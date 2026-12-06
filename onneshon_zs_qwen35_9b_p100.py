# Onneshon (RUET CSE Fest 2k27 Datathon) - zero-shot MCQ scoring with an open-weight VLM.
# Runs fully inside a Kaggle Notebook (GPU T4 x2). Internet is used only to download the
# public open-weight checkpoint + pip packages. No external inference APIs.
#
# Method: give the VLM the image + Bangla question + 5 options, read next-token logits of
# the letters A-E, pick the argmax. Per-sample logits are saved for later ensembling.
import os, sys, json, csv, time, subprocess, random
from pathlib import Path

CFG = dict(
    MODEL_ID="Qwen/Qwen3.5-9B",
    QUANT="4bit",          # "none" (fp16) | "4bit" | "8bit"
    N_VAL=600,            # number of labelled train rows to score first (0 = skip, -1 = all)
    MAX_SIDE=1280,      # longest image side in pixels
    UPSCALE=1,        # >1 enlarges small images before patching (more visual tokens for small text)
    TIME_BUDGET_H=8,
    RUN_TEST=True,
    ZOOM=False,              # question-conditioned region re-attending: model localises the needed region, crop is added as 2nd view
    USE_KB=False,          # append offline Bangla-Wikipedia glossary lines for options (needs glossary dataset)
    N_PERM=1,          # cyclic option rotations averaged per sample (1 = none, 5 = full debias)
    SEED=0,
)
print(CFG, flush=True)
T0 = time.monotonic()
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run("nvidia-smi; df -h /tmp /kaggle/working; free -g", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers==5.13.0",
                "accelerate", "bitsandbytes"], check=True)

import torch
from PIL import Image, ImageOps

LETTERS = "ABCDE"
INPUT, OUTPUT = Path("/kaggle/input"), Path("/kaggle/working")


def load_jsonl(path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


roots = [p.parent for p in INPUT.rglob("sample_submission.csv") if (p.parent / "test.jsonl").is_file()]
assert len(roots) == 1, roots
data = roots[0]
train_rows, test_rows = load_jsonl(data / "train.jsonl"), load_jsonl(data / "test.jsonl")
with (data / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as fh:
    submission_ids = [r["id"] for r in csv.DictReader(fh)]
test_by_id = {r["id"]: r for r in test_rows}
print(len(train_rows), len(test_rows), flush=True)

rng = random.Random(CFG["SEED"])
val_rows = list(train_rows)
rng.shuffle(val_rows)  # fixed order: any prefix is a reproducible random subset
if CFG["N_VAL"] >= 0:
    val_rows = val_rows[: CFG["N_VAL"]]


def load_image(row):
    with Image.open(data / row["image"]) as f:
        f.seek(0)
        im = ImageOps.exif_transpose(f).convert("RGB")
    if CFG["UPSCALE"] > 1:   # native-resolution tokenizer => resolution is the visual-token budget knob
        f_ = min(CFG["UPSCALE"], CFG["MAX_SIDE"] / max(im.size))
        if f_ > 1:
            im = im.resize((round(im.width * f_), round(im.height * f_)), Image.Resampling.LANCZOS)
    im.thumbnail((CFG["MAX_SIDE"], CFG["MAX_SIDE"]), Image.Resampling.LANCZOS)
    w, h = im.size
    if min(w, h) < 56:  # guard against degenerate tiny images
        s = 56 / min(w, h)
        im = im.resize((max(56, round(w * s)), max(56, round(h * s))))
    return im


from transformers import AutoModelForImageTextToText, AutoProcessor

processor = AutoProcessor.from_pretrained(CFG["MODEL_ID"])
if hasattr(processor.image_processor, "max_soft_tokens"):   # Gemma-4: use the largest visual token budget (OCR)
    processor.image_processor.max_soft_tokens = 1120
kw = dict(device_map="auto", low_cpu_mem_usage=True)
n_gpu = torch.cuda.device_count()
kw["max_memory"] = {i: "13GiB" for i in range(n_gpu)}
if CFG["QUANT"] == "4bit":
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16)
elif CFG["QUANT"] == "8bit":
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
try:
    model = AutoModelForImageTextToText.from_pretrained(CFG["MODEL_ID"], dtype=torch.float16, **kw).eval()
except Exception as e:   # e.g. Gemma-4 unified checkpoints register under the multimodal auto class
    print("ImageTextToText auto class failed:", repr(e)[:200], flush=True)
    from transformers import AutoModelForMultimodalLM
    model = AutoModelForMultimodalLM.from_pretrained(CFG["MODEL_ID"], dtype=torch.float16, **kw).eval()
print("loaded in %.0fs" % (time.monotonic() - T0), getattr(model, "hf_device_map", None), flush=True)
subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv; df -h /tmp", shell=True)

tok = processor.tokenizer
opt_ids = []
for L in LETTERS:
    ids = tok.encode(L, add_special_tokens=False)
    assert len(ids) == 1, (L, ids)
    opt_ids.append(ids[0])
opt_ids_t = torch.tensor(opt_ids)

import re, unicodedata
GLOSS = {}
if CFG["USE_KB"]:
    gp = list(INPUT.rglob("glossary.jsonl"))
    assert len(gp) == 1, gp
    for line in gp[0].open(encoding="utf-8"):
        d = json.loads(line)
        GLOSS[d["key"]] = d["text"]
    print("glossary entries", len(GLOSS), flush=True)


def kb_block(options):
    """Offline RAG: exact-title glossary lookup per option. Used only when most options are named
    entities with an entry (>=3 hits, no purely numeric options) so colours/years/counts add no noise."""
    def norm(s):
        s = re.sub(r"\(.*?\)", "", unicodedata.normalize("NFC", s))
        return re.sub(r"\s+", " ", s).strip().lower()
    if not GLOSS or any(re.fullmatch(r"[\d০-৯\s.,টি]+", o) for o in options):
        return ""
    hits = [(o, GLOSS[norm(o)]) for o in options if norm(o) in GLOSS and len(norm(o)) >= 4]
    if len(hits) < 3:
        return ""
    return "\n\nসহায়ক তথ্য (উইকিপিডিয়া থেকে):\n" + "\n".join(f"- {o}: {t[:200]}" for o, t in hits)


INSTR = "ছবি দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। শুধু উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।"


def prompt_for(row, n_img=1):
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, row["options_bn"]))
    text = f"{INSTR}\n{row['question_bn']}\n{options}" + kb_block(row["options_bn"])
    if n_img > 1:
        text = "প্রথম ছবিটি সম্পূর্ণ দৃশ্য; দ্বিতীয় ছবিটি তারই প্রাসঙ্গিক অংশের বড় করা রূপ।\n" + text
    messages = [{"role": "user", "content": [{"type": "image"}] * n_img + [{"type": "text", "text": text}]}]
    try:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


print(prompt_for(train_rows[0]), flush=True)
first_dev = next(model.parameters()).device


def to_dev(inputs):
    inputs = inputs.to(first_dev)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(model.dtype)
    return inputs


@torch.inference_mode()
def score_once(row, images):
    inputs = processor(text=[prompt_for(row, len(images))], images=images, return_tensors="pt")
    n_tok = inputs["input_ids"].shape[1]
    inputs = to_dev(inputs)
    try:
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    except TypeError:
        out = model(**inputs, use_cache=False)
    logits = out.logits[0, -1].float().cpu()
    return torch.log_softmax(logits[opt_ids_t], -1), n_tok, tok.decode([int(logits.argmax())])


GROUND = ("Question about this image: {q}\nLocate the single image region that must be looked at closely to answer "
          "this question (for example the sign, banner, object or person it refers to). "
          "Output only its bounding box as JSON: {{\"bbox_2d\": [x1, y1, x2, y2]}}")


def parse_box(text, w, h, pad=0.15, min_frac=0.25):
    """Parse 4 numbers (Qwen grounding convention: 0-1000 relative coords) -> padded pixel box, or None."""
    m = re.search(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text)
    if not m:
        return None
    x0, y0, x1, y1 = (float(v) / 1000 for v in m.groups())
    if not (0 <= x0 < x1 <= 1.001 and 0 <= y0 < y1 <= 1.001):
        return None
    bw, bh = max(x1 - x0, min_frac) * (1 + 2 * pad), max(y1 - y0, min_frac) * (1 + 2 * pad)
    if bw * bh > 0.7:                      # box is (almost) the whole image: zooming adds nothing
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = min(bw, 1), min(bh, 1)
    cx, cy = min(max(cx, bw / 2), 1 - bw / 2), min(max(cy, bh / 2), 1 - bh / 2)
    return (round((cx - bw / 2) * w), round((cy - bh / 2) * h), round((cx + bw / 2) * w), round((cy + bh / 2) * h))


@torch.inference_mode()
def zoom_view(row, image):
    """Stage 1 of region re-attending: the model localises the region; returns (enlarged crop | None, box)."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": GROUND.format(q=row["question_bn"])}]}]
    try:
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = to_dev(processor(text=[prompt], images=[image], return_tensors="pt"))
    out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    box = parse_box(text, *image.size)
    if box is None:
        return None, text[:80]
    crop = image.crop(box)
    f = CFG["MAX_SIDE"] / max(crop.size)
    return crop.resize((round(crop.width * f), round(crop.height * f)), Image.Resampling.LANCZOS), box


ZLOG = {}


def score(row):
    """Average letter log-probs over cyclic rotations of the options (removes position bias)."""
    images = [load_image(row)]
    zinfo = None
    if CFG["ZOOM"]:
        crop, zinfo = zoom_view(row, images[0])
        if crop is not None:
            images.append(crop)
    ZLOG[row["id"]] = zinfo
    acc = torch.zeros(5)
    for k in range(CFG["N_PERM"]):
        opts = row["options_bn"][k:] + row["options_bn"][:k]   # new position j holds original (j+k)%5
        lp, n_tok, top = score_once({**row, "options_bn": opts}, images)
        for j in range(5):
            acc[(j + k) % 5] += lp[j]
        if k == 0:
            n_tok0, top0 = n_tok, top
    return (acc / CFG["N_PERM"]).tolist(), n_tok0, top0


def run(rows, name, deadline):
    path = OUTPUT / f"{name}_logits.jsonl"
    done, correct, n, t = [], 0, 0, time.monotonic()
    with path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            if time.monotonic() > deadline:
                print("TIME BUDGET HIT at", i, flush=True)
                break
            try:
                lg, n_tok, top = score(row)
            except Exception as e:  # keep going; fall back to uniform
                print("ERR", row["id"], repr(e)[:300], flush=True)
                torch.cuda.empty_cache()
                lg, n_tok, top = [0.0] * 5, -1, ""
            pred = LETTERS[max(range(5), key=lambda j: lg[j])]
            rec = {"id": row["id"], "logits": lg, "pred": pred, "n_tok": n_tok, "top": top, "zoom": ZLOG.get(row["id"])}
            if "answer" in row:
                rec["answer"] = row["answer"]
                correct += pred == row["answer"]
            n += 1
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done.append(rec)
            if i < 3 or (i + 1) % 50 == 0 or i + 1 == len(rows):
                el = time.monotonic() - t
                msg = f"[{name}] {i+1}/{len(rows)} {el:.0f}s ({el/(i+1):.2f}s/it) n_tok={n_tok} top={top!r}"
                if "answer" in row:
                    msg += f" acc={correct/n:.4f}"
                print(msg, flush=True)
    return done


deadline = T0 + CFG["TIME_BUDGET_H"] * 3600
if val_rows:
    val = run(val_rows, "val", deadline)
    acc = sum(r["pred"] == r["answer"] for r in val) / max(1, len(val))
    print(f"VAL ACC {acc:.4f} on {len(val)}", flush=True)
    json.dump({"cfg": CFG, "val_acc": acc, "n_val": len(val)}, open(OUTPUT / "summary.json", "w"))

if CFG["RUN_TEST"]:
    rows = [test_by_id[i] for i in submission_ids]
    preds = {r["id"]: r["pred"] for r in run(rows, "test", deadline)}
    missing = [i for i in submission_ids if i not in preds]
    print("missing test preds:", len(missing), flush=True)
    with (OUTPUT / "submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "answer"])
        for i in submission_ids:
            w.writerow([i, preds.get(i, "A")])
    print("saved submission.csv", flush=True)
print("total %.0fs" % (time.monotonic() - T0))
