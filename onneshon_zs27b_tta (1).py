# %% [code]
# Onneshon (RUET CSE Fest 2k27 Datathon) - QLoRA fine-tuning + inference of an open-weight VLM for Bangla MCQ-VQA.
# Runs fully OFFLINE inside a Kaggle Notebook (GPU T4 x2, internet OFF). Inputs attached to the notebook:
#   - the competition data
#   - onneshon-mirror-qwen35-9b : unmodified Qwen/Qwen3.5-9B checkpoint (Apache-2.0) + Python wheels
#   - onneshon-kb-bnwiki        : glossary.jsonl built from the Bangla Wikipedia dump (CC BY-SA 4.0), optional
#
# Method
#   * Each T4 runs its own process (one job per GPU), so the two GPUs train / score two models at once.
#   * Prompt = image + Bangla question + five options. The model is read out through the next-token logits of
#     the letters A-E. Fine-tuning minimises cross-entropy on exactly those five logits (LoRA on the language
#     model, vision tower frozen, base weights 4-bit), with the option order re-shuffled for every sample so the
#     model cannot learn a position prior.
#   * Folds are fixed: fold 0 is the 600-row holdout used by every earlier notebook; folds 1-4 split the rest.
#   * Inference: one pass per row; rows whose top probability is below a threshold get four extra passes with
#     the options cyclically rotated. The image + question prefix is encoded once and re-used (KV cache), so a
#     rotation costs only the few option tokens. A run-time self-check compares cached vs. uncached scores and
#     disables the cache if they disagree.
#   * Optional offline RAG: exact-title Wikipedia glossary lines for the answer options are appended to the prompt.
import os, sys, json, csv, time, subprocess, random, re, unicodedata, math, copy, traceback, shutil
from pathlib import Path

CFG = dict(
    MODEL_DIR_HINT="Qwen3.5-9B",       # path fragment of the attached checkpoint folder under /kaggle/input
    MODEL_OVERLAY="",                  # attached folder whose small files replace the checkpoint's (see locate_model)
    HF_FALLBACK="",                    # debugging only (CPU rehearsal with internet): HF repo id to download
    QUANT="4bit",                      # "none" | "4bit"
    SPLIT_GPUS=False,                  # True: ONE model over both T4s (27B); jobs then run one after another
    MAX_MEMORY=["9GiB", "10GiB"],      # per-GPU cap for the weights when SPLIT_GPUS (the rest is for training)
    FLA="auto",                        # "auto": install the attached flash-linear-attention wheels and keep them
                                       # only if a GPU self-test against the torch reference passes; "off"
    JOBS=[dict(name="f0_base", fold=0, use_kb=False, seed=0),
          dict(name="f0_kb", fold=0, use_kb=True, seed=0)],
    # ---- training
    EPOCHS=2, LR=2e-4, ACCUM=8, WARMUP_UPDATES=30, MAX_GRAD_NORM=1.0,
    LORA_R=16, LORA_ALPHA=32, LORA_DROPOUT=0.05,
    TRAIN_SIDE=896,                    # longest image side while training (fewer visual tokens => faster steps)
    # ---- fitting a 15 GB T4: short samples train normally, long ones (e.g. with glossary lines) with gradient
    # checkpointing, and anything that still does not fit gets a smaller image. The token-count thresholds are
    # measured on the GPU before training (peak memory of a median / long / longest sample) and tightened by
    # any out-of-memory error afterwards.
    GRAD_CKPT=False,                   # True = checkpoint every sample
    MEM_FRAC=0.92,                     # share of GPU memory a training step may use
    SHRINK_SIDES=[768, 640, 512],
    CKPT_ABOVE=None, SHRINK_ABOVE=None,   # debugging: preset the token-count thresholds
    MAX_TRAIN_STEPS=0,                 # >0 caps the number of samples seen (smoke tests)
    TRAIN_BUDGET_H=5.0,                # training must END by this wall-clock mark: the step count (and with it the
                                       # LR schedule) is shortened from the measured step time, not cut off
    MULTI_SESSION=False,               # True: no shortening; at the budget mark the full training state is saved
                                       # (<job>/resume) and the next notebook session continues from it
    RESUME_FROM="",                    # path fragment of the attached previous session whose <job>/resume to load
    TOTAL_BUDGET_H=11.2,               # nothing new is started after this mark (Kaggle limit is 12 h)
    # ---- early-abort gates: stop burning GPU quota if the run is clearly broken
    PROBE_AT=320, PROBE_N=100, PROBE_MIN_ACC=0.50,
    CACHE_CHECK_N=3,                   # rows scored with forced rotations before training (prefix-cache self-check)
    ZS_CHECK_N=30, ZS_MIN_ACC=0.40,    # zero-shot holdout rows scored before training (earlier notebook: 0.65)
    # ---- inference
    INFER_SIDE=1280, EXTRA_EVAL_SIDE=896, EXTRA_EVAL_N=200,
    INFER_SIDES=[1280, 896],           # the holdout is scored at each; the test uses the best (ties: the smaller)
    SIDE_TOL=0.005,
    N_PERM=5, TTA_CONF_VAL=0.90, TTA_CONF_TEST=0.60, KB_CHARS=160, KB_MIN_HITS=3,
    N_VAL=-1, N_TEST=-1,               # row caps (smoke tests); -1 = all
    RUN_TEST=True, TEST_MIN_VAL_ACC=0.70,   # test scoring only runs if the holdout accuracy clears this bar
    TEST_MODE="best_sharded",          # "best_sharded": after all jobs, the best holdout model scores the test set
                                       # split over both GPUs (half the wall time); "each": every job scores it
)
CFG.update({'MODEL_DIR_HINT': 'qwen3-8-27b-base',
 'MODEL_OVERLAY': 'Qwen3.8-27B-overlay',
 'SPLIT_GPUS': True,
 'MAX_MEMORY': ['13GiB', '13GiB'],
 'FLA': 'off',
 'JOBS': [{'name': 'zs27b_tta',
           'fold': 0,
           'train': False,
           'val': True,
           'test': True,
           'use_kb': False,
           'seed': 0}],
 'INFER_SIDES': [896],
 'INFER_SIDE': 896,
 'TTA_CONF_VAL': 0.9,
 'TTA_CONF_TEST': 0.9,
 'TEST_MODE': 'each',
 'TEST_MIN_VAL_ACC': 0.0})   # settings of this run
if os.environ.get("ONN_CFG"):
    CFG.update(json.loads(os.environ["ONN_CFG"]))
T0 = time.monotonic()
LETTERS = "ABCDE"
ON_KAGGLE = Path("/kaggle/working").is_dir()
INPUT = Path(os.environ.get("ONN_INPUT", "/kaggle/input"))
OUTPUT = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("ONN_OUT", "out"))
OUTPUT.mkdir(parents=True, exist_ok=True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # variable-length inputs fragment less
if ON_KAGGLE and not CFG["HF_FALLBACK"]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
INSTR = "ছবি দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। শুধু উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।"


def elapsed_h():
    return (time.monotonic() - T0) / 3600


# ------------------------------------------------------------------------------------------------ data
def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def find_data():
    if os.environ.get("ONN_DATA"):
        return Path(os.environ["ONN_DATA"])
    roots = [p.parent for p in INPUT.rglob("sample_submission.csv") if (p.parent / "test.jsonl").is_file()]
    assert len(roots) == 1, roots
    return roots[0]


def make_folds(train_rows):
    """Fold 0 = the 600-row holdout of all earlier notebooks (seed-0 shuffle prefix); folds 1-4 = the rest."""
    order = list(train_rows)
    random.Random(0).shuffle(order)
    n0 = 600 if len(order) >= 1500 else len(order) // 5
    rest = order[n0:]
    q = len(rest) // 4
    return [order[:n0]] + [rest[i * q:(i + 1) * q] for i in range(3)] + [rest[3 * q:]]


def norm(s):
    """Glossary lookup key. MUST stay identical to norm() in onneshon-kb-bnwiki."""
    s = unicodedata.normalize("NFC", s).replace("‌", "").replace("‍", "")
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def load_glossary():
    gp = [Path(os.environ["ONN_KB"])] if os.environ.get("ONN_KB") else list(INPUT.rglob("glossary.jsonl"))
    assert len(gp) == 1, ("expected exactly one glossary.jsonl", gp)
    g = {}
    with open(gp[0], encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            t = re.sub(r"\(\s*[;,]?\s*\)\s*", "", d["text"])          # brackets emptied by template removal
            g[d["key"]] = re.sub(r"\(\s*[;,]\s*", "(", t)
    return g


def kb_block(options, gloss):
    """Offline RAG: exact-title glossary lookup per option. Fires only when most options are named entities
    with an entry and none is purely numeric, so colours / years / counts add no noise."""
    if not gloss or any(re.fullmatch(r"[\d০-৯\s.,টি]+", o) for o in options):
        return ""
    hits = [(o, gloss[norm(o)]) for o in options if len(norm(o)) >= 4 and norm(o) in gloss]
    if len(hits) < CFG["KB_MIN_HITS"]:
        return ""
    return "\n\nসহায়ক তথ্য (উইকিপিডিয়া থেকে):\n" + "\n".join(f"- {o}: {t[:CFG['KB_CHARS']]}" for o, t in hits)


def user_text(question, options, gloss):
    opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, options))
    return f"{INSTR}\n{question}\n{opts}" + kb_block(options, gloss)


# ------------------------------------------------------------------------------------------------ worker
class Log:
    def __init__(self, path, prefix):
        self.path, self.prefix = path, prefix

    def __call__(self, *a):
        msg = self.prefix + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"{time.monotonic() - T0:8.0f}s {msg}\n")


class EarlyAbort(RuntimeError):
    pass


class SessionPaused(RuntimeError):
    pass


def mem_now():
    import torch
    return "/".join("%.1f" % (torch.cuda.memory_allocated(i) / 2 ** 30) for i in range(torch.cuda.device_count())) + "GB"


def locate_model():
    """The attached checkpoint: a folder with config.json + safetensors whose path contains MODEL_DIR_HINT.
    With MODEL_OVERLAY, small files (tokenizer, chat template, ...) from that attached folder replace the
    checkpoint's own; the merge is a folder of symlinks, so nothing large is copied."""
    if CFG["HF_FALLBACK"]:                          # debugging only (CPU rehearsal with a tiny model)
        from huggingface_hub import snapshot_download
        return snapshot_download(CFG["HF_FALLBACK"])
    cands = sorted({p.parent for p in INPUT.rglob("config.json")
                    if CFG["MODEL_DIR_HINT"] in str(p.parent) and any(p.parent.glob("*.safetensors"))})
    if len(cands) != 1:
        raise FileNotFoundError("expected one checkpoint matching %r, found %s" % (CFG["MODEL_DIR_HINT"], cands))
    base = cands[0]
    if not CFG["MODEL_OVERLAY"]:
        return str(base)
    ov = [p for p in INPUT.rglob(CFG["MODEL_OVERLAY"]) if p.is_dir()]
    assert len(ov) == 1, ("overlay folder", CFG["MODEL_OVERLAY"], ov)
    merged = Path("/tmp/onn_model") if ON_KAGGLE else OUTPUT / "_merged_model"
    if merged.exists():
        shutil.rmtree(merged)
    merged.mkdir(parents=True)
    for f in base.iterdir():
        if f.is_file():
            try:
                (merged / f.name).symlink_to(f)
            except OSError:                        # Windows without symlink rights (local tests only)
                shutil.copyfile(f, merged / f.name)
    for f in ov[0].iterdir():
        if f.is_file():
            if (merged / f.name).exists() or (merged / f.name).is_symlink():
                (merged / f.name).unlink()
            shutil.copyfile(f, merged / f.name)
    print("model folder: weights from", base, "| small files from", ov[0], flush=True)
    return str(merged)


def peft_ready():
    """The Kaggle image ships a torchao that PEFT refuses to work next to (ImportError inside its LoRA layer
    dispatch). torchao is not used here, so PEFT is told it is absent."""
    try:
        import peft.import_utils as iu
        import peft.tuners.lora.torchao as lt
        iu.is_torchao_available = lambda: False
        lt.is_torchao_available = lambda: False
    except Exception as e:
        print("peft torchao guard not applied:", repr(e)[:200], flush=True)


def worker(idx, job, gpu):
    out = OUTPUT / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt", f"[{job['name']}] ")
    summary = {"job": job, "cfg": CFG, "status": "started"}
    try:
        if gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)     # must happen before CUDA is initialised
        run_job(job, out, log, summary)
        summary["status"] = "ok"
    except EarlyAbort as e:
        summary["status"] = "aborted: " + str(e)
        log("ABORTED:", e)
    except SessionPaused as e:
        summary = json.load(open(out / "summary.json"))
        summary["status"] = "paused: " + str(e)
    except Exception:
        summary["status"] = "error"
        summary["error"] = traceback.format_exc()[-3000:]
        log(traceback.format_exc())
    summary["hours"] = round(elapsed_h(), 3)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    log("job finished:", summary["status"], "at %.2f h" % elapsed_h())


def run_job(job, out, log, summary):
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor

    random.seed(job.get("seed", 0))
    torch.manual_seed(job.get("seed", 0))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.set_num_threads(4 if CFG["SPLIT_GPUS"] else 2)   # two workers share the notebook's four CPU cores
    dev = torch.device("cuda:0" if cuda else "cpu")
    data = find_data()
    train_rows, test_rows = load_jsonl(data / "train.jsonl"), load_jsonl(data / "test.jsonl")
    with open(data / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
        submission_ids = [r["id"] for r in csv.DictReader(fh)]
    folds = make_folds(train_rows)
    fold = job.get("fold", 0)
    val_rows = folds[fold] if fold >= 0 else []
    val_ids = {r["id"] for r in val_rows}
    fit_rows = [r for r in train_rows if r["id"] not in val_ids]
    if CFG["N_VAL"] >= 0:
        val_rows = val_rows[:CFG["N_VAL"]]
    gloss = load_glossary() if job.get("use_kb") else {}
    kb_rate = sum(bool(kb_block(r["options_bn"], gloss)) for r in train_rows) / len(train_rows)
    log(f"fold {fold}: fit {len(fit_rows)} val {len(val_rows)} test {len(test_rows)} | glossary {len(gloss)} "
        f"entries, fires on {kb_rate:.1%} of train rows | cuda={cuda}")
    summary["kb_fire_rate_train"] = kb_rate

    # ---------------- model
    model_dir = os.environ.get("ONN_MODEL") or locate_model()
    processor = AutoProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    kw = dict(low_cpu_mem_usage=True)
    dtype = torch.float16 if cuda else torch.float32
    if CFG["QUANT"] == "4bit" and cuda:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    n_dev = torch.cuda.device_count() if cuda else 0
    if CFG["SPLIT_GPUS"] and n_dev >= 2:
        # one model over both T4s (layer by layer): for checkpoints that do not fit one 15 GB card
        kw["device_map"] = "auto"
        kw["max_memory"] = {i: CFG["MAX_MEMORY"][i] for i in range(n_dev)}
    t = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, **kw)
    if "device_map" not in kw:
        model = model.to(dev)
    model.eval()
    base_dtype = model.dtype
    dev = model.get_input_embeddings().weight.device      # inputs go where the embedding lives
    devmap = getattr(model, "hf_device_map", None)
    if devmap and len(set(map(str, devmap.values()))) > 1:
        per = {}
        for v in devmap.values():
            per[str(v)] = per.get(str(v), 0) + 1
        log("model split over devices (modules per device):", per)
    log("model %s loaded in %.0fs, dtype %s | memory %s" % (model_dir, time.monotonic() - t, base_dtype,
                                                            mem_now() if cuda else "cpu"))
    opt_ids = []
    for L in LETTERS:
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, (L, ids)
        opt_ids.append(ids[0])
    opt_ids_t = torch.tensor(opt_ids)
    state = {"model": model, "cache_ok": True, "cache_checks": 0, "no_keep": False}

    def mem():
        if not cuda:
            return "cpu"
        return "/".join("%.1f" % (torch.cuda.max_memory_allocated(i) / 2 ** 30) for i in range(n_dev)) + "GB"

    def letters_of(out):
        lg = out.logits[0, -1].float()
        return lg[opt_ids_t.to(lg.device)]

    def load_image(row, side):
        with Image.open(data / row["image"]) as f:
            f.seek(0)
            im = ImageOps.exif_transpose(f).convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        w, h = im.size
        if min(w, h) < 56:  # guard against degenerate tiny images
            s = 56 / min(w, h)
            im = im.resize((max(56, round(w * s)), max(56, round(h * s))))
        return im

    def prompt_for(question, options):
        messages = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": user_text(question, options, gloss)}]}]
        try:
            return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def to_dev(inputs):
        inputs = inputs.to(dev)
        for k, v in inputs.items():
            if torch.is_floating_point(v):
                inputs[k] = v.to(base_dtype)
        return inputs

    def forward(**inputs):
        """Model call that returns only the last position's logits where the model supports it."""
        if not state["no_keep"]:
            try:
                return state["model"](**inputs, logits_to_keep=1)
            except TypeError:
                state["no_keep"] = True
        return state["model"](**inputs)

    def letter_logp(out):
        return torch.log_softmax(letters_of(out), -1)

    def amp():
        return torch.autocast("cuda", dtype=torch.float16, enabled=cuda)

    # ---------------- scoring (single pass + confidence-routed rotations over a cached prefix)
    def full_pass(question, options, image):
        inputs = to_dev(processor(text=[prompt_for(question, options)], images=[image], return_tensors="pt"))
        with amp():
            out = forward(**inputs, use_cache=False)
        return letter_logp(out).cpu(), inputs

    def rotations_cached(row, inputs0, ks):
        """Score rotations `ks` re-using the keys/values of the shared prefix (image + instruction + question).
        The split point is found on the un-expanded text; image placeholders live entirely in the prefix, so
        the suffix has the same length in the expanded sequence."""
        opts = row["options_bn"]
        text_ids = [tok(prompt_for(row["question_bn"], opts[k:] + opts[:k]), add_special_tokens=False)["input_ids"]
                    for k in [0] + list(ks)]
        sentinel = tok(prompt_for(row["question_bn"], ["@@"] * 5), add_special_tokens=False)["input_ids"]
        lcp = 0
        while lcp < min(len(sentinel), len(text_ids[0])) and sentinel[lcp] == text_ids[0][lcp]:
            lcp += 1
        lcp -= 2                                    # safety margin against merges across the boundary
        ids0 = inputs0["input_ids"][0]
        n_suf0 = len(text_ids[0]) - lcp
        assert lcp > 0 and ids0[-n_suf0:].tolist() == text_ids[0][lcp:], "suffix alignment"
        n_pre = ids0.shape[0] - n_suf0
        n_all = ids0.shape[0]                       # every per-token input is cut to the prefix; pixels stay whole
        pre = {k: (v[:, :n_pre] if v.dim() == 2 and v.shape[1] == n_all and not torch.is_floating_point(v) else v)
               for k, v in inputs0.items()}
        with amp():
            out_pre = forward(**pre, use_cache=True)
        past, delta = out_pre.past_key_values, out_pre.rope_deltas
        assert delta is not None, "model output carries no rope_deltas"
        res = {}
        for j, k in enumerate([0] + list(ks)):
            if k == 0 and state["cache_checks"] >= 3:
                continue                            # k=0 is only re-scored for the self-check
            ids = text_ids[j]
            assert ids[:lcp] == text_ids[0][:lcp], "prefix mismatch"
            suf = torch.tensor([ids[lcp:]], device=dev)
            mask = torch.ones((1, n_pre + suf.shape[1]), dtype=inputs0["attention_mask"].dtype, device=dev)
            # Text after the image continues the multimodal rotary positions: token index + the image's offset
            # (the same rule the model applies during generation).
            pos = torch.arange(n_pre, n_pre + suf.shape[1], device=dev).view(1, 1, -1).expand(3, 1, -1) + delta.to(dev)
            with amp():
                out = forward(input_ids=suf, attention_mask=mask, position_ids=pos,
                              past_key_values=copy.deepcopy(past), use_cache=True)
            res[k] = letter_logp(out).cpu()
        return res

    def unrotate(lp, k):
        """Rotation k put original option (j+k)%5 at position j; map scores back to the original order."""
        o = torch.zeros(5)
        for j in range(5):
            o[(j + k) % 5] = lp[j]
        return o

    @torch.inference_mode()
    def score(row, side, tta_conf):
        image = load_image(row, side)
        lp0, inputs0 = full_pass(row["question_bn"], row["options_bn"], image)
        n_tok = int(inputs0["input_ids"].shape[1])
        rots = [lp0.tolist()]
        if CFG["N_PERM"] > 1 and float(lp0.max().exp()) < tta_conf:
            ks = list(range(1, CFG["N_PERM"]))
            got = None
            if state["cache_ok"]:
                try:
                    got = rotations_cached(row, inputs0, ks)
                    if 0 in got:                    # self-check on the first rows: cached k=0 vs. the full pass
                        d = float((got[0] - lp0).abs().max())
                        state["cache_checks"] += 1
                        log(f"prefix-cache self-check {state['cache_checks']}/3: max |dlogp| = {d:.4f}")
                        if d > 0.15:
                            raise ValueError("cached scores differ from full pass")
                except Exception as e:
                    state["cache_ok"], got = False, None
                    log("prefix cache DISABLED:", repr(e)[:300])
            if got is None:
                opts = row["options_bn"]
                got = {k: full_pass(row["question_bn"], opts[k:] + opts[:k], image)[0] for k in ks}
            rots += [unrotate(got[k], k).tolist() for k in ks]
        final = torch.tensor(rots).mean(0)
        return final.tolist(), rots, n_tok

    def evaluate(rows, name, side, tta_conf, deadline_h, quiet=False):
        path = out / f"{name}_logits.jsonl"
        done, correct, k0_correct, n_tta, t = [], 0, 0, 0, time.monotonic()
        with open(path, "w", encoding="utf-8") as fh:
            for i, row in enumerate(rows):
                if elapsed_h() > deadline_h:
                    log(f"[{name}] TIME BUDGET HIT at {i}")
                    break
                try:
                    lg, rots, n_tok = score(row, side, tta_conf)
                except Exception as e:  # keep going; fall back to uniform
                    log("ERR", row["id"], repr(e)[:300])
                    if cuda:
                        torch.cuda.empty_cache()
                    lg, rots, n_tok = [0.0] * 5, [[0.0] * 5], -1
                pred = LETTERS[max(range(5), key=lambda j: lg[j])]
                rec = {"id": row["id"], "logits": lg, "pred": pred, "n_tok": n_tok, "rot": rots}
                n_tta += len(rots) > 1
                if "answer" in row:
                    rec["answer"] = row["answer"]
                    correct += pred == row["answer"]
                    k0_correct += LETTERS[max(range(5), key=lambda j: rots[0][j])] == row["answer"]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done.append(rec)
                if not quiet and (i < 2 or (i + 1) % 100 == 0 or i + 1 == len(rows)):
                    el = time.monotonic() - t
                    msg = f"[{name}] {i + 1}/{len(rows)} {el:.0f}s ({el / (i + 1):.2f}s/row) n_tok={n_tok} tta_rows={n_tta}"
                    if "answer" in row:
                        msg += f" acc={correct / (i + 1):.4f} single-pass acc={k0_correct / (i + 1):.4f}"
                    log(msg + " mem " + mem())
        n = max(1, len(done))
        res = {"n": len(done), "tta_rows": n_tta, "s_per_row": round((time.monotonic() - t) / n, 3)}
        if rows and "answer" in rows[0]:
            res.update(acc=correct / n, acc_single_pass=k0_correct / n)
        return done, res

    # ---------------- pre-flight on the untouched model: a few minutes that protect the hours after them
    will_train = job.get("train", True) and not job.get("adapter") and not job.get("adapter_path")
    if will_train and val_rows and CFG["CACHE_CHECK_N"] > 0 and CFG["N_PERM"] > 1:
        evaluate(val_rows[:CFG["CACHE_CHECK_N"]], "cache_check", CFG["INFER_SIDE"], 1.01, CFG["TOTAL_BUDGET_H"], quiet=True)
        summary["prefix_cache_ok"] = state["cache_ok"]
        log("prefix cache", "verified" if state["cache_ok"] else "DISABLED (rotations will use full passes)")
    if will_train and val_rows and CFG["ZS_CHECK_N"] > 0:
        _, r = evaluate(val_rows[:CFG["ZS_CHECK_N"]], "zs_check", CFG["INFER_SIDE"], 0.0, CFG["TOTAL_BUDGET_H"], quiet=True)
        summary["zero_shot_check"] = r
        log("zero-shot check:", r, "mem", mem())
        if r["acc"] < CFG["ZS_MIN_ACC"]:
            raise EarlyAbort("zero-shot accuracy %.3f below %.2f: the pipeline is broken" % (r["acc"], CFG["ZS_MIN_ACC"]))

    # ---------------- fine-tuning
    peft_ready()
    if job.get("adapter") or job.get("adapter_path"):
        from peft import PeftModel
        if job.get("adapter_path"):
            cands = [Path(job["adapter_path"])]
        else:
            cands = [p.parent for p in INPUT.rglob("adapter_config.json") if job["adapter"] in p.parts]
        assert len(cands) == 1, (job.get("adapter"), cands)
        state["model"] = PeftModel.from_pretrained(model, str(cands[0])).eval()
        log("loaded adapter", cands[0])
    elif job.get("train", True):
        from peft import LoraConfig, get_peft_model
        # Qwen3.5 interleaves full-attention layers (q/k/v/o_proj) with linear-attention layers
        # (in_proj_qkv / in_proj_z / out_proj); every layer has a gated MLP. All of them get an adapter.
        want = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj")
        lin = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "language_model" in n]
        targets = [n for n in lin if n.rsplit(".", 1)[-1] in want] or lin
        assert targets, "no LoRA target modules found"
        log(f"LoRA on {len(targets)} linear layers of the language model (of {len(lin)}); e.g. {targets[:2]}")
        for p in model.parameters():
            p.requires_grad_(False)
        model.config.use_cache = False
        resume = None
        if CFG["RESUME_FROM"]:
            rs = [p.parent for p in INPUT.rglob("resume_state.pt")
                  if CFG["RESUME_FROM"] in str(p) and p.parent.parent.name == job["name"]]
            assert len(rs) == 1, ("resume state of", job["name"], CFG["RESUME_FROM"], rs)
            resume = rs[0]
        if resume:
            from peft import PeftModel
            peft_model = PeftModel.from_pretrained(model, str(resume / "adapter"), is_trainable=True)
        else:
            peft_model = get_peft_model(model, LoraConfig(
                r=CFG["LORA_R"], lora_alpha=CFG["LORA_ALPHA"], lora_dropout=CFG["LORA_DROPOUT"],
                target_modules=targets, bias="none"))
        named = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        for p in params:
            p.data = p.data.float()
        log("trainable params: %.1fM" % (sum(p.numel() for p in params) / 1e6))
        state["model"] = peft_model
        n_steps = len(fit_rows) * CFG["EPOCHS"]
        if CFG["MAX_TRAIN_STEPS"] > 0:
            n_steps = min(n_steps, CFG["MAX_TRAIN_STEPS"])
        plan = {"n_steps": n_steps, "n_updates": max(1, math.ceil(n_steps / CFG["ACCUM"]))}
        opt = torch.optim.AdamW(params, lr=CFG["LR"], weight_decay=0.0)

        def lr_at(u):                               # reads `plan`, so a shortened run still ends its cosine
            if u < CFG["WARMUP_UPDATES"]:
                return (u + 1) / CFG["WARMUP_UPDATES"]
            p = (u - CFG["WARMUP_UPDATES"]) / max(1, plan["n_updates"] - CFG["WARMUP_UPDATES"])
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        rng = random.Random(1000 + job.get("seed", 0))
        inf = float("inf")
        fit = {"ckpt_above": 0 if CFG["GRAD_CKPT"] else (inf if CFG["CKPT_ABOVE"] is None else CFG["CKPT_ABOVE"]),
               "shrink_above": inf if CFG["SHRINK_ABOVE"] is None else CFG["SHRINK_ABOVE"],
               "ckpt_on": False, "ckpt_steps": 0, "shrunk_steps": 0, "ooms": 0}
        sides = [CFG["TRAIN_SIDE"]] + [s for s in CFG["SHRINK_SIDES"] if s < CFG["TRAIN_SIDE"]]

        def set_ckpt(on):
            if fit["ckpt_on"] != on:
                if on:      # non-reentrant: gradients reach the adapters although no model input requires grad
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                else:
                    model.gradient_checkpointing_disable()
                fit["ckpt_on"] = on

        def fwd_bwd(inputs, gold):
            with amp():
                o = forward(**inputs, use_cache=False)
            logits = letters_of(o)
            loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([gold], device=logits.device))
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            scaler.scale(loss / CFG["ACCUM"]).backward()
            return float(loss.detach()), int(logits.argmax()) == gold

        def train_sample(row, options, gold):
            """Forward + backward of one sample in the cheapest mode that fits the GPU: plain, then gradient
            checkpointing, then a smaller image. An out-of-memory error tightens the token-count thresholds for
            all later samples and the sample is retried one rung down. `reset` reports that the gradients
            accumulated so far in this window had to be dropped."""
            res, si = {"reset": False}, 0
            for _ in range(2 * len(sides) + 2):
                inputs = to_dev(processor(text=[prompt_for(row["question_bn"], options)],
                                          images=[load_image(row, sides[si])], return_tensors="pt"))
                n = int(inputs["input_ids"].shape[1])
                if n > fit["shrink_above"] and si + 1 < len(sides):
                    si += 1
                    continue
                set_ckpt(n > fit["ckpt_above"])
                err = None
                try:
                    loss, hit = fwd_bwd(inputs, gold)
                except FloatingPointError:
                    err = "non-finite loss"
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    err = "OOM"
                if err is None:
                    fit["ckpt_steps"] += fit["ckpt_on"]
                    fit["shrunk_steps"] += si > 0
                    res.update(loss=loss, hit=hit, n=n, ckpt=fit["ckpt_on"], side=sides[si])
                    return res
                del inputs                           # a failed backward may have left partial gradients behind
                opt.zero_grad(set_to_none=True)
                res["reset"] = True
                if cuda:
                    torch.cuda.empty_cache()
                if err == "OOM":
                    fit["ooms"] += 1
                    if not fit["ckpt_on"]:
                        fit["ckpt_above"] = min(fit["ckpt_above"], n - 1)
                        log(f"OOM at {n} tokens -> gradient checkpointing above {fit['ckpt_above']} tokens")
                        continue
                    if si + 1 < len(sides):
                        fit["shrink_above"] = min(fit["shrink_above"], n - 1)
                        si += 1
                        log(f"OOM at {n} tokens with checkpointing -> smaller image above {fit['shrink_above']} tokens")
                        continue
                res["skip"] = err
                return res
            res["skip"] = "no fitting mode"
            return res

        # The whole sample schedule (order + option shuffles of every epoch) is drawn up front from the seed, so
        # a session that resumes at step k sees exactly the samples an uninterrupted run would have seen.
        schedule = []
        for epoch in range(CFG["EPOCHS"]):
            order = list(fit_rows)
            rng.shuffle(order)
            schedule += [(epoch, row, rng.sample(range(5), 5)) for row in order]   # perm[j] = original option at j
        step, skipped, train_secs = 0, 0, 0.0
        if resume:
            st = torch.load(resume / "resume_state.pt", map_location="cpu", weights_only=False)
            assert st["names"] == [n for n, _ in named], "adapter parameter order changed between sessions"
            opt.load_state_dict(st["opt"])
            plan.update(st["plan"])
            sched.load_state_dict(st["sched"])
            if st.get("scaler"):
                scaler.load_state_dict(st["scaler"])
            for k in ("ckpt_above", "shrink_above"):
                fit[k] = inf if st["fit"][k] is None else st["fit"][k]
            step, skipped, train_secs = st["step"], st["skipped"], st["train_secs"]
            summary["resumed"] = {"from": str(resume), "step": step, "of": plan["n_steps"]}
            log(f"RESUMED from {resume} at step {step}/{plan['n_steps']} (lr {sched.get_last_lr()[0]:.2e}, "
                f"{st['sessions']} earlier session(s))")
        sessions = (st["sessions"] if resume else 0) + 1

        def save_resume():
            d = out / "resume"
            d.mkdir(exist_ok=True)
            peft_model.save_pretrained(str(d / "adapter"))
            torch.save({"names": [n for n, _ in named], "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict() if cuda else None, "plan": dict(plan), "step": step,
                        "skipped": skipped, "train_secs": train_secs, "sessions": sessions,
                        "fit": {k: (None if fit[k] == inf else fit[k]) for k in ("ckpt_above", "shrink_above")}},
                       d / "resume_state.pt")

        peft_model.train()
        opt.zero_grad(set_to_none=True)
        fake_gb = CFG.get("DEBUG_CALIB_GB")         # CPU debugging: pretend to be a GPU of this size
        if (cuda or fake_gb) and fit["ckpt_above"] == inf:
            # Memory calibration: peak memory of a median and a long sample gives bytes per token; the longest
            # sample then confirms that the chosen mode fits. Costs four steps. With the model split over two
            # GPUs, memory is counted on the fuller one, scaled to the size of GPU 0.
            if cuda:
                tot = [torch.cuda.get_device_properties(i).total_memory for i in range(n_dev)]
                total = tot[0]

                def reset_peak():
                    for i in range(n_dev):
                        torch.cuda.reset_peak_memory_stats(i)

                peak_of = lambda r: int(max(torch.cuda.max_memory_allocated(i) / tot[i] for i in range(n_dev)) * total)
            else:
                total, reset_peak = fake_gb * 2 ** 30, lambda: None
                peak_of = lambda r: int(2e9 + 4e6 * (r.get("n") or 0))
            limit = CFG["MEM_FRAC"] * total

            def approx_tokens(row):
                with Image.open(data / row["image"]) as f:
                    w, h = f.size
                s = min(1.0, CFG["TRAIN_SIDE"] / max(w, h))
                return w * s * h * s / 1024 + len(tok(user_text(row["question_bn"], row["options_bn"], gloss),
                                                      add_special_tokens=False)["input_ids"])

            sample = random.Random(7).sample(fit_rows, min(400, len(fit_rows)))
            ranked = sorted(sample, key=approx_tokens)
            meas = []
            for i, q in enumerate((0.5, 0.5, 0.9, 1.0)):            # the first step only warms the GPU libraries up
                row = ranked[min(len(ranked) - 1, int(q * len(ranked)))]
                reset_peak()
                t = time.monotonic()
                r = train_sample(row, row["options_bn"], LETTERS.index(row["answer"]))
                opt.zero_grad(set_to_none=True)
                peak = peak_of(r)
                log(f"memory calibration {'warm-up' if i == 0 else 'q=%.1f' % q}: {r.get('n')} tokens, side {r.get('side')}, "
                    f"checkpointing {r.get('ckpt')}, peak {peak / 2 ** 30:.2f} GB, {time.monotonic() - t:.1f}s"
                    + (" SKIPPED " + r["skip"] if "skip" in r else ""))
                if i > 0 and "loss" in r and not r["ckpt"] and r["side"] == sides[0]:
                    meas.append((r["n"], peak))
                if len(meas) == 2 and q == 0.9:
                    (n1, m1), (n2, m2) = meas
                    if n2 > n1 and m2 > m1:
                        fit["ckpt_above"] = min(fit["ckpt_above"], int(n1 + (limit - m1) * (n2 - n1) / (m2 - m1)))
            summary["memory_fit"] = {"limit_gb": round(limit / 2 ** 30, 2), "calibration": meas,
                                     "ckpt_above": None if fit["ckpt_above"] == inf else fit["ckpt_above"],
                                     "shrink_above": None if fit["shrink_above"] == inf else fit["shrink_above"]}
            log(f"memory fit: plain steps up to {fit['ckpt_above']} tokens, checkpointing above, "
                f"smaller image above {fit['shrink_above']} tokens (limit {limit / 2 ** 30:.1f} GB)")
            reset_peak()

        run_loss, run_acc, run_n = 0.0, 0, 0
        has_grad = False
        t_train, step0, secs0 = time.monotonic(), step, train_secs
        # seconds kept back for the accuracy probes that run in between the training steps
        reserve = 2.0 * (CFG["PROBE_N"] + CFG["EXTRA_EVAL_N"] * max(0, CFG["EPOCHS"] - 1))
        paused = False
        while step < plan["n_steps"]:
            # stop only between optimizer updates: a half-accumulated gradient is not part of the saved state
            if step % CFG["ACCUM"] == 0 and step > step0 and (
                    elapsed_h() > CFG["TRAIN_BUDGET_H"] + (0.0 if CFG["MULTI_SESSION"] else 0.25)
                    or step >= CFG.get("DEBUG_PAUSE_AT_STEP", float("inf"))):
                paused = CFG["MULTI_SESSION"]
                break
            t_it = time.monotonic()
            epoch, row, perm = schedule[step]
            options = [row["options_bn"][p] for p in perm]
            gold = perm.index(LETTERS.index(row["answer"]))
            r = train_sample(row, options, gold)
            if "loss" in r:
                has_grad = True
                run_loss += r["loss"]; run_acc += r["hit"]; run_n += 1
            else:
                has_grad = has_grad and not r["reset"]
                skipped += 1
                log(f"step {step}: skipped ({r['skip']}), total skipped {skipped}")
                if skipped > 25 and skipped > 0.05 * (step + 1):
                    raise EarlyAbort("too many skipped training steps (%d)" % skipped)
            step += 1
            if step % CFG["ACCUM"] == 0 or step == plan["n_steps"]:
                if has_grad:                        # a window emptied by a skipped sample has nothing to apply
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, CFG["MAX_GRAD_NORM"])
                    scaler.step(opt)
                    scaler.update()
                opt.zero_grad(set_to_none=True)
                has_grad = False
                sched.step()
            train_secs += time.monotonic() - t_it
            done_here = step - step0
            if done_here in (50, 200, 800) and step < plan["n_steps"]:
                sps = (train_secs - secs0) / done_here
                if CFG["MULTI_SESSION"]:            # no shortening: report how many sessions the schedule needs
                    per = max(1.0, CFG["TRAIN_BUDGET_H"] * 3600 - (time.monotonic() - T0) + sps * done_here)
                    log(f"time plan: {sps:.2f}s/step -> {plan['n_steps'] - step} steps left = "
                        f"{sps * (plan['n_steps'] - step) / 3600:.2f} h; this session trains until "
                        f"{CFG['TRAIN_BUDGET_H']} h, so about {math.ceil(sps * (plan['n_steps'] - step0) / per)} "
                        f"session(s) from step {step0}")
                else:   # time fit: shorten the schedule so that training ends, with its LR decay complete, on budget
                    left = CFG["TRAIN_BUDGET_H"] * 3600 - (time.monotonic() - T0) - reserve
                    cap = step + int(max(0.0, left) / sps)
                    cap = max(step, cap - cap % CFG["ACCUM"])
                    if cap < plan["n_steps"]:
                        log(f"time fit: {sps:.2f}s/step -> {plan['n_steps']} steps do not fit the "
                            f"{CFG['TRAIN_BUDGET_H']} h budget; schedule shortened to {cap} steps "
                            f"({cap / len(fit_rows):.2f} epochs)")
                        plan["n_steps"] = cap
                        plan["n_updates"] = max(1, math.ceil(plan["n_steps"] / CFG["ACCUM"]))
                    else:
                        log(f"time fit: {sps:.2f}s/step -> {plan['n_steps']} steps end at about "
                            f"{(time.monotonic() - T0 + reserve + sps * (plan['n_steps'] - step)) / 3600:.2f} h, within budget")
            if done_here in (10, 50, 100) or step % 200 == 0 or step == plan["n_steps"]:
                sps = (train_secs - secs0) / max(1, done_here)
                log(f"train step {step}/{plan['n_steps']} ep {epoch} loss {run_loss / max(1, run_n):.4f} "
                    f"acc {run_acc / max(1, run_n):.3f} lr {sched.get_last_lr()[0]:.2e} {sps:.2f}s/step "
                    f"-> {sps * plan['n_steps'] / 3600:.2f} h of training in total | checkpointed "
                    f"{fit['ckpt_steps']} shrunk {fit['shrunk_steps']} OOM {fit['ooms']} | mem {mem()}")
                run_loss, run_acc, run_n = 0.0, 0, 0
            if step == CFG["PROBE_AT"] and val_rows and CFG["PROBE_N"] > 0:
                peft_model.eval()
                _, r = evaluate(val_rows[:CFG["PROBE_N"]], "probe", CFG["TRAIN_SIDE"], 0.0, CFG["TOTAL_BUDGET_H"], quiet=True)
                peft_model.train()
                summary["probe"] = r
                log(f"probe after {step} steps on {r['n']} holdout rows: acc {r['acc']:.3f} "
                    f"(abort below {CFG['PROBE_MIN_ACC']})")
                if r["acc"] < CFG["PROBE_MIN_ACC"]:
                    raise EarlyAbort("probe accuracy %.3f below %.2f" % (r["acc"], CFG["PROBE_MIN_ACC"]))
            if step % len(fit_rows) == 0 and step < plan["n_steps"]:          # end of an epoch (not the last)
                peft_model.save_pretrained(str(out / "adapter"))      # a later failure keeps this epoch's weights
                if CFG["MULTI_SESSION"]:
                    save_resume()
                if val_rows and CFG["EXTRA_EVAL_N"] > 0:
                    # paired with the same rows at the end of training => "was another epoch worth it?"
                    peft_model.eval()
                    _, r = evaluate(val_rows[:CFG["EXTRA_EVAL_N"]], f"epoch{epoch + 1}", CFG["EXTRA_EVAL_SIDE"], 0.0,
                                    CFG["TOTAL_BUDGET_H"], quiet=True)
                    peft_model.train()
                    summary.setdefault("epoch_probe", {})[f"epoch{epoch + 1}"] = r
                    log(f"after epoch {epoch + 1}: acc {r['acc']:.3f} on {r['n']} holdout rows at side {CFG['EXTRA_EVAL_SIDE']}")
        set_ckpt(False)
        peft_model.eval()
        peft_model.save_pretrained(str(out / "adapter"))
        summary["train"] = {"steps": step, "planned_steps": n_steps, "final_plan_steps": plan["n_steps"],
                            "epochs": round(step / max(1, len(fit_rows)), 2), "skipped": skipped,
                            "checkpointed_steps": fit["ckpt_steps"], "shrunk_steps": fit["shrunk_steps"], "ooms": fit["ooms"],
                            "s_per_step": round((train_secs - secs0) / max(1, step - step0), 3), "session": sessions,
                            "hours": round((time.monotonic() - t_train) / 3600, 3), "peak_mem": mem()}
        if paused:
            save_resume()
            summary["train"]["paused"] = True
            log("training PAUSED at the session budget:", summary["train"], "-> resume state saved in", out / "resume")
            json.dump(summary, open(out / "summary.json", "w"), indent=1)
            raise SessionPaused(f"step {step}/{plan['n_steps']}")
        log("training done:", summary["train"], "-> adapter saved")
        json.dump(summary, open(out / "summary.json", "w"), indent=1)
        state["cache_checks"] = 0                   # the prefix cache is verified again with the adapters attached
        if cuda:
            torch.cuda.empty_cache()

    # ---------------- holdout evaluation at every candidate image side; the best one is used for the test set
    val_acc, side_pick = None, job.get("side", CFG["INFER_SIDE"])
    if val_rows and job.get("val", True):
        by_side = {}
        for s in CFG["INFER_SIDES"]:
            _, r = evaluate(val_rows, f"val_side{s}", s, CFG["TTA_CONF_VAL"], CFG["TOTAL_BUDGET_H"])
            by_side[s] = r
            log(f"VAL side {s}: acc {r['acc']:.4f} (single pass {r['acc_single_pass']:.4f}) on {r['n']} rows, "
                f"{r['tta_rows']} rows rotated, {r['s_per_row']}s/row")
            summary["val_sides"] = {str(k): v for k, v in by_side.items()}
            json.dump(summary, open(out / "summary.json", "w"), indent=1)
        top = max(r["acc"] for r in by_side.values())
        side_pick = min(s for s, r in by_side.items() if r["acc"] >= top - CFG["SIDE_TOL"])
        shutil.copyfile(out / f"val_side{side_pick}_logits.jsonl", out / "val_logits.jsonl")
        summary["val"] = dict(by_side[side_pick], side=side_pick)
        val_acc = summary["val"]["acc"]
        log(f"VAL ACC {val_acc:.4f} at the chosen image side {side_pick}")
        json.dump(summary, open(out / "summary.json", "w"), indent=1)

    # ---------------- test
    if job.get("test", CFG["RUN_TEST"] and CFG["TEST_MODE"] == "each"):
        if val_acc is not None and val_acc < CFG["TEST_MIN_VAL_ACC"]:
            log(f"holdout accuracy {val_acc:.4f} < {CFG['TEST_MIN_VAL_ACC']}: skipping test scoring to save GPU time")
            summary["test"] = "skipped (holdout accuracy below bar)"
        else:
            by_id = {r["id"]: r for r in test_rows}
            rows = [by_id[i] for i in submission_ids]
            if job.get("shard"):
                a, b = job["shard"]
                rows = rows[a::b]
            if CFG["N_TEST"] >= 0:
                rows = rows[:CFG["N_TEST"]]
            done, r = evaluate(rows, "test", side_pick, CFG["TTA_CONF_TEST"], 11.8)
            summary["test"] = dict(r, side=side_pick)
            preds = {d["id"]: d["pred"] for d in done}
            if not job.get("shard"):
                with open(out / "submission.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["id", "answer"])
                    for i in submission_ids:
                        w.writerow([i, preds.get(i, "A")])
            log("test done:", r, "| rows", len(preds), "of", len(submission_ids))


# ------------------------------------------------------------------------------------------------ launcher
def install_wheels():
    wheels = [p.parent for p in INPUT.rglob("transformers-*.whl")] if ON_KAGGLE else []
    if not wheels:
        print("no mirrored wheels attached: using the packages already installed", flush=True)
        return
    reqs = (wheels[0] / "REQUIREMENTS.txt").read_text().split()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels[0])] + reqs)
    print("offline wheel install from", wheels[0], "exit code", r.returncode, flush=True)
    # see peft_ready(): an outdated, unused torchao breaks PEFT; removing a package needs no network
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    fla = sorted({p.parent for p in INPUT.rglob("flash_linear_attention-*.whl")})
    if CFG["FLA"] == "off" or not fla:
        print("flash-linear-attention:", "off" if fla else "no wheels attached", "-> torch fallback", flush=True)
        return
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps"]
                       + [str(p) for p in fla[0].glob("*.whl")])
    ok = r.returncode == 0 and subprocess.run([sys.executable, "-c", FLA_SELFTEST]).returncode == 0
    if not ok:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "flash-linear-attention", "fla-core"])
    print("flash-linear-attention", "KEPT (self-test passed)" if ok else "REMOVED (self-test failed) -> torch fallback",
          flush=True)


# GPU self-test of the flash-linear-attention kernels the model would pick up, against transformers' own torch
# reference, forward AND backward, in fp16 on this GPU. Exit code 0 = use them.
FLA_SELFTEST = r'''
import sys, time, torch
if not torch.cuda.is_available():
    sys.exit(1)
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.modules import FusedRMSNormGated
torch.manual_seed(0)
dev, B, T, H, K = "cuda", 1, 777, 8, 128
def inputs():
    q = torch.randn(B, T, H, K, device=dev, dtype=torch.float16)
    k = torch.randn(B, T, H, K, device=dev, dtype=torch.float16)
    v = torch.randn(B, T, H, K, device=dev, dtype=torch.float16) * 0.5
    a = torch.randn(B, T, H, device=dev, dtype=torch.float16)
    g = -torch.rand(H, device=dev).exp() * torch.nn.functional.softplus(a.float() + 1.0)
    beta = torch.randn(B, T, H, device=dev, dtype=torch.float16).sigmoid()
    return [t.requires_grad_(True) for t in (q, k, v)] + [g, beta]
def run(fn):
    q, k, v, g, beta = inputs()
    torch.cuda.synchronize(); t = time.time()
    o, _ = fn(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
    (o.float() * w).sum().backward()
    torch.cuda.synchronize()
    return o.float(), [x.grad.float() for x in (q, k, v)], time.time() - t
torch.manual_seed(1); w = torch.randn(B, T, H, K, device=dev)
torch.manual_seed(0); ref = run(M.torch_chunk_gated_delta_rule)
torch.manual_seed(0); fst = run(chunk_gated_delta_rule)
torch.manual_seed(0); fst = run(chunk_gated_delta_rule)            # second call: compiled
rel = lambda a, b: float((a - b).norm() / (b.norm() + 1e-6))
eo = rel(fst[0], ref[0]); eg = max(rel(a, b) for a, b in zip(fst[1], ref[1]))
x = torch.randn(T * H, K, device=dev, dtype=torch.float16, requires_grad=True)
z = torch.randn(T * H, K, device=dev, dtype=torch.float16, requires_grad=True)
n1 = M.Qwen3_5RMSNormGated(K, eps=1e-6).to(dev).half()
n2 = FusedRMSNormGated(K, eps=1e-6, activation="silu").to(dev).half()
r1 = n1(x, z).float(); r1.sum().backward(); g1 = x.grad.clone(); x.grad = None
r2 = n2(x, z).float(); r2.sum().backward(); g2 = x.grad.clone()
en = max(rel(r2, r1), rel(g2.float(), g1.float()))
print(f"fla self-test: gated delta rule out err {eo:.2e} grad err {eg:.2e} | gated norm err {en:.2e} | "
      f"fwd+bwd {ref[2] * 1000:.0f} ms torch vs {fst[2] * 1000:.0f} ms fla", flush=True)
sys.exit(0 if (eo < 2e-2 and eg < 5e-2 and en < 2e-2) else 1)
'''


def sharded_test(n_gpu):
    """Second phase of TEST_MODE "best_sharded": the job with the best holdout accuracy scores the test set, split
    over the GPUs. Its adapter is re-loaded from this run's own output folder."""
    best = None
    for job in CFG["JOBS"]:
        d = OUTPUT / job["name"]
        if not ((d / "summary.json").is_file() and (d / "adapter" / "adapter_config.json").is_file()):
            continue
        s = json.load(open(d / "summary.json"))
        v = s.get("val")
        if s.get("status") == "ok" and isinstance(v, dict) and v.get("acc", 0) >= CFG["TEST_MIN_VAL_ACC"]:
            if best is None or v["acc"] > best[1]["acc"]:
                best = (job, v)
    if best is None:
        print("no job cleared the holdout bar %.2f: test scoring skipped to save GPU time" % CFG["TEST_MIN_VAL_ACC"], flush=True)
        return [], None
    job, v = best
    n_sh = 2 if (n_gpu >= 2 or CFG.get("FORCE_FORK")) and hasattr(os, "fork") and not CFG["SPLIT_GPUS"] else 1
    print(f"test phase: {job['name']} (holdout {v['acc']:.4f}, image side {v['side']}) on {n_sh} shard(s)", flush=True)
    tjobs = [dict(name=f"test_s{i}", fold=-1, train=False, val=False, test=True, use_kb=job.get("use_kb", False),
                  seed=job.get("seed", 0), adapter_path=str(OUTPUT / job["name"] / "adapter"), shard=[i, n_sh],
                  side=v["side"]) for i in range(n_sh)]
    run_jobs(tjobs, n_gpu)
    recs = {}
    for tj in tjobs:
        p = OUTPUT / tj["name"] / "test_logits.jsonl"
        if p.is_file():
            recs.update({r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))})
    with open(find_data() / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
        ids = [r["id"] for r in csv.DictReader(fh)]
    with open(OUTPUT / job["name"] / "test_logits.jsonl", "w", encoding="utf-8") as fh:
        for i in ids:
            if i in recs:
                fh.write(json.dumps(recs[i]) + "\n")
    complete = all(i in recs for i in ids)
    if complete:
        for p in (OUTPUT / "submission.csv", OUTPUT / job["name"] / "submission.csv"):
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "answer"])
                w.writerows((i, recs[i]["pred"]) for i in ids)
    print(f"test phase done: {len(recs)}/{len(ids)} rows" + (" -> submission.csv" if complete else " (incomplete: no submission)"), flush=True)
    return tjobs, job["name"]


def merge(extra_jobs=()):
    """Top-level summary; in TEST_MODE "each" also an equal-weight log-prob average of all jobs that scored the
    full test set."""
    summ, tests = {}, []
    for job in list(CFG["JOBS"]) + list(extra_jobs):
        d = OUTPUT / job["name"]
        if (d / "summary.json").is_file():
            s = json.load(open(d / "summary.json"))
            summ[job["name"]] = {k: s.get(k) for k in ("status", "memory_fit", "train", "probe", "epoch_probe", "prefix_cache_ok",
                                                       "zero_shot_check", "val_sides", "val", "test", "hours",
                                                       "kb_fire_rate_train") if s.get(k) is not None}
        if job in CFG["JOBS"] and (d / "test_logits.jsonl").is_file():
            tests.append({r["id"]: r for r in map(json.loads, open(d / "test_logits.jsonl", encoding="utf-8"))})
    json.dump(summ, open(OUTPUT / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    if CFG["TEST_MODE"] != "each":
        return
    data = find_data()
    with open(data / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
        ids = [r["id"] for r in csv.DictReader(fh)]
    tests = [t for t in tests if len(t) == len(ids)]
    if tests:
        def lsm(x):
            m = max(x); z = m + math.log(sum(math.exp(v - m) for v in x)); return [v - z for v in x]
        with open(OUTPUT / "submission.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "answer"])
            for i in ids:
                s = [sum(v) for v in zip(*[lsm(t[i]["logits"]) for t in tests])]
                w.writerow([i, LETTERS[s.index(max(s))]])
        print("wrote submission.csv from", len(tests), "job(s)", flush=True)


def prefetch_model():
    """Attached notebook outputs are fetched lazily and slowly on first read (the pilot spent 51 min loading the
    9B with two workers reading at once). Reading every weight file once, eight streams in parallel, puts the
    checkpoint in the page cache; the workers then load it from memory."""
    if not ON_KAGGLE or CFG["HF_FALLBACK"]:
        return
    from concurrent.futures import ThreadPoolExecutor
    try:
        d = Path(locate_model())
    except Exception as e:
        print("prefetch skipped:", repr(e)[:200], flush=True)
        return
    files = sorted(d.glob("*.safetensors"), key=lambda p: -p.stat().st_size)
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if sum(p.stat().st_size for p in files) > 0.6 * ram:          # would not stay cached (the 27B)
        print("prefetch skipped: checkpoint larger than 60% of RAM", flush=True)
        return

    def read(p):
        with open(p, "rb") as f:
            while f.read(1 << 24):
                pass
        return p.stat().st_size

    t = time.monotonic()
    with ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(read, files))
    print(f"prefetched {len(files)} weight files, {n / 2 ** 30:.1f} GB in {time.monotonic() - t:.0f}s", flush=True)


def run_jobs(jobs, n_gpu):
    if CFG["SPLIT_GPUS"]:                           # every job needs both GPUs: one after another, in-process
        for i, job in enumerate(jobs):
            worker(i, job, None)
        return
    if (n_gpu >= 2 or CFG.get("FORCE_FORK")) and len(jobs) >= 2 and hasattr(os, "fork"):
        import multiprocessing as mp
        ctx = mp.get_context("fork")              # children pick their GPU before CUDA is initialised
        width = max(n_gpu, 2)
        for start in range(0, len(jobs), width):
            procs = [ctx.Process(target=worker, args=(start + g, job, g if n_gpu else None))
                     for g, job in enumerate(jobs[start:start + width])]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            print("worker exit codes", [p.exitcode for p in procs], flush=True)
    else:
        for i, job in enumerate(jobs):
            worker(i, job, 0 if n_gpu else None)


def main():
    print(CFG, flush=True)
    n_gpu = 0
    try:
        n_gpu = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
        subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2", shell=True)
    except Exception:
        pass
    install_wheels()
    prefetch_model()
    run_jobs(CFG["JOBS"], n_gpu)
    extra = []
    if CFG["RUN_TEST"] and CFG["TEST_MODE"] == "best_sharded":
        try:
            extra, _ = sharded_test(n_gpu)
        except Exception:
            traceback.print_exc()                 # the adapters and holdout scores are already saved
    merge(extra)
    print("total %.2f h" % elapsed_h(), flush=True)


if __name__ == "__main__":
    main()
