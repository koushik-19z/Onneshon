# %% [code]
# Inference-only adaptation of the team's onneshon-ft9b-adv2 scorer.
# Qwen/Qwen3.5-9B (Apache-2.0), trained c_base and c_kb LoRAs.
# Glossary: Bangla Wikipedia dump (CC BY-SA 4.0), onneshon-kb-bnwiki.
import tempfile
from concurrent.futures import ThreadPoolExecutor
import copy, csv, json, math, multiprocessing, os, random, re, subprocess, sys, time, unicodedata
from pathlib import Path

# Change to "test" only after a successful hardware pilot.
MODE = "pilot"
CFG = dict(N_PERM=5, KB_MIN_HITS=3, KB_CHARS=160)
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
LETTERS = "ABCDE"
T0 = time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
INSTR = "ছবি দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। শুধু উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।"


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def find_data():
    if os.environ.get("ONN_DATA"):
        return Path(os.environ["ONN_DATA"])
    roots = [p.parent for p in INPUT.rglob("sample_submission.csv") if (p.parent / "test.jsonl").is_file()]
    assert len(roots) == 1, roots
    return roots[0]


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



def unique(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected one matching input, found {paths}")
    return paths[0]

def checkpoint9():
    return unique(p.parent for p in INPUT.rglob("config.json") if p.parent.name == "Qwen3.5-9B")

def warm_weights():
    files = list(checkpoint9().glob("*.safetensors"))
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    def read_file(path):
        with path.open("rb") as f:
            while f.read(8 << 20):
                pass
    if sum(p.stat().st_size for p in files) < .6 * ram:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(read_file, files))

def checkpoint27():
    base = unique(p.parent for p in INPUT.rglob("config.json")
                  if "qwen3-8-27b-base" in str(p.parent) and any(p.parent.glob("*.safetensors")))
    overlay = unique(p for p in INPUT.rglob("Qwen3.8-27B-overlay") if p.is_dir())
    merged = Path(tempfile.mkdtemp(prefix="onneshon-overlay-"))
    files = {p.name:p for p in base.iterdir() if p.is_file()}
    files.update({p.name:p for p in overlay.iterdir() if p.is_file()})
    for name, path in files.items():
        (merged/name).symlink_to(path)
    return merged

def run_adapter(gpu, name, rows, data, budget):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1" if name == "27b" else str(gpu)
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    peft_ready()
    from peft import PeftModel
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Requires one T4 per adapter")
    cuda, dev = True, torch.device("cuda:0")
    gloss = load_glossary() if name == "c_kb" else {}
    model_dir = checkpoint27() if name == "27b" else checkpoint9()
    processor = AutoProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    placement = dict(device_map="auto", max_memory={0:"13GiB",1:"13GiB"}) if name=="27b" else dict(device_map={"":0})
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float16,
                low_cpu_mem_usage=True, quantization_config=quant, **placement)
    dev = model.get_input_embeddings().weight.device
    base_dtype = model.dtype
    log = print
    opt_ids = []
    for L in LETTERS:
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, (L, ids)
        opt_ids.append(ids[0])
    opt_ids_t = torch.tensor(opt_ids, device=dev)
    if name != "27b":
        adapter = unique(p.parent for p in INPUT.rglob("adapter_config.json") if name in p.parts and p.parent.name == "adapter")
        model = PeftModel.from_pretrained(model, str(adapter))
    state = {"model": model.eval(), "cache_ok": True, "cache_checks": 0, "no_keep": False}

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
        last = out.logits[0, -1].float()
        return torch.log_softmax(last[opt_ids_t.to(last.device)], -1)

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


    started = time.monotonic()
    with (OUTPUT / f"{name}_fresh.jsonl").open("w") as stream:
        for index, row in enumerate(rows, 1):
            logits, _, _ = score(row, 896 if name == "27b" else 1280, .90)
            if len(logits) != 5 or not all(map(math.isfinite, logits)):
                raise ValueError(f"Invalid scores for {row['id']}")
            stream.write(json.dumps(dict(id=row["id"], logits=logits)) + "\n")
            if index % 25 == 0:
                stream.flush()
                per_row = (time.monotonic()-started)/index
                if time.monotonic() - T0 + 1.15*per_row*(len(rows)-index) > budget:
                    raise TimeoutError(f"{name}: projected runtime exceeds budget at row {index}")
                print(name, index, round(per_row,2), "seconds/row", flush=True)

def main():
    assert MODE in ("pilot","test")
    budget = 30*60 if MODE == "pilot" else 10*3600
    if len(subprocess.check_output(["nvidia-smi","-L"],text=True).strip().splitlines()) != 2:
        raise RuntimeError("Select the dual T4 accelerator")
    wheel_dir = unique(p.parent for p in INPUT.rglob("transformers-*.whl"))
    requirements = (wheel_dir/"REQUIREMENTS.txt").read_text().split()
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--find-links",str(wheel_dir),*requirements],
                   check=True,timeout=min(300,budget))
    data = find_data()
    warm = multiprocessing.get_context("fork").Process(target=warm_weights)
    warm.start()
    warm.join(timeout=min(300, budget/4))
    if warm.is_alive():
        warm.kill()
        warm.join()
    if MODE == "pilot":
        rows = load_jsonl(data/"train.jsonl")
        random.Random(0).shuffle(rows)
        rows = rows[:48]
    else:
        rows = load_jsonl(data/"test.jsonl")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or not rows:
        raise ValueError("Invalid question IDs")
    if MODE == "test":
        with (data/"sample_submission.csv").open(encoding="utf-8-sig") as f:
            order = [r["id"] for r in csv.DictReader(f)]
        if len(order) != len(ids) or set(order) != set(ids):
            raise ValueError("Template and test set disagree")
    report = json.loads(unique(INPUT.rglob("calibration.json")).read_text())
    weights = report["results"]["dual_adapter"]["weights"]
    if len(weights)!=2 or not all(math.isfinite(w) and w>=0 for w in weights) or sum(weights)<=0:
        raise ValueError("Invalid adapter weights")
    names = ["c_base","c_kb"]
    ctx = multiprocessing.get_context("fork")
    processes = []
    try:
        for gpu, name in enumerate(names):
            p = ctx.Process(target=run_adapter,args=(gpu,name,rows,data,budget))
            p.start()
            processes.append(p)
        while any(p.is_alive() for p in processes):
            if any(p.exitcode not in (0,None) for p in processes):
                raise RuntimeError("Adapter worker failed")
            if time.monotonic()-T0 > budget-30:
                raise TimeoutError("Session budget reached")
            time.sleep(1)
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError("Adapter worker failed")
    finally:
        for p in processes:
            if p.is_alive():
                p.kill()
            p.join()
    scores = []
    for name in names:
        records = load_jsonl(OUTPUT / f"{name}_fresh.jsonl")
        if [r["id"] for r in records] != ids:
            raise ValueError(f"Incomplete {name} predictions")
        scores.append([r["logits"] for r in records])
    predictions = {}
    for j,i in enumerate(ids):
        fused = [sum(w * model[j][c] for w,model in zip(weights,scores)) for c in range(5)]
        predictions[i] = LETTERS[fused.index(max(fused))]
    routed = report["routed_27b"]
    # Adjudicate only if the historical development experiment improved accuracy.
    eligible = []
    if routed["correct"] > report["results"]["dual_adapter"]["correct"]:
        for j,row in enumerate(rows):
            raw = [sum(w * model[j][c] for w,model in zip(weights,scores)) for c in range(5)]
            sorted_scores = sorted(raw)
            margin = sorted_scores[-1]-sorted_scores[-2]
            if margin <= routed["cutoff"]:
                eligible.append((margin,j))
    # Allow 5 min to load the reviewer and 10 s per hard row, then enforce the actual deadline.
    capacity = max(0,int((budget - (time.monotonic()-T0) - 330) / 10))
    chosen = [j for _,j in sorted(eligible)[:capacity]]
    if chosen:
        reviewer = ctx.Process(target=run_adapter,args=(None,"27b",[rows[j] for j in chosen],data,budget))
        reviewer.start()
        reviewer.join(timeout=max(0,budget-(time.monotonic()-T0)-30))
        if reviewer.is_alive():
            reviewer.kill()
            reviewer.join()
        if reviewer.exitcode == 0:
            judgments = load_jsonl(OUTPUT/"27b_fresh.jsonl")
            if [r["id"] for r in judgments] != [ids[j] for j in chosen]:
                raise ValueError("Incomplete reviewer output")
            for j,r in zip(chosen,judgments):
                values = [scores[0][j],scores[1][j],r["logits"]]
                fused = [sum(w*v[c] for w,v in zip(routed["weights"],values)) for c in range(5)]
                predictions[ids[j]] = LETTERS[fused.index(max(fused))]
            print("Routed questions", len(chosen))
        else:
            print("Reviewer incomplete. Using the complete dual-adapter result.",flush=True)
    else:
        print("No questions routed within the accuracy and time gates.", flush=True)
    if MODE == "pilot":
        for m,name in enumerate(names):
            source = unique(p for p in INPUT.rglob("val_logits.jsonl") if name in p.parts)
            historic = {r["id"]:r["logits"] for r in load_jsonl(source)}
            same = sum(max(range(5),key=historic[i].__getitem__) ==
                       max(range(5),key=scores[m][j].__getitem__) for j,i in enumerate(ids))
            print(name, "matches saved top-1",same,"of",len(ids),flush=True)
            if same < .95 * len(ids):
                raise RuntimeError(f"{name} differs from its saved pilot predictions")
        print("Pilot correct",sum(predictions[r["id"]]==r["answer"] for r in rows),"of",len(rows))
    else:
        tmp = OUTPUT/"submission.tmp"
        with tmp.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["id","answer"])
            w.writerows((i,predictions[i]) for i in order)
        tmp.replace(OUTPUT/"submission.csv")
    print("Elapsed seconds",round(time.monotonic()-T0))

if __name__=="__main__":
    main()
