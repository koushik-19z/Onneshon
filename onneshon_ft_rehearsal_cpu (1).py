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
import os, sys, json, csv, time, subprocess, random, re, unicodedata, math, copy, traceback
from pathlib import Path

CFG = dict(
    MODEL_DIR_HINT="Qwen3.5-9B",       # folder name of the mirrored checkpoint under /kaggle/input
    HF_FALLBACK="",                    # debugging only (CPU rehearsal with internet): HF repo id to download
    QUANT="4bit",                      # "none" | "4bit"
    JOBS=[dict(name="f0_base", fold=0, use_kb=False, seed=0),
          dict(name="f0_kb", fold=0, use_kb=True, seed=0)],
    # ---- training
    EPOCHS=2, LR=2e-4, ACCUM=8, WARMUP_UPDATES=30, MAX_GRAD_NORM=1.0,
    LORA_R=16, LORA_ALPHA=32, LORA_DROPOUT=0.05,
    TRAIN_SIDE=896,                    # longest image side while training (fewer visual tokens => faster steps)
    GRAD_CKPT=False,                   # switched on automatically after an out-of-memory error
    MAX_TRAIN_STEPS=0,                 # >0 caps the number of samples seen (smoke tests)
    TRAIN_BUDGET_H=6.0,                # training stops at this wall-clock mark and moves on to evaluation
    TOTAL_BUDGET_H=11.2,               # nothing new is started after this mark (Kaggle limit is 12 h)
    # ---- early-abort gates: stop burning GPU quota if the run is clearly broken
    PROBE_AT=320, PROBE_N=100, PROBE_MIN_ACC=0.50,
    ZS_CHECK_N=0,                      # >0: score this many holdout rows before training (pipeline parity check)
    # ---- inference
    INFER_SIDE=1280, EXTRA_EVAL_SIDE=896, EXTRA_EVAL_N=200,
    N_PERM=5, TTA_CONF_VAL=0.90, TTA_CONF_TEST=0.60, KB_CHARS=160, KB_MIN_HITS=3,
    N_VAL=-1, N_TEST=-1,               # row caps (smoke tests); -1 = all
    RUN_TEST=True, TEST_MIN_VAL_ACC=0.70,   # test scoring only runs if the holdout accuracy clears this bar
)
CFG.update({'HF_FALLBACK': 'Qwen/Qwen3.5-0.8B',
 'QUANT': 'none',
 'FORCE_FORK': True,
 'EPOCHS': 1,
 'MAX_TRAIN_STEPS': 12,
 'ACCUM': 4,
 'WARMUP_UPDATES': 1,
 'PROBE_AT': 8,
 'PROBE_N': 2,
 'PROBE_MIN_ACC': 0.0,
 'ZS_CHECK_N': 4,
 'TRAIN_SIDE': 336,
 'INFER_SIDE': 448,
 'EXTRA_EVAL_SIDE': 336,
 'EXTRA_EVAL_N': 2,
 'TTA_CONF_VAL': 1.01,
 'TTA_CONF_TEST': 1.01,
 'N_VAL': 5,
 'N_TEST': 2,
 'TEST_MIN_VAL_ACC': 0.0})   # settings of this run
if os.environ.get("ONN_CFG"):
    CFG.update(json.loads(os.environ["ONN_CFG"]))
T0 = time.monotonic()
LETTERS = "ABCDE"
ON_KAGGLE = Path("/kaggle/working").is_dir()
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("ONN_OUT", "out"))
OUTPUT.mkdir(parents=True, exist_ok=True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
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
    model_dir = os.environ.get("ONN_MODEL")
    if not model_dir:
        cands = [p.parent for p in INPUT.rglob("config.json") if p.parent.name == CFG["MODEL_DIR_HINT"]]
        if CFG["HF_FALLBACK"]:                      # debugging only (CPU rehearsal with a tiny model)
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(CFG["HF_FALLBACK"])
        elif cands:
            model_dir = str(cands[0])
        else:
            raise FileNotFoundError("mirrored checkpoint %s not attached" % CFG["MODEL_DIR_HINT"])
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
    t = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, **kw)
    if "device_map" not in kw:
        model = model.to(dev)
    model.eval()
    base_dtype = model.dtype
    log("model %s loaded in %.0fs, dtype %s" % (model_dir, time.monotonic() - t, base_dtype))
    opt_ids = []
    for L in LETTERS:
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, (L, ids)
        opt_ids.append(ids[0])
    opt_ids_t = torch.tensor(opt_ids, device=dev)
    state = {"model": model, "cache_ok": True, "cache_checks": 0, "no_keep": False}

    def mem():
        return "%.1fGB" % (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else "cpu"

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
        return torch.log_softmax(out.logits[0, -1].float()[opt_ids_t], -1)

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

    # ---------------- optional: zero-shot parity check before any training
    if CFG["ZS_CHECK_N"] > 0 and val_rows:
        _, r = evaluate(val_rows[:CFG["ZS_CHECK_N"]], "zs_check", CFG["INFER_SIDE"], 0.0, CFG["TOTAL_BUDGET_H"], quiet=True)
        summary["zero_shot_check"] = r
        log("zero-shot check:", r)

    # ---------------- fine-tuning
    peft_ready()
    if job.get("adapter"):
        from peft import PeftModel
        cands = [p.parent for p in INPUT.rglob("adapter_config.json") if job["adapter"] in p.parts]
        assert len(cands) == 1, (job["adapter"], cands)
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
        peft_model = get_peft_model(model, LoraConfig(
            r=CFG["LORA_R"], lora_alpha=CFG["LORA_ALPHA"], lora_dropout=CFG["LORA_DROPOUT"],
            target_modules=targets, bias="none"))
        params = [p for p in peft_model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        log("trainable params: %.1fM" % (sum(p.numel() for p in params) / 1e6))
        state["model"] = peft_model
        n_steps = len(fit_rows) * CFG["EPOCHS"]
        if CFG["MAX_TRAIN_STEPS"] > 0:
            n_steps = min(n_steps, CFG["MAX_TRAIN_STEPS"])
        n_updates = max(1, math.ceil(n_steps / CFG["ACCUM"]))
        opt = torch.optim.AdamW(params, lr=CFG["LR"], weight_decay=0.0)

        def lr_at(u):
            if u < CFG["WARMUP_UPDATES"]:
                return (u + 1) / CFG["WARMUP_UPDATES"]
            p = (u - CFG["WARMUP_UPDATES"]) / max(1, n_updates - CFG["WARMUP_UPDATES"])
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        rng = random.Random(1000 + job.get("seed", 0))
        step, skipped, ooms, run_loss, run_acc, run_n, t_train = 0, 0, 0, 0.0, 0, 0, time.monotonic()
        has_grad = False
        peft_model.train()
        opt.zero_grad(set_to_none=True)
        stop = False
        for epoch in range(CFG["EPOCHS"]):
            order = list(fit_rows)
            rng.shuffle(order)
            for row in order:
                if step >= n_steps or elapsed_h() > CFG["TRAIN_BUDGET_H"]:
                    stop = True
                    break
                perm = rng.sample(range(5), 5)                        # new position j shows original option perm[j]
                options = [row["options_bn"][p] for p in perm]
                gold = perm.index(LETTERS.index(row["answer"]))
                try:
                    inputs = to_dev(processor(text=[prompt_for(row["question_bn"], options)],
                                              images=[load_image(row, CFG["TRAIN_SIDE"])], return_tensors="pt"))
                    with amp():
                        o = forward(**inputs, use_cache=False)
                    logits = o.logits[0, -1].float()[opt_ids_t]
                    loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([gold], device=dev))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite loss")
                    scaler.scale(loss / CFG["ACCUM"]).backward()
                    has_grad = True
                    run_loss += float(loss); run_acc += int(logits.argmax()) == gold; run_n += 1
                except (FloatingPointError, RuntimeError) as e:
                    oom = "out of memory" in str(e).lower()
                    if not (oom or isinstance(e, FloatingPointError)):
                        raise
                    skipped += 1
                    has_grad = False
                    opt.zero_grad(set_to_none=True)
                    if cuda:
                        torch.cuda.empty_cache()
                    if oom:
                        ooms += 1
                        if ooms == 1:
                            try:
                                peft_model.gradient_checkpointing_enable()
                                log("OOM -> gradient checkpointing enabled")
                            except Exception as e2:
                                log("could not enable gradient checkpointing:", repr(e2)[:200])
                    log(f"step {step}: skipped ({'OOM' if oom else 'non-finite loss'}), total skipped {skipped}")
                    if skipped > 25 and skipped > 0.05 * (step + 1):
                        raise EarlyAbort("too many skipped training steps (%d)" % skipped)
                step += 1
                if step % CFG["ACCUM"] == 0 or step == n_steps:
                    if has_grad:                    # a window emptied by a skipped sample has nothing to apply
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(params, CFG["MAX_GRAD_NORM"])
                        scaler.step(opt)
                        scaler.update()
                    opt.zero_grad(set_to_none=True)
                    has_grad = False
                    sched.step()
                if step in (10, 50, 100) or step % 200 == 0 or step == n_steps:
                    sps = (time.monotonic() - t_train) / step
                    log(f"train step {step}/{n_steps} ep {epoch} loss {run_loss / max(1, run_n):.4f} "
                        f"acc {run_acc / max(1, run_n):.3f} lr {sched.get_last_lr()[0]:.2e} {sps:.2f}s/step "
                        f"-> projected {sps * n_steps / 3600:.2f} h total, mem {mem()}")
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
            if stop:
                break
            if epoch < CFG["EPOCHS"] - 1 and val_rows and CFG["EXTRA_EVAL_N"] > 0:
                # same rows / image side as the end-of-run comparison below => paired "is another epoch worth it?"
                peft_model.eval()
                _, r = evaluate(val_rows[:CFG["EXTRA_EVAL_N"]], f"epoch{epoch + 1}", CFG["EXTRA_EVAL_SIDE"], 0.0,
                                CFG["TOTAL_BUDGET_H"], quiet=True)
                peft_model.train()
                summary.setdefault("epoch_probe", {})[f"epoch{epoch + 1}"] = r
                log(f"after epoch {epoch + 1}: acc {r['acc']:.3f} on {r['n']} holdout rows at side {CFG['EXTRA_EVAL_SIDE']}")
        peft_model.eval()
        peft_model.save_pretrained(str(out / "adapter"))
        summary["train"] = {"steps": step, "planned_steps": n_steps, "skipped": skipped,
                            "s_per_step": round((time.monotonic() - t_train) / max(1, step), 3),
                            "hours": round((time.monotonic() - t_train) / 3600, 3), "peak_mem": mem()}
        log("training done:", summary["train"], "-> adapter saved")
        json.dump(summary, open(out / "summary.json", "w"), indent=1)

    # ---------------- holdout evaluation
    val_acc = None
    if val_rows:
        _, r = evaluate(val_rows, "val", CFG["INFER_SIDE"], CFG["TTA_CONF_VAL"], CFG["TOTAL_BUDGET_H"])
        summary["val"] = r
        val_acc = r["acc"]
        log(f"VAL ACC {r['acc']:.4f} (single pass {r['acc_single_pass']:.4f}) on {r['n']} rows, "
            f"{r['tta_rows']} rows rotated, {r['s_per_row']}s/row")
        json.dump(summary, open(out / "summary.json", "w"), indent=1)
        if CFG["EXTRA_EVAL_N"] > 0 and CFG["EXTRA_EVAL_SIDE"] != CFG["INFER_SIDE"]:
            sub = val_rows[:CFG["EXTRA_EVAL_N"]]
            _, r2 = evaluate(sub, f"val_side{CFG['EXTRA_EVAL_SIDE']}", CFG["EXTRA_EVAL_SIDE"], 0.0, CFG["TOTAL_BUDGET_H"], quiet=True)
            hi = sum(json.loads(l)["rot"][0].index(max(json.loads(l)["rot"][0])) == LETTERS.index(json.loads(l)["answer"])
                     for l in open(out / "val_logits.jsonl", encoding="utf-8").read().splitlines()[:len(sub)]) / max(1, len(sub))
            summary["val_side_compare"] = {"n": r2["n"], f"acc_{CFG['EXTRA_EVAL_SIDE']}": r2["acc"],
                                           f"acc_{CFG['INFER_SIDE']}_same_rows": hi, "s_per_row": r2["s_per_row"]}
            log("image-side comparison (single pass, same rows):", summary["val_side_compare"])

    # ---------------- test
    if CFG["RUN_TEST"]:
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
            done, r = evaluate(rows, "test", CFG["INFER_SIDE"], CFG["TTA_CONF_TEST"], 11.8)
            summary["test"] = r
            preds = {d["id"]: d["pred"] for d in done}
            with open(out / "submission.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "answer"])
                for i in submission_ids:
                    w.writerow([i, preds.get(i, "A")])
            log("test done:", r, "| missing", sum(i not in preds for i in submission_ids))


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


def merge():
    """Top-level summary + an equal-weight log-prob average of all jobs that scored the full test set."""
    summ, tests = {}, []
    for job in CFG["JOBS"]:
        d = OUTPUT / job["name"]
        if (d / "summary.json").is_file():
            s = json.load(open(d / "summary.json"))
            summ[job["name"]] = {k: s.get(k) for k in ("status", "train", "probe", "epoch_probe", "zero_shot_check", "val",
                                                       "val_side_compare", "test", "hours", "kb_fire_rate_train")}
        if (d / "test_logits.jsonl").is_file():
            tests.append({r["id"]: r for r in map(json.loads, open(d / "test_logits.jsonl", encoding="utf-8"))})
    json.dump(summ, open(OUTPUT / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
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


def main():
    print(CFG, flush=True)
    n_gpu = 0
    try:
        n_gpu = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
        subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2", shell=True)
    except Exception:
        pass
    install_wheels()
    jobs = CFG["JOBS"]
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
    merge()
    print("total %.2f h" % elapsed_h(), flush=True)


if __name__ == "__main__":
    main()
