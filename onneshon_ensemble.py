# Onneshon - calibrated ensemble (Kaggle Notebook, CPU). Inputs: outputs of the member notebooks
# (attached as notebook sources), each with val_logits.jsonl (600 held-out labelled rows) and test_logits.jsonl.
# Per-member temperature + weight are fitted by maximum likelihood on the held-out rows; 5-fold CV is reported.
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
MEMBERS = ['onneshon-zs-qwen38-27b-4bit', 'f0_kb', 'kb1280', 'ftbase1280', 'c_base', 'c_kb', 'onneshon-text-prior']
import os
INPUT = Path(os.environ.get("ONN_INPUT", "/kaggle/input")); WORK = Path(os.environ.get("ONN_WORK", "/kaggle/working"))
# kb1280: the glossary adapter (f0_kb) scored at 1280 px - holdout from onneshon-ft-pilot, test from the two shards
# of koushikrudra/onneshon-ft-test1280
import shutil
KB = WORK / "kb1280"; KB.mkdir(exist_ok=True)
v = [p for p in INPUT.rglob("val_side1280_logits.jsonl") if "f0_kb" in p.parts]
sh = sorted(p for p in INPUT.rglob("test_logits.jsonl") if p.parent.name in ("kb1280_s0", "kb1280_s1"))
assert len(v) == 1 and len(sh) == 2, (v, sh)
shutil.copyfile(v[0], KB / "val_logits.jsonl")
with open(KB / "test_logits.jsonl", "w", encoding="utf-8") as fh:
    for p in sh:
        fh.write(open(p, encoding="utf-8").read())
dirs = []
for m in MEMBERS:
    c = [p.parent for r in (INPUT, WORK) for p in r.rglob("val_logits.jsonl") if m in p.parts]
    assert len(c) == 1, (m, c)
    dirs.append(str(c[0]))
out = str(WORK / "submission.csv")
SAMPLE = [p for p in INPUT.rglob("sample_submission.csv")][0]
L = "ABCDE"
def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}
def lsm(x):
    x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))

vals = [load(f"{d}/val_logits.jsonl") for d in dirs]; tests = [load(f"{d}/test_logits.jsonl") for d in dirs]
ids = sorted(set.intersection(*[set(v) for v in vals if len(v) >= 600]))   # judge members cover only routed rows
y = np.array([L.index(vals[0][i]["answer"]) for i in ids])
FLAT = [0.0] * 5
X = np.stack([[v[i]["logits"] if i in v else FLAT for i in ids] for v in vals])          # M,N,5
M = len(dirs)
for d, x, v in zip(dirs, X, vals):
    k = np.array([i in v for i in ids])
    print(f"{d}: acc {np.mean(x[k].argmax(-1) == y[k]):.4f} on its {int(k.sum())} scored holdout rows")

def combine(theta, X):
    w, t = np.exp(theta[:M]), np.exp(theta[M:])
    return sum(w[m] * lsm(X[m] / t[m]) for m in range(M))
def nll(theta, X, y):
    return -lsm(combine(theta, X))[np.arange(len(y)), y].mean() + 1e-3 * np.sum(theta ** 2)
fit = lambda X, y: minimize(nll, np.zeros(2 * M), args=(X, y), method="L-BFGS-B").x

def greedy(X, y, rounds=30):
    """Greedy forward selection with replacement (Caruana-style): start from the best single member (the
    anchor) and repeatedly add the member that most lowers held-out NLL of the averaged log-probs.
    Returns integer counts per member (= ensemble weights)."""
    P = np.stack([lsm(x) for x in X]); n = np.arange(len(y))
    cnt = np.zeros(M, int); tot = np.zeros_like(P[0]); best = np.inf
    for _ in range(rounds):
        cand = [-lsm((tot + P[m]) / (cnt.sum() + 1))[n, y].mean() for m in range(M)]
        m = int(np.argmin(cand))
        if cand[m] >= best - 1e-5:
            break
        best = cand[m]; cnt[m] += 1; tot += P[m]
    return cnt
def greedy_combine(cnt, X):
    return sum(c * lsm(x) for c, x in zip(cnt, X))

# "family": the fine-tuned Qwen3.5-9B adapters make nearly the same errors, so their log-probabilities are averaged
# into one expert first; weight + temperature are then fitted for 27B zero-shot, that family average, (text prior).
FT9 = [k for k, m in enumerate(MEMBERS) if m in ("f0_kb", "kb1280", "ftbase1280", "c_base", "c_kb")]
def family(keep_prior):
    rest = [k for k in range(M) if k not in FT9 and (keep_prior or "prior" not in MEMBERS[k])]
    def group(X):
        return np.stack([lsm(X[k]) for k in rest] + [np.mean([lsm(X[k]) for k in FT9], 0)])
    def comb(theta, X):
        G = group(X); g = len(G)
        return sum(np.exp(theta[m]) * lsm(G[m] / np.exp(theta[g + m])) for m in range(g))
    def fitter(X, y):
        g = len(rest) + 1
        f = lambda th: -lsm(comb(th, X))[np.arange(len(y)), y].mean() + 1e-3 * np.sum(th ** 2)
        return minimize(f, np.zeros(2 * g), method="L-BFGS-B").x
    return fitter, comb
methods = {"ml": (fit, combine), "greedy": (greedy, greedy_combine), "family+prior": family(True), "family": family(False)}
cv_acc = {}
for name, (fitter, comb) in methods.items():
    accs = []
    for seed in range(10):                       # repeated 5-fold CV: the holdout is small, so average out fold noise
        fold = np.random.default_rng(seed).permutation(len(ids)) % 5; cv = np.zeros(len(ids), int)
        for f in range(5):
            cv[fold == f] = comb(fitter(X[:, fold != f], y[fold != f]), X[:, fold == f]).argmax(-1)
        accs.append(np.mean(cv == y))
    cv_acc[name] = float(np.mean(accs))
    print(f"{name}: repeated 5-fold CV acc {np.mean(accs):.4f} (sd {np.std(accs):.4f})")
print(f"equal-weight acc {np.mean(sum(lsm(x) for x in X).argmax(-1) == y):.4f}")
best = max(cv_acc, key=cv_acc.get); fitter, comb = methods[best]
th = fitter(X, y); print("selected method:", best, "| params:", np.round(th, 3).tolist())
combine = comb
sub = [r["id"] for r in csv.DictReader(open(SAMPLE, encoding="utf-8-sig"))]
XT = np.stack([[t[i]["logits"] if i in t else FLAT for i in sub] for t in tests])
FT = lsm(combine(th, XT)); pred = FT.argmax(-1)
# ---- attempt 2, verdict: reverse-reasoning scores of the two leading candidates on the hardest rows
# (onneshon-reverse-probe on the holdout, onneshon-reverse-test on the test set). The fused log-probabilities of
# those two candidates get lam * (yes/no logit of the verifier); lam is chosen on the holdout hard rows and the
# correction is used only if it wins in repeated 2-fold CV there.
rv = list(INPUT.rglob("reverse_val.jsonl")); rt = list(INPUT.rglob("reverse_test.jsonl"))
rev_info = {"used": False}
if len(rv) == 1 and len(rt) == 1:
    RV = [r for r in map(json.loads, open(rv[0], encoding="utf-8")) if r["id"] in set(ids)]
    RT = [r for r in map(json.loads, open(rt[0], encoding="utf-8"))]
    FV = lsm(combine(th, X)); pos = {i: k for k, i in enumerate(ids)}
    def corrected(F, recs, where, lam):
        G = F.copy()
        for r in recs:
            for c, s_ in zip(r["cands"], r["s"]):
                G[where[r["id"]], c] += lam * s_
        return G
    hv = np.array([pos[r["id"]] for r in RV]); LAMS = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0]
    def acc(lam, sel):
        recs = [RV[k] for k in sel]; G = corrected(FV, recs, pos, lam)
        return np.mean(G[hv[sel]].argmax(-1) == y[hv[sel]])
    rng = np.random.default_rng(0); gains = []
    for _ in range(200):
        pm = rng.permutation(len(RV)); a_, b_ = pm[:len(RV) // 2], pm[len(RV) // 2:]
        for tr, te in ((a_, b_), (b_, a_)):
            gains.append(acc(max(LAMS, key=lambda l: acc(l, tr)), te) - acc(0, te))
    allr = np.arange(len(RV)); lam = max(LAMS, key=lambda l: acc(l, allr))
    print(f"reverse reasoning: {len(RV)} holdout hard rows, fused acc {acc(0, allr):.3f} -> {acc(lam, allr):.3f} at lam {lam}; "
          f"2-fold CV gain {np.mean(gains):+.3f} (positive in {np.mean(np.array(gains) > 0):.0%} of splits); "
          f"holdout overall {np.mean(FV.argmax(-1) == y):.4f} -> {np.mean(corrected(FV, RV, pos, lam).argmax(-1) == y):.4f}")
    rev_info = {"used": False, "lam": lam, "cv_gain_hard": float(np.mean(gains)), "test_rows": len(RT)}
    if np.mean(gains) > 0.01 and lam > 0:
        tpos = {i: k for k, i in enumerate(sub)}
        new = corrected(FT, RT, tpos, lam).argmax(-1)
        print(f"reverse reasoning applied to {len(RT)} test rows: {int((new != pred).sum())} answers changed")
        pred = new; rev_info["used"] = True
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["id", "answer"]); w.writerows(zip(sub, (L[p] for p in pred)))
print("wrote", out, "pred dist", np.bincount(pred, minlength=5))

json.dump({"members": MEMBERS, "cv_acc": cv_acc, "selected": best, "params": np.asarray(th, float).tolist(), "reverse": rev_info}, open(WORK / "summary.json", "w"))
