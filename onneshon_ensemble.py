# Onneshon - calibrated ensemble (Kaggle Notebook, CPU). Inputs: outputs of the member notebooks
# (attached as notebook sources), each with val_logits.jsonl (600 held-out labelled rows) and test_logits.jsonl.
# Per-member temperature + weight are fitted by maximum likelihood on the held-out rows; 5-fold CV is reported.
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
MEMBERS = ['onneshon-zs-qwen38-27b-4bit', 'onneshon-zs-qwen35-9b-p100', 'onneshon-text-prior']
INPUT = Path("/kaggle/input")
dirs = []
for m in MEMBERS:
    c = [p.parent for p in INPUT.rglob("val_logits.jsonl") if m in p.parts]
    assert len(c) == 1, (m, c)
    dirs.append(str(c[0]))
out = "/kaggle/working/submission.csv"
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

methods = {"ml": (fit, combine), "greedy": (greedy, greedy_combine)}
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
pred = combine(th, XT).argmax(-1)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["id", "answer"]); w.writerows(zip(sub, (L[p] for p in pred)))
print("wrote", out, "pred dist", np.bincount(pred, minlength=5))

json.dump({"members": MEMBERS, "cv_acc": cv_acc, "selected": best, "params": np.asarray(th, float).tolist()}, open("/kaggle/working/summary.json", "w"))
