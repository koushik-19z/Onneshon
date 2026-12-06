# Onneshon - calibrated ensemble (Kaggle Notebook, CPU). Inputs: outputs of the member notebooks
# (attached as notebook sources), each with val_logits.jsonl (600 held-out labelled rows) and test_logits.jsonl.
# Per-member temperature + weight are fitted by maximum likelihood on the held-out rows; 5-fold CV is reported.
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
MEMBERS = ['onneshon-zs-qwen35-9b-p100', 'onneshon-text-prior']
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
ids = sorted(set.intersection(*[set(v) for v in vals]))
y = np.array([L.index(vals[0][i]["answer"]) for i in ids])
X = np.stack([[v[i]["logits"] for i in ids] for v in vals])          # M,N,5
M = len(dirs)
for d, x in zip(dirs, X): print(f"{d}: acc {np.mean(x.argmax(-1) == y):.4f} on {len(ids)}")

def combine(theta, X):
    w, t = np.exp(theta[:M]), np.exp(theta[M:])
    return sum(w[m] * lsm(X[m] / t[m]) for m in range(M))
def nll(theta, X, y):
    return -lsm(combine(theta, X))[np.arange(len(y)), y].mean() + 1e-3 * np.sum(theta ** 2)
fit = lambda X, y: minimize(nll, np.zeros(2 * M), args=(X, y), method="L-BFGS-B").x

rng = np.random.default_rng(0); fold = rng.permutation(len(ids)) % 5; cv = np.zeros(len(ids), int)
for f in range(5):
    th = fit(X[:, fold != f], y[fold != f]); cv[fold == f] = combine(th, X[:, fold == f]).argmax(-1)
print(f"ensemble 5-fold CV acc {np.mean(cv == y):.4f} | equal-weight acc {np.mean(sum(lsm(x) for x in X).argmax(-1) == y):.4f}")
th = fit(X, y); print("weights", np.exp(th[:M]).round(3), "temps", np.exp(th[M:]).round(3))
sub = [r["id"] for r in csv.DictReader(open(SAMPLE, encoding="utf-8-sig"))]
XT = np.stack([[t[i]["logits"] for i in sub] for t in tests])
pred = combine(th, XT).argmax(-1)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["id", "answer"]); w.writerows(zip(sub, (L[p] for p in pred)))
print("wrote", out, "pred dist", np.bincount(pred, minlength=5))

json.dump({"members": MEMBERS, "cv_acc": float(np.mean(cv == y)), "weights": np.exp(th[:M]).tolist(), "temps": np.exp(th[M:]).tolist()},
          open("/kaggle/working/summary.json", "w"))
