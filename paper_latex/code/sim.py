import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16.0
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
Xcal, Xte, ycal, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=1, stratify=ytmp)

clf = MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=600, random_state=0, alpha=1e-6)
clf.fit(Xtr, ytr)

def logits(model, X):
    # recover logits: for multiclass MLP, final layer is softmax; use log of proba as logits (up to constant)
    p = np.clip(model.predict_proba(X), 1e-12, 1)
    return np.log(p)

def shift(X, sigma):
    r = np.random.default_rng(42)
    return np.clip(X + r.normal(0, sigma, X.shape), 0, 1)

def ece(conf, correct, M=10):
    bins = np.linspace(0, 1, M + 1)
    n = len(conf); e = 0.0; rows = []
    for m in range(M):
        lo, hi = bins[m], bins[m + 1]
        idx = (conf > lo) & (conf <= hi) if m > 0 else (conf >= lo) & (conf <= hi)
        if idx.sum() == 0:
            rows.append((float((lo + hi) / 2), None, None, 0)); continue
        a = correct[idx].mean(); c = conf[idx].mean()
        e += idx.sum() / n * abs(a - c)
        rows.append((float((lo + hi) / 2), float(a), float(c), int(idx.sum())))
    return float(e), rows

def brier(P, y):
    Y = np.eye(P.shape[1])[y]
    return float(((P - Y) ** 2).sum(1).mean())

def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)

# temperature scaling fitted on calibration set
Zcal = logits(clf, Xcal)
def nll(T):
    P = softmax(Zcal / T, axis=1)
    return -np.log(np.clip(P[np.arange(len(ycal)), ycal], 1e-12, 1)).mean()
T = minimize_scalar(nll, bounds=(0.5, 20), method="bounded").x

out = {"T": float(T), "sets": {}}
sets = {"clean": Xte, "shift_0.25": shift(Xte, 0.25), "shift_0.4": shift(Xte, 0.4)}
for name, Xs in sets.items():
    Z = logits(clf, Xs)
    P0 = softmax(Z, axis=1); P1 = softmax(Z / T, axis=1)
    res = {}
    for tag, P in (("raw", P0), ("temp", P1)):
        pred = P.argmax(1); conf = P.max(1); corr = (pred == yte).astype(float)
        e, rows = ece(conf, corr)
        H = entropy(P)
        res[tag] = {"acc": float(corr.mean()), "meanconf": float(conf.mean()), "ece": e,
                    "brier": brier(P, yte), "rows": rows,
                    "H_correct": float(H[corr == 1].mean()), "H_wrong": float(H[corr == 0].mean()) if (corr == 0).any() else None,
                    "n_wrong": int((corr == 0).sum()),
                    "n_wrong_conf90": int(((corr == 0) & (conf >= 0.9)).sum())}
        # risk coverage
        order = np.argsort(-conf)
        cs = np.cumsum(1 - corr[order]) / np.arange(1, len(corr) + 1)
        cov = np.arange(1, len(corr) + 1) / len(corr)
        pts = [(float(c), float(r)) for c, r in zip(cov[::max(1, len(cov) // 40)], cs[::max(1, len(cov) // 40)])]
        res[tag]["riskcov"] = pts
    # conformal on calibration (clean) set, alpha=0.1, using temp-scaled probs
    alpha = 0.1
    Pc = softmax(Zcal / T, axis=1)
    s = 1 - Pc[np.arange(len(ycal)), ycal]
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    qhat = np.sort(s)[min(k, n) - 1]
    sets_pred = (1 - P1) <= qhat
    cover = float(sets_pred[np.arange(len(yte)), yte].mean())
    res["conformal"] = {"alpha": alpha, "qhat": float(qhat), "coverage": cover, "avg_set_size": float(sets_pred.sum(1).mean())}
    out["sets"][name] = res

# confidently wrong example: pick on shift_0.4
Z = logits(clf, sets["shift_0.4"]); P = softmax(Z, axis=1)
pred = P.argmax(1); conf = P.max(1)
idx = np.where((pred != yte) & (conf >= 0.95))[0]
out["conf_wrong_95_shift0.4"] = int(len(idx))
out["n_test"] = int(len(yte)); out["n_cal"] = int(len(ycal)); out["n_train"] = int(len(ytr))

# scatter data entropy vs correctness (shift_0.25 raw), subsample
P = softmax(logits(clf, sets["shift_0.25"]), axis=1)
H = entropy(P); corr = (P.argmax(1) == yte)
out["entropy_hist"] = {
    "bins": list(np.linspace(0, float(np.log(10)), 11)),
    "correct": np.histogram(H[corr], bins=np.linspace(0, np.log(10), 11))[0].tolist(),
    "wrong": np.histogram(H[~corr], bins=np.linspace(0, np.log(10), 11))[0].tolist(),
}
json.dump(out, open("sim_out.json", "w"), indent=1)

for nm, r in out["sets"].items():
    print(nm, {t: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r[t].items() if k in ("acc","meanconf","ece","brier","n_wrong","n_wrong_conf90","H_correct","H_wrong")} for t in ("raw","temp")}, r["conformal"])
print("T", T, "conf wrong >=.95 at shift .4:", out["conf_wrong_95_shift0.4"], out["n_test"])
