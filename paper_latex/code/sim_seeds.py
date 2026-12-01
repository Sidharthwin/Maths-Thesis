"""Multi-seed version of the digits experiment (Sections 4 and 6.3).

Seed s controls: stratified split (random_state=s, then s+1), network init and
shuffling (random_state=s), and the Gaussian noise draw (default_rng(42 + s)).
Seed 0 reproduces the single-run numbers in the paper exactly.

Usage: python3 -I sim_seeds.py [n_seeds]   (default 20)
"""
import sys, json, warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from scipy.optimize import minimize_scalar
from scipy.special import softmax

warnings.filterwarnings("ignore")
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CONDS = {"clean": 0.0, "noise 0.25": 0.25, "noise 0.40": 0.40}
ALPHA, L_ERR, C_H, E_H = 0.1, 1.0, 0.10, 0.02
THR = 1 - (C_H + E_H * L_ERR) / L_ERR


def ece(conf, correct, m=10):
    bins = np.linspace(0, 1, m + 1)
    n, e = len(conf), 0.0
    for i in range(m):
        lo, hi = bins[i], bins[i + 1]
        idx = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if idx.any():
            e += idx.sum() / n * abs(correct[idx].mean() - conf[idx].mean())
    return e


def brier(P, y):
    return float(((P - np.eye(P.shape[1])[y]) ** 2).sum(1).mean())


def run(seed):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=y)
    Xcal, Xte, ycal, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=seed + 1, stratify=ytmp)
    clf = MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=600, random_state=seed, alpha=1e-6)
    clf.fit(Xtr, ytr)
    Zcal = np.log(np.clip(clf.predict_proba(Xcal), 1e-12, 1))

    def nll(T):
        P = softmax(Zcal / T, axis=1)
        return -np.log(np.clip(P[np.arange(len(ycal)), ycal], 1e-12, 1)).mean()

    T = minimize_scalar(nll, bounds=(0.5, 20), method="bounded").x
    Pc = softmax(Zcal / T, axis=1)
    s = np.sort(1 - Pc[np.arange(len(ycal)), ycal])
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    qhat = s[min(k, n) - 1]
    out = {"T": float(T), "n_iter": int(clf.n_iter_)}
    for name, sigma in CONDS.items():
        r = np.random.default_rng(42 + seed)
        Xs = np.clip(Xte + r.normal(0, sigma, Xte.shape), 0, 1) if sigma > 0 else Xte
        P0 = clf.predict_proba(Xs)
        P1 = softmax(np.log(np.clip(P0, 1e-12, 1)) / T, axis=1)
        pred = P0.argmax(1)
        wrong = pred != yte
        conf = P0.max(1)
        corr = (~wrong).astype(float)
        ans = conf >= THR
        d = {
            "acc": float(1 - wrong.mean()),
            "ece_raw": float(ece(conf, corr)),
            "ece_temp": float(ece(P1.max(1), corr)),
            "brier_raw": brier(P0, yte),
            "brier_temp": brier(P1, yte),
            "conf_wrong95": int(((conf >= 0.95) & wrong).sum()),
            "cover": float(((1 - P1) <= qhat)[np.arange(len(yte)), yte].mean()),
            "loss_answer": float(wrong.mean() * L_ERR),
            "loss_mudf": float((wrong & ans).sum() / len(yte) * L_ERR + (~ans).mean() * (C_H + E_H * L_ERR)),
            "esc_share": float((~ans).mean()),
            "loss_escalate": C_H + E_H * L_ERR,
        }
        out[name] = d
    return out


if __name__ == "__main__":
    runs = [run(s) for s in range(N_SEEDS)]
    json.dump(runs, open("seeds_out.json", "w"), indent=1)
    print("seeds:", N_SEEDS, " iterations (min,max):", min(r["n_iter"] for r in runs), max(r["n_iter"] for r in runs))
    print("T mean/sd: %.3f / %.3f" % (np.mean([r["T"] for r in runs]), np.std([r["T"] for r in runs], ddof=1)))
    for name in CONDS:
        print(name)
        for k in runs[0][name]:
            v = np.array([r[name][k] for r in runs])
            print("  %-14s mean %.4f  sd %.4f  min %.4f  max %.4f  seed0 %.4f" % (k, v.mean(), v.std(ddof=1), v.min(), v.max(), v[0]))
    # how often does the threshold rule lose to always-escalate?
    for name in CONDS:
        worse = sum(r[name]["loss_mudf"] > r[name]["loss_escalate"] for r in runs)
        print(name, "threshold worse than always-escalate in", worse, "of", N_SEEDS, "seeds")
