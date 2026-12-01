import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from scipy.special import softmax

X, y = load_digits(return_X_y=True)
X = X / 16.0
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
Xcal, Xte, ycal, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=1, stratify=ytmp)
clf = MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=600, random_state=0, alpha=1e-6)
clf.fit(Xtr, ytr)

def shift(X, sigma):
    r = np.random.default_rng(42)
    return np.clip(X + r.normal(0, sigma, X.shape), 0, 1)

sets = {"clean": Xte, "noise 0.25": shift(Xte, 0.25), "noise 0.40": shift(Xte, 0.4)}
L_err, c_h, e_h = 1.0, 0.10, 0.02          # error cost, human review cost, human error rate
thr = 1 - (c_h + e_h * L_err) / L_err      # defer when 1-p > c_h + e_h*L_err
print("threshold p* =", thr)
out = {}
for nm, Xs in sets.items():
    P = clf.predict_proba(Xs)
    pred = P.argmax(1); conf = P.max(1); wrong = (pred != yte)
    n = len(yte)
    always = wrong.mean() * L_err
    ans = conf >= thr
    defer = ~ans
    mudf = (wrong & ans).sum() / n * L_err + defer.mean() * (c_h + e_h * L_err)
    always_defer = c_h + e_h * L_err
    out[nm] = {"acc": float(1 - wrong.mean()), "always_answer": float(always), "mudf": float(mudf),
               "defer_frac": float(defer.mean()), "answered_err": float((wrong & ans).sum() / max(ans.sum(), 1)),
               "always_defer": always_defer}
    print(nm, {k: round(v, 4) for k, v in out[nm].items()})
json.dump(out, open("sim2_out.json", "w"), indent=1)
