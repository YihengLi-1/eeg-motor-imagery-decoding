"""Ocular check: how much of the left/right information in the 0.1-75 Hz windows is ocular? Per subject, 5-fold CV logistic
regression on the post-cue 0-4 s of (a) the horizontal-EOG proxy F8-F7 (8 bins of 500 ms), (b) six frontal channels
Fp1 Fp2 AF7 AF8 F7 F8 (same bins), (c) mu/beta log power at C3 and C4 (the motor-imagery signal). PhysioNet shows the target
on the left or right of the screen; Cho2017 participants were seen to look toward the imagined hand."""
import os, sys, pickle, numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sets = {"physionet": (f"{R}/_cache_meta.pkl", f"{R}/_cache_broad_0.1-75.pkl"),
        "cho2017fix": (f"{R}/heldout/_cache_cho2017fix_meta.pkl", f"{R}/heldout/_cache_cho2017fix_broad_0.1-75.pkl")}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
for name, (mp, dp) in sets.items():
    chs = [c["ch_name"].strip(".").upper() for c in pickle.load(open(mp, "rb"))["chs_info"]]
    ix = lambda n: chs.index(n.upper())
    D = pickle.load(open(dp, "rb")); res = {"F8-F7": [], "frontal6": [], "C3C4 mu/beta": []}
    for s, (X, y) in D.items():
        post = X[:, :, 200:1000]
        bins = lambda Z: Z.reshape(len(Z), -1, 8, 100).mean(-1).reshape(len(Z), -1)
        heog = (post[:, ix("F8")] - post[:, ix("F7")])[:, None]
        front = post[:, [ix(c) for c in ["FP1", "FP2", "AF7", "AF8", "F7", "F8"]]]
        f, P = welch(post[:, [ix("C3"), ix("C4")]], fs=200, nperseg=200, axis=-1)
        mb = np.log(np.stack([P[..., (f >= 8) & (f < 13)].mean(-1), P[..., (f >= 13) & (f < 30)].mean(-1)], -1)).reshape(len(X), -1)
        for k, F in [("F8-F7", bins(heog)), ("frontal6", bins(front)), ("C3C4 mu/beta", mb)]:
            res[k].append(cross_val_score(clf(), F, y, cv=cv).mean())
    print(name, f"n={len(D)}", "  ".join(f"{k}: median {np.median(v):.2f} (>0.7 in {np.sum(np.array(v) > 0.7)})" for k, v in res.items()), flush=True)
    del D
