"""Leak check for the Cho2017 caches: can left/right be decoded from the PRE-cue second (-1..0 s), before any cue?
Per subject, 5-fold CV logistic regression on 64 channels x 5 time bins of the pre-cue window (channel means alone are zero after a baseline); plus the class difference
of the F8-F7 pre-cue mean (the horizontal-EOG proxy where the old loader put +50/-57 uV). Old vs fixed cache."""
import os, sys, pickle, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
ROOT = os.path.join(os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "heldout")
CH = ["Fp1","AF7","AF3","F1","F3","F5","F7","FT7","FC5","FC3","FC1","C1","C3","C5","T7","TP7","CP5","CP3","CP1","P1","P3","P5","P7",
      "P9","PO7","PO3","O1","Iz","Oz","POz","Pz","CPz","Fpz","Fp2","AF8","AF4","AFz","Fz","F2","F4","F6","F8","FT8","FC6","FC4",
      "FC2","FCz","Cz","C2","C4","C6","T8","TP8","CP6","CP4","CP2","P2","P4","P6","P8","P10","PO8","PO4","O2"]
f8, f7 = CH.index("F8"), CH.index("F7")
for tag in ["cho2017", "cho2017fix"]:
    for band in ["broad_0.1-75", "narrow_8-30"]:
        p = f"{ROOT}/_cache_{tag}_{band}.pkl"
        if not os.path.exists(p): print(tag, band, "missing"); continue
        D = pickle.load(open(p, "rb")); accs, offs = [], []
        for s, (X, y) in D.items():
            pre = X[:, :, :200].reshape(len(X), 64, 5, 40).mean(-1).reshape(len(X), -1)   # 64 ch x 5 bins of 200 ms
            clf = LogisticRegression(max_iter=3000, C=0.1)
            accs.append(cross_val_score(clf, pre, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())
            d = X[:, f8, 100:200].mean(1) - X[:, f7, 100:200].mean(1); offs.append(d[y == 0].mean() - d[y == 1].mean())   # last 500 ms before cue
        accs, offs = np.array(accs), np.array(offs)
        print(f"{tag:11s} {band:13s} pre-cue decoding median {np.median(accs):.2f} (max {accs.max():.2f}, >0.6 in {np.sum(accs > 0.6)}/{len(accs)})  "
              f"F8-F7 left-right pre-cue diff median {np.median(offs):+.1f} uV", flush=True)
        del D
