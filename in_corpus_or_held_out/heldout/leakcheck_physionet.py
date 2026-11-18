"""Same pre-cue leak check as cho2017_precue_leakcheck.py, on the PhysioNet caches (no per-epoch baseline): can left/right be
decoded from the pre-cue second (-1..0 s)? If not, the Cho2017-only per-epoch baseline removes a Cho2017-only artefact."""
import os, pickle, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
chs = [c["ch_name"].strip(".").upper() for c in pickle.load(open(f"{ROOT}/_cache_meta.pkl", "rb"))["chs_info"]]
f8, f7 = chs.index("F8"), chs.index("F7")
for band in ["broad_0.1-75", "narrow_8-30"]:
    D = pickle.load(open(f"{ROOT}/_cache_{band}.pkl", "rb")); accs, offs = [], []
    for s, (X, y) in D.items():
        pre = X[:, :, :200].reshape(len(X), X.shape[1], 5, 40).mean(-1).reshape(len(X), -1)
        accs.append(cross_val_score(LogisticRegression(max_iter=3000, C=0.1), pre, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())
        d = X[:, f8, 100:200].mean(1) - X[:, f7, 100:200].mean(1); offs.append(d[y == 0].mean() - d[y == 1].mean())
    accs = np.array(accs)
    print(f"physionet {band:13s} pre-cue decoding median {np.median(accs):.2f} (max {accs.max():.2f}, >0.6 in {np.sum(accs > 0.6)}/{len(accs)})  "
          f"F8-F7 left-right pre-cue diff median {np.median(offs):+.1f} uV", flush=True)
