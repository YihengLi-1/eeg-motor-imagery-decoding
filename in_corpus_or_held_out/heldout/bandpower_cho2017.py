"""Log band power of 9 sensorimotor channels + logistic regression (C chosen on the validation subjects), on the same
windows and the same 4 subject splits as step3d_matrix.py.
MI_DATASET=physionet | cho2017 (default here; CHO_FIX=1 for the corrected cache). BP_BANDS=8-30 keeps only the bands
inside 8-30 Hz (separate result file)."""
import os, json, pickle
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAG = "physionet" if os.environ.get("MI_DATASET") == "physionet" else ("cho2017fix" if os.environ.get("CHO_FIX") == "1" else "cho2017")   # CHO_FIX=1: per-block demean + per-epoch baseline caches (see step3d_matrix.py)
CHANS = ["FC3", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CP4"]
BANDS = [(4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 40)]
NARROW = os.environ.get("BP_BANDS") == "8-30"
if NARROW: BANDS = [(lo, hi) for lo, hi in BANDS if lo >= 8 and hi <= 30]
_MP, _DP = ((f"{ROOT}/_cache_meta.pkl", f"{ROOT}/_cache_broad_0.1-75.pkl") if TAG == "physionet" else
            (f"{ROOT}/heldout/_cache_{TAG}_meta.pkl", f"{ROOT}/heldout/_cache_{TAG}_broad_0.1-75.pkl"))
meta = pickle.load(open(_MP, "rb")); clean = meta["clean"]
idx = [[c["ch_name"] for c in meta["chs_info"]].index(c) for c in CHANS]
D = pickle.load(open(_DP, "rb"))
def feats(X):
    f, P = welch(X[:, idx, 200:], fs=200, nperseg=200, axis=-1)          # 0..4 s after cue
    return np.log(np.stack([P[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in BANDS], -1)).reshape(len(X), -1)
E = {s: (feats(D[s][0]), D[s][1]) for s in D}
accs = []
for seed in [0, 1, 2, 3]:
    perm = np.random.RandomState(seed).permutation(clean); te, va, tr = list(perm[:10]), list(perm[10:15]), list(perm[15:])
    g = lambda ss: (np.concatenate([E[s][0] for s in ss]), np.concatenate([E[s][1] for s in ss]))
    (Xtr, ytr), (Xva, yva) = g(tr), g(va)
    best = max((make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, ytr)
                for C in (1e-4, 1e-3, 1e-2, 1e-1)), key=lambda m: m.score(Xva, yva))
    accs.append(float(np.mean([best.score(*g([s])) for s in te])))
print(f"log band power (9 ch x {len(BANDS)} bands) + LR: {np.mean(accs)*100:.1f} +- {np.std(accs)*100:.1f}  per seed {np.round(np.array(accs)*100,1)}")
json.dump({"bandpower_lr": {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "per_seed": accs}},
          open(f"{ROOT}/heldout/results_{TAG}_bandpower" + ("_8-30" if NARROW else "") + ".json", "w"), indent=1)
