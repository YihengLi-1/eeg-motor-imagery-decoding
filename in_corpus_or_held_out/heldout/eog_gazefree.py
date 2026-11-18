"""Gaze proxy in the gaze-removed input: cross-subject decoding from F8-F7 (half-second means)
and from C3/C4 mu and beta log power, as in eog_check_xsubj.py (same splits 0-3, C chosen on validation), for
  broad_0.1-75 0..4 s   the paper's input after the cue,
  broad_0.1-75 1..4 s   first post-cue second dropped, 0.1 Hz high-pass kept,
  gazefree_1-75 1..4 s  first second dropped and 1 Hz high-pass: the gaze proxy still decodes the task (1.0-1.5 s),
  broad_0.1-75 2..4 s, gazefree_1-75 2..4 s  first two seconds dropped (the gaze-removed input of the networks: 1 Hz, 2..4 s).
_cache_gazefree1s_1-75.pkl is the 1..4 s cut of the same 1-75 Hz epochs (step3d_matrix.py prep_gazefree with window 400:1000).
    python heldout/eog_gazefree.py      # -> heldout/results_eog_gazefree.json"""
import os, json, pickle, numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
meta = pickle.load(open(f"{R}/_cache_meta.pkl", "rb")); clean = meta["clean"]
chs = [c["ch_name"].strip(".").upper() for c in meta["chs_info"]]; ix = chs.index
CASES = {"broad_0.1-75 0-4 s": (f"{R}/_cache_broad_0.1-75.pkl", 200, 1000), "broad_0.1-75 1-4 s": (f"{R}/_cache_broad_0.1-75.pkl", 400, 1000),
         "gazefree_1-75 1-4 s": (f"{R}/_cache_gazefree1s_1-75.pkl", 0, 600), "broad_0.1-75 2-4 s": (f"{R}/_cache_broad_0.1-75.pkl", 600, 1000),
         "gazefree_1-75 2-4 s": (f"{R}/_cache_gazefree_1-75.pkl", 0, 400)}
out = {}
for case, (path, a, b) in CASES.items():
    D = pickle.load(open(path, "rb"))
    def feats(X, kind):
        post = X[:, :, a:b]
        if kind == "F8-F7": return (post[:, ix("F8")] - post[:, ix("F7")]).reshape(len(X), -1, 100).mean(-1)
        f, P = welch(post[:, [ix("C3"), ix("C4")]], fs=200, nperseg=200, axis=-1)
        return np.log(np.stack([P[..., (f >= 8) & (f < 13)].mean(-1), P[..., (f >= 13) & (f < 30)].mean(-1)], -1)).reshape(len(X), -1)
    for kind in ["F8-F7", "C3C4 mu/beta"]:
        E = {s: (feats(D[s][0], kind), D[s][1]) for s in clean if s in D}; accs = []
        for seed in [0, 1, 2, 3]:
            perm = np.random.RandomState(seed).permutation(clean); te, va, tr = list(perm[:10]), list(perm[10:15]), list(perm[15:])
            g = lambda ss: (np.concatenate([E[s][0] for s in ss]), np.concatenate([E[s][1] for s in ss]))
            best = max((make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(*g(tr)) for C in (1e-3, 1e-2, 1e-1, 1)),
                       key=lambda m: m.score(*g(va)))
            accs.append(float(np.mean([best.score(*g([s])) for s in te])))
        out[f"{case}|{kind}"] = {"mean": float(np.mean(accs)), "sd": float(np.std(accs, ddof=1)), "per_split": accs}
        print(f"{case:20s} {kind:13s}: {100 * np.mean(accs):.1f} +- {100 * np.std(accs, ddof=1):.1f}  per split {np.round(100 * np.array(accs), 1)}", flush=True)
    del D
json.dump(out, open(f"{R}/heldout/results_eog_gazefree.json", "w"), indent=1)
