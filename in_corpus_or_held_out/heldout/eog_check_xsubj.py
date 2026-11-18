"""Cross-subject version of eog_check.py with the paper's four splits (seed permutation of the clean subjects: 10 test,
5 validation, rest training; C chosen on validation), and the per-subject link between ocular decodability and EEGNet's
test accuracy in the matrix runs."""
import os, json, pickle, numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sets = {"physionet": (f"{R}/_cache_meta.pkl", f"{R}/_cache_broad_0.1-75.pkl", f"{R}/step3c_fullmatrix_results.json"),
        "cho2017fix": (f"{R}/heldout/_cache_cho2017fix_meta.pkl", f"{R}/heldout/_cache_cho2017fix_broad_0.1-75.pkl", f"{R}/heldout/results_cho2017fix_matrix.json")}
for name, (mp, dp, rp) in sets.items():
    meta = pickle.load(open(mp, "rb")); clean = meta["clean"]
    chs = [c["ch_name"].strip(".").upper() for c in meta["chs_info"]]; ix = lambda n: chs.index(n)
    D = pickle.load(open(dp, "rb"))
    def feats(X, kind):
        post = X[:, :, 200:1000]
        if kind == "F8-F7": return (post[:, ix("F8")] - post[:, ix("F7")]).reshape(len(X), 8, 100).mean(-1)
        f, P = welch(post[:, [ix("C3"), ix("C4")]], fs=200, nperseg=200, axis=-1)
        return np.log(np.stack([P[..., (f >= 8) & (f < 13)].mean(-1), P[..., (f >= 13) & (f < 30)].mean(-1)], -1)).reshape(len(X), -1)
    for kind in ["F8-F7", "C3C4 mu/beta"]:
        E = {s: (feats(D[s][0], kind), D[s][1]) for s in D}; accs = []
        for seed in [0, 1, 2, 3]:
            perm = np.random.RandomState(seed).permutation(clean); te, va, tr = list(perm[:10]), list(perm[10:15]), list(perm[15:])
            g = lambda ss: (np.concatenate([E[s][0] for s in ss]), np.concatenate([E[s][1] for s in ss]))
            best = max((make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(*g(tr)) for C in (1e-3, 1e-2, 1e-1, 1)),
                       key=lambda m: m.score(*g(va)))
            accs.append(np.mean([best.score(*g([s])) for s in te]))
        print(f"{name:11s} cross-subject LR on {kind:13s}: {100*np.mean(accs):.1f} +- {100*np.std(accs, ddof=1):.1f}  per split {np.round(100*np.array(accs),1)}", flush=True)
    # per-subject: within-subject ocular decodability vs EEGNet/LaBraM test accuracy
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    ocu = {s: cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)), feats(D[s][0], "F8-F7"), D[s][1], cv=cv).mean() for s in D}
    res = json.load(open(rp)); res = res.get("results") or res
    for m in ["EEGNet|broad_0.1-75", "fullFT|broad_0.1-75"]:
        pairs = [(ocu[p["subject"]], p["acc"]) for r in res[m] if r["seed"] < 4 for p in r["per_subject"] if p["subject"] in ocu]  # splits 0-3, as in the paper
        a, b = np.array(pairs).T; rho, pv = spearmanr(a, b)
        print(f"{name:11s} {m.split('|')[0]:7s} per-subject test acc vs within-subject F8-F7 decodability: Spearman {rho:+.2f} (p={pv:.1g}, n={len(a)})", flush=True)
    del D
