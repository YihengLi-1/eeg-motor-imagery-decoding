"""Does horizontal-gaze information reach the 21 sensorimotor channels? (11/14, after the motor21 runs.)
Same splits and logistic-regression protocol as eog_check_xsubj.py, on slow post-cue means (eight 0.5 s means, 0-4 s):
  F8-F7 (reference ocular proxy), lateral motor pairs FC6-FC5 / C6-C5 / CP6-CP5, and all 21 motor channels.
Plus: per-subject link between F8-F7 decodability and the motor21 networks' test accuracy."""
import os, json, pickle, numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOTOR21 = ["FC5","FC3","FC1","FCZ","FC2","FC4","FC6","C5","C3","C1","CZ","C2","C4","C6","CP5","CP3","CP1","CPZ","CP2","CP4","CP6"]
sets = {"physionet": (f"{R}/_cache_meta.pkl", f"{R}/_cache_broad_0.1-75.pkl", f"{R}/heldout/results_physionet_matrix_motor21.json"),
        "cho2017fix": (f"{R}/heldout/_cache_cho2017fix_meta.pkl", f"{R}/heldout/_cache_cho2017fix_broad_0.1-75.pkl", f"{R}/heldout/results_cho2017fix_matrix_motor21.json")}
out = {}
for name, (mp, dp, rp) in sets.items():
    meta = pickle.load(open(mp, "rb")); clean = meta["clean"]
    chs = [c["ch_name"].strip(".").upper() for c in meta["chs_info"]]; ix = lambda n: chs.index(n)
    D = pickle.load(open(dp, "rb"))
    slow = lambda X, i: X[:, i, 200:1000].reshape(len(X), -1, 8, 100).mean(-1).reshape(len(X), -1)
    kinds = {"F8-F7": lambda X: slow(X[:, [ix("F8")]] - X[:, [ix("F7")]], [0]),
             "FC6-FC5": lambda X: slow(X[:, [ix("FC6")]] - X[:, [ix("FC5")]], [0]),
             "C6-C5": lambda X: slow(X[:, [ix("C6")]] - X[:, [ix("C5")]], [0]),
             "CP6-CP5": lambda X: slow(X[:, [ix("CP6")]] - X[:, [ix("CP5")]], [0]),
             "motor21 slow means": lambda X: slow(X, [ix(c) for c in MOTOR21])}
    out[name] = {}
    for kind, fx in kinds.items():
        E = {s: (fx(D[s][0]), D[s][1]) for s in D}; accs = []
        for seed in [0, 1, 2, 3]:
            perm = np.random.RandomState(seed).permutation(clean); te, va, tr = list(perm[:10]), list(perm[10:15]), list(perm[15:])
            g = lambda ss: (np.concatenate([E[s][0] for s in ss]), np.concatenate([E[s][1] for s in ss]))
            best = max((make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(*g(tr)) for C in (1e-3, 1e-2, 1e-1, 1)),
                       key=lambda m: m.score(*g(va)))
            accs.append(np.mean([best.score(*g([s])) for s in te]))
        out[name][kind] = [float(a) for a in accs]
        print(f"{name:11s} cross-subject LR on {kind:19s}: {100*np.mean(accs):.1f} +- {100*np.std(accs, ddof=1):.1f}", flush=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    ocu = {s: cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)), kinds["F8-F7"](D[s][0]), D[s][1], cv=cv).mean() for s in D}
    res = json.load(open(rp)); res = res.get("results") or res
    for m, rows in res.items():
        pairs = [(ocu[p["subject"]], p["acc"]) for r in rows for p in r["per_subject"] if p["subject"] in ocu]
        if len(pairs) < 10: continue
        a, b = np.array(pairs).T; rho, pv = spearmanr(a, b)
        out[name][f"spearman {m}"] = [float(rho), float(pv), len(a)]
        print(f"{name:11s} motor21 {m:22s} per-subject acc vs F8-F7 decodability: Spearman {rho:+.2f} (p={pv:.1g}, n={len(a)})", flush=True)
    del D
json.dump(out, open(f"{R}/heldout/results_eog_motor21.json", "w"), indent=1)
