"""Per-subject link between gaze-proxy decodability and network accuracy, one point per subject: each subject's test
accuracy is averaged over every split (of the Table 2 splits) in which the subject was a test subject, so a subject who
was tested in several splits is not counted several times. Same F8-F7 features and within-subject decodability as
eog_check_xsubj.py."""
import os, json, pickle, numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sets = {"physionet": (f"{R}/_cache_meta.pkl", f"{R}/_cache_broad_0.1-75.pkl", f"{R}/step3c_fullmatrix_results.json", f"{R}/heldout/results_physionet_matrix_motor21.json"),
        "cho2017fix": (f"{R}/heldout/_cache_cho2017fix_meta.pkl", f"{R}/heldout/_cache_cho2017fix_broad_0.1-75.pkl", f"{R}/heldout/results_cho2017fix_matrix.json", f"{R}/heldout/results_cho2017fix_matrix_motor21.json")}
KEYS = ["EEGNet|broad_0.1-75", "fullFT|broad_0.1-75", "cbramodFT|broad_0.1-75"]
out = {}
for name, (mp, dp, rp, rp21) in sets.items():
    meta = pickle.load(open(mp, "rb")); chs = [c["ch_name"].strip(".").upper() for c in meta["chs_info"]]
    D = pickle.load(open(dp, "rb"))
    f87 = lambda X: (X[:, chs.index("F8"), 200:1000] - X[:, chs.index("F7"), 200:1000]).reshape(len(X), 8, 100).mean(-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    ocu = {s: cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)), f87(D[s][0]), D[s][1], cv=cv).mean() for s in D}
    del D
    res = json.load(open(rp)); res = res.get("results") or res
    seeds = sorted(set.intersection(*[{r["seed"] for r in res[k]} for k in KEYS]))
    res21 = json.load(open(rp21)); res21 = res21.get("results") or res21   # 21 sensorimotor channels: splits 0-3 (Table 4)
    jobs = [(k, res, seeds, "") for k in KEYS] + [(k, res21, [0, 1, 2, 3], "|motor21") for k in KEYS
                                                    if {0, 1, 2, 3} <= {r["seed"] for r in res21.get(k, [])}]
    for k, res, seeds, tag in jobs:
        per = {}
        for r in res[k]:
            if r["seed"] in seeds:
                for p in r["per_subject"]:
                    if p["subject"] in ocu: per.setdefault(p["subject"], []).append(p["acc"])
        subs = sorted(per); a = np.array([ocu[s] for s in subs]); b = np.array([np.mean(per[s]) for s in subs])
        rho, pv = spearmanr(a, b)
        out[f"{name}|{k}{tag}"] = {"rho": rho, "p": pv, "n_subjects": len(subs), "splits": seeds}
        print(f"{name:11s} {k.split('|')[0] + tag:17s} one point per subject: Spearman {rho:+.2f} (p={pv:.1g}, {len(subs)} subjects, splits {seeds[0]}-{seeds[-1]})", flush=True)
json.dump(out, open(f"{R}/heldout/results_eog_subject_level.json", "w"), indent=1)
