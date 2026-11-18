"""Cho2017 pre-cue leak check through MOABB's own code path (loader + LeftRightImagery paradigm), 11/14.

Can left vs right be decoded from the pre-cue second (-1..0 s), before any cue? Per subject: 5-fold CV logistic regression
(C=0.1) on 64 channels x 5 bins of 200 ms; plus the same with shuffled labels as a chance reference. Same test as
cho2017_precue_leakcheck.py, but the data come from MOABB itself, at 0.1-75 Hz, resampled to 200 Hz, no re-referencing.

usage: MOABB_TREE=<exported moabb source> MNE_DATASETS_GIGADB_PATH=<dir> python moabb_develop_leakcheck.py <variant>
  old          : MOABB's earlier Cho2017 loader (each class stream demeaned as a whole), emulated on develop, no baseline
  dev          : moabb develop (per-block fixation demean), no baseline
  dev_baseline : moabb develop, paradigm baseline=(-1, 0) as its Cho2017 docstring recommends for low fmin
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.environ["MOABB_TREE"])
import moabb
from moabb.datasets import Cho2017
from moabb.paradigms import LeftRightImagery
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

variant = sys.argv[1]
assert variant in ("old", "dev", "dev_baseline")
ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{ROOT}/heldout/moabb_develop_check/leakcheck_{variant}.json"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
kw = dict(fmin=0.1, fmax=75, tmin=-1.0, tmax=None, resample=200)
if variant == "dev_baseline":
    kw["baseline"] = (-1.0, 0.0)
if variant == "old":
    # The earlier loader differs from develop only in this line (each class stream minus its own overall mean); the
    # old source tree itself no longer imports here (it needs seaborn), so patch develop instead of importing it.
    from moabb.datasets import gigadb
    gigadb._demean_blocks = lambda stream, event: stream - stream.mean(axis=1, keepdims=True)
paradigm, ds = LeftRightImagery(**kw), Cho2017()
rows = []
for s in ds.subject_list:
    X, labels, _ = paradigm.get_data(ds, subjects=[s])
    X = X * 1e6 if np.abs(X).max() < 1 else X                       # volts -> microvolts, the scale cho2017_precue_leakcheck.py used
    y = (np.asarray(labels) == "right_hand").astype(int)
    assert X.shape[1] == 64 and X.shape[2] >= 200, X.shape            # EEG channels only; first 200 samples = -1..0 s
    pre = X[:, :, :200].reshape(len(X), 64, 5, 40).mean(-1).reshape(len(X), -1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = cross_val_score(LogisticRegression(max_iter=3000, C=0.1), pre, y, cv=cv).mean()
    ysh = np.random.RandomState(s).permutation(y)
    acc_sh = cross_val_score(LogisticRegression(max_iter=3000, C=0.1), pre, ysh, cv=cv).mean()
    rows.append({"subject": int(s), "n_trials": int(len(y)), "precue_acc": float(acc), "precue_acc_shuffled": float(acc_sh)})
    print(f"{variant} s{s:02d} n={len(y)} pre-cue acc {acc:.3f} (shuffled {acc_sh:.3f})", flush=True)
a = np.array([r["precue_acc"] for r in rows]); b = np.array([r["precue_acc_shuffled"] for r in rows])
summary = {"variant": variant, "moabb_version": moabb.__version__, "moabb_tree": os.path.basename(os.path.normpath(os.environ["MOABB_TREE"])), "paradigm": {k: str(v) for k, v in kw.items()},
           "n_subjects": len(rows), "median": float(np.median(a)), "max": float(a.max()), "n_above_0.6": int((a > 0.6).sum()),
           "shuffled_median": float(np.median(b)), "shuffled_n_above_0.6": int((b > 0.6).sum())}
json.dump({"summary": summary, "subjects": rows}, open(OUT, "w"), indent=1)
print("SUMMARY", json.dumps(summary), flush=True)
