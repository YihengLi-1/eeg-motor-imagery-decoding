"""Which preprocessing makes broadband Cho2017 pre-cue class-neutral? 12 subjects, block-demeaned streams (current MOABB loader),
CAR, then: A) 0.1-75 Hz (current), B) 0.5-75, C) 1-75, D) 0.1-75 + per-epoch baseline (-1..0 s mean) subtraction.
Leak = 5-fold CV logistic regression on the pre-cue second, features = 64 channels x 5 time bins (200 ms)."""
import os, numpy as np, mne
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
mne.set_log_level("ERROR")
CH = ["Fp1","AF7","AF3","F1","F3","F5","F7","FT7","FC5","FC3","FC1","C1","C3","C5","T7","TP7","CP5","CP3","CP1","P1","P3","P5","P7",
      "P9","PO7","PO3","O1","Iz","Oz","POz","Pz","CPz","Fpz","Fp2","AF8","AF4","AFz","Fz","F2","F4","F6","F8","FT8","FC6","FC4",
      "FC2","FCz","Cz","C2","C4","C6","T8","TP8","CP6","CP4","CP2","P2","P4","P6","P8","P10","PO8","PO4","O2"]
def blocks(x, ev):
    on = np.flatnonzero(ev); st = on - on[0]; ed = np.append(st, x.shape[1]); y = np.empty_like(x)
    for a, c, b in zip(ed[:-1], on, ed[1:]): y[:, a:b] = x[:, a:b] - x[:, a:c].mean(axis=1, keepdims=True)
    return y
res = {k: [] for k in "ABCD"}
for s in range(1, 13):
    d = loadmat(os.path.join(os.environ.get("EEGFM_DATA", os.path.expanduser("~/mne_data")), f"cho2017/s{s:02d}.mat"), squeeze_me=True, struct_as_record=False, verify_compressed_data_integrity=False)["eeg"]
    info = mne.create_info(CH, float(d.srate), "eeg"); on = np.where(np.asarray(d.imagery_event) == 1)[0]
    for key, lo, base in [("A", .1, False), ("B", .5, False), ("C", 1., False), ("D", .1, True)]:
        Xs, ys = [], []
        for lab, arr in ((0, d.imagery_left), (1, d.imagery_right)):
            x = blocks(np.asarray(arr, float)[:64], d.imagery_event); x = x - x.mean(0, keepdims=True)
            r = mne.io.RawArray(x * 1e-6, info).filter(lo, 75.)
            ep = mne.Epochs(r, np.c_[on, 0 * on, np.full_like(on, lab + 1)], {"c": lab + 1}, tmin=-1., tmax=4., baseline=(-1., 0.) if base else None, preload=True)
            ep.resample(200); X = ep.get_data()[:, :, :200] * 1e6
            Xs.append(X); ys.append(np.full(len(X), lab))
        X = np.concatenate(Xs); y = np.concatenate(ys)
        F = X.reshape(len(X), 64, 5, 40).mean(-1).reshape(len(X), -1)
        res[key].append(cross_val_score(LogisticRegression(max_iter=3000, C=0.1), F, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())
    print(s, {k: round(v[-1], 2) for k, v in res.items()}, flush=True)
for k, lab in zip("ABCD", ["0.1-75", "0.5-75", "1-75", "0.1-75 + per-epoch baseline"]):
    a = np.array(res[k]); print(f"{k} {lab:28s} pre-cue decoding median {np.median(a):.2f}, >0.6 in {np.sum(a > 0.6)}/{len(a)}")
