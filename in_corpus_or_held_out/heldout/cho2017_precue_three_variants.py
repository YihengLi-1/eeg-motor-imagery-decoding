"""Pre-cue leak check for the paper's own Cho2017 pipeline, all 52 subjects, 0.1-75 Hz, three loader variants:
  stream : each class's concatenated stream minus its overall mean (the first pipeline), no epoch baseline
  block  : each 7 s block minus the mean of its own fixation period, no epoch baseline
  block+baseline : block, then each epoch minus its pre-cue (-1..0 s) mean (the pipeline every reported number uses)
Pipeline otherwise identical to step3d_matrix.cho2017_subject: common average reference, MNE default FIR band-pass,
epochs -1..4 s, resampled to 200 Hz, microvolts. Test: per subject, 5-fold logistic regression (C=0.1) on the pre-cue
second, 64 channels x 5 bins of 200 ms; shuffled labels as chance reference. Output: results_cho2017_precue_variants.json"""
import os, json, numpy as np, mne
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
mne.set_log_level("ERROR")
ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("EEGFM_DATA", os.path.expanduser("~/mne_data"))
CH = ["Fp1","AF7","AF3","F1","F3","F5","F7","FT7","FC5","FC3","FC1","C1","C3","C5","T7","TP7","CP5","CP3","CP1","P1","P3","P5","P7",
      "P9","PO7","PO3","O1","Iz","Oz","POz","Pz","CPz","Fpz","Fp2","AF8","AF4","AFz","Fz","F2","F4","F6","F8","FT8","FC6","FC4",
      "FC2","FCz","Cz","C2","C4","C6","T8","TP8","CP6","CP4","CP2","P2","P4","P6","P8","P10","PO8","PO4","O2"]

def block_demean(x, ev):
    on = np.flatnonzero(ev); st = on - on[0]; ed = np.append(st, x.shape[1]); y = np.empty_like(x)
    for a, c, b in zip(ed[:-1], on, ed[1:]): y[:, a:b] = x[:, a:b] - x[:, a:c].mean(axis=1, keepdims=True)
    return y

def precue(s, variant):
    d = loadmat(f"{DATA}/cho2017/s{s:02d}.mat", squeeze_me=True, struct_as_record=False, verify_compressed_data_integrity=False)["eeg"]
    info = mne.create_info(CH, float(d.srate), "eeg"); ev0 = np.asarray(d.imagery_event); on = np.flatnonzero(ev0 == 1)
    Xs, ys = [], []
    for lab, arr in ((0, d.imagery_left), (1, d.imagery_right)):
        x = np.asarray(arr, dtype="float64")[:64]
        x = x - x.mean(axis=1, keepdims=True) if variant == "stream" else block_demean(x, ev0)
        x = x - x.mean(axis=0, keepdims=True)
        r = mne.io.RawArray(x * 1e-6, info).filter(0.1, 75.)
        ep = mne.Epochs(r, np.c_[on, 0 * on, np.full_like(on, lab + 1)], {"c": lab + 1}, tmin=-1., tmax=4.,
                        baseline=(-1., 0.) if variant == "block+baseline" else None, preload=True)
        ep.resample(200); Xs.append(ep.get_data()[:, :, :200] * 1e6); ys.append(np.full(len(Xs[-1]), lab))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    F = X.reshape(len(X), 64, 5, 40).mean(-1).reshape(len(X), -1); cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = cross_val_score(LogisticRegression(max_iter=3000, C=0.1), F, y, cv=cv).mean()
    sh = cross_val_score(LogisticRegression(max_iter=3000, C=0.1), F, np.random.RandomState(s).permutation(y), cv=cv).mean()
    return float(acc), float(sh)

if __name__ == "__main__":
    out = {}
    for v in ["stream", "block", "block+baseline"]:
        rows = [(s, *precue(s, v)) for s in range(1, 53)]
        a = np.array([r[1] for r in rows]); b = np.array([r[2] for r in rows])
        out[v] = {"median": float(np.median(a)), "max": float(a.max()), "n_above_0.6": int((a > 0.6).sum()),
                  "shuffled_n_above_0.6": int((b > 0.6).sum()), "subjects": [{"subject": s, "acc": x, "shuffled": z} for s, x, z in rows]}
        print(f"{v:15s} median {np.median(a):.3f}  max {a.max():.3f}  >0.6 in {(a > 0.6).sum()}/52  (shuffled {(b > 0.6).sum()}/52)", flush=True)
    json.dump(out, open(f"{ROOT}/heldout/results_cho2017_precue_variants.json", "w"), indent=1)
