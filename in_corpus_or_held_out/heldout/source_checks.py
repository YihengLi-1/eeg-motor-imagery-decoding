"""Saved sources for two numbers in the paper that had none.
1. PhysioNet pre-cue check (Appendix C.2): left vs right from the pre-cue second (-1..0 s, 64 channels x five 200 ms means,
   5-fold CV within subject, C=0.1, no baseline), as heldout/leakcheck_physionet.py, plus a shuffled-label reference over
   eight label permutations per subject (seeds 0-7).
2. LaBraM input units (Appendix A): cosine similarity of LaBraM's pooled feature (the input of its classifier, through
   braindecode's InterpolatedLaBraM with the pretrained weights) for inputs in uV and in 100 uV, on 16 trials from each of
   the first 10 clean PhysioNet subjects, on the CPU.
    python heldout/source_checks.py      # -> heldout/results_source_checks.json"""
import os, json, pickle, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(os.environ.get("EEGFM_DATA", os.path.expanduser("~/mne_data")), "labram_pretrained")
meta = pickle.load(open(f"{R}/_cache_meta.pkl", "rb")); D = pickle.load(open(f"{R}/_cache_broad_0.1-75.pkl", "rb"))
out = {}
# 1. pre-cue check with shuffled-label reference
cv = StratifiedKFold(5, shuffle=True, random_state=0); lr = lambda: LogisticRegression(max_iter=3000, C=0.1)
acc, sh = [], np.zeros((8, len(D)))
for j, (s, (X, y)) in enumerate(D.items()):
    F = X[:, :, :200].reshape(len(X), X.shape[1], 5, 40).mean(-1).reshape(len(X), -1)
    acc.append(cross_val_score(lr(), F, y, cv=cv).mean())
    for k in range(8): sh[k, j] = cross_val_score(lr(), F, np.random.RandomState(k).permutation(y), cv=cv).mean()
acc = np.array(acc); n_sh = [int((sh[k] > 0.6).sum()) for k in range(8)]
out["physionet_precue"] = {"median": float(np.median(acc)), "n_above_0.6": int((acc > 0.6).sum()), "n_subjects": len(acc),
                           "shuffled_n_above_0.6_per_seed": n_sh, "shuffled_median_per_seed": [float(np.median(sh[k])) for k in range(8)]}
print(f"PhysioNet pre-cue: median {np.median(acc):.3f}, above 0.6 in {(acc > 0.6).sum()}/{len(acc)}; shuffled labels above 0.6 in "
      f"{min(n_sh)} to {max(n_sh)} (per seed {n_sh})", flush=True)
# 2. LaBraM pooled features in uV vs 100 uV
import torch; torch.backends.nnpack.set_flags(False)
from braindecode.models import InterpolatedLaBraM
chs = meta["chs_info"]
full = InterpolatedLaBraM.from_pretrained("braindecode/labram-pretrained", chs_info=chs, n_times=3000, n_outputs=2, patch_size=200, strict=False, cache_dir=CACHE)
m = InterpolatedLaBraM(chs_info=chs, n_times=1000, n_outputs=2, patch_size=200)
sf, sd = full.state_dict(), m.state_dict()
m.load_state_dict({k: (sf[k] if k in sf and sf[k].shape == v.shape else sf[k][:, :v.shape[1], :].clone() if k == "temporal_embedding" else v) for k, v in sd.items()})
m.eval(); got = {}; m.final_layer.register_forward_pre_hook(lambda mod, inp: got.__setitem__("f", inp[0]))
def pooled(x):
    with torch.no_grad(): m(torch.tensor(x)); return got["f"].numpy()
per = {}
for s in meta["clean"][:10]:
    X = D[s][0][np.random.RandomState(0).permutation(len(D[s][0]))[:16]]
    a, b = pooled(X), pooled(X * np.float32(0.01))
    per[int(s)] = (np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).tolist()
allc = np.concatenate(list(per.values())); subm = [float(np.mean(v)) for v in per.values()]
out["labram_units_cosine"] = {"mean": float(allc.mean()), "min_trial": float(allc.min()), "subject_means_min": min(subm), "subject_means_max": max(subm),
                              "n_trials": int(len(allc)), "per_subject": per}
print(f"LaBraM pooled feature, uV vs 100 uV: cosine mean {allc.mean():.4f} (subject means {min(subm):.4f} to {max(subm):.4f}, lowest trial {allc.min():.4f}, {len(allc)} trials)", flush=True)
json.dump(out, open(f"{R}/heldout/results_source_checks.json", "w"), indent=1)
