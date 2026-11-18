"""Frozen-encoder linear probe, the readout where an in-corpus effect should be easiest to see.

The first probe runs (step3d_matrix.py `probe`, final layer trained with Adam on raw features) left LaBraM at chance even on
its training subjects, so they say nothing about the representation. Here the encoders stay frozen; the features (LaBraM: the pooled
200-d token its classifier reads, and its tokens averaged over time per channel, through the interpolation wrapper and on its
own channel embeddings; CBraMod: its 200-d output tokens averaged over time, per channel) are
standardised on the training subjects and fed to an L2 logistic regression whose strength is chosen on the validation
subjects. Same splits, inputs and test subjects as the main table (seeds 0-9).

    python heldout/frozen_probe.py                    # -> heldout/results_frozen_probe.json
"""
import os, sys, json, pickle, warnings
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{R}/heldout"); import mps_sdpa, mps_groupconv  # noqa: F401,E401
from braindecode.models import InterpolatedLaBraM, CBraMod
CACHE = os.path.join(os.environ.get("EEGFM_DATA", os.path.expanduser("~/mne_data")), "labram_pretrained")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
if DEV == "cpu": torch.backends.nnpack.set_flags(False)
CHO_SCALE = 12.70 / 105.4          # as in step3d_matrix.py
SETS = {"PhysioNet": (f"{R}/_cache_meta.pkl", f"{R}/_cache_broad_0.1-75.pkl", 1.0),
        "Cho2017": (f"{R}/heldout/_cache_cho2017fix_meta.pkl", f"{R}/heldout/_cache_cho2017fix_broad_0.1-75.pkl", CHO_SCALE)}
SEEDS = range(10); CS = np.logspace(-6, 1, 8)   # 1e-4 was often chosen with the first grid (1e-4..10)


def labram(chs):
    full = InterpolatedLaBraM.from_pretrained("braindecode/labram-pretrained", chs_info=chs, n_times=3000, n_outputs=2,
                                              patch_size=200, strict=False, cache_dir=CACHE)
    m = InterpolatedLaBraM(chs_info=chs, n_times=1000, n_outputs=2, patch_size=200)
    sf, sd = full.state_dict(), m.state_dict()
    m.load_state_dict({k: (sf[k] if k in sf and sf[k].shape == v.shape else
                           sf[k][:, :v.shape[1], :].clone() if k == "temporal_embedding" else v) for k, v in sd.items()})
    return m, lambda f: f                                  # pooled token, (B, 200)


def labram_tokens(chs):
    m, _ = labram(chs); n = 128                            # interpolation wrapper: 128 canonical positions
    return m, lambda f: f, lambda m, x: m(x, return_features=True)["features"].reshape(len(x), n, -1, 200).mean(2).flatten(1)


def labram_native_tokens(chs):
    from braindecode.models import Labram
    full = Labram.from_pretrained("braindecode/labram-pretrained", n_chans=len(chs), chs_info=chs, n_times=3000, n_outputs=2,
                                  patch_size=200, strict=False, cache_dir=CACHE)
    m = Labram(n_chans=len(chs), chs_info=chs, n_times=1000, n_outputs=2, patch_size=200)
    sf, sd = full.state_dict(), m.state_dict()
    m.load_state_dict({k: (sf[k] if k in sf and sf[k].shape == v.shape else
                           sf[k][:, :v.shape[1], :].clone() if k == "temporal_embedding" else v) for k, v in sd.items()})
    names = [c["ch_name"].strip(".").upper() for c in chs]
    return m, lambda f: f, lambda m, x: m(x * 0.01, return_features=True, ch_names=names)["features"].reshape(len(x), len(chs), -1, 200).mean(2).flatten(1)


def cbramod(chs):
    m = CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=2, n_chans=len(chs), n_times=1000, cache_dir=CACHE)
    m.register_forward_pre_hook(lambda mod, inp: (inp[0] * 0.01,))   # CBraMod expects units of 100 uV
    return m, lambda f: f.mean(2).flatten(1)               # (B, C, patches, 200) -> time-averaged, per channel


@torch.no_grad()
def features(build, chs, D, subs, sc):
    built = build(chs); m, red = built[0], built[1]; ext = built[2] if len(built) > 2 else None
    m.to(DEV).eval(); got = {}
    m.final_layer.register_forward_pre_hook(lambda mod, inp: got.__setitem__("f", inp[0]))
    out = []
    for s in subs:                                         # one subject at a time keeps memory low
        X = D[s][0]
        for i in range(0, len(X), 64):
            xb = torch.tensor(X[i:i + 64] * np.float32(sc)).to(DEV)
            if ext is not None: out.append(ext(m, xb).float().cpu().numpy())
            else: m(xb); out.append(red(got["f"]).float().cpu().numpy())
    return np.concatenate(out)


# LaBraM: its classifier's input (all tokens averaged into one vector) and, as for CBraMod, its tokens averaged over time
# per channel, either through the interpolation wrapper (128 positions) or on its own channel embeddings (native)
MODELS = [("LaBraM", labram), ("LaBraM-tokens", labram_tokens), ("LaBraM-native-tokens", labram_native_tokens), ("CBraMod", cbramod)]
RES = f"{R}/heldout/results_frozen_probe.json"
res = json.load(open(RES)) if os.path.exists(RES) else {}
for ds, (meta_p, cache_p, sc) in SETS.items():
    meta = pickle.load(open(meta_p, "rb")); chs, clean = meta["chs_info"], meta["clean"]
    D = pickle.load(open(cache_p, "rb")); subs = [s for s in clean if s in D]
    y = np.concatenate([D[s][1] for s in subs])
    who = np.concatenate([[s] * len(D[s][1]) for s in subs])
    for name, build in MODELS:
        if f"{ds}|{name}" in res: continue
        fp = f"{R}/heldout/_cache_frozenfeat_{ds}_{name}.npy"
        F = np.load(fp) if os.path.exists(fp) else features(build, chs, D, subs, sc)
        np.save(fp, F); print(f"{ds} {name}: features {F.shape}", flush=True)
        rows = []
        for seed in SEEDS:
            perm = np.random.RandomState(seed).permutation(clean)
            te, va, tr = perm[:10], perm[10:15], perm[15:]
            itr, iva = np.isin(who, tr), np.isin(who, va)
            mu, sd = F[itr].mean(0), F[itr].std(0) + 1e-6; Z = (F - mu) / sd
            best = max(CS, key=lambda C: LogisticRegression(C=C, max_iter=3000).fit(Z[itr], y[itr]).score(Z[iva], y[iva]))
            clf = LogisticRegression(C=best, max_iter=3000).fit(Z[itr], y[itr])
            per = [float(clf.score(Z[who == s], y[who == s])) for s in te]
            rows.append({"seed": seed, "mean_acc": float(np.mean(per)), "train_acc": float(clf.score(Z[itr], y[itr])), "C": float(best)})
            print(f"  seed {seed}: test {100 * np.mean(per):.1f}  train {100 * rows[-1]['train_acc']:.1f}  C={best:g}", flush=True)
        res[f"{ds}|{name}"] = rows
json.dump(res, open(RES, "w"), indent=1)

# summary: accuracy per model and dataset, and the difference in drops with the corrected interval used in the paper
from scipy import stats
A = {k: np.array([r["mean_acc"] for r in v]) * 100 for k, v in res.items()}
for m, _ in MODELS:
    print(f"{m:22s} PhysioNet {A['PhysioNet|' + m].mean():.1f}, Cho2017 {A['Cho2017|' + m].mean():.1f}, drop {(A['PhysioNet|' + m] - A['Cho2017|' + m]).mean():+.1f}")
for m in ("LaBraM", "LaBraM-tokens", "LaBraM-native-tokens"):
    d = (A["PhysioNet|" + m] - A["Cho2017|" + m]) - (A["PhysioNet|CBraMod"] - A["Cho2017|CBraMod"]); n = len(d)
    h = stats.t.ppf(0.975, n - 1) * np.sqrt((1 / n + 10 / 35) * d.var(ddof=1))
    print(f"difference in drops, {m} - CBraMod: {d.mean():+.1f} (95% CI {d.mean() - h:+.1f} to {d.mean() + h:+.1f}, corrected)")
