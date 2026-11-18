"""Full motor-imagery matrix, one configuration per process (so MPS memory is released after every run).
Usage (called in a loop by a driver script):
  python step3d_matrix.py prep                 # preprocess both bands and cache them to disk (once)
  python step3d_matrix.py run <kind> <band> <seed>   # one fresh process runs one configuration
  python step3d_matrix.py summary              # summary table
Each run is its own process, so all GPU memory is freed on exit. Results are appended; finished runs are skipped.
Test subjects never enter training, validation or any fitted statistic.
"""
import os, sys, json, warnings, pickle, time
warnings.filterwarnings("ignore")
import numpy as np

ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.abspath(__file__)))   # repo root (EEGFM_ROOT overrides)
# MI_DATASET=cho2017: held-out replication on a dataset outside LaBraM's pretraining corpus (same protocol)
DATASET = os.environ.get("MI_DATASET", "physionet")
BANDS = {"narrow_8-30": (8., 30.), "broad_0.1-75": (0.1, 75.)}
SFREQ, N_TIMES, PATCH = 200, 1000, 200
# gazefree_1-75: 1-75 Hz and only 2..4 s after the cue (samples 600:1000 of the -1..4 s epoch),
# 400 samples. With 1..4 s the F8-F7 gaze proxy still decodes the task (68.5% across subjects: the 1 Hz zero-phase filter
# spreads the saccade at 0.2-0.8 s into 1.0-1.5 s); with 2..4 s it falls to 54.7%, below C3/C4 band power (57.1%)
# (heldout/eog_gazefree.py). The 1 Hz high-pass removes the sustained offset that the 0.1 Hz input keeps after 2 s (63.8%).
GAZEFREE = {"gazefree_1-75": (1., 75., 600, 1000)}
SEEDS = [0, 1, 2, 3]
DATA = os.environ.get("EEGFM_DATA", os.path.expanduser("~/mne_data"))   # Cho2017 .mat files and the pretrained-weight cache (EEGFM_DATA overrides)
CACHE = f"{DATA}/labram_pretrained"
# Cho2017 amplitudes (MOABB units, CAR) are ~9x larger than PhysioNet's, a scale LaBraM never saw in pretraining.
# Primary analysis rescales by one global constant so the median 8-30 Hz channel SD matches PhysioNet's;
# CHO_SCALE=1 keeps the raw scale (sensitivity analysis, separate result file). EEGNet is scale-robust (BatchNorm).
CHO_SCALE_DEFAULT = 12.70 / 105.4   # median 8-30 Hz channel SD: PhysioNet subjects 1-10 (run 4) vs Cho2017 (52 subjects, CAR)
CHO_SCALE = os.environ.get("CHO_SCALE")
# N_TRAIN=<k>: learning-curve mode, keep only the first k training subjects of each split (test/val subjects unchanged);
# results go to a separate file so the main matrix is untouched. Answers "when does pretraining help": gain vs. labelled subjects.
N_TRAIN = int(os.environ["N_TRAIN"]) if os.environ.get("N_TRAIN") else None
# CHO_FIX=1: demean each tiled trial block by its own pre-cue fixation period (as MOABB's current Cho2017 loader does) instead of each
# class stream as a whole, AND subtract each epoch's pre-cue (-1..0 s) mean after filtering. The block demean alone does
# not make the 0.1-75 Hz pre-cue class-neutral (the 0.1 Hz high-pass spreads same-class neighbours' offsets into every
# block; above 60% in 35 of 52 subjects, median 0.62); with the per-epoch baseline it is at chance (heldout/cho2017_precue_three_variants.py).
# Separate caches and result file.
CHO_FIX = os.environ.get("CHO_FIX") == "1"
# MI_CHANNELS=motor21: keep only the 21 FC/C/CP sensorimotor channels (ocular check). Separate result file.
MI_CHANNELS = os.environ.get("MI_CHANNELS")
MOTOR21 = ["FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6"]
_CHSUF = f"_{MI_CHANNELS}" if MI_CHANNELS else ""
# FORCE_CPU=1: run on CPU (MPS-vs-CPU cross-check); FT_LR=<x>: LaBraM full fine-tuning learning rate
# (default 1e-4; tuning check on one split). Both write separate result files.
FORCE_CPU = os.environ.get("FORCE_CPU") == "1"
FT_LR = os.environ.get("FT_LR")
_XSUF = ("_cpu" if FORCE_CPU else "") + (f"_lr{FT_LR}" if FT_LR else "")
CHO_TAG = "cho2017fix" if CHO_FIX else "cho2017"
if DATASET == "cho2017":
    OUT = f"{ROOT}/heldout/results_{CHO_TAG}_matrix" + ("_unscaled" if CHO_SCALE == "1" else "") + (f"_ntrain{N_TRAIN}" if N_TRAIN else "") + _CHSUF + _XSUF + ".json"
    META = f"{ROOT}/heldout/_cache_{CHO_TAG}_meta.pkl"
    SUBJECTS = list(range(1, 53))
    def band_cache(b): return f"{ROOT}/heldout/_cache_{CHO_TAG}_{b}.pkl"
else:
    OUT = (f"{ROOT}/heldout/results_physionet_matrix{_CHSUF}{_XSUF}.json" if (MI_CHANNELS or _XSUF) else f"{ROOT}/step3c_fullmatrix_results.json") if not N_TRAIN else f"{ROOT}/heldout/results_physionet_matrix_ntrain{N_TRAIN}.json"
    META = f"{ROOT}/_cache_meta.pkl"
    SUBJECTS, RUNS = list(range(1, 51)), [4, 8, 12]
    def band_cache(b): return f"{ROOT}/_cache_{b}.pkl"

CHO_CH = ["Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1",
          "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7",
          "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2",
          "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4",
          "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2",
          "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2"]       # channel order as in MOABB's Cho2017 loader

def cho2017_subject(s):
    """Return {band: (X[n,64,1000] in µV, y)} for one Cho2017 subject; left=0, right=1, epochs -1..4 s around cue."""
    import mne
    from scipy.io import loadmat
    d = loadmat(f"{DATA}/cho2017/s{s:02d}.mat", squeeze_me=True,
                struct_as_record=False, verify_compressed_data_integrity=False)["eeg"]
    info = mne.create_info(CHO_CH, float(d.srate), "eeg")
    onsets = np.where(np.asarray(d.imagery_event) == 1)[0]
    out, chs = {b: ([], []) for b in BANDS}, None
    for lab, arr in ((0, d.imagery_left), (1, d.imagery_right)):
        x = np.asarray(arr, dtype="float64")[:64]
        if CHO_FIX:                                     # each block minus the mean of its own fixation period (current MOABB loader)
            ev_ = np.asarray(d.imagery_event); on_ = np.flatnonzero(ev_); st_ = on_ - on_[0]
            ed_ = np.append(st_, x.shape[1]); y_ = np.empty_like(x)
            for a_, c_, b_ in zip(ed_[:-1], on_, ed_[1:]):
                y_[:, a_:b_] = x[:, a_:b_] - x[:, a_:c_].mean(axis=1, keepdims=True)
            x = y_
        else:
            x = x - x.mean(axis=1, keepdims=True)       # as in MOABB's earlier loader; trials are pre-concatenated per class
        x = x - x.mean(axis=0, keepdims=True)           # common average reference (Biosemi has no fixed reference)
        raw = mne.io.RawArray(x * 1e-6, info, verbose="ERROR")
        raw.set_montage("standard_1005", on_missing="ignore")
        ev = np.c_[onsets, np.zeros_like(onsets), np.full_like(onsets, lab + 1)]
        for bname, (lo, hi) in BANDS.items():
            r = raw.copy().filter(lo, hi, verbose="ERROR")
            ep = mne.Epochs(r, ev, {"c": lab + 1}, tmin=-1., tmax=4., baseline=(-1., 0.) if CHO_FIX else None, preload=True, verbose="ERROR")
            ep.resample(SFREQ, verbose="ERROR")
            X = ep.get_data()[:, :, :N_TIMES] * 1e6
            out[bname][0].append(X.astype("float32")); out[bname][1].append(np.full(len(X), lab, "int64"))
            chs = ep.info["chs"]
    return {b: (np.concatenate(v[0]), np.concatenate(v[1])) for b, v in out.items()}, chs

# ---------- mode 1: preprocess and cache ----------
def do_prep():
    if os.path.exists(META) and all(os.path.exists(band_cache(b)) for b in BANDS):
        print("   cache exists, skipping preprocessing"); return
    import mne; mne.set_log_level("ERROR")
    from mne.datasets import eegbci
    from mne.io import read_raw_edf, concatenate_raws
    from mne import Epochs, pick_types, events_from_annotations
    print("   preprocessing both bands (once)...")
    store = {b: {} for b in BANDS}; chs_info = None
    if DATASET == "cho2017":
        for s in SUBJECTS:
            try:
                bd, chs = cho2017_subject(s)
            except Exception as e:
                print(f"   subject {s} skipped: {e}"); continue
            if all(bd[b][0].shape[1:] == (64, N_TIMES) for b in BANDS):
                for b in BANDS: store[b][s] = bd[b]
                if chs_info is None: chs_info = chs
            print(f"   subject {s}: {len(bd[next(iter(BANDS))][1])} trials", flush=True)
    for s in (SUBJECTS if DATASET != "cho2017" else []):
        try:
            raw = concatenate_raws([read_raw_edf(f, preload=True, verbose="ERROR")
                                    for f in eegbci.load_data(subjects=[s], runs=RUNS)])
            eegbci.standardize(raw); raw.set_montage("standard_1005", on_missing="ignore")
            events, _ = events_from_annotations(raw, event_id=dict(T1=2, T2=3), verbose="ERROR")
            picks = pick_types(raw.info, eeg=True, meg=False, stim=False, eog=False, exclude="bads")
            for bname, (lo, hi) in BANDS.items():
                r = raw.copy().filter(lo, hi, verbose="ERROR")
                ep = Epochs(r, events, dict(T1=2, T2=3), tmin=-1., tmax=4., picks=picks,
                            baseline=None, preload=True, verbose="ERROR")
                ep.resample(SFREQ, verbose="ERROR")
                X = ep.get_data()[:, :, :N_TIMES] * 1e6
                if X.shape[1] == 64 and X.shape[2] == N_TIMES:
                    store[bname][s] = (X.astype("float32"), (ep.events[:, -1] - 2).astype("int64"))
                    if chs_info is None: chs_info = ep.info["chs"]
        except Exception:
            continue
    clean = sorted(set(store["narrow_8-30"]) & set(store["broad_0.1-75"]))
    for b in BANDS:
        pickle.dump(store[b], open(band_cache(b), "wb"))
    pickle.dump({"chs_info": chs_info, "clean": clean}, open(META, "wb"))
    print(f"   cache written, {len(clean)} subjects clean in both bands")

def do_prep_gazefree():
    """Build the gazefree_1-75 cache for PhysioNet or Cho2017 from the raw files; the existing band caches are not touched."""
    for bname, (lo, hi, a, b) in GAZEFREE.items():
        if os.path.exists(band_cache(bname)): print(f"   {bname} cache exists, skipped"); continue
        import mne; mne.set_log_level("ERROR"); store = {}
        if DATASET == "cho2017":
            global BANDS
            BANDS = {bname: (lo, hi)}                     # cho2017_subject filters every entry of BANDS
            for s in SUBJECTS:
                try: bd, _ = cho2017_subject(s)
                except Exception as e: print(f"   subject {s} skipped: {e}"); continue
                X, y = bd[bname]
                if X.shape[1:] == (64, N_TIMES): store[s] = (X[:, :, a:b].copy(), y)
        else:
            from mne.datasets import eegbci
            from mne.io import read_raw_edf, concatenate_raws
            from mne import Epochs, pick_types, events_from_annotations
            for s in SUBJECTS:
                raw = concatenate_raws([read_raw_edf(f, preload=True, verbose="ERROR") for f in eegbci.load_data(subjects=[s], runs=RUNS)])
                eegbci.standardize(raw); raw.set_montage("standard_1005", on_missing="ignore")
                events, _ = events_from_annotations(raw, event_id=dict(T1=2, T2=3), verbose="ERROR")
                picks = pick_types(raw.info, eeg=True, meg=False, stim=False, eog=False, exclude="bads")
                ep = Epochs(raw.copy().filter(lo, hi, verbose="ERROR"), events, dict(T1=2, T2=3), tmin=-1., tmax=4., picks=picks,
                            baseline=None, preload=True, verbose="ERROR")
                ep.resample(SFREQ, verbose="ERROR"); X = ep.get_data()[:, :, :N_TIMES] * 1e6
                if X.shape[1:] == (64, N_TIMES): store[s] = (X[:, :, a:b].astype("float32"), (ep.events[:, -1] - 2).astype("int64"))
        pickle.dump(store, open(band_cache(bname), "wb")); print(f"   {bname}: {len(store)} subjects, {b - a} samples")

# ---------- mode 2: run one configuration (own process) ----------
def load_results():
    if os.path.exists(OUT):
        try:
            d = json.load(open(OUT)); return d.get("results") or d.get("raw") or {}
        except Exception: pass
    return {}

def do_run(kind, band, seed):
    seed = int(seed); key = f"{kind}|{band}"
    global N_TIMES
    if band in GAZEFREE: N_TIMES = GAZEFREE[band][3] - GAZEFREE[band][2]   # 400 samples (2..4 s after the cue)
    res = load_results()
    if any(r["seed"] == seed for r in res.get(key, [])):
        print(f"   [{kind}/{band} seed{seed}] done, skipping"); return
    import torch, torch.nn as nn
    sys.path.insert(0, f"{ROOT}/heldout"); import mps_sdpa, mps_groupconv  # noqa: F401  (attention dropout on MPS; grouped-conv bug at batch%32==0, see docs/mps_groupconv_bug.md)
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    from braindecode.models import EEGNet, InterpolatedLaBraM
    DEV = "mps" if torch.backends.mps.is_available() and not FORCE_CPU else "cpu"
    if DEV == "cpu": torch.backends.nnpack.set_flags(False)   # NNPACK makes small CPU convs ~200x slower under load

    meta = pickle.load(open(META, "rb")); CHS_INFO, clean = meta["chs_info"], meta["clean"]
    D = pickle.load(open(band_cache(band), "rb"))
    if MI_CHANNELS == "motor21":
        _nm = [c["ch_name"].strip(".").upper() for c in CHS_INFO]; _keep = [_nm.index(n) for n in MOTOR21]
        CHS_INFO = [CHS_INFO[i] for i in _keep]; D = {k: (X[:, _keep], y) for k, (X, y) in D.items()}
        print(f"   channels: {len(_keep)} sensorimotor (MI_CHANNELS=motor21)")
    NCH = len(CHS_INFO)
    if DATASET == "cho2017":
        sc = float(CHO_SCALE) if CHO_SCALE else CHO_SCALE_DEFAULT
        D = {k: (X * np.float32(sc), y) for k, (X, y) in D.items()}
        print(f"   cho2017 amplitude scale x{sc:.4f}")
    rng = np.random.RandomState(seed); perm = rng.permutation(clean)
    test_s, val_s, train_s = list(perm[:10]), list(perm[10:15]), list(perm[15:])
    if N_TRAIN: train_s = train_s[:N_TRAIN]; print(f"   learning-curve mode: {len(train_s)} training subjects")
    def gather(subs): return (np.concatenate([D[s][0] for s in subs], 0),
                              np.concatenate([D[s][1] for s in subs], 0))
    Xtr, ytr = gather(train_s); Xva, yva = gather(val_s)

    @torch.no_grad()
    def predict(m, X, bs=32):
        m.eval(); o = []
        for i in range(0, len(X), bs):
            o.append(m(torch.tensor(X[i:i+bs]).to(DEV)).argmax(1).cpu().numpy())
        return np.concatenate(o)

    def train(m, params, lr, wd, max_ep, patience, bs):
        m.to(DEV); opt = torch.optim.Adam(params, lr=lr, weight_decay=wd); lf = nn.CrossEntropyLoss()
        ld = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=bs, shuffle=True)
        best, bs_state, pc, t0, last = -1, None, 0, time.time(), (0, 0)
        for ep in range(max_ep):
            m.train()
            for xb, yb in ld:
                opt.zero_grad(); lf(m(xb.to(DEV)), yb.to(DEV)).backward(); opt.step()
            va = float((predict(m, Xva) == yva).mean()); ta = float((predict(m, Xtr[:600]) == ytr[:600]).mean())
            last = (ta, va)
            if va > best: best, pc, bs_state = va, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            else: pc += 1
            if pc >= patience: break
        m.load_state_dict(bs_state)
        print(f"      stopped at epoch {ep+1} train={last[0]:.3f} best_val={best:.3f} ({time.time()-t0:.0f}s)")
        return m, last

    def transplant():
        full = InterpolatedLaBraM.from_pretrained("braindecode/labram-pretrained", chs_info=CHS_INFO,
                n_times=3000, n_outputs=2, patch_size=PATCH, strict=False, cache_dir=CACHE)
        mm = InterpolatedLaBraM(chs_info=CHS_INFO, n_times=N_TIMES, n_outputs=2, patch_size=PATCH)
        sf, sd, new = full.state_dict(), mm.state_dict(), {}
        for k, v in sd.items():
            if k in sf and sf[k].shape == v.shape: new[k] = sf[k]
            elif k == "temporal_embedding" and k in sf: new[k] = sf[k][:, :v.shape[1], :].clone()
            else: new[k] = v
        mm.load_state_dict(new, strict=False); return mm

    torch.manual_seed(seed)
    if kind == "EEGNet":
        m = EEGNet(n_chans=NCH, n_outputs=2, n_times=N_TIMES, drop_prob=0.5)
        m, last = train(m, m.parameters(), 1e-3, 1e-4, 60, 10, 32)
    elif kind == "probe":
        m = transplant()
        for n, p in m.named_parameters(): p.requires_grad = n.startswith("final_layer.")
        m, last = train(m, [p for p in m.parameters() if p.requires_grad], 1e-3, 1e-4, 40, 8, 32)
    elif kind in ("cbramodProbe", "cbramodFT"):   # second foundation model (TUEG-only pretraining), same protocol
        from braindecode.models import CBraMod
        m = CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=2, n_chans=NCH,
                                    n_times=N_TIMES, cache_dir=CACHE)
        m.register_forward_pre_hook(lambda mod, inp: (inp[0] * 0.01,))   # CBraMod expects units of 100 uV
        probe = kind == "cbramodProbe"
        for n, p in m.named_parameters(): p.requires_grad = (not probe) or n.startswith("final_layer.")
        params = [p for p in m.parameters() if p.requires_grad]
        m, last = (train(m, params, 1e-3, 1e-4, 40, 8, 32) if probe else train(m, params, 1e-4, 1e-4, 30, 8, 16))
    elif kind == "randFT":   # same LaBraM architecture, random initialisation. From-scratch recipe (EEGNet's: lr 1e-3, 60 epochs, patience 10):
        # the fine-tuning recipe (lr 1e-4, 30 epochs) leaves a randomly initialised transformer at chance (seed 0: train acc 0.500), which
        # would understate scratch training rather than measure it. Pretrained rows keep their own recipe; both get a validation-selected stop.
        m = InterpolatedLaBraM(chs_info=CHS_INFO, n_times=N_TIMES, n_outputs=2, patch_size=PATCH)
        m, last = train(m, m.parameters(), 1e-3, 1e-4, 60, 10, 32)
    elif kind == "cbramodRand":   # same CBraMod architecture, random initialisation, same from-scratch recipe
        from braindecode.models import CBraMod
        m = CBraMod(n_outputs=2, n_chans=NCH, n_times=N_TIMES)
        m.register_forward_pre_hook(lambda mod, inp: (inp[0] * 0.01,))
        m, last = train(m, m.parameters(), 1e-3, 1e-4, 60, 10, 32)
    elif kind == "nativeFT":   # LaBraM on its own channel position embeddings (no interpolation onto 128
        # positions) and in its own input units (100 uV), same fine-tuning recipe as fullFT
        from braindecode.models import Labram
        names = [c["ch_name"].strip(".").upper() for c in CHS_INFO]
        full = Labram.from_pretrained("braindecode/labram-pretrained", n_chans=NCH, chs_info=CHS_INFO, n_times=3000, n_outputs=2,
                                      patch_size=PATCH, strict=False, cache_dir=CACHE)
        base = Labram(n_chans=NCH, chs_info=CHS_INFO, n_times=N_TIMES, n_outputs=2, patch_size=PATCH)
        sf, sd = full.state_dict(), base.state_dict()
        base.load_state_dict({k: (sf[k] if k in sf and sf[k].shape == v.shape else
                                  sf[k][:, :v.shape[1], :].clone() if k == "temporal_embedding" else v) for k, v in sd.items()})
        class _Native(nn.Module):
            def __init__(self, b): super().__init__(); self.b = b
            def forward(self, x): return self.b(x * 0.01, ch_names=names)
        m = _Native(base)
        m, last = train(m, m.parameters(), 1e-4, 1e-4, 30, 8, 16)
    elif kind == "origFT":   # LaBraM's own fine-tuning recipe, on its own channel embeddings and
        # input units. From github.com/935963004/LaBraM (README TUAB command and run_class_finetuning.py defaults): AdamW
        # (0.9, 0.999), weight decay 0.05 (none on biases, 1-d weights, position/temporal embeddings and the CLS token), batch 64,
        # peak lr 5e-4 with no batch scaling, 5 linear warm-up epochs then a per-step cosine to 1e-6, 50 epochs, layer-wise lr decay
        # 0.65 (embeddings 0.65^13, block i 0.65^(12-i), norm and head 1), drop path 0.1, mean pooling, best epoch by validation
        # accuracy, no gradient clipping. Binary tasks in that code use one logit with BCE and no label smoothing; two-class
        # cross-entropy without smoothing is the same objective.
        from braindecode.models import Labram
        names = [c["ch_name"].strip(".").upper() for c in CHS_INFO]
        full = Labram.from_pretrained("braindecode/labram-pretrained", n_chans=NCH, chs_info=CHS_INFO, n_times=3000, n_outputs=2,
                                      patch_size=PATCH, strict=False, cache_dir=CACHE)
        base = Labram(n_chans=NCH, chs_info=CHS_INFO, n_times=N_TIMES, n_outputs=2, patch_size=PATCH, drop_path_prob=0.1,
                      use_mean_pooling=True)
        sf, sd = full.state_dict(), base.state_dict()
        base.load_state_dict({k: (v if k.startswith("final_layer") else sf[k] if k in sf and sf[k].shape == v.shape else
                                  sf[k][:, :v.shape[1], :].clone() if k == "temporal_embedding" else v) for k, v in sd.items()})
        class _Native(nn.Module):
            def __init__(self, b): super().__init__(); self.b = b
            def forward(self, x): return self.b(x * 0.01, ch_names=names)
        m = _Native(base).to(DEV)
        EP, WU, PEAK, MINLR, LD, NL = int(os.environ.get("ORIG_EPOCHS", 50)), 5, 5e-4, 1e-6, 0.65, 12
        def layer_id(n):
            if n in ("cls_token", "position_embedding") or n.startswith("patch_embed"): return 0
            if n.startswith("blocks."): return int(n.split(".")[1]) + 1
            return NL + 1
        groups = {}
        for n, p in base.named_parameters():
            nd = p.ndim <= 1 or n.endswith(".bias") or n in ("position_embedding", "cls_token", "temporal_embedding")
            g = groups.setdefault((layer_id(n), nd), {"params": [], "weight_decay": 0. if nd else 0.05, "lr_scale": LD ** (NL + 1 - layer_id(n))})
            g["params"].append(p)
        opt = torch.optim.AdamW(list(groups.values()), lr=PEAK, betas=(0.9, 0.999), eps=1e-8)
        ld = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=64, shuffle=True, drop_last=True)
        spe = len(ld); wu = WU * spe; tot = EP * spe
        sched = np.concatenate([np.linspace(0, PEAK, wu, endpoint=False),
                                MINLR + 0.5 * (PEAK - MINLR) * (1 + np.cos(np.pi * np.arange(tot - wu) / (tot - wu)))])
        assert len(sched) == tot and abs(sched[wu] - PEAK) < 1e-12 and sched[0] == 0 and np.all(np.diff(sched[wu:]) <= 0)
        assert torch.equal(base.state_dict()["blocks.0.attn.qkv.weight"].cpu(), sf["blocks.0.attn.qkv.weight"].cpu())   # weights transplanted
        assert sorted({round(g["lr_scale"], 6) for g in opt.param_groups})[-1] == 1.0 and len({g["lr_scale"] for g in opt.param_groups}) == NL + 2
        lf = nn.CrossEntropyLoss(); best, bs_state, it, t0 = -1, None, 0, time.time()
        for ep in range(EP):
            m.train()
            for xb, yb in ld:
                for g in opt.param_groups: g["lr"] = sched[it] * g["lr_scale"]
                opt.zero_grad(); lf(m(xb.to(DEV)), yb.to(DEV)).backward(); opt.step(); it += 1
            va = float((predict(m, Xva) == yva).mean()); ta = float((predict(m, Xtr[:600]) == ytr[:600]).mean())
            if va > best: best, bs_state, last = va, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, (ta, va)
        m.load_state_dict(bs_state); last = (ta, last[1])
        print(f"      {EP} epochs, best_val={best:.3f}, train(last)={ta:.3f} ({time.time()-t0:.0f}s)")
    else:  # fullFT
        m = transplant()
        for p in m.parameters(): p.requires_grad = True
        m, last = train(m, m.parameters(), float(FT_LR) if FT_LR else 1e-4, 1e-4, 30, 8, 16)

    rows = []
    for s in test_s:
        Xs, ys = D[s]; pred = predict(m, Xs)
        rows.append({"subject": int(s), "acc": float(accuracy_score(ys, pred)),
                     "kappa": float(cohen_kappa_score(ys, pred))})
    macc = float(np.mean([r["acc"] for r in rows])); mkap = float(np.mean([r["kappa"] for r in rows]))

    res = load_results()                       # re-read to avoid overwriting concurrent writes
    res.setdefault(key, []).append({"seed": seed, "mean_acc": macc, "mean_kappa": mkap,
                                    "train_acc_last": last[0], "per_subject": rows})
    json.dump({"results": res}, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"   [{kind}/{band} seed{seed}] => acc={macc*100:.1f}% kappa={mkap:+.3f} train={last[0]:.3f} saved")

# ---------- mode 3: summary ----------
def do_summary():
    res = load_results()
    CONFIGS = [("EEGNet", "narrow_8-30"), ("EEGNet", "broad_0.1-75"),
               ("probe", "narrow_8-30"), ("probe", "broad_0.1-75"),
               ("fullFT", "narrow_8-30"), ("fullFT", "broad_0.1-75"),
               ("cbramodProbe", "broad_0.1-75"), ("cbramodFT", "broad_0.1-75"),
               ("randFT", "broad_0.1-75"), ("cbramodRand", "broad_0.1-75")]
    lab = {"EEGNet": "EEGNet from scratch", "probe": "LaBraM probe", "fullFT": "LaBraM full FT",
           "cbramodProbe": "CBraMod probe", "cbramodFT": "CBraMod full FT",
           "randFT": "LaBraM random init", "cbramodRand": "CBraMod random init"}
    bl = {"narrow_8-30": "8-30Hz", "broad_0.1-75": "0.1-75Hz"}
    print("\n" + "=" * 80)
    print(f"{'Model':<14}{'Band':<12}{'Accuracy (over seeds)':<22}{'Kappa':<18}{'last train':<10}")
    print("-" * 80)
    final = {}
    for kind, band in CONFIGS:
        rows = res.get(f"{kind}|{band}", [])
        if not rows:
            print(f"{lab[kind]:<12}{bl[band]:<10}  (none)"); continue
        a = np.array([r["mean_acc"] for r in rows]); k = np.array([r["mean_kappa"] for r in rows])
        tr = np.array([r["train_acc_last"] for r in rows])
        final[f"{kind}|{band}"] = {"acc_mean": float(a.mean()), "acc_std": float(a.std()),
                                   "kappa_mean": float(k.mean()), "kappa_std": float(k.std()),
                                   "train_acc_mean": float(tr.mean()), "n_seeds": len(a)}
        print(f"{lab[kind]:<12}{bl[band]:<10}{a.mean()*100:5.1f}% ± {a.std()*100:4.1f}% (n={len(a)})   "
              f"{k.mean():+.3f} ± {k.std():.3f}   {tr.mean():.3f}")
    print(f"\n{'chance':<12}{'':<10} 50.0%")
    json.dump({"final_mean_std_over_seeds": final, "results": res},
              open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT}\nSUMMARY_DONE")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prep": do_prep()
    elif mode == "run": do_run(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "summary": do_summary()
    elif mode == "prep_gazefree": do_prep_gazefree()
