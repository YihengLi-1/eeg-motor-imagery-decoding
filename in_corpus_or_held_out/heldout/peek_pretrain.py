"""Does seeing the TEST subjects' unlabeled EEG during self-supervised pretraining inflate cross-subject accuracy?

Causal version of the pretraining-overlap question. Cho2017 (52 subjects, outside CBraMod's TUEG corpus) is split per
seed into test 10 / val 5 / control pool 10 / train 27 subjects. From the released CBraMod checkpoint:
  none    : fine-tune directly
  control : continue masked-patch pretraining on the control pool's unlabeled EEG, then fine-tune
  peek    : the same continued pretraining, but on the TEST subjects' unlabeled EEG, then fine-tune
Same windows, steps and fine-tuning in every condition; peek - control = the effect of having seen the test subjects.
Labels of test subjects are never used before evaluation. The same number read as a deployment method is
"label-free calibration on a new user's EEG".
Usage: python peek_pretrain.py <seed> <none|control|peek> [frac]    (frac: share of each test subject's windows seen)
"""
import os, sys, json, pickle, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mps_sdpa  # noqa: F401,E402

ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(os.environ.get("EEGFM_DATA", os.path.expanduser("~/mne_data")), "labram_pretrained")
_TAG = "cho2017fix" if os.environ.get("CHO_FIX") == "1" else "cho2017"   # CHO_FIX=1: corrected Cho2017 preprocessing (see step3d_matrix.py)
# HEAD_POOL=train: warm the reconstruction head on 10 TRAINING subjects (not the control pool), so the head has seen neither
# condition's continued-pretraining data; removes the head-start the pool warm-up gave the control arm.
HEAD_POOL = os.environ.get("HEAD_POOL", "pool")
OUT = f"{ROOT}/heldout/results_peek_pretrain" + ("_fix" if _TAG == "cho2017fix" else "") + ("_headtrain" if HEAD_POOL == "train" else "") + ".json"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PT_EPOCHS, MASK_RATIO = int(os.environ.get("PT_EPOCHS", 10)), 0.5
PT_LR = float(os.environ.get("PT_LR", 5e-5))          # dose of continued pretraining (default = main experiment)


def load(seed):
    meta = pickle.load(open(f"{ROOT}/heldout/_cache_{_TAG}_meta.pkl", "rb"))
    D = pickle.load(open(f"{ROOT}/heldout/_cache_{_TAG}_broad_0.1-75.pkl", "rb"))
    perm = np.random.RandomState(seed).permutation(meta["clean"])
    te, va, pool, tr = list(perm[:10]), list(perm[10:15]), list(perm[15:25]), list(perm[25:])
    # one global gain, from TRAIN subjects only, putting the median window std at 0.5 (CBraMod's pretraining range,
    # 100 uV units), then clip artefacts at +-10 (CBraMod's pretraining dropped segments above 100 uV)
    gain = 0.5 / np.median(np.concatenate([D[s][0].std(axis=(1, 2)) for s in tr]))
    D = {k: (np.clip(X * np.float32(gain), -10, 10), y) for k, (X, y) in D.items()}
    return D, te, va, pool, tr


def model():
    from braindecode.models import CBraMod
    return CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=2, n_chans=64, n_times=1000,
                                   cache_dir=CACHE).to(DEV)


def continue_pretraining(m, X, seed, head_only=False, epochs=PT_EPOCHS):
    """Masked-patch reconstruction (CBraMod's own objective) on unlabeled windows X: (N, 64, 1000).
    head_only trains just the reconstruction head (proj_out) with the encoder frozen."""
    g = torch.Generator().manual_seed(seed)
    params = [p for n, p in m.named_parameters()
              if (n.startswith("proj_out") if head_only else not n.startswith("final_layer"))]
    opt = torch.optim.AdamW(params, lr=1e-3 if head_only else PT_LR, weight_decay=0.05)
    m.train(); losses = []
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 32):
            xb = torch.tensor(X[order[i:i + 32].numpy()]).to(DEV)
            B, C, T = xb.shape; P = T // 200
            mask = (torch.rand(B, C, P, generator=g) < MASK_RATIO).to(DEV).long()
            rec = m(xb, mask=mask, return_features=True)["features"]            # (B, C, P, 200)
            target = xb.reshape(B, C, P, 200)
            loss = ((rec - target) ** 2)[mask == 1].mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
    return losses[0], float(np.mean(losses[-20:]))


@torch.no_grad()
def recon_ratio(m, X, seed=123):
    """Masked-reconstruction MSE / predict-zero MSE on X with a fixed mask: the manipulation check (did continued
    pretraining actually adapt the encoder to these subjects?)."""
    g = torch.Generator().manual_seed(seed); m.eval(); num = den = 0.0
    for i in range(0, len(X), 32):
        xb = torch.tensor(X[i:i + 32]).to(DEV); B, C, T = xb.shape; P = T // 200
        mask = (torch.rand(B, C, P, generator=g) < MASK_RATIO).to(DEV).long()
        rec = m(xb, mask=mask, return_features=True)["features"]; t = xb.reshape(B, C, P, 200)
        num += float(((rec - t) ** 2)[mask == 1].sum()); den += float((t[mask == 1] ** 2).sum())
    return num / den


def finetune_eval(m, D, tr, va, te, seed):
    from sklearn.metrics import accuracy_score
    torch.manual_seed(seed)
    gat = lambda ss: (np.concatenate([D[s][0] for s in ss]), np.concatenate([D[s][1] for s in ss]))
    (Xtr, ytr), (Xva, yva) = gat(tr), gat(va)
    @torch.no_grad()
    def pred(X):
        m.eval(); return np.concatenate([m(torch.tensor(X[i:i + 32]).to(DEV)).argmax(1).cpu().numpy() for i in range(0, len(X), 32)])
    opt = torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-4); lf = nn.CrossEntropyLoss()
    best, state, pc = -1, None, 0
    for ep in range(30):
        m.train(); order = np.random.RandomState(seed + ep).permutation(len(Xtr))
        for i in range(0, len(Xtr), 16):
            j = order[i:i + 16]
            opt.zero_grad(); lf(m(torch.tensor(Xtr[j]).to(DEV)), torch.tensor(ytr[j]).to(DEV)).backward(); opt.step()
        va_acc = float((pred(Xva) == yva).mean())
        if va_acc > best: best, pc, state = va_acc, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else: pc += 1
        if pc >= 8: break
    m.load_state_dict(state)
    return float(np.mean([accuracy_score(D[s][1], pred(D[s][0])) for s in te])), best, ep + 1


if __name__ == "__main__":
    seed, cond = int(sys.argv[1]), sys.argv[2]; frac = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    key = f"{cond}|frac{frac}" + ("" if (PT_EPOCHS, PT_LR) == (10, 5e-5) else f"|ep{PT_EPOCHS}_lr{PT_LR:g}"); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if any(r["seed"] == seed for r in res.get(key, [])): print("done already"); sys.exit()
    D, te, va, pool, tr = load(seed); t0 = time.time(); m = model(); pt = None
    # The released braindecode checkpoint has an untrained reconstruction head (masked MSE = predict-zero MSE), and
    # proj_out also feeds final_layer. Warm it up once per seed on the control pool, encoder frozen, and start every
    # condition (none / control / peek) from that same state.
    warm = f"{ROOT}/heldout/_peek_warm" + ("_fix" if _TAG == "cho2017fix" else "") + ("_headtrain" if HEAD_POOL == "train" else "") + f"_seed{seed}.pt"
    if not os.path.exists(warm):
        Xpool = np.concatenate([D[s][0] for s in (tr[:10] if HEAD_POOL == "train" else pool)])
        h = continue_pretraining(m, Xpool, seed, head_only=True, epochs=3)
        torch.save(m.state_dict(), warm); print(f"   head warm-up on pool: masked MSE {h[0]:.3f} -> {h[1]:.3f}", flush=True)
    m.load_state_dict(torch.load(warm, map_location=DEV))
    rs0 = np.random.RandomState(99)
    chk0 = recon_ratio(m, np.concatenate([D[s][0][rs0.permutation(len(D[s][0]))[:40]] for s in te]))
    print(f"   test-subject masked recon (MSE / zero-MSE) before continued pretraining: {chk0:.3f}", flush=True)
    if cond != "none":
        src = te if cond == "peek" else pool
        rng = np.random.RandomState(seed)
        X = np.concatenate([D[s][0][rng.permutation(len(D[s][0]))[:int(round(frac * len(D[s][0])))]] for s in src])
        pt = continue_pretraining(m, X, seed)
        print(f"   continued pretraining on {len(X)} unlabeled windows: masked MSE {pt[0]:.3f} -> {pt[1]:.3f}", flush=True)
    rs = np.random.RandomState(99)
    Xchk = np.concatenate([D[s][0][rs.permutation(len(D[s][0]))[:40]] for s in te])      # 400 test-subject windows
    chk = {"test_recon_after_pt": recon_ratio(m, Xchk)}
    acc, va_best, ep = finetune_eval(m, D, tr, va, te, seed)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.setdefault(key, []).append({"seed": seed, "test_acc": acc, "val_acc": va_best, "ft_epochs": ep, "pt_mse": pt, **chk,
                                    "minutes": round((time.time() - t0) / 60, 1)})
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"   test-subject recon after: {chk['test_recon_after_pt']:.3f}", flush=True)
    print(f"   [{key} seed{seed}] test acc {acc * 100:.1f}%  (val {va_best * 100:.1f}%, {ep} ft epochs, {(time.time() - t0) / 60:.0f} min)", flush=True)
