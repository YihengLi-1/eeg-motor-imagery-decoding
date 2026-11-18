"""Frozen-probe read-out of the continued-pretraining experiment.

Section 6 reads accuracy only after full fine-tuning, which may wash out what continued pretraining changed. Here the
encoder is frozen right after continued pretraining and read with the same linear probe as heldout/frozen_probe.py: its
output tokens averaged over time, kept per channel, standardised on the training subjects, L2 logistic regression with the
strength chosen on the validation subjects. Same splits, gain, head warm-up (HEAD_POOL=train) and continued pretraining as
heldout/peek_pretrain.py; the continued pretraining is rerun (its weights were not saved), with torch seeded by the split.

    HEAD_POOL=train CHO_FIX=1 python heldout/peek_probe.py <seed> <none|control|peek>   # -> heldout/results_peek_probe.json
"""
import os, sys, json, time
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peek_pretrain as P                                     # noqa: E402  (load, model, continue_pretraining, recon_ratio)

assert P.HEAD_POOL == "train" and P._TAG == "cho2017fix", "run with HEAD_POOL=train CHO_FIX=1 (the design in the paper)"
OUT = f"{P.ROOT}/heldout/results_peek_probe.json"
CS = np.logspace(-6, 1, 8)


@torch.no_grad()
def features(m, X):
    got = {}; h = m.final_layer.register_forward_pre_hook(lambda mod, inp: got.__setitem__("f", inp[0]))
    m.eval(); out = []
    for i in range(0, len(X), 32):
        m(torch.tensor(X[i:i + 32]).to(P.DEV)); out.append(got["f"].mean(2).flatten(1).float().cpu().numpy())   # (B, C*200)
    h.remove(); return np.concatenate(out)


if __name__ == "__main__":
    seed, cond = int(sys.argv[1]), sys.argv[2]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if any(r["seed"] == seed for r in res.get(cond, [])): print("done already"); sys.exit()
    D, te, va, pool, tr = P.load(seed); t0 = time.time(); m = P.model()
    warm = f"{P.ROOT}/heldout/_peek_warm_fix_headtrain_seed{seed}.pt"
    assert os.path.exists(warm), f"missing {warm} (made by peek_pretrain.py)"
    m.load_state_dict(torch.load(warm, map_location=P.DEV)); torch.manual_seed(seed); pt = None
    if cond != "none":                                         # same windows as peek_pretrain.py with frac 1.0
        src = te if cond == "peek" else pool; rng = np.random.RandomState(seed)
        X = np.concatenate([D[s][0][rng.permutation(len(D[s][0]))[:len(D[s][0])]] for s in src])
        pt = P.continue_pretraining(m, X, seed)
    rs = np.random.RandomState(99)
    rec = P.recon_ratio(m, np.concatenate([D[s][0][rs.permutation(len(D[s][0]))[:40]] for s in te]))
    subs = tr + va + te
    F = {s: features(m, D[s][0]) for s in subs}
    Ztr = np.concatenate([F[s] for s in tr]); ytr = np.concatenate([D[s][1] for s in tr])
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6; Z = {s: (F[s] - mu) / sd for s in subs}; Ztr = (Ztr - mu) / sd
    Zva = np.concatenate([Z[s] for s in va]); yva = np.concatenate([D[s][1] for s in va])
    fits = {C: LogisticRegression(C=C, max_iter=3000).fit(Ztr, ytr) for C in CS}
    best = max(CS, key=lambda C: fits[C].score(Zva, yva)); clf = fits[best]
    acc = float(np.mean([clf.score(Z[s], D[s][1]) for s in te]))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.setdefault(cond, []).append({"seed": seed, "test_acc": acc, "val_acc": float(clf.score(Zva, yva)),
                                     "train_acc": float(clf.score(Ztr, ytr)), "C": float(best), "pt_mse": pt,
                                     "test_recon_after_pt": rec, "minutes": round((time.time() - t0) / 60, 1)})
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"   [peek probe {cond} seed{seed}] probe test acc {acc * 100:.1f}%  recon {rec:.3f}  C={best:g}  "
          f"({(time.time() - t0) / 60:.0f} min)", flush=True)
