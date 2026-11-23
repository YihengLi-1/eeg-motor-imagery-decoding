"""Recompute the paper's two main tables from the result files, in one command:

    python scripts/recompute_tables.py          # add --tex to also write numbers.tex

Table 2 (motor imagery, 0.1-75 Hz): mean +- SD over splits for EEGNet, LaBraM, CBraMod on PhysioNet and Cho2017, each
model's drop, and the differences in drops with a 95% corrected resampled t interval over splits (Nadeau & Bengio 2003;
each split: both models scored on the same test subjects). Table 3 (continued pretraining on Cho2017): none / control / peek, paired peek - control.
Only splits that every model finished on both datasets are used, so a partly finished run cannot skew the table.
"""
import json, os
import numpy as np
from scipy import stats

R = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (EEGFM_ROOT overrides)
FILES = {"PhysioNet": f"{R}/step3c_fullmatrix_results.json", "Cho2017": f"{R}/heldout/results_cho2017fix_matrix.json"}
MODELS = {"EEGNet (from scratch)": "EEGNet|broad_0.1-75", "LaBraM": "fullFT|broad_0.1-75", "CBraMod (control)": "cbramodFT|broad_0.1-75"}
SESOI = 3.0   # smallest overlap effect of interest, in accuracy points (stated in the paper before the extra splits)


def load(path):
    d = json.load(open(path))
    return d.get("results", d)


def acc_by_seed(res, key):
    return {r["seed"]: 100 * r["mean_acc"] for r in res.get(key, [])}


def t_ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def nb_ci(x, ratio):
    """Corrected resampled t interval (Nadeau & Bengio 2003): random splits share subjects, so the variance factor 1/J
    of a mean over J splits becomes 1/J + n_test/n_train. This is the interval the paper reports; t_ci is the uncorrected one."""
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * x.var(ddof=1))
    return m, m - h, m + h


RATIO = {"PhysioNet": 10 / 35, "Cho2017": 10 / 37}   # test / training subjects per split
RATIO_DID = max(RATIO.values())                      # the more conservative of the two for differences across datasets
RATIO_PEEK = 10 / 27                                 # Section 6: 10 test, 27 training subjects


res = {ds: load(p) for ds, p in FILES.items()}
A = {(ds, m): acc_by_seed(res[ds], k) for ds in FILES for m, k in MODELS.items()}
seeds = sorted(set.intersection(*[set(v) for v in A.values()]))
assert len(seeds) >= 2, f"need at least two finished splits, have {seeds}"
print(f"Table 2 (motor imagery): {len(seeds)} splits (seeds {seeds})")
print(f"{'Model':24s} {'PhysioNet':>13s} {'Cho2017':>13s} {'Drop':>6s}")
drop = {}
for m in MODELS:
    p = np.array([A["PhysioNet", m][s] for s in seeds]); c = np.array([A["Cho2017", m][s] for s in seeds])
    drop[m] = p - c
    print(f"{m:24s} {p.mean():6.1f} ± {p.std(ddof=1):4.1f} {c.mean():6.1f} ± {c.std(ddof=1):4.1f} {drop[m].mean():6.1f}")
cr = acc_by_seed(res["Cho2017"], "cbramodRand|broad_0.1-75")
if cr:
    v = np.array(list(cr.values())); print(f"{'CBraMod, random init.':24s} {'--':>13s} {v.mean():6.1f} ± {v.std(ddof=1):4.1f}   (seeds {sorted(cr)})")
print()
L, C, E = "LaBraM", "CBraMod (control)", "EEGNet (from scratch)"
for a, b in [(L, C), (L, E)]:
    m, lo, hi = nb_ci(drop[a] - drop[b], RATIO_DID); _, ulo, uhi = t_ci(drop[a] - drop[b])
    within = "inside" if (lo > -SESOI and hi < SESOI) else "NOT inside"
    print(f"difference in drops, {a} - {b.split(' (')[0]}: {m:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}, corrected; "
          f"uncorrected {ulo:+.1f} to {uhi:+.1f}); corrected interval {within} +-{SESOI:g}")
for ds in FILES:
    m, lo, hi = nb_ci([A[ds, L][s] - A[ds, E][s] for s in seeds], RATIO[ds])
    print(f"LaBraM - EEGNet on {ds}: {m:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}, corrected)")

print("\nTable 3: continued pretraining on Cho2017 (reconstruction head fitted on training subjects)")
pk = load(f"{R}/heldout/results_peek_pretrain_fix_headtrain.json")
arms = {c: {r["seed"]: (100 * r["test_acc"], r["test_recon_after_pt"]) for r in pk[f"{c}|frac1.0"]} for c in ("none", "control", "peek")}
ps = sorted(set.intersection(*[set(v) for v in arms.values()]))
for c in arms:
    a = np.array([arms[c][s][0] for s in ps]); r = np.array([arms[c][s][1] for s in ps])
    print(f"{c:8s} {a.mean():5.1f} ± {a.std(ddof=1):3.1f}   reconstruction {r.mean():.2f} ± {r.std(ddof=1):.2f}")
d = np.array([arms["peek"][s][0] - arms["control"][s][0] for s in ps]); m, lo, hi = nb_ci(d, RATIO_PEEK); _, ulo, uhi = t_ci(d)
print(f"peek - control ({len(ps)} seeds): {m:+.1f} ± {d.std(ddof=1):.1f} points (95% CI {lo:+.1f} to {hi:+.1f}, corrected; "
      f"uncorrected {ulo:+.1f} to {uhi:+.1f}); positive in {(d > 0).sum()} of {len(d)}")
pk1 = load(f"{R}/heldout/results_peek_pretrain_fix.json")   # first run, head fitted on the control pool (appendix)
a1 = {c: {r["seed"]: 100 * r["test_acc"] for r in pk1[f"{c}|frac1.0"]} for c in ("control", "peek")}
d1 = np.array([a1["peek"][s] - a1["control"][s] for s in sorted(set(a1["peek"]) & set(a1["control"]))])
m1, lo1, hi1 = nb_ci(d1, RATIO_PEEK); _, ulo1, uhi1 = t_ci(d1)
print(f"first run (head on control pool), peek - control ({len(d1)} seeds): {m1:+.1f} ± {d1.std(ddof=1):.1f} "
      f"(95% CI {lo1:+.1f} to {hi1:+.1f}, corrected; uncorrected {ulo1:+.1f} to {uhi1:+.1f})")

# ---- write the numbers the paper uses (numbers.tex), so every number in Tables 1-2 and the text that
# ---- quotes them comes from this script. Run with --tex.
import sys
if "--tex" in sys.argv:
    f1 = lambda x: f"{x:.1f}"; sg = lambda x: f"${x:+.1f}$" if round(x, 1) != 0 else "$0.0$"   # no "-0.0"
    W = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    out = {"NSplits": W.get(len(seeds), str(len(seeds))), "NSplitsNum": str(len(seeds))}
    for tag, m in [("EEGNet", E), ("LaBraM", L), ("CBraMod", C)]:
        p = np.array([A["PhysioNet", m][s] for s in seeds]); c = np.array([A["Cho2017", m][s] for s in seeds])
        out[f"Tab{tag}P"] = f"{f1(p.mean())} $\\pm$ {f1(p.std(ddof=1))}"; out[f"Tab{tag}C"] = f"{f1(c.mean())} $\\pm$ {f1(c.std(ddof=1))}"
        out[f"Tab{tag}Pm"] = f1(p.mean()); out[f"Tab{tag}Cm"] = f1(c.mean()); out[f"Tab{tag}D"] = f1((p - c).mean())
    if cr:
        v = np.array(list(cr.values())); out["TabRandC"] = f"{f1(v.mean())} $\\pm$ {f1(v.std(ddof=1))}"; out["TabRandCm"] = f1(v.mean())
    for tag, (a, b) in {"LC": (L, C), "LE": (L, E)}.items():
        m, lo, hi = nb_ci(drop[a] - drop[b], RATIO_DID); _, ulo, uhi = t_ci(drop[a] - drop[b])
        out[f"Did{tag}"] = sg(m); out[f"Did{tag}ci"] = f"{sg(lo)} to {sg(hi)}"; out[f"Did{tag}bound"] = f"{max(abs(lo), abs(hi)):.0f}"
        out[f"Did{tag}ciU"] = f"{sg(ulo)} to {sg(uhi)}"
        out[f"Did{tag}hi"] = f1(hi)   # upper end: an overlap effect inflates LaBraM on PhysioNet, i.e. makes its drop larger
        out[f"Did{tag}within"] = "within" if (lo > -SESOI and hi < SESOI) else "not within"
        out[f"Did{tag}withinU"] = "within" if (ulo > -SESOI and uhi < SESOI) else "not within"
    for tag, ds in [("P", "PhysioNet"), ("C", "Cho2017")]:
        m, lo, hi = nb_ci([A[ds, L][s] - A[ds, E][s] for s in seeds], RATIO[ds]); out[f"LmE{tag}"] = sg(m); out[f"LmE{tag}ci"] = f"{sg(lo)} to {sg(hi)}"
    for c in arms:
        a = np.array([arms[c][s][0] for s in ps]); r = np.array([arms[c][s][1] for s in ps]); t = c.capitalize()
        out[f"Peek{t}"] = f"{f1(a.mean())} $\\pm$ {f1(a.std(ddof=1))}"; out[f"Peek{t}Rec"] = f"{r.mean():.2f} $\\pm$ {r.std(ddof=1):.2f}"
    m, lo, hi = nb_ci(d, RATIO_PEEK); _, ulo, uhi = t_ci(d)
    out.update({"PeekCIU": f"{sg(ulo)} to {sg(uhi)}", "PeekHi": f1(hi),
                "PeekFirst": sg(m1), "PeekFirstSD": f1(d1.std(ddof=1)), "PeekFirstCI": f"{sg(lo1)} to {sg(hi1)}", "PeekFirstCIU": f"{sg(ulo1)} to {sg(uhi1)}"})
    out.update({"PeekDiff": sg(m), "PeekDiffSD": f1(d.std(ddof=1)), "PeekCI": f"{sg(lo)} to {sg(hi)}", "PeekPos": f"{(d > 0).sum()} of {len(d)}",
                "PeekNSeeds": W.get(len(ps), str(len(ps))),
                "PeekRecDiff": f"${np.mean([arms['peek'][s][1] - arms['control'][s][1] for s in ps]):+.2f}$"})
    dn = np.array([arms["peek"][s][0] - arms["none"][s][0] for s in ps]); mn, lon, hin = nb_ci(dn, RATIO_PEEK)
    out.update({"PeekNoneDiff": sg(mn), "PeekNoneCI": f"{sg(lon)} to {sg(hin)}", "PeekNoneHi": f1(hin)})
    print(f"peek - none ({len(dn)} seeds): {mn:+.2f} (95% CI {lon:+.1f} to {hin:+.1f}, corrected)")
    # Table 4: all 64 channels vs the 21 sensorimotor channels, splits 0-3 for both (the motor21 runs use seeds 0-3)
    M21 = {"PhysioNet": f"{R}/heldout/results_physionet_matrix_motor21.json", "Cho2017": f"{R}/heldout/results_cho2017fix_matrix_motor21.json"}
    for ds, path21 in M21.items():
        r21 = load(path21) if os.path.exists(path21) else {}
        for tag, (m, key) in {"EEGNet": (E, MODELS[E]), "LaBraM": (L, MODELS[L]), "CBraMod": (C, MODELS[C])}.items():
            a64 = A[ds, m]; a21 = acc_by_seed(r21, key); dt = "P" if ds == "PhysioNet" else "C"
            if all(s in a21 for s in range(4)) and all(s in a64 for s in range(4)):
                x64 = np.array([a64[s] for s in range(4)]); x21 = np.array([a21[s] for s in range(4)])
                out[f"Mt{tag}{dt}All"] = f"{f1(x64.mean())} $\\pm$ {f1(x64.std(ddof=1))}"; out[f"Mt{tag}{dt}Mot"] = f"{f1(x21.mean())} $\\pm$ {f1(x21.std(ddof=1))}"
                print(f"Table 4 (21 channels) {ds} {tag}: 64 ch {x64.mean():.1f}, 21 ch {x21.mean():.1f} (change {x21.mean() - x64.mean():+.1f})")
            else:
                out[f"Mt{tag}{dt}All"] = "\\pending{--}"; out[f"Mt{tag}{dt}Mot"] = "\\pending{--}"
    # 8-30 Hz input (Section 4 text): splits 0-3, the same splits for both models
    for ds, dt in [("PhysioNet", "P"), ("Cho2017", "C")]:
        for tag, key in [("EEGNet", "EEGNet|narrow_8-30"), ("LaBraM", "fullFT|narrow_8-30")]:
            an = acc_by_seed(res[ds], key)
            if all(s in an for s in range(4)):
                out[f"Narrow{tag}{dt}"] = f1(np.mean([an[s] for s in range(4)]))
                out[f"BroadFour{tag}{dt}"] = f1(np.mean([A[ds, {"EEGNet": E, "LaBraM": L}[tag]][s] for s in range(4)]))   # same splits, 0.1-75 Hz
                print(f"8-30 Hz {ds} {tag}: {out[f'Narrow{tag}{dt}']} (seeds 0-3: {', '.join(f'{an[s]:.1f}' for s in range(4))})")
            else:
                out[f"Narrow{tag}{dt}"] = "\\pending{--}"
    # Appendix D, frozen-encoder probe (heldout/frozen_probe.py, seeds 0-9) and the first probe runs (final layer by Adam, seeds 0-3)
    fpath = f"{R}/heldout/results_frozen_probe.json"
    if os.path.exists(fpath):
        fp = json.load(open(fpath)); acc = lambda k: np.array([100 * r["mean_acc"] for r in sorted(fp[k], key=lambda r: r["seed"])])
        for tag, k in [("Pool", "LaBraM"), ("Tok", "LaBraM-tokens"), ("Nat", "LaBraM-native-tokens"), ("Cbr", "CBraMod")]:
            out[f"Probe{tag}P"] = f1(acc(f"PhysioNet|{k}").mean()); out[f"Probe{tag}C"] = f1(acc(f"Cho2017|{k}").mean())
        dd = (acc("PhysioNet|LaBraM-native-tokens") - acc("Cho2017|LaBraM-native-tokens")) - (acc("PhysioNet|CBraMod") - acc("Cho2017|CBraMod"))
        m, lo, hi = nb_ci(dd, RATIO_DID); out["ProbeDid"] = sg(m); out["ProbeDidci"] = f"{sg(lo)} to {sg(hi)}"
        print(f"frozen probe (10 splits): LaBraM pooled {out['ProbePoolP']}/{out['ProbePoolC']}, per-channel {out['ProbeTokP']}/{out['ProbeTokC']}, "
              f"native per-channel {out['ProbeNatP']}/{out['ProbeNatC']}, CBraMod {out['ProbeCbrP']}/{out['ProbeCbrC']}; "
              f"difference in drops native LaBraM - CBraMod {out['ProbeDid']} ({out['ProbeDidci']})")
    for tag, key in [("L", "probe|broad_0.1-75"), ("C", "cbramodProbe|broad_0.1-75")]:
        rows = {r["seed"]: r for r in res["PhysioNet"].get(key, [])}
        if all(s in rows for s in range(4)):
            out[f"OldProbe{tag}"] = f1(np.mean([100 * rows[s]["mean_acc"] for s in range(4)]))
            out[f"OldProbe{tag}train"] = f"{min(100 * rows[s]['train_acc_last'] for s in range(4)):.0f}--{max(100 * rows[s]['train_acc_last'] for s in range(4)):.0f}"
    # Appendix D, LaBraM on its own channel embeddings (step3d_matrix.py nativeFT) vs the interpolation wrapper: 64 channels on
    # every split it finished on both datasets (as for origFT below); 21 sensorimotor channels of PhysioNet on splits 0-1 only
    nat = {ds: acc_by_seed(res[ds], "nativeFT|broad_0.1-75") for ds in FILES}
    sn = sorted(set(nat["PhysioNet"]) & set(nat["Cho2017"]) & set(seeds))
    if len(sn) >= 2:
        gn = lambda a: np.array([a[s] for s in sn]); ix = [seeds.index(s) for s in sn]
        dN = gn(nat["PhysioNet"]) - gn(nat["Cho2017"])
        ci = lambda t: (sg(t[0]), f"{sg(t[1])} to {sg(t[2])}")
        out.update({"NatN": str(len(sn)), "NatLP": f1(gn(nat["PhysioNet"]).mean()), "NatLC": f1(gn(nat["Cho2017"]).mean()),
                    "IntLP": f1(gn(A["PhysioNet", L]).mean()), "IntLC": f1(gn(A["Cho2017", L]).mean()),
                    "NatDrop": f1(dN.mean()), "IntDrop": f1(drop[L][ix].mean()), "NatEP": f1(gn(A["PhysioNet", E]).mean())})
        for tag, ds in [("P", "PhysioNet"), ("C", "Cho2017")]:          # own embeddings minus wrapper
            out[f"NatmI{tag}"], out[f"NatmI{tag}ci"] = ci(nb_ci(gn(nat[ds]) - gn(A[ds, L]), RATIO[ds]))
        out["NatmEP"], out["NatmEPci"] = ci(nb_ci(gn(nat["PhysioNet"]) - gn(A["PhysioNet", E]), RATIO["PhysioNet"]))
        for tag, b in [("C", C), ("E", E), ("I", L)]:                    # difference in drops; I = against the wrapper
            out[f"NatDid{tag}"], out[f"NatDid{tag}ci"] = ci(nb_ci(dN - drop[b][ix], RATIO_DID))
        print(f"native LaBraM ({len(sn)} splits {sn}): PhysioNet {out['NatLP']} vs {out['IntLP']} interpolated ({out['NatmIP']}, {out['NatmIPci']}), "
              f"Cho2017 {out['NatLC']} vs {out['IntLC']} ({out['NatmIC']}, {out['NatmICci']}); drop {out['NatDrop']} vs {out['IntDrop']}; "
              f"difference in drops vs CBraMod {out['NatDidC']} ({out['NatDidCci']}), vs EEGNet {out['NatDidE']} ({out['NatDidEci']}), "
              f"vs the wrapper {out['NatDidI']} ({out['NatDidIci']}); native - EEGNet on PhysioNet {out['NatmEP']} ({out['NatmEPci']})")
    r21p = load(M21["PhysioNet"]) if os.path.exists(M21["PhysioNet"]) else {}
    nat21 = acc_by_seed(r21p, "nativeFT|broad_0.1-75")
    S2 = [0, 1]
    if all(s in nat["PhysioNet"] for s in S2) and all(s in nat21 for s in S2):
        mean2 = lambda a: np.mean([a[s] for s in S2])
        nP, iP, n21, i21 = mean2(nat["PhysioNet"]), mean2(A["PhysioNet", L]), mean2(nat21), mean2(acc_by_seed(r21p, MODELS[L]))
        out.update({"NatMot": f1(n21), "IntMot": f1(i21), "NatMotLoss": f1(nP - n21), "IntMotLoss": f1(iP - i21)})
        for tag, m in [("E", E), ("C", C)]:
            out[f"NatMotLoss{tag}"] = f1(mean2(A["PhysioNet", m]) - mean2(acc_by_seed(r21p, MODELS[m])))
        print(f"native LaBraM, 21 channels (splits 0-1): {n21:.1f} (loss {nP - n21:.1f}) vs {i21:.1f} (loss {iP - i21:.1f}); "
              f"EEGNet loss {out['NatMotLossE']}, CBraMod {out['NatMotLossC']}")
    # Appendix D, LaBraM's own fine-tuning recipe (step3d_matrix.py origFT: own channel embeddings, AdamW, layer decay 0.65,
    # warm-up, 50 epochs), on every split it finished on both datasets, against the other models on the same splits
    org = {ds: acc_by_seed(res[ds], "origFT|broad_0.1-75") for ds in FILES}
    so = sorted(set(org["PhysioNet"]) & set(org["Cho2017"]) & set(seeds))
    sp = sorted(set(org["PhysioNet"]) & set(seeds))
    if len(sp) >= 2:
        g = lambda a, ss: np.array([a[s] for s in ss])
        m, lo, hi = nb_ci(g(org["PhysioNet"], sp) - g(A["PhysioNet", E], sp), RATIO["PhysioNet"])
        out.update({"OrigNP": str(len(sp)), "OrigPP": f1(g(org["PhysioNet"], sp).mean()), "OrigFixPP": f1(g(A["PhysioNet", L], sp).mean()),
                    "OrigEPP": f1(g(A["PhysioNet", E], sp).mean()), "OrigCPP": f1(g(A["PhysioNet", C], sp).mean()),
                    "OrigmEP": sg(m), "OrigmEPci": f"{sg(lo)} to {sg(hi)}"})
        print(f"LaBraM own recipe, PhysioNet ({len(sp)} splits {sp}): {out['OrigPP']} vs fixed recipe {out['OrigFixPP']}, EEGNet {out['OrigEPP']}, "
              f"CBraMod {out['OrigCPP']}; own recipe - EEGNet {sg(m)} ({sg(lo)} to {sg(hi)})")
    if len(so) >= 2:
        dO = g(org["PhysioNet"], so) - g(org["Cho2017"], so)
        out.update({"OrigN": str(len(so)), "OrigP": f1(g(org["PhysioNet"], so).mean()), "OrigC": f1(g(org["Cho2017"], so).mean()),
                    "OrigDrop": f1(dO.mean()), "OrigFixDrop": f1(drop[L][[seeds.index(s) for s in so]].mean()),
                    "OrigFixP": f1(g(A["PhysioNet", L], so).mean()), "OrigFixC": f1(g(A["Cho2017", L], so).mean()),
                    "OrigGainP": f1((g(org["PhysioNet"], so) - g(A["PhysioNet", L], so)).mean()),
                    "OrigGainC": f1((g(org["Cho2017"], so) - g(A["Cho2017", L], so)).mean()),
                    "OrigEC": f1(g(A["Cho2017", E], so).mean()),
                    "OrigSplits": f"{so[0]}--{so[-1]}" if so == list(range(so[0], so[-1] + 1)) else ", ".join(map(str, so))})
        for tag, b in [("C", C), ("E", E)]:
            m, lo, hi = nb_ci(dO - drop[b][[seeds.index(s) for s in so]], RATIO_DID)
            out[f"OrigDid{tag}"] = sg(m); out[f"OrigDid{tag}ci"] = f"{sg(lo)} to {sg(hi)}"; out[f"OrigDrop{tag}"] = f1(drop[b][[seeds.index(s) for s in so]].mean())
        m, lo, hi = nb_ci(g(org["Cho2017"], so) - g(A["Cho2017", E], so), RATIO["Cho2017"]); out["OrigmEC"] = sg(m); out["OrigmECci"] = f"{sg(lo)} to {sg(hi)}"
        print(f"LaBraM own recipe ({len(so)} splits {so}): PhysioNet {out['OrigP']}, Cho2017 {out['OrigC']}, drop {out['OrigDrop']} "
              f"(fixed recipe {out['OrigFixDrop']}, CBraMod {out['OrigDropC']}, EEGNet {out['OrigDropE']}); difference in drops vs CBraMod "
              f"{out['OrigDidC']} ({out['OrigDidCci']}), vs EEGNet {out['OrigDidE']} ({out['OrigDidEci']}); own recipe - EEGNet on Cho2017 {out['OrigmEC']} ({out['OrigmECci']})")
    if len(so) >= 2:
        for tag, b in [("C", C), ("E", E)]:
            out[f"OrigDid{tag}hi"] = sg(nb_ci(dO - drop[b][[seeds.index(s) for s in so]], RATIO_DID)[2])
    # Section 7, PhysioNet without the gaze shift (1-75 Hz, 2-4 s after the cue; step3d_matrix.py band gazefree_1-75, splits 0-3)
    GF = [("E", "EEGNet|gazefree_1-75"), ("C", "cbramodFT|gazefree_1-75"), ("L", "fullFT|gazefree_1-75"), ("O", "origFT|gazefree_1-75")]
    gf = {tag: acc_by_seed(res["PhysioNet"], key) for tag, key in GF}
    if all(set(range(4)) <= set(v) for v in gf.values()):
        for tag, key in GF:
            v = np.array([gf[tag][s] for s in range(4)]); out[f"Gf{tag}"] = f1(v.mean())
            m, lo, hi = nb_ci(v - 50, RATIO["PhysioNet"]); out[f"Gf{tag}hi"] = f1(50 + hi)   # upper end of the interval for accuracy
            tr = [100 * r["train_acc_last"] for r in res["PhysioNet"][key] if r["seed"] in range(4)]
            out[f"Gf{tag}train"] = f"{min(tr):.0f}--{max(tr):.0f}"
        means = [np.mean([gf[t][s] for s in range(4)]) for t, _ in GF]; out["GfMin"], out["GfMax"] = f1(min(means)), f1(max(means))
        trT = [100 * r["train_acc_last"] for t, key in GF if t != "E" for r in res["PhysioNet"][key] if r["seed"] in range(4)]
        out["GfTtrain"] = f"{min(trT):.0f}--{max(trT):.0f}"          # the three transformer runs: training accuracy range
        print("PhysioNet without the gaze shift (splits 0-3): " + ", ".join(f"{t} {out[f'Gf{t}']} (upper end {out[f'Gf{t}hi']}, train {out[f'Gf{t}train']})" for t, _ in GF))
    eg = f"{R}/heldout/results_eog_gazefree.json"
    if os.path.exists(eg):
        Eg = json.load(open(eg)); pct = lambda k: f1(100 * Eg[k]["mean"])
        for tag, case in [("BroadZF", "broad_0.1-75 0-4 s"), ("BroadOF", "broad_0.1-75 1-4 s"), ("BroadTF", "broad_0.1-75 2-4 s"),
                          ("GfOF", "gazefree_1-75 1-4 s"), ("GfTF", "gazefree_1-75 2-4 s")]:
            out[f"Eg{tag}"] = pct(f"{case}|F8-F7"); out[f"Eg{tag}BP"] = pct(f"{case}|C3C4 mu/beta")
        print("gaze proxy F8-F7 / C3C4 band power by window: " + ", ".join(f"{t} {out[f'Eg{t}']}/{out[f'Eg{t}BP']}" for t in ["BroadZF", "BroadOF", "BroadTF", "GfOF", "GfTF"]))
    # Section 6, frozen-encoder probe right after continued pretraining (heldout/peek_probe.py, 8 seeds)
    pp = f"{R}/heldout/results_peek_probe.json"
    if os.path.exists(pp):
        Pp = json.load(open(pp)); Ap = {c: {r["seed"]: 100 * r["test_acc"] for r in Pp.get(c, [])} for c in ("none", "control", "peek")}
        sk = sorted(set(Ap["none"]) & set(Ap["control"]) & set(Ap["peek"]))
        if len(sk) >= 2:
            for tag, c in [("None", "none"), ("Ctrl", "control"), ("Peek", "peek")]: out[f"Pk{tag}"] = f1(np.mean([Ap[c][s] for s in sk]))
            for tag, b in [("", "control"), ("None", "none")]:
                m, lo, hi = nb_ci([Ap["peek"][s] - Ap[b][s] for s in sk], RATIO_PEEK)
                out[f"Pk{tag}Diff"] = sg(m); out[f"Pk{tag}CI"] = f"{sg(lo)} to {sg(hi)}"; out[f"Pk{tag}Hi"] = f1(hi)
            out["PkN"] = str(len(sk))
            Hh = load(f"{R}/heldout/results_peek_pretrain_fix_headtrain.json")   # the rerun's reconstruction against Table 3's runs
            dev = [abs(r["test_recon_after_pt"] - h["test_recon_after_pt"]) for c in ("none", "control", "peek")
                   for r in Pp[c] for h in Hh[f"{c}|frac1.0"] if h["seed"] == r["seed"]]
            out["PkRecDev"] = f"{max(dev):.2f}"
            print(f"frozen probe after continued pretraining ({len(sk)} seeds): none {out['PkNone']}, control {out['PkCtrl']}, peek {out['PkPeek']}; "
                  f"peek - control {out['PkDiff']} ({out['PkCI']}), peek - none {out['PkNoneDiff']} ({out['PkNoneCI']}); rerun reconstruction within {out['PkRecDev']}")
    for k in ["OrigN", "OrigP", "OrigC", "OrigDrop", "OrigFixDrop", "OrigFixP", "OrigFixC", "OrigGainP", "OrigGainC", "OrigEC", "OrigSplits",
              "OrigDidC", "OrigDidCci", "OrigDropC", "OrigDidE", "OrigDidEci", "OrigDropE", "OrigmEC", "OrigmECci",
              "OrigNP", "OrigPP", "OrigFixPP", "OrigEPP", "OrigCPP", "OrigmEP", "OrigmEPci"]:
        out.setdefault(k, "\\pending{--}")       # fewer than two finished splits
    out["PeekFirstHi"] = f1(hi1)   # upper end of the first (asymmetric) run's interval
    # Differences in drops with the two datasets' splits treated as independent: split s of one dataset shares no subject
    # with split s of the other, so pairing them is a convention. Corrected variance per dataset, Welch degrees of freedom.
    for tag, b in [("LC", C), ("LE", E)]:
        dP = np.array([A["PhysioNet", L][s] - A["PhysioNet", b][s] for s in seeds]); dC = np.array([A["Cho2017", L][s] - A["Cho2017", b][s] for s in seeds])
        n = len(seeds); vP = (1 / n + RATIO["PhysioNet"]) * dP.var(ddof=1); vC = (1 / n + RATIO["Cho2017"]) * dC.var(ddof=1)
        dfw = (vP + vC) ** 2 / (vP ** 2 / (n - 1) + vC ** 2 / (n - 1)); hw = stats.t.ppf(0.975, dfw) * np.sqrt(vP + vC); mw = dP.mean() - dC.mean()
        out[f"Did{tag}unp"] = f"{sg(mw - hw)} to {sg(mw + hw)}"
        print(f"difference in drops, splits of the two datasets independent, LaBraM - {b.split(' (')[0]}: {mw:+.1f} ({mw - hw:+.1f} to {mw + hw:+.1f}, Welch df {dfw:.1f})")
    # Appendix D, CPU cross-check (FORCE_CPU=1, split 0 of PhysioNet) and LaBraM learning rates (FT_LR, split 0 of each dataset)
    s0 = lambda path, key: acc_by_seed(load(path), key).get(0) if os.path.exists(path) else None
    trio = [("E", E), ("L", L), ("C", C)]
    cpu = {tag: s0(f"{R}/heldout/results_physionet_matrix_cpu.json", MODELS[m]) for tag, m in trio}
    for tag, m in trio:
        out[f"Cpu{tag}"] = f1(cpu[tag]) if cpu[tag] is not None else "\\pending{--}"; out[f"Gpu{tag}"] = f1(A["PhysioNet", m][0])
    out["CpuMaxDiff"] = (f1(max(abs(cpu[tag] - A["PhysioNet", m][0]) for tag, m in trio)) if None not in cpu.values() else "\\pending{--}")
    lr_diff = []
    for dt, ds, stem in [("P", "PhysioNet", "results_physionet_matrix"), ("C", "Cho2017", "results_cho2017fix_matrix")]:
        out[f"LrDef{dt}"] = f1(A[ds, L][0])
        for tag, lr in [("Lo", "3e-5"), ("Hi", "3e-4")]:
            v = s0(f"{R}/heldout/{stem}_lr{lr}.json", MODELS[L]); out[f"Lr{tag}{dt}"] = f1(v) if v is not None else "\\pending{--}"
            lr_diff.append(None if v is None else v - A[ds, L][0])
    out["LrMaxDiff"] = f1(max(abs(x) for x in lr_diff)) if None not in lr_diff else "\\pending{--}"
    out["LrBestGain"] = f1(max(lr_diff)) if None not in lr_diff else "\\pending{--}"      # best alternative rate minus the default
    out["LrWorstLoss"] = f1(-min(lr_diff)) if None not in lr_diff else "\\pending{--}"    # default minus the worst alternative rate
    print("CPU vs Metal, split 0 of PhysioNet: " + ", ".join(f"{tag} {out[f'Cpu{tag}']} vs {out[f'Gpu{tag}']}" for tag, _ in trio)
          + f"; LaBraM learning rate 3e-5 / 1e-4 / 3e-4: PhysioNet {out['LrLoP']} / {out['LrDefP']} / {out['LrHiP']}, "
          f"Cho2017 {out['LrLoC']} / {out['LrDefC']} / {out['LrHiC']}")
    path = f"{R}/numbers.tex"
    with open(path, "w") as fh:
        fh.write("% Generated by scripts/recompute_tables.py --tex from the result files. Do not edit by hand.\n")
        for k, v in out.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"\nwrote {path} ({len(out)} numbers)")
