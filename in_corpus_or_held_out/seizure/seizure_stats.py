"""Seizure-detection numbers quoted in the paper, from the saved per-patient results only (no training):
pooled sensitivity / event F1 / false alarms per 24 h for LaBraM (fullFT) and EEGNet, and the per-patient comparison of
false-alarm rates (medians, patients where LaBraM is lower, Wilcoxon signed-rank with tied patients dropped, normal
approximation), and a patient bootstrap of the pooled false-alarm ratio EEGNet/LaBraM. Siena = leave-one-patient-out (results_repostproc_loso.json), CHB-MIT = 8 folds (results_repostproc_chbmit.json).
Usage: python seizure/seizure_stats.py
"""
import json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
boot = {}
for tag, name in (("_loso", "Siena (LOSO)"), ("_chbmit", "CHB-MIT")):
    r = json.load(open(f"{HERE}/results_repostproc{tag}.json"))
    for k, lab in (("fullFT", "LaBraM"), ("EEGNet", "EEGNet")):
        p = r[k]["pooled"]
        print(f"{name:12s} {lab:6s} pooled: sensitivity {p['sensitivity']:.2f}  F1 {p['f1']:.2f}  "
              f"false alarms/24 h {p['fp_per_24h']:.1f}  ({p['n_seizures']} seizures, {p['hours']:.0f} h)")
    per = {k: {q["subject"]: q["fp"] * 24 / q["hours"] for q in r[k]["per_subject"]} for k in ("fullFT", "EEGNet")}
    subs = sorted(per["EEGNet"])
    assert set(per["fullFT"]) == set(subs), "LaBraM and EEGNet must cover the same patients"
    lb, ee = np.array([per["fullFT"][s] for s in subs]), np.array([per["EEGNet"][s] for s in subs])
    p = wilcoxon(lb, ee, zero_method="wilcox", method="approx").pvalue
    print(f"{name:12s} per patient: median FA/24 h LaBraM {np.median(lb):.1f} vs EEGNet {np.median(ee):.1f}; "
          f"LaBraM lower in {(lb < ee).sum()} of {len(subs)}; {(lb != ee).sum()} untied; Wilcoxon p = {p:.2f}")
    fpL = np.array([q["fp"] for q in sorted(r["fullFT"]["per_subject"], key=lambda q: q["subject"])], float)
    fpE = np.array([q["fp"] for q in sorted(r["EEGNet"]["per_subject"], key=lambda q: q["subject"])], float)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(subs), (5000, len(subs)))   # resample patients
    b = fpE[idx].sum(1) / np.maximum(fpL[idx].sum(1), 1e-9); boot[name] = b               # same hours for both models
    print(f"{name:12s} pooled false-alarm ratio EEGNet/LaBraM {fpE.sum() / fpL.sum():.2f}; patient bootstrap 95% interval "
          f"{np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f} (5000 resamples)")
rr = boot["Siena (LOSO)"] / boot["CHB-MIT"]
print(f"ratio of ratios, Siena / CHB-MIT: 95% interval {np.percentile(rr, 2.5):.2f} to {np.percentile(rr, 97.5):.2f}")
