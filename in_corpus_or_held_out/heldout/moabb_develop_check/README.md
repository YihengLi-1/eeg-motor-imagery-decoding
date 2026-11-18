# Cho2017 pre-cue leak check through MOABB's own code (11/14)

MOABB develop as of 2026-11-14 (moabb 1.8.0), `Cho2017` + `LeftRightImagery(fmin=0.1, fmax=75, tmin=-1, resample=200)`,
no re-referencing. Per subject: 5-fold logistic regression (C=0.1) on the pre-cue second (-1..0 s), 64 channels x 5 bins
of 200 ms; shuffled labels as chance reference. Script: ../moabb_develop_leakcheck.py. Data: local GigaDB .mat files
(md5 of s05 identical to MOABB's own download).

| variant | loader | paradigm baseline | median | max | subjects > 0.6 | shuffled > 0.6 |
|---|---|---|---|---|---|---|
| old | each class stream demeaned as a whole (MOABB's earlier loader; emulated by patching `_demean_blocks`, the only differing line) | none | 0.565 | 0.995 | 20/52 | 0/52 |
| dev | each block demeaned by its own fixation period (current loader) | none | 0.625 | 1.000 | 34/52 | 0/52 |
| dev_baseline | same | (-1, 0), as the Cho2017 docstring recommends for low fmin | 0.503 | 0.585 | 0/52 | 1/52 |

Conclusion: the practice MOABB documents (pass a pre-cue baseline when fmin is below a few Hz) removes the leak; no
code patch needed. Our own pipeline (MNE FIR, common average reference) gives the same pattern: 12/52, 35/52, 0/52 (heldout/cho2017_precue_three_variants.py).
Per-subject numbers: leakcheck_{old,dev,dev_baseline}.json.
