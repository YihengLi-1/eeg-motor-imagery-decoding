# In-Corpus or Held-Out? Code and results

Code, per-split results and audit data for the submission "In-Corpus or Held-Out? An Audit and Controlled Tests of
Pretraining Overlap in EEG Foundation Models". The repository contains the audit of 20 EEG foundation models (which
downstream results use a dataset in the model's pretraining list or a sub-corpus of a collection it pretrained on) as a table and as
machine-readable metadata, a function that checks a dataset against a model's stated corpus, the motor-imagery
experiments (LaBraM, CBraMod and EEGNet on PhysioNet EEGMMIDB and Cho2017; continued pretraining on the test subjects'
unlabeled EEG), the seizure-detection comparison (Siena and CHB-MIT, SzCORE event scoring), the ocular and pre-cue
checks, the check and workaround for a PyTorch MPS grouped-convolution defect, and one script that recomputes the main
tables from the result files.

## Quick checks (no data or GPU needed)

```
python scripts/recompute_tables.py        # main tables from the result files (add --tex to write numbers.tex)
python seizure/seizure_stats.py           # seizure numbers quoted in the text, incl. patient bootstrap of the false-alarm ratio
python overlap_check.py                   # self-test of the overlap check against the audit
python overlap_check.py LaBraM "PhysioNet EEGMMIDB"     # -> in-corpus
python scripts/make_figure_control.py     # control-model figure -> figures/
python seizure/make_fa_scatter.py         # per-patient false-alarm figure -> seizure/figure_fa_scatter.png
```

`scripts/recompute_tables.py` prints the motor-imagery control table (0.1-75 Hz, every split finished by all three
models on both datasets, with the differences in drops and their 95% corrected resampled t intervals) as "Table 2", the
continued-pretraining table as "Table 3" and the 21-channel comparison as "Table 4", matching the paper's numbering; with `--tex` it also writes every table number used in the text, including the
64- versus 21-channel table, to `numbers.tex`.

## Requirements

Python 3.12.5 with

```
pip install torch==2.14.1 braindecode==1.5.1 mne==1.13.2 pyriemann==0.12 scikit-learn==1.9.1 scipy==1.18.1 \
    numpy==2.5.4 matplotlib==3.11.2 pandas==3.0.6 timescoring==0.0.7 huggingface_hub==2.2.0
```

`timescoring` implements the SzCORE event scoring. The MOABB pre-cue check additionally needs a MOABB 1.8.0 source tree
(`MOABB_TREE`). The experiments ran on one Apple M3 Pro laptop with PyTorch's Metal (MPS) backend; without MPS every
script falls back to the CPU. `heldout/mps_groupconv.py` is imported by the training scripts and is inert off MPS.

Paths are set by two environment variables:

| variable | default | contents |
|---|---|---|
| `EEGFM_ROOT` | the repository root | result files and preprocessed caches are read and written below it |
| `EEGFM_DATA` | `~/mne_data` | `cho2017/s01.mat ... s52.mat`, `BIDS_Siena/`, `BIDS_CHB-MIT/`, and the downloaded weights (`labram_pretrained/`) |

## Data

| dataset | role | source |
|---|---|---|
| PhysioNet EEG Motor Movement/Imagery (EEGMMIDB), subjects 1-50, runs 4, 8, 12 | in LaBraM's corpus | downloaded on first use by `mne.datasets.eegbci` (MNE's own data path) |
| Cho2017, 52 subjects | outside both models' corpora | GigaDB dataset 100295, `mat_data/s01.mat ... s52.mat` (about 200 MB each), into `$EEGFM_DATA/cho2017/` |
| Siena Scalp EEG, 14 patients | in LaBraM's corpus | BIDS release, https://zenodo.org/records/10640762 (`BIDS_Siena.zip`), unpacked to `$EEGFM_DATA/BIDS_Siena/` |
| CHB-MIT Scalp EEG, 23 patients | outside LaBraM's corpus | BIDS release, https://zenodo.org/records/10259996 (`BIDS_CHB-MIT.zip`), unpacked to `$EEGFM_DATA/BIDS_CHB-MIT/` |

Pretrained weights are `braindecode/labram-pretrained` and `braindecode/cbramod-pretrained` from the Hugging Face Hub,
fetched by braindecode's `from_pretrained` into `$EEGFM_DATA/labram_pretrained/`.

## Experiments

Each training command runs one configuration in its own process, appends one row to its result file, and skips rows
that are already there. Training on MPS is not bit-reproducible, so reruns vary within the split-to-split spread.

### Motor imagery: `step3d_matrix.py`

```
MI_DATASET=physionet python step3d_matrix.py prep               # both bands -> _cache_*.pkl (about 0.6 GB each)
MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py prep       # -> heldout/_cache_cho2017fix_*.pkl (about 2.7 GB each)
MI_DATASET=physionet python step3d_matrix.py prep_gazefree      # 1-75 Hz, 2-4 s after the cue -> _cache_gazefree_1-75.pkl
python step3d_matrix.py run <kind> <band> <seed>
```

`kind`: `EEGNet` (from scratch), `fullFT` (LaBraM through braindecode's `InterpolatedLaBraM`, full fine-tuning),
`nativeFT` (the original LaBraM on its own channel embeddings, inputs in 100 uV; Appendix D), `origFT` (the same model
with LaBraM's own fine-tuning recipe: AdamW, peak learning rate 5e-4 after 5 linear warm-up epochs and a cosine decay to
1e-6, layer-wise decay 0.65, weight decay 0.05, drop path 0.1, mean pooling, 50 epochs, best validation epoch kept;
two classes, so no label smoothing, as in LaBraM's code; `ORIG_EPOCHS` overrides the 50), `probe` (LaBraM, final layer
trained by Adam on unscaled features; superseded by `heldout/frozen_probe.py`), `cbramodFT`, `cbramodProbe`, `cbramodRand`
(CBraMod architecture, random initialisation). `band`: `broad_0.1-75`, `narrow_8-30` or `gazefree_1-75` (1-75 Hz,
only 2-4 s after the cue, so that the gaze shift in the first second after the cue is outside the window).
Seed `s` permutes the subjects; the first 10 are test, the next 5 validation, the rest training.
`python step3d_matrix.py summary` prints the mean over seeds for each configuration and stores it in the result file.

| variable | effect | result file |
|---|---|---|
| `MI_DATASET=physionet` (default) | PhysioNet | `step3c_fullmatrix_results.json` |
| `MI_DATASET=cho2017 CHO_FIX=1` | Cho2017 with the corrected preprocessing (per-block fixation demean, per-epoch pre-cue baseline) | `heldout/results_cho2017fix_matrix.json` |
| `MI_DATASET=cho2017` | Cho2017 before the correction (appendix history) | `heldout/results_cho2017_matrix.json` |
| `MI_CHANNELS=motor21` | only the 21 FC/C/CP channels | `..._matrix_motor21.json` |
| `FORCE_CPU=1` | run on the CPU (MPS cross-check) | `heldout/results_physionet_matrix_cpu.json` |
| `FT_LR=3e-5` or `3e-4` | LaBraM fine-tuning learning rate (default 1e-4) | `..._matrix_lr<value>.json` |
| `CHO_SCALE=1`, `N_TRAIN=<k>` | raw Cho2017 amplitudes; first k training subjects only (not used in the paper) | separate files |

Runs behind the paper:

```
for seed in 0 1 2 3 4 5 6 7 8 9; do for kind in EEGNet fullFT cbramodFT; do      # control table, both datasets
  MI_DATASET=physionet python step3d_matrix.py run $kind broad_0.1-75 $seed
  MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py run $kind broad_0.1-75 $seed
done; done
for seed in 0 1 2 3; do
  MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py run cbramodRand broad_0.1-75 $seed
  for kind in EEGNet fullFT probe; do MI_DATASET=physionet python step3d_matrix.py run $kind narrow_8-30 $seed; done
  for kind in EEGNet fullFT; do MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py run $kind narrow_8-30 $seed; done
  MI_DATASET=physionet python step3d_matrix.py run probe broad_0.1-75 $seed                  # LaBraM linear probe
  for kind in EEGNet fullFT cbramodFT; do                                          # 64 vs 21 channels
    MI_DATASET=physionet MI_CHANNELS=motor21 python step3d_matrix.py run $kind broad_0.1-75 $seed
    MI_DATASET=cho2017 CHO_FIX=1 MI_CHANNELS=motor21 python step3d_matrix.py run $kind broad_0.1-75 $seed
  done
done
for kind in EEGNet fullFT cbramodFT; do FORCE_CPU=1 MI_DATASET=physionet python step3d_matrix.py run $kind broad_0.1-75 0; done
for seed in 0 1; do                                                                # LaBraM without the interpolation wrapper
  MI_DATASET=physionet python step3d_matrix.py run nativeFT broad_0.1-75 $seed
  MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py run nativeFT broad_0.1-75 $seed
  MI_DATASET=physionet MI_CHANNELS=motor21 python step3d_matrix.py run nativeFT broad_0.1-75 $seed
done
for seed in 0 1 2 3 4 5 6 7 8 9; do                                               # LaBraM's own fine-tuning recipe
  MI_DATASET=physionet python step3d_matrix.py run origFT broad_0.1-75 $seed
  MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py run origFT broad_0.1-75 $seed
done
for seed in 0 1 2 3; do for kind in EEGNet cbramodFT fullFT origFT; do           # PhysioNet without the gaze shift
  MI_DATASET=physionet python step3d_matrix.py run $kind gazefree_1-75 $seed
done; done
python heldout/frozen_probe.py                    # frozen encoders, standardised features, logistic regression (seeds 0-9)
for lr in 3e-5 3e-4; do
  FT_LR=$lr MI_DATASET=physionet python step3d_matrix.py run fullFT broad_0.1-75 0
  FT_LR=$lr MI_DATASET=cho2017 CHO_FIX=1 python step3d_matrix.py run fullFT broad_0.1-75 0
done
```

### Continued pretraining on the test subjects: `heldout/peek_pretrain.py`

Needs the corrected Cho2017 cache from `step3d_matrix.py prep`.

```
for seed in 0 1 2 3 4 5 6 7; do for cond in none control peek; do
  HEAD_POOL=train CHO_FIX=1 python heldout/peek_pretrain.py $seed $cond        # -> heldout/results_peek_pretrain_fix_headtrain.json
done; done
```

`HEAD_POOL=train` fits the reconstruction head on 10 training subjects that neither arm uses for continued pretraining.
Without it (`HEAD_POOL=pool`, the first run in the appendix, seeds 0-3) the head is fitted on the control pool and the
results go to `heldout/results_peek_pretrain_fix.json`; without `CHO_FIX=1`, to `heldout/results_peek_pretrain.json`.
`PT_EPOCHS` (default 10) and `PT_LR` (default 5e-5) set the dose of continued pretraining; non-default values are stored
under separate keys. Each seed's fitted head is cached as `heldout/_peek_warm*_seed<s>.pt` (about 20 MB).

The same arms read with a frozen-encoder linear probe right after continued pretraining (no fine-tuning; the continued
pretraining is rerun from the cached head, as its weights are not saved):

```
for seed in 0 1 2 3 4 5 6 7; do for cond in none control peek; do
  HEAD_POOL=train CHO_FIX=1 python heldout/peek_probe.py $seed $cond           # -> heldout/results_peek_probe.json
done; done
```

### Seizure detection: `seizure/`

```
SZ_DATASET=siena python seizure/szcore_siena.py prep           # BIDS EDF -> seizure/_cache/ (200 Hz, 19 channels)
SZ_DATASET=chbmit python seizure/szcore_siena.py prep          # -> seizure/_cache_chbmit/ (18 bipolar channels)
for fold in $(seq 0 13); do for kind in EEGNet fullFT; do       # Siena, leave one patient out
  SZ_SCHEME=loso python seizure/szcore_siena.py run $kind $fold
done; done
for fold in $(seq 0 7); do for kind in EEGNet fullFT; do        # CHB-MIT, 8 folds
  SZ_DATASET=chbmit python seizure/szcore_siena.py run $kind $fold
done; done
SZ_SCHEME=loso python seizure/repostproc.py EEGNet fullFT       # -> seizure/results_repostproc_loso.json
SZ_DATASET=chbmit python seizure/repostproc.py EEGNet fullFT    # -> seizure/results_repostproc_chbmit.json
python seizure/seizure_stats.py
python seizure/make_fa_scatter.py
```

`szcore_siena.py run` trains one fold, saves the weights and per-second probability traces to `seizure/_models_*/`, and
writes per-fold results to `seizure/results_szcore_{siena_loso,chbmit}.json`. `repostproc.py` then re-selects the
detection threshold (0.05 to 0.99) and smoothing window (5, 10, 20 or 30 s) on the validation patients' traces and
scores the test traces once; the paper's seizure numbers come from its output.

### Ocular checks and classical baselines: `heldout/`

These read the preprocessed caches and the result files; they train no network.

```
python heldout/eog_check.py              # within subject: F8-F7, six frontal channels, C3/C4 mu and beta power
python heldout/eog_check_xsubj.py        # cross subject on the paper's splits: F8-F7 and C3/C4; per-subject Spearman rho
python heldout/eog_check_motor21.py      # FC6-FC5, C6-C5, CP6-CP5, all 21 motor channels -> heldout/results_eog_motor21.json
python heldout/eog_subject_level.py      # gaze-proxy decodability vs network accuracy, one point per subject -> heldout/results_eog_subject_level.json
python heldout/eog_gazefree.py           # F8-F7 and C3/C4 band power by input window and band -> heldout/results_eog_gazefree.json
python heldout/source_checks.py          # PhysioNet pre-cue decoding, shuffled labels, LaBraM features in uV vs 100 uV -> heldout/results_source_checks.json
python heldout/check_mps_groupconv_transformers.py   # MPS vs CPU for the grouped convolution in CBraMod (LaBraM has none); output in heldout/check_mps_groupconv_transformers.log
RIEMANN_DATA=physionet python heldout/riemann_cho2017.py      # tangent space -> heldout/results_physionet_riemann.json
RIEMANN_DATA=cho2017fix python heldout/riemann_cho2017.py     # -> heldout/results_cho2017fix_riemann.json
MI_DATASET=physionet python heldout/bandpower_cho2017.py      # log band power, 4-40 Hz -> heldout/results_physionet_bandpower.json
MI_DATASET=physionet BP_BANDS=8-30 python heldout/bandpower_cho2017.py   # 8-30 Hz only -> ..._bandpower_8-30.json
CHO_FIX=1 python heldout/bandpower_cho2017.py                 # Cho2017 -> heldout/results_cho2017fix_bandpower.json
```

### Pre-cue checks

```
python heldout/cho2017_precue_leakcheck.py     # pre-cue decoding, Cho2017 caches before and after the correction
python heldout/cho2017_precue_variants.py      # four preprocessing variants on 12 subjects, from the .mat files
python heldout/cho2017_precue_three_variants.py  # the three loader variants in the paper, all 52 subjects (Appendix C.2)
python heldout/leakcheck_physionet.py          # the same test on PhysioNet
MOABB_TREE=<moabb source tree> MNE_DATASETS_GIGADB_PATH=<dir with the .mat files> \
  python heldout/moabb_develop_leakcheck.py old|dev|dev_baseline   # through MOABB's loader -> heldout/moabb_develop_check/
```

`cho2017_precue_leakcheck.py` needs both Cho2017 caches (`prep` with and without `CHO_FIX=1`).
`heldout/moabb_develop_check/README.md` summarises the MOABB results.

### MPS grouped-convolution defect

`python heldout/mps_groupconv.py` compares the patched grouped convolution on MPS with the CPU at batch sizes 32, 64 and
128 and reports whether the unpatched defect is present. `docs/mps_groupconv_bug.md` describes the defect, the first
workaround's remaining error at batch 64 and 128, and which results were rerun. `heldout/mps_sdpa.py` adds attention
dropout on MPS, where the fused kernel has none.

## Audit and overlap check

`docs/pretraining_overlap_eeg_fm.md` is the audit table with page-cited quotes; `docs/pretraining_overlap_eeg_fm.json`
is the machine-readable version (in the files, "PARTIAL" is the paper's "same collection"). `overlap_check.py` provides

```python
from overlap_check import check_pretraining_overlap
check_pretraining_overlap("CBraMod", "TUAB")      # 'same collection'
```

which returns `in-corpus`, `same collection`, `held-out` or `unclear`, matching model and dataset names and aliases
case-insensitively. Its self-test also checks that every audited result gets its audit label back and that the totals
are 1 / 32 / 93 / 16 of 142. The check uses names only and cannot detect unlisted, renamed or re-recorded data.

## Result files

| paper | file(s) |
|---|---|
| control-model table and figure, 8-30 Hz numbers, first probe runs | `step3c_fullmatrix_results.json`, `heldout/results_cho2017fix_matrix.json` |
| continued-pretraining table | `heldout/results_peek_pretrain_fix_headtrain.json` |
| 64 vs 21 channels | `heldout/results_physionet_matrix_motor21.json`, `heldout/results_cho2017fix_matrix_motor21.json` |
| seizure detection, per-patient figure | `seizure/results_repostproc_{loso,chbmit}.json` (per patient), `seizure/results_szcore_{siena_loso,chbmit}.json` (per fold) |
| ocular check, classical baselines | `heldout/results_eog_motor21.json`, `heldout/results_eog_subject_level.json`, `heldout/results_*_riemann.json`, `heldout/results_*_bandpower*.json` |
| history of the corrections | `heldout/results_cho2017_matrix.json`, `heldout/results_peek_pretrain.json`, `heldout/results_peek_pretrain_fix.json`, `heldout/results_peek_pretrain_pilot_seed0.json` |
| pre-cue check through MOABB | `heldout/moabb_develop_check/leakcheck_*.json` |
| CPU and learning-rate checks | `heldout/results_physionet_matrix_cpu.json`, `heldout/results_*_matrix_lr*.json` |
| LaBraM on its own channel embeddings | `nativeFT` rows in `step3c_fullmatrix_results.json`, `heldout/results_cho2017fix_matrix.json`, `heldout/results_physionet_matrix_motor21.json` |
| frozen-encoder probe | `heldout/results_frozen_probe.json` |
| LaBraM's own fine-tuning recipe, PhysioNet without the gaze shift | `origFT` rows and `gazefree_1-75` rows in `step3c_fullmatrix_results.json`, `heldout/results_cho2017fix_matrix.json` |
| frozen probe after continued pretraining | `heldout/results_peek_probe.json` |
| gaze proxy by window, pre-cue and unit checks | `heldout/results_eog_gazefree.json`, `heldout/results_source_checks.json` |

Every motor-imagery row stores the seed, mean test accuracy and kappa, last-epoch training accuracy and per-subject
accuracy. `sync_results.sh` is the maintainers' script that refreshes these files from the working tree.
