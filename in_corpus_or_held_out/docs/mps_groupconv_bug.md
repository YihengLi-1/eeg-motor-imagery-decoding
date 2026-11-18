# PyTorch Metal (MPS) grouped-convolution defect and the workaround used in this repository

## What is wrong
On torch 2.14.1 (macOS, MPS backend), `conv2d` / `conv1d` with `groups > 1` and a tall kernel returns wrong forward
and backward results whenever the batch size is a multiple of 32. The upstream report describes the trigger as a
filter height of 64 to 255. In this repository the affected layer is EEGNet's spatial convolution (8 -> 16 channels,
kernel 64 x 1, groups 8):

| batch | result vs CPU |
|---|---|
| 16, 31, 33 | identical |
| 32, 64, 128, 256 | wrong (forward max abs diff about 3 on outputs of scale about 26; weight-gradient relative error about 1) |

EEGNet's 1 x 16 grouped (separable) convolution is not affected. LaBraM has no grouped convolution. CBraMod has one
depthwise convolution (kernel 19 x 7, in its positional encoding); `heldout/check_mps_groupconv_transformers.py`
compares it with CPU at batch 16 to 128 (largest difference about 1e-6).

Symptom before the fix: every from-scratch EEGNet run stayed at chance on its own training subjects (training
accuracy 0.49-0.53), while the same loop fitted the pretrained models.

## Workaround
`heldout/mps_groupconv.py` patches `torch.nn.functional.conv1d/conv2d`: on MPS, a grouped convolution whose batch
size is a multiple of 32 is split into halves recursively until the pieces are not multiples of 32 (a single split
is not enough: halves of 64 and 128 are still multiples of 32). On import it compares the patched operation with a
CPU reference at batch 32, 64 and 128 (forward and weight gradient) and raises if they disagree. It is imported by
`step3d_matrix.py`, `seizure/szcore_siena.py` and `heldout/frozen_probe.py`.

Check: `python heldout/mps_groupconv.py`.

## Which results were rerun
Every EEGNet result in the paper (motor imagery, both datasets and bands; seizure detection) was produced with the
recursive workaround. The paper's Appendix C.1 lists the numbers produced before the fix. The CPU cross-check in
Appendix D reruns one split of every model on the CPU.
