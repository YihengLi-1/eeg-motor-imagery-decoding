"""Does the Metal defect touch the EEGNet used in the seizure experiments (19 or 18 channels, 4 s at 200 Hz = 800 samples, batch 64)?
Forward only, the real braindecode EEGNet and its grouped spatial convolution alone, MPS against CPU, no workaround loaded."""
import copy, torch, torch.nn as nn
from braindecode.models import EEGNet
torch.manual_seed(0)
print(torch.__version__)
for nch in (19, 18, 64):
    m = EEGNet(n_chans=nch, n_outputs=2, n_times=800, drop_prob=0.5).eval(); mm = copy.deepcopy(m).to("mps")
    convs = [(n, c) for n, c in m.named_modules() if isinstance(c, nn.Conv2d) and c.groups > 1]
    print(f"EEGNet {nch} channels; grouped convs: " + ", ".join(f"{n} kernel {tuple(c.kernel_size)} groups {c.groups}" for n, c in convs))
    for b in (16, 32, 64, 128, 256):
        x = torch.randn(b, nch, 800)
        with torch.no_grad():
            ref = m(x); out = mm(x.to("mps")).cpu()
            n, c = convs[0]; z = torch.randn(b, c.in_channels, nch, 800); r2 = c(z); o2 = copy.deepcopy(c).to("mps")(z.to("mps")).cpu()
        print(f"   batch {b:3d}: whole net max|diff| {float((ref - out).abs().max()):.2e} (output scale {float(ref.abs().max()):.2f});  spatial conv alone rel diff {float((r2 - o2).abs().max() / r2.abs().max()):.2e}")
