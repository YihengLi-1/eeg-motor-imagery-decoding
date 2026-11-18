"""MPS versus CPU for the grouped convolutions in the two pretrained models (braindecode implementations): LaBraM has
none; CBraMod has one depthwise convolution in its positional encoding. Prints the largest absolute difference of
that layer's output at batch sizes 16-128 (the EEGNet defect appears at multiples of 32)."""
import torch, warnings; warnings.filterwarnings("ignore")
from braindecode.models import CBraMod, Labram
for name, m in [("CBraMod", CBraMod(n_outputs=2, n_chans=64, n_times=1000)),
                ("LaBraM", Labram(n_outputs=2, n_chans=64, n_times=1000, input_window_seconds=5, sfreq=200))]:
    convs = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d)) and mod.groups > 1]
    print(name, "grouped convolutions:", [(n, mod.groups, tuple(mod.kernel_size)) for n, mod in convs] or "none")
    for n, mod in convs:
        for bs in (16, 32, 64, 128):
            x = torch.randn(bs, mod.in_channels, 19, 200) if isinstance(mod, torch.nn.Conv2d) else torch.randn(bs, mod.in_channels, 200)
            with torch.no_grad():
                ref = mod.cpu()(x); d = (ref - mod.to("mps")(x.to("mps")).cpu()).abs().max().item()
            print(f"  {n} batch {bs}: largest |MPS - CPU| = {d:.1e}")
