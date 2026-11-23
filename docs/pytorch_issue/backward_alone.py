"""Is the MPS backward of a tall grouped conv wrong on its own, or only because the forward output it starts from is wrong?
The upstream gradient g is fixed and identical on both devices, so the forward VALUES never enter the gradients."""
import torch, torch.nn.functional as F

def check(batch, T, kh=64, cin=8, cout=16, groups=8):
    torch.manual_seed(0)
    w = torch.randn(cout, cin // groups, kh, 1); x = torch.randn(batch, cin, kh, T); g = torch.randn(batch, cout, 1, T)
    xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    ref = F.conv2d(xr, wr, groups=groups); ref.backward(g)
    xm, wm = x.to("mps").requires_grad_(True), w.to("mps").requires_grad_(True)
    out = F.conv2d(xm, wm, groups=groups); out.backward(g.to("mps"))
    rel = lambda a, b: ((a - b.cpu()).abs().max() / a.abs().max()).item()
    return rel(ref.detach(), out.detach()), rel(wr.grad, wm.grad), rel(xr.grad, xm.grad)

print(torch.__version__, "| columns: batch, forward rel diff, weight-grad rel diff, input-grad rel diff (upstream gradient fixed)")
for name, kw, T, batches in (("Conv2d(8,16,(64,1),groups=8)", {}, 1001, (1, 16, 31, 32, 33, 64)), ("Conv2d(8,8,(200,1),groups=8)", dict(kh=200, cout=8), 64, (1, 3, 16, 32))):
    print(name)
    for b in batches: print("  ", b, *(f"{v:.3g}" for v in check(b, T, **kw)))
