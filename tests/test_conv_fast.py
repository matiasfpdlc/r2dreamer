"""KLASK_CONV_FAST (compile-speed, 2026-10-08) must not change the maths: the fast conv path (symmetric
built-in padding, channels-last) gives the same outputs and gradients as TF-SAME padding via F.pad."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networks  # noqa: E402


def _pair(build, inputs):
    torch.manual_seed(0)
    networks.CONV_FAST = False
    ref = build()
    networks.CONV_FAST = True
    fast = build()
    fast.load_state_dict(ref.state_dict())
    outs = []
    for net, fast_flag in ((ref, False), (fast, True)):
        networks.CONV_FAST = fast_flag
        xs = [x.clone().requires_grad_(x.is_floating_point()) for x in inputs]
        y = net(*xs)
        (y.float() ** 2).mean().backward()
        outs.append((y.detach(), [x.grad for x in xs if x.grad is not None], {k: p.grad for k, p in net.named_parameters()}))
    networks.CONV_FAST = False
    return outs


def _close(a, b, tol=1e-5):
    return torch.allclose(a.float(), b.float(), rtol=tol, atol=tol)


def test_encoder_same_maths():
    cfg = SimpleNamespace(act="SiLU", depth=8, mults=[2, 3, 4, 4], kernel_size=5, norm=True)
    obs = torch.rand(2, 3, 64, 64, 3)
    (y0, g0, p0), (y1, g1, p1) = _pair(lambda: networks.ConvEncoder(cfg, (64, 64, 3)), [obs])
    assert _close(y0, y1), (y0 - y1).abs().max()
    assert all(_close(a, b) for a, b in zip(g0, g1))
    assert all(_close(p0[k], p1[k], 1e-4) for k in p0), max((p0[k] - p1[k]).abs().max().item() for k in p0)


def test_decoder_same_maths():
    cfg = SimpleNamespace(act="SiLU", depth=8, mults=[2, 3, 4, 4], kernel_size=5, bspace=8, units=32)
    deter, stoch = torch.rand(2, 3, 64), torch.rand(2, 3, 4, 4)
    (y0, g0, p0), (y1, g1, p1) = _pair(lambda: networks.ConvDecoder(cfg, 64, 16, shape=(3, 64, 64)), [stoch, deter])
    assert _close(y0, y1), (y0 - y1).abs().max()
    assert all(_close(a, b) for a, b in zip(g0, g1))
    assert all(_close(p0[k], p1[k], 1e-4) for k in p0), max((p0[k] - p1[k]).abs().max().item() for k in p0)


if __name__ == "__main__":
    test_encoder_same_maths()
    test_decoder_same_maths()
    print("ok")
