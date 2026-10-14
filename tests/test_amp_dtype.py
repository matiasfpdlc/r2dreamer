"""Checks for model.amp_dtype (branch shared-imag, 2026-10-11): float16 (default, GradScaler loss scaling, as
before) or bfloat16 (no scaler, so no update is skipped for an overflow). CPU; needs torch, torchrl and
tensordict (run in the Isaac Lab container):

    cd <r2dreamer> && CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_amp_dtype.py
"""

import copy
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("torchrl")
from omegaconf import OmegaConf  # noqa: E402
from test_shared_imag import DEVICE, INDEX, R2, SIGN, _buffer, _config  # noqa: E402

import dreamer as dreamer_module  # noqa: E402


def _amp_agent(amp_dtype=None, world="separate"):
    """The tiny state agent of test_shared_imag (self-play opponent, option A), with model.amp_dtype set."""
    m = _config(world=world)
    if amp_dtype is not None:
        m.amp_dtype = amp_dtype
    torch.manual_seed(0)
    box = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    agent = dreamer_module.Dreamer(
        m, gym.spaces.Dict({"policy": box, "opponent": box}), gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    ).to(DEVICE)
    enc, rssm, actor = (copy.deepcopy(x).eval() for x in (agent.encoder, agent.rssm, agent.actor))
    agent.set_imag_opponent_networks(rssm, actor, enc)
    if world == "shared":
        agent.set_imag_opponent_view({"policy": (INDEX, SIGN)})
    return agent


@pytest.fixture
def scaler_calls(monkeypatch):
    """The ``enabled`` argument of every GradScaler the agent builds (on CPU a scaler disables itself anyway)."""
    calls = []

    class RecordingScaler(dreamer_module.GradScaler):
        def __init__(self, *a, **k):
            calls.append(bool(k.get("enabled", True)))
            super().__init__(*a, **k)

    monkeypatch.setattr(dreamer_module, "GradScaler", RecordingScaler)
    return calls


def _first_linear_dtypes(agent):
    """Output dtypes of the encoder's first Linear layer during the training step (= the autocast dtype)."""
    seen = []
    layer = next(mod for mod in agent.encoder.modules() if isinstance(mod, torch.nn.Linear))
    layer.register_forward_hook(lambda mod, inp, out: seen.append(out.dtype))
    return seen


def test_default_is_float16_with_the_scaler(scaler_calls):
    assert OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml").amp_dtype == "float16"
    agent = _amp_agent()
    assert agent._amp_dtype == torch.float16
    assert scaler_calls == [True]  # GradScaler(enabled=True) == GradScaler(): as before


def test_float16_step_runs_under_float16_autocast():
    agent = _amp_agent()
    dtypes = _first_linear_dtypes(agent)
    mets = agent.update(_buffer(agent))
    assert np.isfinite(float(mets["opt/loss"])) and set(dtypes) == {torch.float16}


@pytest.mark.parametrize("world", ["separate", "shared"])
def test_bfloat16_trains_without_a_scaler(scaler_calls, world):
    agent = _amp_agent("bfloat16", world=world)
    assert agent._amp_dtype == torch.bfloat16 and scaler_calls == [False] and not agent._scaler.is_enabled()
    dtypes = _first_linear_dtypes(agent)
    buf = _buffer(agent)
    before = {k: v.detach().clone() for k, v in agent.named_parameters()}
    for _ in range(2):
        mets = agent.update(buf)
    assert np.isfinite(float(mets["opt/loss"])) and mets["opt/grad_scale"] == 1.0
    assert dtypes and set(dtypes) == {torch.bfloat16}  # the training step ran under bfloat16 autocast
    changed = [k for k, v in agent.named_parameters() if not torch.equal(v, before[k])]
    assert any(k.startswith("rssm.") for k in changed) and any(k.startswith("actor.") for k in changed)


def test_bfloat16_scaler_state_for_checkpoints():
    """A disabled scaler saves an empty state and ignores a float16 one (train_dreamer.py skips empty states)."""
    agent = _amp_agent("bfloat16")
    assert agent._scaler.state_dict() == {}
    agent._scaler.load_state_dict(
        {"scale": 1024.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000, "_growth_tracker": 0}
    )
    assert agent._scaler.get_scale() == 1.0


def test_unknown_amp_dtype_is_rejected():
    with pytest.raises(ValueError, match="amp_dtype"):
        _amp_agent("float32")
