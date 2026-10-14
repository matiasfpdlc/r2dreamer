"""Checks for the 1M real-table push settings (off by default; never used in the standard runs):
AR(1) exploration noise in collected actions and event-anchored replay (buffer mode "events").

    cd <r2dreamer> && python -m pytest -q tests/test_one_m_push.py
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("torchrl")
from tensordict import TensorDict  # noqa: E402

# ---------------------------------------------------------------------------
# AR(1) exploration noise
# ---------------------------------------------------------------------------


def test_ar1_noise_is_unit_variance_with_the_set_autocorrelation():
    from distributions import ar1_noise

    torch.manual_seed(0)
    rho = math.exp(-0.02 / 0.4)
    B, T = 4000, 200
    eps = torch.randn(B, 2)
    xs = []
    for _ in range(T):
        eps = ar1_noise(eps, rho, torch.zeros(B, dtype=torch.bool))
        xs.append(eps)
    x = torch.stack(xs)  # (T, B, 2)
    assert abs(x.var().item() - 1.0) < 0.03
    lag1 = (x[1:] * x[:-1]).mean().item()
    assert abs(lag1 - rho) < 0.02
    # rho = 0 is white noise.
    w = torch.stack([ar1_noise(eps, 0.0, torch.zeros(B, dtype=torch.bool)) for _ in range(50)])
    assert abs((w[1:] * w[:-1]).mean().item()) < 0.02


def test_ar1_noise_restarts_at_episode_starts():
    from distributions import ar1_noise

    torch.manual_seed(0)
    prev = torch.full((2000, 2), 3.0)
    reset = torch.zeros(2000, dtype=torch.bool)
    reset[:1000] = True
    out = ar1_noise(prev, 0.99, reset)
    assert abs(out[:1000].mean().item()) < 0.1  # fresh N(0, 1)
    assert out[1000:].mean().item() > 2.5  # carried over


def test_sample_with_noise_keeps_the_policy_marginal():
    from distributions import bounded_normal, sample_with_noise

    torch.manual_seed(0)
    x = torch.randn(1, 4).repeat(20000, 1)
    dist = bounded_normal(x, 0.1, 1.0)
    a = sample_with_noise(dist, torch.randn(20000, 2))
    b = dist.rsample()
    assert torch.allclose(a.mean(0), b.mean(0), atol=0.03)
    assert torch.allclose(a.std(0), b.std(0), atol=0.03)


def test_agent_act_carries_correlated_noise_only_when_sampling():
    from test_seq_prio_latent import _tiny_config

    from dreamer import Dreamer
    import gymnasium as gym
    import numpy as np

    torch.manual_seed(0)
    cfg = _tiny_config()
    cfg.explore_noise.tau = 0.4
    obs_space = gym.spaces.Dict({"image": gym.spaces.Box(0, 255, (32, 32, 3), dtype=np.uint8)})
    act_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    agent = Dreamer(cfg, obs_space, act_space).to("cpu")
    assert abs(agent.explore_rho - math.exp(-0.05)) < 1e-9
    B = 256
    state = agent.get_initial_state(B)
    obs = {"image": torch.zeros(B, 32, 32, 3, dtype=torch.uint8), "is_first": torch.zeros(B, 1, dtype=torch.bool)}
    noises = []
    for _ in range(30):
        _, state = agent.act(dict(obs), state)
        noises.append(state["noise"].clone())
    n = torch.stack(noises)
    lag1 = (n[1:] * n[:-1]).mean().item() / n.var().item()
    assert lag1 > 0.85  # correlated (rho = 0.95)
    # eval=True: the mode, no noise state.
    _, s_eval = agent.act(dict(obs), agent.get_initial_state(B), eval=True)
    assert "noise" not in s_eval.keys()
    # Default config: white noise, no noise state.
    plain = Dreamer(_tiny_config(), obs_space, act_space).to("cpu")
    assert plain.explore_rho == 0.0
    _, s_plain = plain.act(dict(obs), plain.get_initial_state(B))
    assert "noise" not in s_plain.keys()


# ---------------------------------------------------------------------------
# Event-anchored replay
# ---------------------------------------------------------------------------


def _event_buffer(envs=4, rows=200, batch_size=40, batch_length=8, terminal_frac=0.25, contact_frac=0.65):
    from buffer import PrioritizedBuffer

    config = SimpleNamespace(
        device="cpu",
        storage_device="cpu",
        batch_size=batch_size,
        batch_length=batch_length,
        max_size=envs * rows,
        mirror=False,
        mirror_opp_warm_start=False,
        aligned_opponent_action=True,
        slice_sampling="crossing",
        prioritized=SimpleNamespace(
            alpha=1.0, beta=0.0, baseline_priority=1.0, mode="events",
            events=SimpleNamespace(terminal_frac=terminal_frac, contact_frac=contact_frac, key="event", min_offset=2),
        ),
    )
    return PrioritizedBuffer(config)


def _add_event_rows(buffer, start, count, envs=4, contact_every=37, contact_len=3, term_every=97):
    for t in range(start, start + count):
        contact = (t % contact_every) < contact_len
        term = t % term_every == term_every - 1
        row = {
            "t": torch.full((envs, 1), float(t)),
            "action": torch.zeros(envs, 2),
            "opponent_action": torch.zeros(envs, 2),
            "policy": torch.zeros(envs, 1),
            "opponent": torch.zeros(envs, 1),
            "reward": torch.zeros(envs, 1),
            "opponent_reward": torch.zeros(envs, 1),
            "event": torch.full((envs, 1), float(contact)),
            "is_first": torch.full((envs, 1), t % term_every == 0),
            "is_terminal": torch.full((envs, 1), term),
            "is_last": torch.full((envs, 1), term),
            "stoch": torch.zeros(envs, 1),
            "deter": torch.zeros(envs, 1),
            "episode": torch.full((envs,), t // term_every, dtype=torch.int64),
        }
        buffer.add_transition(TensorDict(row, batch_size=[envs]))


def test_event_anchors_are_onsets_and_terminals():
    buf = _event_buffer(rows=400)
    _add_event_rows(buf, 0, 300)
    kind = buf._ev_kind[:300, 0]
    t = torch.arange(300)
    assert torch.equal(kind == 2, t % 97 == 96)
    onsets = (t % 37 == 0) & ~(t % 97 == 96)
    assert torch.equal(kind == 1, onsets)  # one anchor per 3-step touch


def test_event_windows_contain_their_event_at_the_set_shares():
    torch.manual_seed(0)
    buf = _event_buffer()
    _add_event_rows(buf, 0, 500)  # 200 rows capacity: wrapped
    n_term = n_cont = 0
    for _ in range(100):
        data, index, _, _ = buf.sample()
        t = data["t"][..., 0]
        assert torch.all(t[:, 1:] - t[:, :-1] == 1)  # contiguous, never across the seam
        kind = index.items["kind"]
        term_in = data["is_terminal"][..., 0].any(1)
        cont_in = data["event"][..., 0].any(1)
        assert torch.all(term_in[kind == 2]) and torch.all(cont_in[kind == 1])
        n_term += int((kind == 2).sum())
        n_cont += int((kind == 1).sum())
    assert n_term == 100 * 10 and n_cont == 100 * 26  # round(40 * 0.25), round(40 * 0.65)


def test_event_share_falls_back_to_uniform_without_events():
    buf = _event_buffer()
    _add_event_rows(buf, 0, 100, contact_len=0, term_every=10_000)
    data, index, _, _ = buf.sample()
    assert torch.all(index.items["kind"] == 0) and data["t"].shape[0] == 40


def test_event_buffer_save_load_rebuilds_the_anchors(tmp_path):
    buf = _event_buffer()
    _add_event_rows(buf, 0, 500)
    assert buf.save(tmp_path / "rb")
    other = _event_buffer()
    other.load(tmp_path / "rb")
    assert torch.equal((buf._ev_kind == 2), (other._ev_kind == 2))
    # Onsets agree except possibly at the ring seam.
    diff = (buf._ev_kind == 1) != (other._ev_kind == 1)
    assert int(diff.sum()) <= buf._ev_kind.shape[1]
    data, index, _, _ = other.sample()
    assert torch.all(data["is_terminal"][..., 0].any(1)[index.items["kind"] == 2])
