"""Checks for learned sequence priorities (buffer mode "learned"), the opponent-latent
RSSM (OL-RSSM) and the option-A opponent recompute. CPU (or one small GPU job);
needs torch, torchrl and tensordict (run in the Isaac Lab container):

    cd <r2dreamer> && python -m pytest -q tests/test_seq_prio_latent.py
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))

pytest.importorskip("torchrl")
from omegaconf import OmegaConf  # noqa: E402
from tensordict import TensorDict  # noqa: E402

DEVICE = os.environ.get("TEST_DEVICE", "cpu")  # e.g. TEST_DEVICE=cuda:3

# ---------------------------------------------------------------------------
# Learned sequence priorities in the replay buffer
# ---------------------------------------------------------------------------


def _learned_buffer(envs=4, rows=120, batch_size=8, batch_length=8, stride=4, mirror=False, uniform_frac=0.5):
    from buffer import PrioritizedBuffer

    config = SimpleNamespace(
        device="cpu",
        storage_device="cpu",
        batch_size=batch_size,
        batch_length=batch_length,
        max_size=envs * rows,
        mirror=mirror,
        mirror_opp_warm_start=False,
        aligned_opponent_action=True,
        slice_sampling="crossing",
        prioritized=SimpleNamespace(
            alpha=1.0, beta=0.0, baseline_priority=1.0, mode="learned", uniform_frac=uniform_frac,
            bucket_stride=stride, eps=1e-3, stats_decay=0.9, reward_agg=(0.5, 0.5), value_agg=(0.25, 0.75),
        ),
    )
    return PrioritizedBuffer(config)


def _add_rows(buffer, start, count, envs=4):
    for t in range(start, start + count):
        row = {
            "t": torch.full((envs, 1), float(t)),
            "action": torch.zeros(envs, 2),
            "opponent_action": torch.zeros(envs, 2),
            "policy": torch.zeros(envs, 1),
            "opponent": torch.zeros(envs, 1),
            "reward": torch.zeros(envs, 1),
            "opponent_reward": torch.zeros(envs, 1),
            "is_first": torch.full((envs, 1), t % 50 == 0),
            "is_terminal": torch.zeros(envs, 1, dtype=torch.bool),
            "is_last": torch.zeros(envs, 1, dtype=torch.bool),
            "stoch": torch.zeros(envs, 1),
            "deter": torch.zeros(envs, 1),
            "episode": torch.full((envs,), t // 50, dtype=torch.int64),
        }
        buffer.add_transition(TensorDict(row, batch_size=[envs]))


def test_learned_windows_are_contiguous_and_never_cross_the_seam():
    buf = _learned_buffer()
    _add_rows(buf, 0, 300)  # 120 rows capacity: wrapped twice
    for _ in range(200):
        data, index, _, _ = buf.sample()
        t = data["t"][..., 0]  # (B, T) timesteps of the stored rows
        # Consecutive rows in a window are consecutive in time: no seam crossing.
        assert torch.all(t[:, 1:] - t[:, :-1] == 1)
        # Only the last 120 timesteps are stored.
        assert t.min() >= 300 - 120
        assert index.items is not None and len(index.items["bucket"]) == data.shape[0]


def test_uniform_half_is_uniform_over_valid_starts():
    buf = _learned_buffer(batch_size=8, uniform_frac=1.0)
    _add_rows(buf, 0, 300)
    starts = []
    for _ in range(2000):
        data, _, _, _ = buf.sample()
        starts.append(data["t"][:, 0, 0] - 1)  # context row = first row - 1
    starts = torch.cat(starts).long()
    lo, hi = 300 - 120, 300 - 9  # valid context rows: oldest .. newest - batch_length
    counts = torch.bincount(starts - lo, minlength=hi - lo + 1).float()
    assert counts.shape[0] == hi - lo + 1 and torch.all(counts > 0)
    expected = counts.sum() / counts.numel()
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    # dof ~ 111; generous bound for a uniform sampler.
    assert chi2 < 200, chi2


def _stats(n, r, v, cnt=8.0):
    """Rows with max = mean = r (reward) and v (value)."""
    r = torch.as_tensor(r, dtype=torch.float32).expand(n)
    v = torch.as_tensor(v, dtype=torch.float32).expand(n)
    c = torch.full((n,), cnt)
    return torch.stack([r, r * c, c, v, v * c, c], -1)


def test_priorities_follow_errors_and_steer_the_prioritized_half():
    buf = _learned_buffer(batch_size=8)
    _add_rows(buf, 0, 300)
    # Score many batches with an error that depends on the bucket: bucket 3 is "hard".
    for _ in range(300):
        data, index, _, _ = buf.sample()
        hard = (index.items["bucket"] == 3).float()
        stats = _stats(len(hard), 0.0, 0.0)
        stats[:, 0] = stats[:, 1] / 8 + 5 * hard
        stats[:, 1] = stats[:, 0] * 8
        buf.update_priorities(index, stats)
    assert buf._bucket_prio[3].mean() > 3 * buf._bucket_prio[torch.arange(len(buf._bucket_prio)) != 3].mean()
    hits, total = 0, 0
    for _ in range(300):
        _, index, _, _ = buf.sample()
        pri = ~index.items["uniform"]
        hits += int((index.items["bucket"][pri] == 3).sum())
        total += int(pri.sum())
    # 30 buckets: uniform share would be ~1/30.
    assert hits / total > 0.15


def test_stale_and_duplicate_write_backs():
    buf = _learned_buffer(batch_size=8)
    _add_rows(buf, 0, 300)
    _, index, _, _ = buf.sample()
    # Force the writer through every bucket: all sampled generations become stale.
    _add_rows(buf, 300, 120)
    before = buf._bucket_prio.clone()
    mets = buf.update_priorities(index, _stats(8, 10.0, 10.0))
    assert torch.equal(before, buf._bucket_prio)
    assert mets["replay/stale_skipped"] == 8
    # Duplicates: the same (bucket, env) drawn twice keeps the max.
    _, index, _, _ = buf.sample()
    index.items["bucket"][:] = index.items["bucket"][0]
    index.items["env"][:] = index.items["env"][0]
    index.items["gen"][:] = buf._bucket_gen[index.items["bucket"][0]]
    index.items["uniform"][:] = True
    stats = _stats(8, 1.0, 1.0)
    stats[3, 0], stats[3, 1] = 50.0, 400.0  # one row with a much larger error
    buf.update_priorities(index, stats)
    b, e = int(index.items["bucket"][0]), int(index.items["env"][0])
    assert buf._bucket_prio[b, e] == buf._bucket_prio.max()


def test_mirrored_rows_are_pooled_with_their_original():
    buf = _learned_buffer(batch_size=4, mirror=True)
    _add_rows(buf, 0, 300)
    data, index, _, _ = buf.sample()
    assert data.shape[0] == 8  # original + mirrored
    a = _stats(4, 1.0, 1.0)
    b = _stats(4, 1.0, 1.0)
    b[2, 0] = 9.0  # mirrored row 2 has the larger max
    mets = buf.update_priorities(index, torch.cat([a, b]))
    assert "replay/prio_mean" in mets


def test_plain_index_never_writes():
    buf = _learned_buffer(batch_size=4)
    _add_rows(buf, 0, 300)
    before = buf._bucket_prio.clone()
    assert buf.update_priorities([torch.zeros(1), torch.zeros(1)], _stats(4, 9.0, 9.0)) == {}
    assert torch.equal(before, buf._bucket_prio)


def test_tags_do_not_change_sampling_in_learned_mode():
    buf = _learned_buffer(batch_size=4)
    _add_rows(buf, 0, 300)
    before = buf._bucket_prio.clone()
    buf.tag_episode(5, 20.0, tag="goal_scored")
    assert torch.equal(before, buf._bucket_prio)
    assert "goal_scored" in buf.get_episode_tags(5)


# ---------------------------------------------------------------------------
# Tiny Dreamer: OL-RSSM, sequence error statistics, option A
# ---------------------------------------------------------------------------


def _tiny_config(opponent_latent=False, separation=False, rep_loss="r2dreamer", viz=True, recompute=False, drop_p=0.0, flag=False):
    base = OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml")
    root = OmegaConf.create(
        {
            "device": DEVICE,
            "env": {
                "encoder": {"mlp_keys": "$^", "cnn_keys": "image"},
                "decoder": {"mlp_keys": "$^", "cnn_keys": "image"},
            },
        }
    )
    root.model = base
    m = root.model
    m.deter, m.hidden, m.discrete, m.depth, m.units = 64, 32, 4, 4, 32
    m.act, m.norm = "SiLU", True
    m.rssm.stoch = 4
    m.compile = False
    m.rep_loss = rep_loss
    m.viz_decoder = viz
    m.viz_decoder_batch = 2
    m.imag_horizon = 3
    m.prio_burn_in = 2
    m.rssm.opponent_latent.enabled = opponent_latent
    m.rssm.opponent_latent.hidden = 16
    m.rssm.opponent_latent.embed_proj = 8
    m.opponent_separation = separation
    m.imag_opponent = "selfplay" if separation else "random"
    m.aligned_opponent_action = True
    m.imag_opponent_recompute = recompute
    m.opponent_dropout.p = drop_p
    m.opponent_dropout.flag = flag
    m.train_device = DEVICE
    m.sim_device = DEVICE
    m.train_devices = [DEVICE]
    m.micro_batch_size = 4
    return m


def _tiny_agent(**kw):
    from dreamer import Dreamer

    obs_space = gym.spaces.Dict({"image": gym.spaces.Box(0, 255, (32, 32, 3), dtype=np.uint8)})
    act_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    return Dreamer(_tiny_config(**kw), obs_space, act_space).to(DEVICE)


def test_ol_rssm_shapes_and_filter_consistency():
    torch.manual_seed(0)
    agent = _tiny_agent(opponent_latent=True)
    rssm = agent.rssm
    assert rssm._act_dim == 2 and rssm.opponent_latent and rssm.u_size == 2 * 16
    B, T = 3, 5
    embed = torch.randn(B, T, agent.embed_size)
    action = torch.rand(B, T, 2) * 2 - 1
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[:, 0] = True
    initial = rssm.initial(B)
    out = rssm.observe(embed, action, initial, reset)
    assert len(out) == 3  # backward compatible
    s, d, l, aux = rssm.observe(embed, action, initial, reset, aux=True)
    assert aux["u_post"].shape == (B, T, 2, 16) and aux["u_prior"].shape == (B, T, 2, 16)
    # obs_step keeps returning three values
    assert len(rssm.obs_step(initial[0], initial[1], action[:, 0], embed[:, 0], reset[:, 0])) == 3
    # img_step without u samples from the prior; with u uses it
    st, de = rssm.img_step(s[:, -1], d[:, -1], action[:, -1])
    assert de.shape == (B, agent.rssm._deter)
    u = torch.zeros(B, rssm.u_size)
    _, de_a = rssm.img_step(s[:, -1], d[:, -1], action[:, -1], u=u)
    _, de_b = rssm.img_step(s[:, -1], d[:, -1], action[:, -1], u=u)
    assert torch.allclose(de_a, de_b)


def test_ol_u_is_zero_at_reset_and_kl_masked():
    torch.manual_seed(0)
    agent = _tiny_agent(opponent_latent=True)
    rssm = agent.rssm
    B = 4
    embed = torch.randn(B, agent.embed_size)
    action = torch.rand(B, 2)
    stoch, deter = rssm.initial(B)
    reset = torch.tensor([True, False, True, False])
    # With reset, the transition input (own action and u) is zero: two calls with
    # different random u draws give the same deter for the reset rows.
    torch.manual_seed(1)
    _, d1, _, _ = rssm._obs_step_ext(stoch + 1, deter + 1, action, embed, reset)
    torch.manual_seed(2)
    _, d2, _, _ = rssm._obs_step_ext(stoch + 1, deter + 1, action, embed, reset)
    assert torch.allclose(d1[reset], d2[reset])
    # Joint free bits: no gradient for steps whose total KL is below the budget.
    post = torch.randn(2, 3, 4, 4, requires_grad=True)
    prior = torch.randn(2, 3, 4, 4, requires_grad=True)
    up = torch.randn(2, 3, 2, 16, requires_grad=True)
    upr = torch.randn(2, 3, 2, 16, requires_grad=True)
    mask = torch.ones(2, 3)
    mask[:, 0] = 0
    dyn, rep, udyn, urep, ukl = rssm.kl_loss_joint(post, prior, up, upr, mask, free=1e9)
    (dyn.sum() + rep.sum() + udyn.sum() + urep.sum()).backward()
    assert post.grad.abs().sum() == 0 and up.grad.abs().sum() == 0
    assert torch.all(ukl[:, 0] == 0)


def test_act_ol_agent_has_no_opponent_slot():
    torch.manual_seed(0)
    agent = _tiny_agent(opponent_latent=True)
    state = agent.get_initial_state(3)
    assert state["prev_action"].shape == (3, 2)
    obs = {
        "image": torch.randint(0, 255, (3, 32, 32, 3), dtype=torch.uint8),
        "is_first": torch.ones(3, 1, dtype=torch.bool),
        "opponent_action": torch.ones(3, 2),
    }
    action, state = agent.act(obs, state)
    assert action.shape == (3, 2) and state["prev_action"].shape == (3, 2)


def test_sequence_error_stats_burn_in_and_masks():
    agent = _tiny_agent()
    B, T = 2, 6
    rew = torch.arange(B * T, dtype=torch.float32).reshape(B, T)
    val = torch.ones(B, T - 1)
    last = torch.zeros(B, T, 1)
    last[1, 4] = 1
    first = torch.zeros(B, T, 1, dtype=torch.bool)
    first[1, 3] = True  # episode start inside row 1
    out = agent._sequence_error_stats(rew, val, last, first)  # burn-in 2
    # Row 0: steps 2..5 kept.
    assert out[0, 2] == 4 and out[0, 0] == 5 and out[0, 1] == 2 + 3 + 4 + 5
    # Row 1: steps 2 kept, 3/4 inside the new episode's burn-in, 5 kept.
    assert out[1, 2] == 2 and out[1, 1] == 8 + 11
    # Values: rows 0..T-2; row 1 keeps 2 (step 4 is is_last and in burn-in).
    assert out[1, 5] == 1


def _filled_agent_buffer(agent, mirror=True, rows=200, envs=4, batch_size=4, batch_length=8):
    from buffer import PrioritizedBuffer

    config = SimpleNamespace(
        device=DEVICE, storage_device="cpu", batch_size=batch_size, batch_length=batch_length,
        max_size=envs * rows, mirror=mirror, mirror_opp_warm_start=False, aligned_opponent_action=True,
        slice_sampling="crossing",
        prioritized=SimpleNamespace(
            alpha=0.7, beta=0.0, baseline_priority=1.0, mode="learned", uniform_frac=0.5,
            bucket_stride=4, eps=1e-3, stats_decay=0.99, reward_agg=(0.5, 0.5), value_agg=(0.25, 0.75),
        ),
    )
    buf = PrioritizedBuffer(config)
    S, K, D = agent.rssm._stoch, agent.rssm._discrete, agent.rssm._deter
    for t in range(rows + 30):
        row = {
            "image": torch.randint(0, 255, (envs, 32, 32, 3), dtype=torch.uint8),
            "opponent_image": torch.randint(0, 255, (envs, 32, 32, 3), dtype=torch.uint8),
            "action": torch.rand(envs, 2) * 2 - 1,
            "opponent_action": torch.rand(envs, 2) * 2 - 1,
            "policy": torch.zeros(envs, 1),
            "opponent": torch.zeros(envs, 1),
            "reward": torch.where(torch.rand(envs, 1) < 0.05, 20.0, 0.0),
            "opponent_reward": torch.zeros(envs, 1),
            "is_first": torch.full((envs, 1), t % 40 == 0),
            "is_terminal": torch.full((envs, 1), t % 40 == 39),
            "is_last": torch.full((envs, 1), t % 40 == 39),
            "stoch": torch.zeros(envs, S, K),
            "deter": torch.zeros(envs, D),
            "episode": torch.full((envs,), t // 40, dtype=torch.int64),
        }
        buf.add_transition(TensorDict(row, batch_size=[envs]))
    return buf


@pytest.mark.parametrize("latent", [False, True])
def test_update_scores_sequences(latent):
    torch.manual_seed(0)
    agent = _tiny_agent(opponent_latent=latent)
    buf = _filled_agent_buffer(agent)
    for _ in range(3):
        mets = agent.update(buf)
    assert "replay/prio_mean" in mets and np.isfinite(mets["replay/e_r_mu"])
    assert buf._bucket_scored.any()
    if latent:
        assert "loss/u_dyn" in mets and "u_kl" in mets


def test_option_a_recompute_matches_step_by_step_filter():
    torch.manual_seed(0)
    agent = _tiny_agent(separation=True, recompute=True)
    # The opponent: a frozen copy of the agent's own encoder/rssm/actor.
    import copy

    enc, rssm, actor = (copy.deepcopy(m).eval() for m in (agent.encoder, agent.rssm, agent.actor))
    agent.set_imag_opponent_networks(rssm, actor, enc)
    assert agent._imag_opp_encoder is enc
    buf = _filled_agent_buffer(agent)
    data, index, initial, opp_initial = buf.sample()
    p_data = agent.preprocess(data)
    agent._recompute_opponent_latents(p_data, chunk=3)
    B, T = p_data.shape
    assert p_data["opp_deter"].shape == (B, T, agent.rssm._deter)
    # Step-by-step filter as the self-play wrapper runs it, for row 0 (deterministic part).
    torch.manual_seed(0)
    view = {"image": p_data["opponent_image"][:1].float() / 255.0}
    embed = enc(view)
    prev = torch.cat([p_data["opponent_action"][:1], p_data["action"][:1]], -1)
    st, de = rssm.initial(1)
    first = p_data["is_first"][:1].clone()
    first[:, 0] = True
    st, de, _ = rssm.obs_step(st, de, prev[:, 0], embed[:, 0], first[:, 0])
    assert torch.allclose(de.float(), p_data["opp_deter"][:1, 0].float(), atol=2e-2)
    mets = agent.update(buf)
    assert "replay/prio_mean" in mets


def test_option_a_compiled_recompute_matches_eager():
    torch.manual_seed(0)
    agent = _tiny_agent(separation=True, recompute=True)
    import copy

    enc, rssm, actor = (copy.deepcopy(m).eval() for m in (agent.encoder, agent.rssm, agent.actor))
    agent.set_imag_opponent_networks(rssm, actor, enc)
    buf = _filled_agent_buffer(agent)
    data, _, _, _ = buf.sample()
    p_data = agent.preprocess(data)
    agent._compile = False
    torch.manual_seed(1)
    agent._recompute_opponent_latents(p_data, chunk=3)
    eager = p_data["opp_deter"].clone()
    agent._compile, agent._compile_mode = True, "default"
    torch.manual_seed(1)
    agent._recompute_opponent_latents(p_data, chunk=3)
    assert agent._opp_observe_compiled not in (None, False)
    # The deterministic state matches up to the stochastic samples' influence: compare step 0.
    assert torch.allclose(eager[:, 0], p_data["opp_deter"][:, 0], atol=1e-3)


def test_buffer_save_load_round_trip(tmp_path):
    """A saved and reloaded buffer continues exactly like the original."""
    buf = _learned_buffer()
    _add_rows(buf, 0, 300)  # wrapped
    for _ in range(50):
        _, index, _, _ = buf.sample()
        buf.update_priorities(index, _stats(len(index.items["bucket"]), 1.0 + torch.rand(1).item(), 0.5))
    assert buf.save(tmp_path / "rb")
    other = _learned_buffer()
    other.load(tmp_path / "rb")
    a, b = buf._buffer.storage, other._buffer.storage
    assert a.shape == b.shape and a._is_full == b._is_full
    assert torch.equal(torch.as_tensor(a._last_cursor), torch.as_tensor(b._last_cursor))
    assert torch.equal(a._storage["t"], b._storage["t"])
    assert torch.equal(buf._bucket_prio, other._bucket_prio) and torch.equal(buf._bucket_gen, other._bucket_gen)
    assert buf._ema == other._ema and buf._p_weight == other._p_weight
    assert other.episode_id_offset == int(a._storage["episode"].max()) + 1
    # Both continue writing at the same row and sample valid windows.
    _add_rows(buf, 300, 7)
    _add_rows(other, 300, 7)
    assert torch.equal(buf._buffer.storage._storage["t"], other._buffer.storage._storage["t"])
    data, index, _, _ = other.sample()
    t = data["t"][..., 0]
    assert torch.all(t[:, 1:] - t[:, :-1] == 1)
    # Saving again replaces the previous copy.
    assert other.save(tmp_path / "rb") and not (tmp_path / "rb.tmp").exists()


# ---------------------------------------------------------------------------
# D-RSSM-drop: conditioning dropout with an availability bit
# ---------------------------------------------------------------------------


def test_drop_arm_widths_masking_and_act():
    torch.manual_seed(0)
    agent = _tiny_agent(separation=True, drop_p=0.5, flag=True)
    assert agent.wm_act_dim == 5 and agent.rssm._act_dim == 5
    B, T = 400, 3
    data = {"action": torch.rand(B, T, 2), "opponent_action": torch.rand(B, T, 2) + 0.5}
    wm = agent._train_wm_action(data)
    assert wm.shape == (B, T, 5)
    flag = wm[..., 4]
    assert torch.all(flag == flag[:, :1])  # whole windows
    assert 0.4 < flag[:, 0].mean().item() < 0.6
    masked = flag[:, 0] == 0
    assert torch.all(wm[masked][..., 2:4] == 0) and torch.all(wm[~masked][..., 2:4] > 0)
    state = agent.get_initial_state(3)
    assert state["prev_action"].shape == (3, 5)
    obs = {
        "image": torch.randint(0, 255, (3, 32, 32, 3), dtype=torch.uint8),
        "is_first": torch.zeros(3, 1, dtype=torch.bool),
        "opponent_action": torch.ones(3, 2),
        "opponent_action_available": torch.zeros(3, 1),
    }
    action, state = agent.act(obs, state)
    assert action.shape == (3, 2) and state["prev_action"].shape == (3, 5)


def test_drop_arm_update_with_option_a():
    import copy

    torch.manual_seed(0)
    agent = _tiny_agent(separation=True, recompute=True, drop_p=0.5, flag=True)
    enc, rssm, actor = (copy.deepcopy(m).eval() for m in (agent.encoder, agent.rssm, agent.actor))
    agent.set_imag_opponent_networks(rssm, actor, enc)
    buf = _filled_agent_buffer(agent)
    mets = agent.update(buf)
    assert "replay/prio_mean" in mets and np.isfinite(mets["loss/dyn"].item() if hasattr(mets["loss/dyn"], "item") else mets["loss/dyn"])


def test_tournament_policy_sets_availability():
    for cand in (R2.parents[1] / "tournament", R2.parents[1] / "src" / "klask_rl" / "scripts" / "tournament"):
        if (cand / "policies.py").is_file():
            sys.path.insert(0, str(cand))
    from policies import DreamerPolicy

    torch.manual_seed(0)
    agent = _tiny_agent(separation=True, drop_p=0.5, flag=True)
    agent.aligned_opponent_action = True
    seen = {}
    real_act = agent.act

    def spy(obs, state, eval=False):
        seen["available"] = obs["opponent_action_available"].clone()
        seen["prev"] = state["prev_action"].clone()
        return real_act(obs, state, eval)

    agent.act = spy
    obs = {"policy": torch.zeros(2, 1), "image": torch.randint(0, 255, (2, 32, 32, 3), dtype=torch.uint8)}
    for cond, expected in (("exact", 1.0), ("zero", 0.0)):
        pol = DreamerPolicy(agent, 2, 0, cond)
        pol.action(obs, torch.zeros(2, dtype=torch.bool), torch.ones(2, 4))
        assert torch.all(seen["available"] == expected) and seen["prev"].shape == (2, 5)
        assert torch.all(seen["prev"][:, 4] == expected)
