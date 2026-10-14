"""Checks for shared-world imagination (model.imag_opponent_world, branch shared-imag, 2026-10-11):
"separate" (default) is unchanged, "shared" feeds the imagined opponent our decoded state from its
seat (signed-permutation seat map), shapes, a whole update, and the configuration errors.
CPU; needs torch, torchrl and tensordict (run in the Isaac Lab container):

    cd <r2dreamer> && CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_shared_imag.py
"""

import copy
import os
import sys
import types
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

DEVICE = os.environ.get("TEST_DEVICE", "cpu")
# KLASK seat map of the 12 basic state values (own peg, other peg, ball; x/y position and velocity):
# swap the pegs, negate everything (opponent_seat_map in klask_rl_observations_cfg.py).
INDEX = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]
SIGN = [-1.0] * 12


def _seat(x):
    return x[..., INDEX] * torch.tensor(SIGN)


# ---------------------------------------------------------------------------
# A tiny state-based agent (env.state_only layout: "policy" and "opponent", 12 values each)
# ---------------------------------------------------------------------------


def _config(world="separate", recompute=True, separation=True, rep_loss="dreamer", image=False, compile=False):
    base = OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml")
    keys = {"mlp_keys": "$^", "cnn_keys": "image"} if image else {"mlp_keys": "^policy$", "cnn_keys": "$^"}
    root = OmegaConf.create({"device": DEVICE, "env": {"encoder": dict(keys), "decoder": dict(keys)}})
    root.model = base
    m = root.model
    m.deter, m.hidden, m.discrete, m.depth, m.units = 64, 32, 4, 4, 32
    m.act, m.norm = "SiLU", True
    m.rssm.stoch = 4
    m.compile = compile
    m.compile_mode = "default"
    m.rep_loss = rep_loss
    m.viz_decoder = False
    m.imag_horizon = 4
    m.prio_burn_in = 2
    m.opponent_separation = separation
    m.imag_opponent = "selfplay" if separation else "random"
    m.aligned_opponent_action = True
    m.imag_opponent_recompute = recompute
    m.imag_opponent_world = world
    m.train_device = DEVICE
    m.sim_device = DEVICE
    m.train_devices = [DEVICE]
    m.micro_batch_size = 8
    return m


def _agent(seed=0, view=True, **kw):
    from dreamer import Dreamer

    torch.manual_seed(seed)
    box = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    spaces = {"policy": box, "opponent": box}
    if kw.get("image"):
        spaces["image"] = gym.spaces.Box(0, 255, (32, 32, 3), dtype=np.uint8)
    act_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    agent = Dreamer(_config(**kw), gym.spaces.Dict(spaces), act_space).to(DEVICE)
    if agent.opponent_separation:
        # The opponent = frozen copies of the agent's own modules (as at a 'latest' rotation).
        enc, rssm, actor = (copy.deepcopy(mod).eval() for mod in (agent.encoder, agent.rssm, agent.actor))
        agent.set_imag_opponent_networks(rssm, actor, enc)
    if view and agent._imag_opp_world == "shared":
        agent.set_imag_opponent_view({"policy": (INDEX, SIGN)})
    return agent


def _buffer(agent, envs=4, rows=200, batch_size=4, batch_length=8, mirror=True):
    """Prioritized buffer (mode learned, mirrored rows) with synthetic rows of plausible size in units;
    the stored opponent state is the seat map of the player state (as in the env)."""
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
    g = torch.Generator().manual_seed(123)
    for t in range(rows + 30):
        pol = torch.randn(envs, 12, generator=g) * 0.5
        row = {
            "policy": pol,
            "opponent": _seat(pol),
            "action": torch.rand(envs, 2, generator=g) * 2 - 1,
            "opponent_action": torch.rand(envs, 2, generator=g) * 2 - 1,
            "reward": torch.where(torch.rand(envs, 1, generator=g) < 0.05, 20.0, 0.0),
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


def _start(agent, B=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    S, K, D = agent.rssm._stoch, agent.rssm._discrete, agent.rssm._deter
    stoch = torch.nn.functional.one_hot(torch.randint(0, K, (B, S), generator=g), K).float()
    return stoch.to(DEVICE), (torch.randn(B, D, generator=g) * 0.1).to(DEVICE)


def _imagine(agent, H=5, B=6, **kw):
    return agent._imagine_with_modules(
        _start(agent, B, 1), H, agent._frozen_rssm, agent._frozen_actor, agent._imag_opp_rssm, agent._imag_opp_actor,
        opp_start=_start(agent, B, 2), decoder=agent.decoder, imag_opp_encoder=agent._imag_opp_encoder, **kw,
    )


# The self-play imagination loop of r2dreamer fb24636 (before shared-imag), verbatim: the reference
# that "separate" must reproduce bit for bit (same random draws in the same order).
@torch.no_grad()
def _reference_imagine(self, start, imag_horizon, frozen_rssm, frozen_actor, imag_opp_rssm=None, imag_opp_actor=None,
                       opp_start=None, **_unused):
    feats = []
    actions = []
    stoch, deter = start
    B = stoch.shape[0]
    selfplay = self.opponent_separation and self._imag_opponent == "selfplay"
    if selfplay:
        if opp_start is not None:
            opp_stoch, opp_deter = opp_start
        else:
            opp_stoch, opp_deter = imag_opp_rssm.initial(B)
        opp_prev_action = torch.zeros(B, imag_opp_rssm._act_dim, device=stoch.device)
    for _ in range(imag_horizon):
        feat = frozen_rssm.get_feat(stoch, deter)
        player_action = frozen_actor(feat).rsample()
        feats.append(feat)
        actions.append(player_action)
        if self.opponent_separation:
            if selfplay:
                opp_feat = imag_opp_rssm.get_feat(opp_stoch, opp_deter)
                opp_action = imag_opp_actor(opp_feat).rsample()
                wm_action = torch.cat(
                    [player_action, self._opponent_input(opp_action, torch.ones_like(opp_action[..., :1]))], dim=-1
                )
                opp_prev_action = self._with_known_flag(imag_opp_rssm, torch.cat([opp_action, player_action], dim=-1))
                opp_stoch, opp_deter = imag_opp_rssm.img_step(opp_stoch, opp_deter, opp_prev_action)
            else:
                opp_action = self._get_imag_opponent_action(feat, player_action)
                known = torch.full_like(opp_action[..., :1], float(self._imag_opponent != "zero"))
                wm_action = torch.cat([player_action, self._opponent_input(opp_action, known)], dim=-1)
        else:
            wm_action = player_action
        stoch, deter = frozen_rssm.img_step(stoch, deter, wm_action)
    return torch.stack(feats, dim=1), torch.stack(actions, dim=1)


# ---------------------------------------------------------------------------
# "separate" is unchanged
# ---------------------------------------------------------------------------


def test_default_world_is_separate():
    assert OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml").imag_opponent_world == "separate"
    assert _agent()._imag_opp_world == "separate"


@pytest.mark.parametrize("separation", [True, False])
def test_separate_imagination_is_bit_identical_to_the_reference(separation):
    agent = _agent(separation=separation, recompute=separation)
    torch.manual_seed(7)
    feats, acts = _imagine(agent)
    torch.manual_seed(7)
    ref_feats, ref_acts = _reference_imagine(
        agent, _start(agent, 6, 1), 5, agent._frozen_rssm, agent._frozen_actor, agent._imag_opp_rssm,
        agent._imag_opp_actor, opp_start=_start(agent, 6, 2),
    )
    assert torch.equal(feats, ref_feats) and torch.equal(acts, ref_acts)


def test_separate_updates_are_bit_identical_to_the_reference():
    """Two identical agents and buffers, three updates each (option A, mirrored rows): the agent
    running the fb24636 imagination loop and the current one end with identical weights."""
    a, b = _agent(seed=0), _agent(seed=0)
    a._imagine_with_modules = types.MethodType(_reference_imagine, a)
    buf_a, buf_b = _buffer(a), _buffer(b)
    for k in range(3):
        torch.manual_seed(100 + k)
        mets_a = a.update(buf_a)
        torch.manual_seed(100 + k)
        mets_b = b.update(buf_b)
        assert float(mets_a["opt/loss"]) == float(mets_b["opt/loss"])
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), name


# ---------------------------------------------------------------------------
# "shared": the opponent observes our decoded state from its seat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", ["separate", "shared"])
def test_imagination_shapes(world):
    agent = _agent(world=world)
    feats, acts = _imagine(agent, H=5, B=6)
    assert feats.shape == (6, 5, agent.rssm.feat_size) and acts.shape == (6, 5, 2)
    assert torch.isfinite(feats).all() and torch.isfinite(acts).all()


def test_shared_world_feeds_the_opponent_our_decoded_state_from_its_seat():
    agent = _agent(world="shared")
    enc = agent._imag_opp_encoder
    seen, steps = [], {"obs": 0, "img": 0}
    orig_forward = enc.forward
    enc.forward = lambda obs: (seen.append(obs["policy"].clone()), orig_forward(obs))[1]
    opp = agent._imag_opp_rssm
    orig_obs, orig_img = opp.obs_step, opp.img_step
    opp.obs_step = lambda *a: (steps.__setitem__("obs", steps["obs"] + 1), orig_obs(*a))[1]
    opp.img_step = lambda *a, **k: (steps.__setitem__("img", steps["img"] + 1), orig_img(*a, **k))[1]
    H = 5
    feats, _ = _imagine(agent, H=H)
    # One observation per opponent decision after the first (none after the last step), no prior steps.
    assert len(seen) == H - 1 and steps == {"obs": H - 1, "img": 0}
    flat = agent.rssm.flat_stoch
    for k in range(H - 1):
        f = feats[:, k + 1]  # our state after step k: what the opponent observed
        stoch = f[:, :flat].reshape(-1, agent.rssm._stoch, agent.rssm._discrete)
        own = agent.decoder(stoch, f[:, flat:])["policy"].mode()
        assert torch.allclose(seen[k], _seat(own), atol=1e-6)


def test_shared_world_changes_the_opponent_but_not_the_first_step():
    sep, sha = _agent(world="separate"), _agent(world="shared")
    torch.manual_seed(3)
    f_sep, a_sep = _imagine(sep, H=5)
    torch.manual_seed(3)
    f_sha, a_sha = _imagine(sha, H=5)
    # Same weights, starts and first draws: step 0 agrees ...
    assert torch.equal(f_sep[:, 0], f_sha[:, 0]) and torch.equal(a_sep[:, 0], a_sha[:, 0])
    # ... afterwards the opponent follows its posterior instead of its prior, and the rollouts part.
    assert not torch.equal(f_sep[:, 2:], f_sha[:, 2:])


def test_opponent_view_is_the_seat_map():
    agent = _agent(world="shared")
    x = torch.randn(3, 7, 12)
    out = agent._opponent_view({"policy": SimpleNamespace(mode=lambda: x)})
    assert torch.equal(out["policy"], _seat(x))
    assert torch.equal(agent._opponent_view({"policy": SimpleNamespace(mode=lambda: out["policy"])})["policy"], x)


@pytest.mark.parametrize("world", ["separate", "shared"])
def test_update_runs_with_option_a_and_mirroring(world):
    agent = _agent(world=world)
    buf = _buffer(agent)
    for _ in range(2):
        mets = agent.update(buf)
    assert np.isfinite(float(mets["opt/loss"])) and "loss/recon_policy" in mets
    assert "timing/opp_recompute_ms" in mets


def test_shared_update_compiled(tmp_path, monkeypatch):
    """The training step is torch.compile'd on the GPU (compile_mode default in the state configs).

    Cold compile in a private cache: on CPU (torch 2.7) a warm inductor/AOT-autograd cache made this
    test take 15 min instead of 2 and once failed inside dynamo (RecursionError while tracing the
    cached backward wrapper); the container's TORCHINDUCTOR_CACHE_DIR is shared with the runs."""
    pytest.importorskip("torch._inductor")
    import torch._functorch.config as functorch_config
    import torch._inductor.config as inductor_config

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setattr(inductor_config, "fx_graph_cache", False)
    monkeypatch.setattr(functorch_config, "enable_autograd_cache", False)
    agent = _agent(world="shared", compile=True)
    buf = _buffer(agent)
    for _ in range(2):
        mets = agent.update(buf)
    assert np.isfinite(float(mets["opt/loss"]))


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------


def test_unknown_world_is_rejected():
    with pytest.raises(ValueError, match="imag_opponent_world"):
        _agent(world="joint")


def test_shared_needs_option_a():
    with pytest.raises(ValueError, match="imag_opponent_recompute"):
        _agent(world="shared", recompute=False)


def test_shared_needs_a_state_decoder():
    with pytest.raises(ValueError, match="state decoder"):
        _agent(world="shared", rep_loss="r2dreamer")


def test_shared_rejects_image_input():
    with pytest.raises(ValueError, match="state input only"):
        _agent(world="shared", image=True)


def test_shared_without_seat_map_fails_at_imagination():
    agent = _agent(world="shared", view=False)  # constructing is fine (checkpoint loaders do not imagine)
    with pytest.raises(RuntimeError, match="set_imag_opponent_view"):
        _imagine(agent)


def test_shared_without_opponent_encoder_fails_at_imagination():
    agent = _agent(world="shared")
    with pytest.raises(RuntimeError, match="opponent encoder"):
        agent._imagine_with_modules(
            _start(agent), 3, agent._frozen_rssm, agent._frozen_actor, agent._imag_opp_rssm, agent._imag_opp_actor,
            opp_start=_start(agent), decoder=agent.decoder, imag_opp_encoder=None,
        )


@pytest.mark.parametrize(
    "view,match",
    [
        ({"opponent": (INDEX, SIGN)}, "encoder keys"),
        ({"policy": (INDEX[:-1] + [0], SIGN)}, "permutation"),
        ({"policy": (INDEX[:-1], SIGN[:-1])}, "permutation"),
        ({"policy": (INDEX, [-1.0] * 11 + [0.5])}, r"\+1 or -1"),
    ],
)
def test_seat_map_validation(view, match):
    agent = _agent(world="shared", view=False)
    with pytest.raises(ValueError, match=match):
        agent.set_imag_opponent_view(view)
