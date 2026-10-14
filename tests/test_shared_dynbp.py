"""Checks for shared-world imagination combined with dynamics backpropagation (branch shared-dynbp, 2026-10-13):
model.imag_opponent_world=shared together with model.actor_grad=dynamics | mix.

  - the defaults are unchanged: reinforce (separate or shared world) is bit-identical to r2dreamer abe108c
    (branch shared-imag), and dynamics/mix in the separate world are bit-identical to 380d030 (branch actor-dynbp):
    losses, weights and optimizer states over three eager updates (reinforce + shared also compiled);
  - gradient design of the combination: the opponent is part of the environment for our actor. It observes our
    imagined state through our live decoder, the seat map, its encoder and its posterior step, all under no_grad on
    the DETACHED state, so the actor loss reaches the actor only (no world-model module, decoder included, and no
    opponent network gets a gradient), and the opponent's command enters our transition as a constant;
  - the differentiable rollout draws the same random numbers in the same order as the no_grad shared rollout
    (same states and actions), with and without activation checkpointing;
  - the gradient is the exact derivative of the imagined return when the opponent's command does not depend on
    what it observes (finite differences), and a step along it raises the imagined return when it does;
  - compiled and eager updates agree (sampling made deterministic, scalar CPU kernels as in test_actor_dynbp.py).

CPU; needs torch, torchrl and tensordict (run in the Isaac Lab container):

    cd <r2dreamer> && CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_shared_dynbp.py

The reference dreamer.py files come from KLASK_REF_DIR (a directory with dreamer_abe108c.py and dreamer_380d030.py)
or from ``git show <commit>:dreamer.py``; without either the bit-identity tests are skipped.
"""

import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("torchrl")
from omegaconf import OmegaConf  # noqa: E402
from test_actor_dynbp import (  # noqa: E402
    _assert_same_run,
    _buffer,
    _deterministic_sampling,
    _frozen,
    _params,
    _private_inductor_cache,
    _randomise_heads,
    _run_updates,
    _start,
)

DEVICE = "cpu"
SHARED_IMAG = "abe108c"  # r2dreamer shared-imag: imag_opponent_world, before actor_grad
ACTOR_DYNBP = "380d030"  # r2dreamer actor-dynbp: actor_grad, before imag_opponent_world
# KLASK seat map of the 12 basic state values: swap the pegs, negate everything (as test_shared_imag.py).
INDEX = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]
SIGN = [-1.0] * 12


# ---------------------------------------------------------------------------
# A tiny state-based self-play agent (env.state_only layout: "policy" and "opponent", 12 values each)
# ---------------------------------------------------------------------------


def _config(world="shared", actor_grad="dynamics", mix=0.5, compile=False, checkpoint=True, max_std=1.0,
            min_std=0.1):
    base = OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml")
    keys = {"mlp_keys": "^policy$", "cnn_keys": "$^"}
    root = OmegaConf.create({"device": DEVICE, "env": {"encoder": dict(keys), "decoder": dict(keys)}})
    root.model = base
    m = root.model
    m.deter, m.hidden, m.discrete, m.depth, m.units = 64, 32, 4, 4, 32
    m.act, m.norm = "SiLU", True
    m.rssm.stoch = 4
    m.compile = compile
    m.compile_mode = "default"
    m.rep_loss = "dreamer"
    m.viz_decoder = False
    m.imag_horizon = 4
    m.prio_burn_in = 2
    m.opponent_separation = True
    m.imag_opponent = "selfplay"
    m.aligned_opponent_action = True
    m.imag_opponent_recompute = True
    m.imag_opponent_world = world
    m.train_device = DEVICE
    m.sim_device = DEVICE
    m.train_devices = [DEVICE]
    m.micro_batch_size = 8
    m.actor.dist.cont.max_std = max_std
    m.actor.dist.cont.min_std = min_std
    m.actor_grad = actor_grad
    m.actor_grad_mix = mix
    m.actor_grad_checkpoint = checkpoint
    return m


def _agent(seed=0, cls=None, opponent=True, **kw):
    if cls is None:
        from dreamer import Dreamer as cls

    torch.manual_seed(seed)
    box = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    spaces = gym.spaces.Dict({"policy": box, "opponent": box})
    agent = cls(_config(**kw), spaces, gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)).to(DEVICE)
    if opponent:
        _set_opponent(agent)
    return agent


def _set_opponent(agent):
    """The opponent = copies of the agent's own modules (as at a 'latest' rotation). They keep requires_grad True
    here, so a gradient reaching them would show up in .grad."""
    enc, rssm, actor = (copy.deepcopy(mod).eval() for mod in (agent.encoder, agent.rssm, agent.actor))
    agent.set_imag_opponent_networks(rssm, actor, enc)
    if getattr(agent, "_imag_opp_world", "separate") == "shared":
        agent.set_imag_opponent_view({"policy": (INDEX, SIGN)})


def _dynbp_losses(agent, B=16, seed=11, ret_norm_state=None):
    """The dynamics/mix actor-critic losses on random starts (no autocast, float32), shared world."""
    losses, metrics = {}, {}
    torch.manual_seed(seed)
    agent._actor_critic_dynbp(
        _start(agent, B, 1), _start(agent, B, 2),
        actor=agent.actor, value=agent.value, frozen=_frozen(agent),
        imag_opp_rssm=agent._imag_opp_rssm, imag_opp_actor=agent._imag_opp_actor,
        ret_norm_state=ret_norm_state, losses=losses, metrics=metrics,
        decoder=agent.decoder, imag_opp_encoder=agent._imag_opp_encoder,
    )
    return losses, metrics


def _world_model_and_opponent(agent):
    """Every parameter that is not the actor's: live world model (decoder included), critic, frozen copies and the
    opponent networks."""
    out = [(n, p) for n, p in agent.named_parameters() if not n.startswith("actor.")]
    for tag, mod in (("opp_rssm", agent._imag_opp_rssm), ("opp_actor", agent._imag_opp_actor),
                     ("opp_encoder", agent._imag_opp_encoder)):
        out += [(f"{tag}.{n}", p) for n, p in mod.named_parameters()]
    for tag, mod in _frozen(agent).items():
        out += [(f"frozen_{tag}.{n}", p) for n, p in mod.named_parameters()]
    return out


# ---------------------------------------------------------------------------
# References: abe108c (shared-imag) and 380d030 (actor-dynbp)
# ---------------------------------------------------------------------------


def _reference_dreamer_cls(commit, tmp_dir):
    ref_dir = os.environ.get("KLASK_REF_DIR")
    path = Path(ref_dir) / f"dreamer_{commit}.py" if ref_dir else None
    if path is None or not path.exists():
        try:
            src = subprocess.run(
                ["git", "-C", str(R2), "show", f"{commit}:dreamer.py"], check=True, capture_output=True, text=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip(f"no reference dreamer.py: set KLASK_REF_DIR or run inside the git checkout ({commit})")
        path = Path(tmp_dir) / f"dreamer_{commit}.py"
        path.write_text(src)
    text = path.read_text()
    if commit == SHARED_IMAG:
        assert "imag_opponent_world" in text and "actor_grad" not in text, "abe108c: shared world, no actor_grad"
    else:
        assert "actor_grad" in text and "imag_opponent_world" not in text, "380d030: actor_grad, no shared world"
    spec = importlib.util.spec_from_file_location(f"dreamer_ref_{commit}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Dreamer


@pytest.mark.parametrize("world", ["separate", "shared"])
def test_reinforce_is_bit_identical_to_shared_imag(tmp_path, world):
    """actor_grad reinforce (the default) in either world: three updates give the losses, weights and optimizer
    states of the shared-imag code (abe108c)."""
    Ref = _reference_dreamer_cls(SHARED_IMAG, tmp_path)
    ref = _agent(cls=Ref, world=world, actor_grad="reinforce")
    new = _agent(world=world, actor_grad="reinforce")
    _assert_same_run(ref, new, _run_updates(ref, _buffer(ref)), _run_updates(new, _buffer(new)))


@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_separate_dynbp_is_bit_identical_to_actor_dynbp(tmp_path, actor_grad, checkpoint):
    """actor_grad dynamics / mix in the separate world (the default world): three updates give the losses, weights
    and optimizer states of the actor-dynbp code (380d030)."""
    Ref = _reference_dreamer_cls(ACTOR_DYNBP, tmp_path)
    kw = dict(world="separate", actor_grad=actor_grad, mix=0.3, checkpoint=checkpoint)
    ref, new = _agent(cls=Ref, **kw), _agent(**kw)
    for agent in (ref, new):
        _randomise_heads(agent)
    _assert_same_run(ref, new, _run_updates(ref, _buffer(ref)), _run_updates(new, _buffer(new)))


def test_shared_reinforce_compiled_is_bit_identical_to_shared_imag(tmp_path, monkeypatch):
    """The state runs compile the training step (compile_mode default): shared world + reinforce, compiled, gives
    the compiled shared-imag (abe108c) update bit for bit."""
    pytest.importorskip("torch._inductor")
    _private_inductor_cache(tmp_path, monkeypatch)
    Ref = _reference_dreamer_cls(SHARED_IMAG, tmp_path)
    ref = _agent(cls=Ref, world="shared", actor_grad="reinforce", compile=True)
    new = _agent(world="shared", actor_grad="reinforce", compile=True)
    _assert_same_run(ref, new, _run_updates(ref, _buffer(ref), n=2), _run_updates(new, _buffer(new), n=2))


# ---------------------------------------------------------------------------
# Shared world + dynamics: where the gradient goes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_actor_loss_reaches_the_actor_and_nothing_else(actor_grad, checkpoint):
    agent = _agent(actor_grad=actor_grad, checkpoint=checkpoint)
    _randomise_heads(agent)
    agent.act_entropy = 0.0  # the return term alone
    losses, _ = _dynbp_losses(agent)
    losses["policy"].backward()
    assert sum(float(p.grad.abs().sum()) for _, p in _params(agent, "actor.")) > 0
    for name, p in _world_model_and_opponent(agent):
        assert p.grad is None, name


@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_whole_update_policy_gradient_reaches_the_actor_only(actor_grad, checkpoint):
    """The integrated path (_cal_grad with option A, mirrored rows, shared world), all loss scales but the policy's
    set to 0: world model (decoder included), heads and critic get exactly zero gradient, the actor a non-zero one,
    the opponent networks none."""
    agent = _agent(actor_grad=actor_grad, checkpoint=checkpoint)
    _randomise_heads(agent)
    agent._loss_scales = {k: (1.0 if k == "policy" else 0.0) for k in agent._loss_scales}
    buf = _buffer(agent)
    torch.manual_seed(3)
    data, _, initial, _ = buf.sample()
    p_data = agent.preprocess(data)
    agent._recompute_opponent_latents(p_data)
    agent._cal_grad(p_data[:8], (initial[0][:8], initial[1][:8]), 1.0)
    assert sum(float(p.grad.abs().sum()) for _, p in _params(agent, "actor.")) > 0
    assert any(n.startswith("decoder.") for n, _ in agent.named_parameters())
    for name, p in agent.named_parameters():
        if not name.startswith("actor."):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, name
    for mod in (agent._imag_opp_rssm, agent._imag_opp_actor, agent._imag_opp_encoder):
        assert all(p.grad is None for p in mod.parameters())


@pytest.mark.parametrize("checkpoint", [True, False])
def test_opponent_perception_and_reaction_are_detached(checkpoint):
    """The decoder call that feeds the opponent, the opponent's observation, its posterior-step inputs and its
    command carry no graph; our transition input carries the graph to the actor through our command only."""
    agent = _agent(checkpoint=checkpoint)
    seen = {"decode_grad": [], "opp_obs": [], "opp_obs_step": [], "opp_img_step": 0, "wm_action": []}
    dec, enc, opp_rssm = agent.decoder, agent._imag_opp_encoder, agent._imag_opp_rssm
    orig_dec, orig_enc, orig_obs, orig_img = dec.forward, enc.forward, opp_rssm.obs_step, opp_rssm.img_step

    def dec_fwd(stoch, deter):
        seen["decode_grad"].append((torch.is_grad_enabled(), stoch.requires_grad, deter.requires_grad))
        return orig_dec(stoch, deter)

    def enc_fwd(obs):
        seen["opp_obs"].append(obs["policy"])
        return orig_enc(obs)

    def obs_step(s, d, prev, embed, reset):
        seen["opp_obs_step"].append((s, d, prev, embed))
        return orig_obs(s, d, prev, embed, reset)

    def img_step(*a, **k):
        seen["opp_img_step"] += 1
        return orig_img(*a, **k)

    dec.forward, enc.forward, opp_rssm.obs_step, opp_rssm.img_step = dec_fwd, enc_fwd, obs_step, img_step
    our_img = agent._frozen_rssm.img_step
    agent._frozen_rssm.img_step = lambda s, d, a, **k: (seen["wm_action"].append(a), our_img(s, d, a, **k))[1]
    _dynbp_losses(agent)
    H = agent.imag_horizon + 1
    # H - 1 transitions of ours, the opponent observes the state after each of them (as the no_grad shared rollout),
    # no opponent prior step.
    assert len(seen["opp_obs"]) == len(seen["opp_obs_step"]) == len(seen["decode_grad"]) == H - 1
    assert seen["opp_img_step"] == 0
    assert all(flags == (False, False, False) for flags in seen["decode_grad"])
    assert not any(t.requires_grad for t in seen["opp_obs"])
    assert not any(t.requires_grad for step in seen["opp_obs_step"] for t in step)
    actor_params = [p for _, p in _params(agent, "actor.")]
    wm_actions = list(seen["wm_action"])[: H - 1]  # (backward re-runs checkpointed steps, which append more)
    assert len(wm_actions) == H - 1
    for a in wm_actions:
        assert a.requires_grad
        own = torch.autograd.grad(a[:, : agent.act_dim].sum(), actor_params, retain_graph=True, allow_unused=True)
        assert sum(float(x.abs().sum()) for x in own if x is not None) > 0
        opp = torch.autograd.grad(a[:, agent.act_dim :].sum(), actor_params, retain_graph=True, allow_unused=True)
        assert all(x is None or float(x.abs().max()) == 0.0 for x in opp)


@pytest.mark.parametrize("checkpoint", [True, False])
def test_shared_dynbp_rollout_matches_the_shared_reinforce_rollout(checkpoint):
    """Same weights and seed: the differentiable shared rollout visits the same states and draws the same actions
    as the no_grad shared rollout (it only skips our discarded transition after the last action), so the opponent
    sees the same imagined ball in both and the random draws come in the same order."""
    agent = _agent(checkpoint=checkpoint)
    H = 5
    args = dict(imag_opp_rssm=agent._imag_opp_rssm, imag_opp_actor=agent._imag_opp_actor, opp_start=_start(agent, 6, 2),
                decoder=agent.decoder, imag_opp_encoder=agent._imag_opp_encoder)
    torch.manual_seed(7)
    f_ref, a_ref = agent._imagine_with_modules(_start(agent), H, agent._frozen_rssm, agent._frozen_actor, **args)
    torch.manual_seed(7)
    f, a = agent._imagine_dynbp(_start(agent), H, agent._frozen_rssm, agent.actor, **args)
    assert torch.equal(f.detach(), f_ref) and torch.equal(a.detach(), a_ref)
    assert f.requires_grad and a.requires_grad
    # ... and the shared world matters here: the separate rollout differs after the first steps.
    sep = _agent(world="separate", checkpoint=checkpoint)
    torch.manual_seed(7)
    f_sep, _ = sep._imagine_dynbp(_start(sep), H, sep._frozen_rssm, sep.actor, **args)
    assert torch.equal(f_sep[:, 0], f[:, 0]) and not torch.equal(f_sep[:, 2:], f[:, 2:])


def test_checkpointing_gives_the_same_losses_gradients_and_random_state():
    """Activation checkpointing in the shared world: the recomputed prior steps replay their RNG state, so losses,
    gradients and the random state afterwards equal those of the stored-activation rollout, although the
    opponent's posterior steps draw between our prior steps."""
    out = {}
    for ckpt in (True, False):
        agent = _agent(checkpoint=ckpt)
        _randomise_heads(agent)
        losses, _ = _dynbp_losses(agent, B=32)
        (losses["policy"] + losses["value"]).backward()
        out[ckpt] = (
            {k: float(v) for k, v in losses.items()},
            [p.grad.clone() for _, p in _params(agent, "actor.")] + [p.grad.clone() for _, p in _params(agent, "value.")],
            torch.rand(4),
        )
    assert out[True][0] == out[False][0]
    for a, b in zip(out[True][1], out[False][1]):
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-9)
    assert torch.equal(out[True][2], out[False][2])


# ---------------------------------------------------------------------------
# Shared world + dynamics: the gradient is the gradient of the imagined return
# ---------------------------------------------------------------------------


def _objective(agent, seed=11, B=32):
    """J = -policy loss (entropy bonus off) with fixed noise and a fixed return normalisation."""
    losses, _ = _dynbp_losses(agent, B=B, seed=seed, ret_norm_state=(0.0, 2.0))
    return -losses["policy"]


def _smooth_shared_agent(checkpoint=True):
    """Tiny shared-world model on which J(theta) is smooth for fixed noise and has no first-order dependence on
    the two intended stop-gradients (as test_actor_dynbp._smooth_agent(exact=True)): our prior emits its
    probabilities, commands stay inside [-1, 1], our actor's first layer is zero (its reaction to a changed state
    vanishes) and the continuation head is constant. The opponent runs the full shared path (decode, seat map,
    encoder, straight-through posterior step) but its actor's first layer is zero too, so its command does not
    depend on what it observed: the detached opponent reaction has no first-order effect either."""
    agent = _agent(max_std=0.05, min_std=0.01, checkpoint=checkpoint, opponent=False)
    _randomise_heads(agent)
    agent.act_entropy = 0.0
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        first = agent.actor.mlp.layers[0]
        first.weight.zero_()
        first.bias.copy_(torch.randn(first.bias.shape, generator=g) * 0.5)
        agent.actor.last.weight.mul_(30.0)  # outscale 0.01: make the command depend on the hidden units
        agent.cont.last.weight.zero_()
        agent.cont.last.bias.fill_(3.0)
    # (the frozen copies share .data with these modules)
    _set_opponent(agent)  # copies of the modified actor: first layer zero
    rssm = agent._frozen_rssm
    rssm.prior = lambda deter: (torch.softmax(rssm._img_net(deter), -1), rssm._img_net(deter))
    return agent


def _finite_difference_errors(agent, eps_list):
    """Relative error of central differences of J along the unit gradient direction (dJ/ds = |g|)."""
    params = [p for _, p in _params(agent, "actor.")]
    grads = torch.autograd.grad(_objective(agent), params)
    norm = sum(float((g * g).sum()) for g in grads) ** 0.5
    assert norm > 0
    direction = [g / norm for g in grads]
    errs = []
    for eps in eps_list:
        with torch.no_grad():
            for p, d in zip(params, direction):
                p.add_(eps * d)
            j_plus = float(_objective(agent))
            for p, d in zip(params, direction):
                p.add_(-2 * eps * d)
            j_minus = float(_objective(agent))
            for p, d in zip(params, direction):
                p.add_(eps * d)
        errs.append(abs((j_plus - j_minus) / (2 * eps) - norm) / norm)
    return errs


@pytest.mark.parametrize("checkpoint", [True, False])
def test_shared_dynamics_gradient_is_the_exact_derivative_of_the_imagined_return(checkpoint):
    """Shared world, opponent command independent of its observation: autograd equals central finite differences
    of the imagined return with the O(eps^2) error of the scheme."""
    agent = _smooth_shared_agent(checkpoint=checkpoint)
    calls = {"obs": 0}
    orig_obs = agent._imag_opp_rssm.obs_step
    agent._imag_opp_rssm.obs_step = lambda *a: (calls.__setitem__("obs", calls["obs"] + 1), orig_obs(*a))[1]
    errs = _finite_difference_errors(agent, (3e-3, 1e-3, 3e-4))
    assert calls["obs"] > 0  # the shared path ran
    assert errs[-1] < 1e-3 and errs[-1] < errs[0], errs


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_shared_dynamics_step_increases_the_imagined_return(seed):
    """The real setting (straight-through categorical prior and opponent posterior, the opponent reacting to our
    decoded state, std up to 1): a small step along the dynamics gradient, which treats the opponent's reaction as
    part of the environment, raises the imagined return of the shared world (where the opponent does react to
    the changed states) for the same noise; a step against it lowers it.

    Step 1e-3 (unit gradient direction): at 1e-2 straight-through samples flip and J jumps, in the separate world
    as well (probe 2026-10-13, seeds 11-13: 1e-2 failed for 2 of 3 separate and 2 of 3 shared seeds, 1e-3 and
    3e-4 passed for all). The central-difference slope is 0.06-0.26 x |g| in both worlds (straight-through bias)."""
    agent = _agent()
    _randomise_heads(agent)
    agent.act_entropy = 0.0
    params = [p for _, p in _params(agent, "actor.")]
    J0 = _objective(agent, seed=seed, B=256)
    grads = torch.autograd.grad(J0, params)
    lr = 1e-3 / sum(float((g * g).sum()) for g in grads) ** 0.5
    out = {}
    for sign in (1.0, -1.0):
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(sign * lr * g)
            out[sign] = float(_objective(agent, seed=seed, B=256))
            for p, g in zip(params, grads):
                p.add_(-sign * lr * g)
    assert out[1.0] > float(J0) > out[-1.0], (out, float(J0))


# ---------------------------------------------------------------------------
# Whole updates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_update_runs_and_trains(actor_grad):
    agent = _agent(actor_grad=actor_grad)
    before = {n: p.detach().clone() for n, p in agent.named_parameters()}
    buf = _buffer(agent)
    mets = _run_updates(agent, buf, n=2)
    for m in mets:
        assert all(np.isfinite(v) for v in m.values())
        assert "loss/policy" in m and "loss/value" in m and "loss/recon_policy" in m
    for prefix in ("actor.", "value.", "rssm.", "reward.", "encoder.", "decoder."):
        assert any(not torch.equal(p, before[n]) for n, p in _params(agent, prefix)), prefix
    assert "timing/opp_recompute_ms" in agent.update(buf)


def test_shared_and_separate_dynbp_updates_differ():
    """Same seed and buffer: the shared world changes the dynamics update (the opponent reacts to our ball)."""
    a, b = _agent(world="shared"), _agent(world="separate")
    for agent in (a, b):
        _randomise_heads(agent)
    m_a, m_b = _run_updates(a, _buffer(a), n=1)[0], _run_updates(b, _buffer(b), n=1)[0]
    assert m_a["loss/recon_policy"] == m_b["loss/recon_policy"]  # same world-model step input
    assert m_a["loss/policy"] != m_b["loss/policy"]


@pytest.mark.parametrize("checkpoint", [True, False])
def test_shared_dynamics_update_compiled_matches_eager(tmp_path, monkeypatch, checkpoint):
    """The compiled training step (compile_mode default, as the state runs) with shared world + dynamics gives the
    eager update: same losses and the same actor step, with sampling made deterministic. Scalar CPU kernels
    (cpp.simdlen 1) against torch 2.7's CPU vectorizer bug, see test_actor_dynbp.py."""
    pytest.importorskip("torch._inductor")
    inductor_config = _private_inductor_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(inductor_config.cpp, "simdlen", 1)
    _deterministic_sampling(monkeypatch)
    eager = _agent(checkpoint=checkpoint)
    compiled = _agent(compile=True, checkpoint=checkpoint)
    for agent in (eager, compiled):
        _randomise_heads(agent)
    before = {n: p.detach().clone() for n, p in eager.named_parameters()}
    m_e = _run_updates(eager, _buffer(eager), n=1)[0]
    m_c = _run_updates(compiled, _buffer(compiled), n=1)[0]
    for key in ("loss/policy", "loss/value", "loss/repval", "loss/recon_policy", "ret", "opt/loss"):
        assert np.isclose(m_e[key], m_c[key], rtol=1e-3, atol=1e-6), (key, m_e[key], m_c[key])
    moved = 0
    for (n, pe), (_, pc) in zip(_params(eager, "actor."), _params(compiled, "actor.")):
        de, dc = (pe - before[n]).flatten(), (pc - before[n]).flatten()
        if float(de.norm()) > 0:
            moved += 1
            assert float(torch.nn.functional.cosine_similarity(de, dc, dim=0)) > 0.99, n
    assert moved > 0


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_shared_with_dynbp_is_accepted(actor_grad):
    agent = _agent(actor_grad=actor_grad)
    assert agent._imag_opp_world == "shared" and agent.actor_grad == actor_grad


def test_shared_dynbp_without_seat_map_fails_at_imagination():
    agent = _agent(opponent=False)
    enc, rssm, actor = (copy.deepcopy(mod).eval() for mod in (agent.encoder, agent.rssm, agent.actor))
    agent.set_imag_opponent_networks(rssm, actor, enc)  # no set_imag_opponent_view
    with pytest.raises(RuntimeError, match="set_imag_opponent_view"):
        _dynbp_losses(agent)


def test_shared_dynbp_without_decoder_fails_at_imagination():
    agent = _agent()
    with pytest.raises(RuntimeError, match="opponent encoder"):
        agent._imagine_dynbp(_start(agent), 3, agent._frozen_rssm, agent.actor, agent._imag_opp_rssm,
                             agent._imag_opp_actor, opp_start=_start(agent), decoder=None,
                             imag_opp_encoder=agent._imag_opp_encoder)
