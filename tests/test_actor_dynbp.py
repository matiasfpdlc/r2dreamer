"""Checks for the actor-gradient option (model.actor_grad, branch actor-dynbp, 2026-10-12):
"reinforce" (default) is bit-identical to r2dreamer fb24636, "dynamics" backpropagates the imagined
lambda return through the frozen world model into the actor's reparameterised actions and into nothing
else, "mix" interpolates (DreamerV2 "both"), and unsupported combinations are rejected.
CPU; needs torch, torchrl and tensordict (run in the Isaac Lab container):

    cd <r2dreamer> && CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_actor_dynbp.py

The bit-identity tests run the fb24636 Dreamer next to the current one: the reference dreamer.py comes
from KLASK_REF_DREAMER (a path) or from ``git show fb24636:dreamer.py``; without either they are skipped.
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

pytest.importorskip("torchrl")
from omegaconf import OmegaConf  # noqa: E402
from tensordict import TensorDict  # noqa: E402

DEVICE = "cpu"
REF_COMMIT = "fb24636"


# ---------------------------------------------------------------------------
# A tiny state-based self-play agent (env.state_only layout: "policy" and "opponent", 12 values each)
# ---------------------------------------------------------------------------


def _config(actor_grad="reinforce", mix=0.5, separation=True, imag_opponent="selfplay", recompute=True,
            compile=False, max_std=1.0, min_std=0.1, checkpoint=None):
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
    m.opponent_separation = separation
    m.imag_opponent = imag_opponent if separation else "random"
    m.aligned_opponent_action = True
    m.imag_opponent_recompute = recompute and separation
    m.train_device = DEVICE
    m.sim_device = DEVICE
    m.train_devices = [DEVICE]
    m.micro_batch_size = 8
    m.actor.dist.cont.max_std = max_std
    m.actor.dist.cont.min_std = min_std
    if actor_grad is not None:
        m.actor_grad = actor_grad
        m.actor_grad_mix = mix
        if checkpoint is not None:
            m.actor_grad_checkpoint = checkpoint
    else:  # a config written before the option existed
        del m["actor_grad"]
        del m["actor_grad_mix"]
        del m["actor_grad_checkpoint"]
    return m


def _agent(seed=0, cls=None, act_space=None, **kw):
    if cls is None:
        from dreamer import Dreamer as cls

    torch.manual_seed(seed)
    box = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    spaces = {"policy": box, "opponent": box}
    if act_space is None:
        act_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    agent = cls(_config(**kw), gym.spaces.Dict(spaces), act_space).to(DEVICE)
    if agent.opponent_separation and agent._imag_opponent == "selfplay":
        # The opponent = copies of the agent's own modules (as at a 'latest' rotation). They keep
        # requires_grad True here, so a gradient reaching them would show up in .grad.
        enc, rssm, actor = (copy.deepcopy(mod).eval() for mod in (agent.encoder, agent.rssm, agent.actor))
        agent.set_imag_opponent_networks(rssm, actor, enc)
    return agent


def _buffer(agent, envs=4, rows=200, batch_size=4, batch_length=8, mirror=True):
    """Prioritized buffer (mode learned, mirrored rows) with synthetic rows of plausible size in units."""
    from types import SimpleNamespace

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
            "opponent": -pol[:, [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]],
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


def _frozen(agent):
    return {
        "encoder": agent._frozen_encoder, "rssm": agent._frozen_rssm, "reward": agent._frozen_reward,
        "cont": agent._frozen_cont, "actor": agent._frozen_actor, "value": agent._frozen_value,
        "slow_value": agent._frozen_slow_value,
    }


def _randomise_heads(agent, seed=5):
    """Reward and critic heads start at zero output (outscale 0): give them random last layers around
    the central two-hot bins (values of order 1), so the imagined return depends on the state."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head in (agent.reward, agent.value, agent._slow_value):
            n = head.last.bias.shape[0]
            head.last.weight.copy_(torch.randn(head.last.weight.shape, generator=g) * 0.3)
            head.last.bias.copy_(-(((torch.arange(n) - (n - 1) / 2) / 6.0) ** 2))


def _dynbp_losses(agent, B=16, seed=11, ret_norm_state=None):
    """The dynamics actor-critic losses on random starts (no autocast, float32)."""
    losses, metrics = {}, {}
    torch.manual_seed(seed)
    agent._actor_critic_dynbp(
        _start(agent, B, 1), _start(agent, B, 2) if agent._imag_opponent == "selfplay" else None,
        actor=agent.actor, value=agent.value, frozen=_frozen(agent),
        imag_opp_rssm=agent._imag_opp_rssm, imag_opp_actor=agent._imag_opp_actor,
        ret_norm_state=ret_norm_state, losses=losses, metrics=metrics,
    )
    return losses, metrics


def _params(agent, prefix):
    return [(n, p) for n, p in agent.named_parameters() if n.startswith(prefix)]


# ---------------------------------------------------------------------------
# The fb24636 reference
# ---------------------------------------------------------------------------


def _reference_dreamer_cls(tmp_dir):
    path = os.environ.get("KLASK_REF_DREAMER")
    if not path:
        try:
            src = subprocess.run(
                ["git", "-C", str(R2), "show", f"{REF_COMMIT}:dreamer.py"], check=True, capture_output=True, text=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip(f"no reference dreamer.py: set KLASK_REF_DREAMER or run inside the git checkout ({REF_COMMIT})")
        path = Path(tmp_dir) / f"dreamer_{REF_COMMIT}.py"
        path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"dreamer_ref_{REF_COMMIT}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "actor_grad" not in Path(path).read_text(), "the reference must predate model.actor_grad"
    return module.Dreamer


def _run_updates(agent, buf, n=3, seed=100):
    mets = []
    for k in range(n):
        torch.manual_seed(seed + k)
        mets.append({k: float(v) for k, v in agent.update(buf).items() if not k.startswith("timing/")})
    return mets


def _assert_same_run(a, b, mets_a, mets_b):
    for ma, mb in zip(mets_a, mets_b):
        assert ma.keys() == mb.keys()
        for key in ma:
            assert ma[key] == mb[key] or (np.isnan(ma[key]) and np.isnan(mb[key])), key
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for name in sa:
        assert torch.equal(sa[name], sb[name]), name
    opt_a, opt_b = a._optimizer.state_dict()["state"], b._optimizer.state_dict()["state"]
    for i in opt_a:
        for key in opt_a[i]:
            assert torch.equal(torch.as_tensor(opt_a[i][key]), torch.as_tensor(opt_b[i][key])), (i, key)


# ---------------------------------------------------------------------------
# Default: reinforce, bit-identical to fb24636
# ---------------------------------------------------------------------------


def test_default_is_reinforce():
    base = OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml")
    assert base.actor_grad == "reinforce" and base.actor_grad_mix == 0.5 and base.actor_grad_checkpoint is True
    assert _agent().actor_grad == "reinforce"
    # Configs written before the option existed (snapshot/opponent loaders) mean reinforce.
    assert _agent(actor_grad=None).actor_grad == "reinforce"


@pytest.mark.parametrize(
    "kw",
    [
        dict(),  # self-play imagination, option A, mirrored rows: the state runs' layout
        dict(separation=False),  # no opponent input
        dict(imag_opponent="random", recompute=False),
    ],
    ids=["selfplay_optionA_mirror", "no_separation", "random_opponent"],
)
def test_reinforce_updates_are_bit_identical_to_fb24636(tmp_path, kw):
    """Same seed, same buffer, three updates: the fb24636 agent and the current one (default config and
    an explicit actor_grad=reinforce) end with identical losses, weights and optimizer states."""
    Ref = _reference_dreamer_cls(tmp_path)
    ref = _agent(cls=Ref, actor_grad=None, **kw)
    new_default = _agent(actor_grad=None, **kw)
    new = _agent(actor_grad="reinforce", **kw)
    mets_ref = _run_updates(ref, _buffer(ref))
    for agent in (new_default, new):
        _assert_same_run(ref, agent, mets_ref, _run_updates(agent, _buffer(agent)))


def test_reinforce_does_not_touch_the_differentiable_path():
    agent = _agent()
    calls = {"dynbp": 0, "imag": 0}
    orig_imag = agent._imagine_with_modules
    agent._imagine_dynbp = lambda *a, **k: calls.__setitem__("dynbp", calls["dynbp"] + 1)
    agent._imagine_with_modules = lambda *a, **k: (calls.__setitem__("imag", calls["imag"] + 1), orig_imag(*a, **k))[1]
    _run_updates(agent, _buffer(agent), n=1)
    assert calls == {"dynbp": 0, "imag": 1}


def test_reinforce_compiled_is_bit_identical_to_fb24636(tmp_path, monkeypatch):
    """The state runs compile the training step (compile_mode default). Cold compile in a private cache
    (a warm shared inductor cache made CPU compiles extremely slow before, see test_shared_imag.py)."""
    pytest.importorskip("torch._inductor")
    _private_inductor_cache(tmp_path, monkeypatch)
    Ref = _reference_dreamer_cls(tmp_path)
    ref, new = _agent(cls=Ref, actor_grad=None, compile=True), _agent(compile=True)
    mets_ref = _run_updates(ref, _buffer(ref), n=2)
    _assert_same_run(ref, new, mets_ref, _run_updates(new, _buffer(new), n=2))


def _private_inductor_cache(tmp_path, monkeypatch):
    """Cold compile in a private cache, from a clean dynamo state: compiled code of an earlier test in the
    process (e.g. traced before a sampler was monkeypatched) must not be reused."""
    import torch._dynamo
    import torch._functorch.config as functorch_config
    import torch._inductor.config as inductor_config

    torch._dynamo.reset()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setattr(inductor_config, "fx_graph_cache", False)
    monkeypatch.setattr(functorch_config, "enable_autograd_cache", False)
    return inductor_config


# ---------------------------------------------------------------------------
# dynamics: where the gradient goes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("checkpoint", [True, False])
def test_dynamics_actor_loss_reaches_the_actor_and_nothing_else(checkpoint):
    agent = _agent(actor_grad="dynamics", checkpoint=checkpoint)
    _randomise_heads(agent)
    agent.act_entropy = 0.0  # the return term alone
    losses, _ = _dynbp_losses(agent)
    losses["policy"].backward()
    actor_grads = [p.grad for _, p in _params(agent, "actor.")]
    assert all(g is not None for g in actor_grads)
    assert sum(float(g.abs().sum()) for g in actor_grads) > 0
    for name, p in agent.named_parameters():
        if not name.startswith("actor."):
            assert p.grad is None, name
    for mod in (agent._imag_opp_rssm, agent._imag_opp_actor, agent._imag_opp_encoder):
        assert all(p.grad is None for p in mod.parameters())
    for mod in _frozen(agent).values():
        assert all(p.grad is None for p in mod.parameters())


def test_dynamics_critic_loss_reaches_the_critic_only():
    agent = _agent(actor_grad="dynamics")
    _randomise_heads(agent)
    losses, _ = _dynbp_losses(agent)
    losses["value"].backward()
    assert sum(float(p.grad.abs().sum()) for _, p in _params(agent, "value.")) > 0
    for name, p in agent.named_parameters():
        if not name.startswith("value."):
            assert p.grad is None, name


@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_whole_update_policy_gradient_reaches_the_actor_only(actor_grad, checkpoint):
    """The integrated path (_cal_grad with option A and mirrored rows), all loss scales but the policy's
    set to 0: the world model, heads and critic get exactly zero gradient, the actor a non-zero one,
    the opponent networks none."""
    agent = _agent(actor_grad=actor_grad, checkpoint=checkpoint)
    _randomise_heads(agent)
    agent._loss_scales = {k: (1.0 if k == "policy" else 0.0) for k in agent._loss_scales}
    buf = _buffer(agent)
    torch.manual_seed(3)
    data, _, initial, opp_initial = buf.sample()
    p_data = agent.preprocess(data)
    agent._recompute_opponent_latents(p_data)
    agent._cal_grad(p_data[:8], (initial[0][:8], initial[1][:8]), 1.0)
    assert sum(float(p.grad.abs().sum()) for _, p in _params(agent, "actor.")) > 0
    for name, p in agent.named_parameters():
        if not name.startswith("actor."):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, name
    for mod in (agent._imag_opp_rssm, agent._imag_opp_actor, agent._imag_opp_encoder):
        assert all(p.grad is None for p in mod.parameters())


@pytest.mark.parametrize("checkpoint", [True, False])
def test_opponent_reaction_is_detached(checkpoint):
    """Self-play imagination: the opponent's command and its RSSM input carry no graph."""
    agent = _agent(actor_grad="dynamics", checkpoint=checkpoint)
    seen = {"opp_action": [], "opp_prev": [], "wm_action": []}
    opp_actor, opp_rssm = agent._imag_opp_actor, agent._imag_opp_rssm
    orig_actor_fwd, orig_opp_img = opp_actor.forward, opp_rssm.img_step

    def actor_fwd(x):
        dist = orig_actor_fwd(x)
        orig_rsample = dist.rsample

        def rsample(*a, **k):
            out = orig_rsample(*a, **k)
            seen["opp_action"].append(out)
            return out

        dist.rsample = rsample
        return dist

    opp_actor.forward = actor_fwd
    opp_rssm.img_step = lambda s, d, prev, **k: (seen["opp_prev"].append(prev), orig_opp_img(s, d, prev, **k))[1]
    our_img = agent._frozen_rssm.img_step
    agent._frozen_rssm.img_step = lambda s, d, a, **k: (seen["wm_action"].append(a), our_img(s, d, a, **k))[1]
    _dynbp_losses(agent)
    H = agent.imag_horizon + 1
    assert len(seen["opp_action"]) == len(seen["opp_prev"]) == len(seen["wm_action"]) == H - 1
    assert not any(t.requires_grad for t in seen["opp_action"] + seen["opp_prev"])
    actor_params = [p for _, p in _params(agent, "actor.")]
    for a in list(seen["wm_action"]):  # (backward re-runs checkpointed steps, which append more)
        # Our command carries the graph to the actor, the opponent's part [command, known flag] does not.
        assert a.requires_grad
        own = torch.autograd.grad(a[:, : agent.act_dim].sum(), actor_params, retain_graph=True, allow_unused=True)
        assert sum(float(x.abs().sum()) for x in own if x is not None) > 0
        opp = torch.autograd.grad(a[:, agent.act_dim :].sum(), actor_params, retain_graph=True, allow_unused=True)
        assert all(x is None or float(x.abs().max()) == 0.0 for x in opp)


@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
@pytest.mark.parametrize("separation", [True, False])
def test_update_runs_and_trains(actor_grad, separation):
    agent = _agent(actor_grad=actor_grad, separation=separation)
    before = {n: p.detach().clone() for n, p in agent.named_parameters()}
    mets = _run_updates(agent, _buffer(agent), n=2)
    for m in mets:
        assert all(np.isfinite(v) for v in m.values())
        assert "loss/policy" in m and "loss/value" in m and "loss/recon_policy" in m
    for prefix in ("actor.", "value.", "rssm.", "reward.", "encoder."):
        assert any(not torch.equal(p, before[n]) for n, p in _params(agent, prefix)), prefix
    if separation:
        assert "timing/opp_recompute_ms" in agent.update(_buffer(agent))


def test_dynamics_rollout_matches_the_reinforce_rollout():
    """Same weights and seed: the differentiable rollout visits the same states and draws the same
    actions as the no_grad one (it only skips the discarded transition after the last step)."""
    agent = _agent(actor_grad="dynamics")
    H = 5
    args = dict(imag_opp_rssm=agent._imag_opp_rssm, imag_opp_actor=agent._imag_opp_actor, opp_start=_start(agent, 6, 2))
    torch.manual_seed(7)
    f_ref, a_ref = agent._imagine_with_modules(_start(agent), H, agent._frozen_rssm, agent._frozen_actor, **args)
    torch.manual_seed(7)
    f, a = agent._imagine_dynbp(_start(agent), H, agent._frozen_rssm, agent.actor, **args)
    assert torch.equal(f.detach(), f_ref) and torch.equal(a.detach(), a_ref)
    assert f.requires_grad and a.requires_grad


def test_checkpointing_gives_the_same_losses_and_gradients():
    """Activation checkpointing recomputes the prior steps (RNG state replayed) and the frozen heads in
    backward: same losses, same gradients, same random state afterwards as storing the activations."""
    out = {}
    for ckpt in (True, False):
        agent = _agent(actor_grad="dynamics", checkpoint=ckpt)
        _randomise_heads(agent)
        losses, _ = _dynbp_losses(agent, B=32)
        total = losses["policy"] + losses["value"]
        total.backward()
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
# dynamics: the gradient is the gradient of the imagined return
# ---------------------------------------------------------------------------


def _objective(agent, seed=11, B=32):
    """J = -policy loss (entropy bonus off) with fixed noise and a fixed return normalisation."""
    losses, _ = _dynbp_losses(agent, B=B, seed=seed, ret_norm_state=(0.0, 2.0))
    return -losses["policy"]


def _smooth_agent(exact, checkpoint=None):
    """Tiny model on which J(theta) is smooth for fixed noise: the prior emits its probabilities instead of a
    straight-through one-hot sample, commands stay inside [-1, 1] (no clipping in the transition) and the
    opponent command is zero. With ``exact`` also the two intended stop-gradients have no first-order effect
    at theta: the actor's first layer is zero (its reaction to a changed state, cut by the stop-gradient on
    its input, vanishes) and the continuation head is constant (the detached step weights do not move)."""
    agent = _agent(actor_grad="dynamics", imag_opponent="zero", recompute=False, max_std=0.05, min_std=0.01,
                   checkpoint=checkpoint)
    _randomise_heads(agent)
    agent.act_entropy = 0.0
    if exact:
        g = torch.Generator().manual_seed(9)
        with torch.no_grad():
            first = agent.actor.mlp.layers[0]
            first.weight.zero_()
            first.bias.copy_(torch.randn(first.bias.shape, generator=g) * 0.5)
            agent.actor.last.weight.mul_(30.0)  # outscale 0.01: make the command depend on the hidden units
            agent.cont.last.weight.zero_()
            agent.cont.last.bias.fill_(3.0)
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
def test_dynamics_gradient_is_the_exact_derivative_of_the_imagined_return(checkpoint):
    """Reward, critic bootstrap and transition paths, no stop-gradient in play: autograd equals central
    finite differences, with the O(eps^2) error of the scheme (measured 6.8e-3, 1.1e-3, 9.6e-5)."""
    errs = _finite_difference_errors(_smooth_agent(exact=True, checkpoint=checkpoint), (3e-3, 1e-3, 3e-4))
    assert errs[-1] < 1e-3 and errs[-1] < errs[0], errs


def test_dynamics_gradient_matches_finite_differences_up_to_the_stop_gradients():
    """With a state-dependent actor and continuation, finite differences of the true imagined return also
    see the actor's reaction to changed states and the change of the step weights, which the loss treats
    as constants (DreamerV1/V2). They stay within about 1% here (measured 8e-3 at eps 3e-4)."""
    errs = _finite_difference_errors(_smooth_agent(exact=False), (1e-3, 3e-4))
    assert min(errs) < 2e-2, errs


def test_dynamics_step_increases_the_imagined_return():
    """The real setting (straight-through categorical prior, self-play opponent, std up to 1): a small
    step along the dynamics gradient raises the imagined return for the same noise, a step against it
    lowers it."""
    agent = _agent(actor_grad="dynamics")
    _randomise_heads(agent)
    agent.act_entropy = 0.0
    params = [p for _, p in _params(agent, "actor.")]
    J0 = _objective(agent, B=256)
    grads = torch.autograd.grad(J0, params)
    lr = 1e-2 / sum(float((g * g).sum()) for g in grads) ** 0.5
    out = {}
    for sign in (1.0, -1.0):
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(sign * lr * g)
            out[sign] = float(_objective(agent, B=256))
            for p, g in zip(params, grads):
                p.add_(-sign * lr * g)
    assert out[1.0] > float(J0) > out[-1.0], (out, float(J0))


# ---------------------------------------------------------------------------
# mix
# ---------------------------------------------------------------------------


def _policy_grads(agent, buf, seed=3):
    agent._loss_scales = {k: (1.0 if k == "policy" else 0.0) for k in agent._loss_scales}
    torch.manual_seed(seed)
    data, _, initial, _ = buf.sample()
    p_data = agent.preprocess(data)
    agent._recompute_opponent_latents(p_data)
    torch.manual_seed(seed + 1)
    _, mets, _ = agent._cal_grad(p_data[:8], (initial[0][:8], initial[1][:8]), 1.0)
    grads = [p.grad.clone() for _, p in _params(agent, "actor.")]
    agent.zero_grad(set_to_none=True)
    return float(mets["loss/policy"]), grads


def test_mix_interpolates_reinforce_and_dynamics():
    """mix 0 is the reinforce loss and gradient (same imagined trajectory), mix 1 the dynamics one, and
    mix w the w-weighted combination of the two gradients."""
    agents = {
        name: _agent(actor_grad=g, mix=w)
        for name, (g, w) in {"rf": ("reinforce", 0.5), "dyn": ("dynamics", 0.5), "m0": ("mix", 0.0),
                             "m1": ("mix", 1.0), "m03": ("mix", 0.3)}.items()
    }
    out = {}
    for name, agent in agents.items():
        _randomise_heads(agent)
        out[name] = _policy_grads(agent, _buffer(agent))
    assert out["m0"][0] == out["rf"][0]
    assert out["m1"][0] == out["dyn"][0]
    for a, b in zip(out["m0"][1], out["rf"][1]):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-8)
    for a, b in zip(out["m1"][1], out["dyn"][1]):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-8)
    for a, rf, dyn in zip(out["m03"][1], out["rf"][1], out["dyn"][1]):
        assert torch.allclose(a, 0.3 * dyn + 0.7 * rf, rtol=1e-4, atol=1e-7)
    # ... and the two estimators really differ.
    assert any(not torch.allclose(a, b, rtol=1e-3) for a, b in zip(out["rf"][1], out["dyn"][1]))


# ---------------------------------------------------------------------------
# compiled
# ---------------------------------------------------------------------------


def _deterministic_sampling(monkeypatch):
    """Noise-free samples: the actor's bounded normal returns its mean, categorical latents their softmax.
    Compiled graphs may reorder the data-independent noise draws (Normal eps, Gumbel noise), so with noise
    eager and compiled imaginations differ (by ~2% in the imagination losses, for reinforce too)."""
    import torch.nn.functional as F
    from torch import distributions as torchd

    import distributions as dists

    class _MeanIndependent(torchd.independent.Independent):
        def rsample(self, sample_shape=torch.Size()):
            return self.base_dist.loc

    orig = dists.bounded_normal

    def bounded_normal(x, min_std, max_std, **kwargs):
        d = orig(x, min_std, max_std, **kwargs)
        return _MeanIndependent(d.base_dist, 1)

    monkeypatch.setattr(dists, "bounded_normal", bounded_normal)
    monkeypatch.setattr(dists.OneHotDist, "rsample", lambda self, sample_shape=(), temperature=1.0: F.softmax(self.logits, -1))


@pytest.mark.parametrize("checkpoint", [True, False])
def test_dynamics_update_compiled_matches_eager(tmp_path, monkeypatch, checkpoint):
    """The compiled training step with dynamics backpropagation (compile_mode default, as the state runs)
    gives the eager update: same losses and the same actor step, with sampling made deterministic.

    Scalar CPU kernels (cpp.simdlen 1): torch 2.7's CPU vectorizer emits invalid C++ ("float +
    Vectorized<float>") for a masked load in the backward of the differentiable lambda return (slices of
    the imagined sequence). That is the CPU C++ backend only; dynamo, AOT autograd and the lowering are
    the same as on the GPU, where inductor generates Triton kernels instead."""
    pytest.importorskip("torch._inductor")
    inductor_config = _private_inductor_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(inductor_config.cpp, "simdlen", 1)
    _deterministic_sampling(monkeypatch)
    eager = _agent(actor_grad="dynamics", checkpoint=checkpoint)
    compiled = _agent(actor_grad="dynamics", compile=True, checkpoint=checkpoint)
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
# Configuration errors
# ---------------------------------------------------------------------------


def test_unknown_actor_grad_is_rejected():
    with pytest.raises(ValueError, match="model.actor_grad must be one of"):
        _agent(actor_grad="backprop")


@pytest.mark.parametrize("mix", [-0.1, 1.5])
def test_mix_weight_out_of_range_is_rejected(mix):
    with pytest.raises(ValueError, match="actor_grad_mix"):
        _agent(actor_grad="mix", mix=mix)


def _discrete_space():
    from types import SimpleNamespace

    # What the r2dreamer env wrappers expose for a discrete action space (an int n and the flag).
    return SimpleNamespace(n=4, discrete=True)


@pytest.mark.parametrize("actor_grad", ["dynamics", "mix"])
def test_discrete_actions_are_rejected(actor_grad):
    with pytest.raises(ValueError, match="continuous, reparameterisable"):
        _agent(actor_grad=actor_grad, separation=False, act_space=_discrete_space())


def test_data_parallel_is_rejected():
    from dreamer import Dreamer

    cfg = _config(actor_grad="dynamics", recompute=False)  # option A has its own one-GPU check
    cfg.train_devices = [DEVICE, DEVICE]
    box = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    with pytest.raises(ValueError, match="actor_grad=dynamics supports one training GPU only"):
        Dreamer(cfg, gym.spaces.Dict({"policy": box, "opponent": box}), gym.spaces.Box(-1.0, 1.0, (2,)))


def test_opponent_latent_is_rejected():
    from dreamer import Dreamer

    cfg = _config(actor_grad="dynamics", separation=False)
    cfg.rssm.opponent_latent.enabled = True
    box = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    with pytest.raises(ValueError, match="not supported with rssm.opponent_latent"):
        Dreamer(cfg, gym.spaces.Dict({"policy": box, "opponent": box}), gym.spaces.Box(-1.0, 1.0, (2,)))


def test_reinforce_accepts_what_dynamics_rejects():
    # The checks only apply to the new estimators.
    _agent(actor_grad="reinforce", separation=False, act_space=_discrete_space())
    _agent(actor_grad="reinforce", mix=7.0)
