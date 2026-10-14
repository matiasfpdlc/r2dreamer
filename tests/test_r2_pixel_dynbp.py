"""Dynamics backpropagation for the actor (model.actor_grad, 380d030) in the pixel R2-Dreamer setup of the R2 pilot v2
(config-sprite-r2-pfsp-eff-v2.yaml, launcher r2_pfsp_v2_run.sh; branch r2-pilot-v2-dynbp, 2026-10-13).

The run's model section on a tiny model: 32 px images, decoder-free Barlow representation loss (rep_loss r2dreamer,
projector) plus the detached visualisation decoder on the first rows, trajectory mirroring, the learned-priority
replay, two micro-batches per update, float16 autocast with a loss-scaling GradScaler (the GPU path: without CUDA
the default GradScaler disables itself, so the tests install a CPU one), and the launcher's two arms:
  exact   - opponent separation (D-RSSM), self-play imagination, option A: the active opponent's latents are
            recomputed per update from its own seat (its encoder on opponent_image, its RSSM)
  vanilla - no opponent input (opponent_separation off; model.imag_opponent stays "selfplay" as train_dreamer.py
            passes it, without effect)

Checks:
  - reinforce (default and explicit) is bit-identical to fb24636 (= r2-pilot-v2 59d6f2a) in both arms: losses,
    weights, optimizer and scaler state after three eager updates and after two compiled updates;
  - dynamics: the actor loss has no autograd path to any parameter but the actor's (encoder, RSSM, reward and
    continuation heads, critic, Barlow projector, visualisation decoder, opponent encoder/RSSM/actor); the critic
    loss reaches the critic only; the imagined opponent's start latents, command and RSSM input carry no graph, so
    its command enters our transition as a constant; updates run without NaN and train every module;
  - float16: the dynamics actor loss differentiates the frozen symexp-twohot heads' mode, whose logit gradient
    p_i (b_i - mode) reaches ~1.9e6 per unit at uniform probabilities (bins up to symexp(20) = 4.9e8); it is
    computed in float32 but enters the float16 backward of the heads' last layer, so with loss scaling it overflows
    (inf, NaN through the zero-initialised weights) at scales where reinforce does not. The scaler catches it,
    skips the whole update and halves the scale; from the GPU default 65536 the scale backs off, then training
    proceeds (the state run 1m_s80_eff_nonoise_dynbp: 128 at 5k steps, recovering to 8k-32k; reinforce 131k);
  - compiled (compile_mode default: the run's reduce-overhead without CUDA graphs, which CPU lacks): same losses
    and actor gradient as eager; the same graph-break
    reasons as reinforce (two more graphs: the ReturnEMA quantile break, which reinforce has too, now sits inside
    the nested _actor_critic_dynbp, so the parent frame is split at that call as well), no recompilation after the
    warm-up updates.

CPU; needs torch, torchrl and tensordict (run in the Isaac Lab container):

    cd <r2dreamer> && CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_r2_pixel_dynbp.py

The fb24636 reference dreamer.py comes from KLASK_REF_DREAMER (a path) or ``git show fb24636:dreamer.py``. The run
config is compared when found (KLASK_RUN_CONFIG, or next to the r2dreamer checkout in a deployed copy or worktree).
"""

import copy
import importlib.util
import os
import random
import subprocess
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
from torch.amp import GradScaler, autocast  # noqa: E402

DEVICE = "cpu"
REF_COMMIT = "fb24636"
IMG = 32
ARMS = ("exact", "vanilla")
RUN_CONFIG = "config-sprite-r2-pfsp-eff-v2.yaml"
# The model section of config-sprite-r2-pfsp-eff-v2.yaml (over configs/model/size50M.yaml), checked against the file
# in test_run_config_model_section when it is found.
RUN_MODEL = {
    "rep_loss": "r2dreamer",
    "viz_decoder": True,
    "viz_decoder_batch": 4,
    "imag_opponent_recompute": True,
    "compile": True,
    "compile_mode": "reduce-overhead",
    "inference_compile_mode": "default",
    "loss_scales": {"smoothness": 0.002, "barlow": 0.0125},
}
# What train_dreamer.py passes to the model for the launcher's arms (opponent_separation dict of the run config).
RUN_ARM = {
    "exact": {"opponent_separation": True, "imag_opponent": "selfplay"},
    "vanilla": {"opponent_separation": False, "imag_opponent": "selfplay"},
}


# ---------------------------------------------------------------------------
# A tiny pixel R2 agent with the run's model section
# ---------------------------------------------------------------------------


def _config(arm, actor_grad="reinforce", compile=False, checkpoint=None):
    base = OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml")
    size = OmegaConf.load(R2 / "configs" / "model" / "size50M.yaml")
    size.pop("defaults", None)
    keys = {"mlp_keys": "$^", "cnn_keys": "image"}
    root = OmegaConf.create({"device": DEVICE, "env": {"encoder": dict(keys), "decoder": dict(keys)}})
    root.model = OmegaConf.merge(base, size, OmegaConf.create(RUN_MODEL))
    m = root.model
    m.compile_mode = "default"  # the run's reduce-overhead adds CUDA graphs, which need a GPU
    m.deter, m.hidden, m.discrete, m.depth, m.units = 64, 32, 4, 4, 32
    m.rssm.stoch = 4
    m.imag_horizon = 4
    m.prio_burn_in = 2
    m.viz_decoder_batch = 2  # the first 2 of 4 rows per micro-batch (the run: 4 of 10)
    m.compile = compile
    m.opponent_separation = RUN_ARM[arm]["opponent_separation"]
    m.imag_opponent = RUN_ARM[arm]["imag_opponent"]
    m.trajectory_mirroring = True
    m.aligned_opponent_action = True
    m.train_device = DEVICE
    m.sim_device = DEVICE
    m.train_devices = [DEVICE]
    m.micro_batch_size = 4
    if actor_grad is not None:
        m.actor_grad = actor_grad
        if checkpoint is not None:
            m.actor_grad_checkpoint = checkpoint
    else:  # a config written before the option existed (the fb24636 reference)
        del m["actor_grad"]
        del m["actor_grad_mix"]
        del m["actor_grad_checkpoint"]
    return m


def _agent(arm, seed=0, cls=None, scale=1.0, **kw):
    if cls is None:
        from dreamer import Dreamer as cls

    torch.manual_seed(seed)
    obs_space = gym.spaces.Dict({"image": gym.spaces.Box(0, 255, (IMG, IMG, 3), dtype=np.uint8)})
    act_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    agent = cls(_config(arm, **kw), obs_space, act_space).to(DEVICE)
    if agent.opponent_separation:
        # train_dreamer.py installs the self-play opponent only with opponent separation. The opponent = copies of
        # the agent's encoder, RSSM and actor (a 'latest' rotation); requires_grad stays True here, so a gradient
        # reaching them would show up.
        enc, rssm, actor = (copy.deepcopy(mod).eval() for mod in (agent.encoder, agent.rssm, agent.actor))
        agent.set_imag_opponent_networks(rssm, actor, enc)
    if scale is not None:
        # The GPU path: float16 autocast with loss scaling and inf/NaN checks (GradScaler() disables itself in a
        # process without CUDA). The tiny model's float16 backward overflows at the GPU's initial scale 65536 (the
        # world model at >= 2^12, the dynamics actor loss at >= 2^4: see the float16 tests), so the default here is
        # a workable 1.0 and the float16 tests start from 65536.
        agent._scaler = GradScaler(DEVICE, init_scale=scale)
    return agent


def _assert_trained(agent, before, prefixes=("actor.", "value.", "rssm.", "reward.", "cont.", "encoder.", "prj.", "decoder.")):
    for prefix in prefixes:
        assert any(not torch.equal(p, before[n]) for n, p in agent.named_parameters() if n.startswith(prefix)), prefix


def _buffer(agent, envs=4, rows=120, batch_size=4, batch_length=8):
    """Learned-priority buffer with mirrored rows (8 rows = 2 micro-batches of 4), synthetic pixel transitions:
    random images for both seats, +-1000 goals at episode ends (zero-sum), zero stored latents."""
    from buffer import PrioritizedBuffer

    config = SimpleNamespace(
        device=DEVICE, storage_device="cpu", batch_size=batch_size, batch_length=batch_length,
        max_size=envs * rows, mirror=True, mirror_opp_warm_start=False, aligned_opponent_action=True,
        slice_sampling="crossing",
        prioritized=SimpleNamespace(
            alpha=0.7, beta=0.0, baseline_priority=1.0, mode="learned", uniform_frac=0.5,
            bucket_stride=4, eps=1e-3, stats_decay=0.99, reward_agg=(0.5, 0.5), value_agg=(0.25, 0.75),
        ),
    )
    buf = PrioritizedBuffer(config)
    S, K, D = agent.rssm._stoch, agent.rssm._discrete, agent.rssm._deter
    g = torch.Generator().manual_seed(123)
    ep = 30
    for t in range(rows + 30):
        end = t % ep == ep - 1
        rew = torch.where(torch.rand(envs, 1, generator=g) < 0.5, 1000.0, -1000.0) if end else torch.zeros(envs, 1)
        row = {
            "image": torch.randint(0, 255, (envs, IMG, IMG, 3), generator=g, dtype=torch.uint8),
            "opponent_image": torch.randint(0, 255, (envs, IMG, IMG, 3), generator=g, dtype=torch.uint8),
            "action": torch.rand(envs, 2, generator=g) * 2 - 1,
            "opponent_action": torch.rand(envs, 2, generator=g) * 2 - 1,
            "policy": torch.zeros(envs, 1),
            "opponent": torch.zeros(envs, 1),
            "reward": rew,
            "opponent_reward": -rew,
            "is_first": torch.full((envs, 1), t % ep == 0),
            "is_terminal": torch.full((envs, 1), end),
            "is_last": torch.full((envs, 1), end),
            "stoch": torch.zeros(envs, S, K),
            "deter": torch.zeros(envs, D),
            "episode": torch.full((envs,), t // ep, dtype=torch.int64),
        }
        buf.add_transition(TensorDict(row, batch_size=[envs]))
    return buf


def _seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _run_updates(agent, buf, n=3, seed=100):
    mets = []
    for k in range(n):
        _seed(seed + k)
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
    assert opt_a.keys() == opt_b.keys()
    for i in opt_a:
        for key in opt_a[i]:
            assert torch.equal(torch.as_tensor(opt_a[i][key]), torch.as_tensor(opt_b[i][key])), (i, key)
    assert a._scaler.get_scale() == b._scaler.get_scale()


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


def _private_inductor_cache(tmp_path, monkeypatch):
    """Cold compile in a private cache from a clean dynamo state (see tests/test_actor_dynbp.py)."""
    import torch._dynamo
    import torch._functorch.config as functorch_config
    import torch._inductor.config as inductor_config

    torch._dynamo.reset()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setattr(inductor_config, "fx_graph_cache", False)
    monkeypatch.setattr(functorch_config, "enable_autograd_cache", False)
    return inductor_config


def _run_config_path():
    env = os.environ.get("KLASK_RUN_CONFIG")
    candidates = [Path(env)] if env else []
    candidates += [
        R2.parent / RUN_CONFIG,  # deployed copy: scripts/dreamer/r2dreamer
        R2.parents[1] / "src" / "klask_rl" / "scripts" / "dreamer" / RUN_CONFIG,  # worktree: third_party/r2dreamer
    ]
    return next((p for p in candidates if p.is_file()), None)


def test_run_config_model_section():
    """The tiny agent uses the run's model section; the run itself leaves actor_grad at the default (reinforce),
    the launcher's *_dynbp arms add model.actor_grad=dynamics."""
    path = _run_config_path()
    if path is None:
        pytest.skip(f"{RUN_CONFIG} not found (set KLASK_RUN_CONFIG)")
    model = OmegaConf.to_container(OmegaConf.load(path).model)
    assert model == RUN_MODEL
    assert OmegaConf.load(path).defaults[0] == {"model": "size50M"}
    assert OmegaConf.load(R2 / "configs" / "model" / "_base_.yaml").actor_grad == "reinforce"
    assert _agent("exact", actor_grad=None).actor_grad == "reinforce"


# ---------------------------------------------------------------------------
# reinforce (default): bit-identical to fb24636 = r2-pilot-v2 59d6f2a
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 65536.0], ids=["scale1", "scale65536"])
@pytest.mark.parametrize("arm", ARMS)
def test_reinforce_updates_are_bit_identical_to_fb24636(tmp_path, arm, scale):
    """Three updates from the same seed: fb24636, the current code with the default config (no actor_grad key) and
    with actor_grad=reinforce end with identical losses, weights, optimizer and scaler states. At scale 1 every
    update steps (checked); at the GPU's initial 65536 the tiny model's float16 backward overflows and the updates
    are skipped identically (the skip path)."""
    Ref = _reference_dreamer_cls(tmp_path)
    ref = _agent(arm, cls=Ref, actor_grad=None, scale=scale)
    before = {n: p.detach().clone() for n, p in ref.named_parameters()}
    mets_ref = _run_updates(ref, _buffer(ref))
    assert all(np.isfinite(m["loss/barlow"]) for m in mets_ref) and "loss/image" in mets_ref[0]
    if scale == 1.0:
        assert [m["opt/grad_scale"] for m in mets_ref] == [1.0] * 3
        _assert_trained(ref, before)
    for agent in (_agent(arm, actor_grad=None, scale=scale), _agent(arm, actor_grad="reinforce", scale=scale)):
        _assert_same_run(ref, agent, mets_ref, _run_updates(agent, _buffer(agent)))


@pytest.mark.parametrize("arm", ARMS)
def test_reinforce_compiled_is_bit_identical_to_fb24636(tmp_path, monkeypatch, arm):
    """The run compiles the training step and the option-A recompute (here with compile_mode default)."""
    pytest.importorskip("torch._inductor")
    _private_inductor_cache(tmp_path, monkeypatch)
    Ref = _reference_dreamer_cls(tmp_path)
    ref, new = _agent(arm, cls=Ref, actor_grad=None, compile=True), _agent(arm, compile=True)
    before = {n: p.detach().clone() for n, p in ref.named_parameters()}
    mets_ref = _run_updates(ref, _buffer(ref), n=2)
    _assert_trained(ref, before)
    _assert_same_run(ref, new, mets_ref, _run_updates(new, _buffer(new), n=2))


# ---------------------------------------------------------------------------
# dynamics: where the actor loss's gradient goes (integrated update, float16 autocast + GradScaler)
# ---------------------------------------------------------------------------


def _check_at_backward(agent, monkeypatch, check):
    """Run ``check(losses)`` on each micro-batch's dynbp losses right before its backward (graph alive)."""
    box = {"calls": 0}
    orig_ac, orig_scale = agent._actor_critic_dynbp, agent._scaler.scale

    def actor_critic(*args, **kwargs):
        box["losses"] = kwargs["losses"]
        return orig_ac(*args, **kwargs)

    def scale(loss):
        check(box.pop("losses"))
        box["calls"] += 1
        return orig_scale(loss)

    monkeypatch.setattr(agent, "_actor_critic_dynbp", actor_critic)
    monkeypatch.setattr(agent._scaler, "scale", scale)
    return box


def _reached(loss, named):
    names, params = zip(*named)
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return {n: g for n, g in zip(names, grads) if g is not None}


@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("arm", ARMS)
def test_dynamics_actor_loss_has_no_path_to_any_other_parameter(monkeypatch, arm, checkpoint):
    """In the real update, the policy loss has an autograd path to the actor's parameters only: nothing to the
    encoder, RSSM, reward/continuation heads, critic, Barlow projector, visualisation decoder or the opponent's
    encoder/RSSM/actor (``torch.autograd.grad`` returns None: not even a zero gradient). The critic loss reaches
    the critic only. Frozen copies and the slow critic cannot take a gradient (requires_grad False)."""
    agent = _agent(arm, actor_grad="dynamics", checkpoint=checkpoint)
    trainable = [(n, p) for n, p in agent.named_parameters() if p.requires_grad]
    prefixes = {n.split(".")[0] for n, _ in trainable}
    expected = {"encoder", "rssm", "reward", "cont", "actor", "value", "prj", "decoder"}
    if arm == "exact":
        expected |= {"_imag_opp_rssm", "_imag_opp_actor", "_imag_opp_encoder"}
    assert prefixes == expected, prefixes
    for name, p in agent.named_parameters():
        if name.startswith(("_frozen_", "_slow_value")):
            assert not p.requires_grad, name
    actor = [(n, p) for n, p in trainable if n.startswith("actor.")]
    others = [(n, p) for n, p in trainable if not n.startswith("actor.")]
    critic_others = [(n, p) for n, p in trainable if not n.startswith("value.")]

    def check(losses):
        got = _reached(losses["policy"], actor)
        assert len(got) == len(actor) and sum(float(g.abs().sum()) for g in got.values()) > 0
        assert not _reached(losses["policy"], others)
        assert sum(float(g.abs().sum()) for g in _reached(losses["value"], [(n, p) for n, p in trainable
                                                                              if n.startswith("value.")]).values()) > 0
        assert not _reached(losses["value"], critic_others)

    box = _check_at_backward(agent, monkeypatch, check)
    mets = _run_updates(agent, _buffer(agent), n=1)[0]
    assert box["calls"] == 2  # both micro-batches
    assert np.isfinite(mets["loss/policy"])


@pytest.mark.parametrize("arm", ARMS)
def test_dynamics_whole_update_policy_gradient_reaches_the_actor_only(arm):
    """All loss scales but the policy's at 0, both micro-batches of a sampled batch accumulated (float16 autocast,
    GradScaler at a workable scale): the actor has a non-zero finite gradient, every other parameter none or
    exactly zero."""
    agent = _agent(arm, actor_grad="dynamics")
    agent._loss_scales = {k: (1.0 if k == "policy" else 0.0) for k in agent._loss_scales}
    buf = _buffer(agent)
    _seed(3)
    data, _, initial, _ = buf.sample()
    p_data = agent.preprocess(data)
    if agent._imag_opp_encoder is not None:
        agent._recompute_opponent_latents(p_data)
    mbs = agent.micro_batch_size
    assert p_data.shape[0] == 2 * mbs
    for s in range(0, p_data.shape[0], mbs):
        with autocast(device_type=DEVICE, dtype=torch.float16):
            agent._cal_grad(p_data[s : s + mbs], (initial[0][s : s + mbs], initial[1][s : s + mbs]), 0.5)
    assert sum(float(p.grad.abs().sum()) for n, p in agent.named_parameters() if n.startswith("actor.")) > 0
    assert all(torch.isfinite(p.grad).all() for n, p in agent.named_parameters() if n.startswith("actor."))
    for name, p in agent.named_parameters():
        if not name.startswith("actor."):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, name


def test_exact_arm_opponent_is_a_constant_input(monkeypatch):
    """Exact arm, dynamics: the option-A opponent latents (imagination starts of the opponent) are computed under
    no_grad; in imagination the opponent's command and its RSSM input carry no graph; in our transition input
    [our command, opponent command] only our part has a path to the actor (the opponent part a zero gradient)."""
    agent = _agent("exact", actor_grad="dynamics")
    act_dim = agent.act_dim
    seen = {"opp_latents": [], "opp_action": [], "opp_prev": [], "wm_action": []}

    orig_recompute = agent._recompute_opponent_latents

    def recompute(p_data, *a, **k):
        orig_recompute(p_data, *a, **k)
        seen["opp_latents"] += [p_data["opp_stoch"], p_data["opp_deter"]]

    monkeypatch.setattr(agent, "_recompute_opponent_latents", recompute)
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

    monkeypatch.setattr(opp_actor, "forward", actor_fwd)
    monkeypatch.setattr(opp_rssm, "img_step", lambda s, d, prev, **k: (seen["opp_prev"].append(prev), orig_opp_img(s, d, prev, **k))[1])
    our_img = agent._frozen_rssm.img_step
    monkeypatch.setattr(agent._frozen_rssm, "img_step", lambda s, d, a, **k: (seen["wm_action"].append(a), our_img(s, d, a, **k))[1])
    actor_params = [p for n, p in agent.named_parameters() if n.startswith("actor.")]
    H = agent.imag_horizon + 1
    orig_ac = agent._actor_critic_dynbp

    def actor_critic(*a, **k):  # each micro-batch's imagination starts with empty records
        for key in ("opp_action", "opp_prev", "wm_action"):  # (backward re-runs checkpointed steps: more entries)
            seen[key].clear()
        return orig_ac(*a, **k)

    monkeypatch.setattr(agent, "_actor_critic_dynbp", actor_critic)

    def check(losses):
        forward_steps = list(seen["wm_action"])
        assert len(forward_steps) == H - 1 and len(seen["opp_action"]) == len(seen["opp_prev"]) == H - 1
        assert not any(t.requires_grad for t in seen["opp_action"] + seen["opp_prev"] + seen["opp_latents"])
        for a in forward_steps:
            assert a.requires_grad
            own = torch.autograd.grad(a[:, :act_dim].sum(), actor_params, retain_graph=True, allow_unused=True)
            assert sum(float(x.abs().sum()) for x in own if x is not None) > 0
            opp = torch.autograd.grad(a[:, act_dim:].sum(), actor_params, retain_graph=True, allow_unused=True)
            assert all(x is None or float(x.abs().max()) == 0.0 for x in opp)

    box = _check_at_backward(agent, monkeypatch, check)
    _run_updates(agent, _buffer(agent), n=1)
    assert box["calls"] == 2 and len(seen["opp_latents"]) == 2  # one recompute per update, both micro-batches checked


@pytest.mark.parametrize("arm", ARMS)
def test_dynamics_updates_run_without_nan_and_train(arm):
    agent = _agent(arm, actor_grad="dynamics")
    before = {n: p.detach().clone() for n, p in agent.named_parameters()}
    mets = _run_updates(agent, _buffer(agent), n=3)
    for m in mets:
        assert all(np.isfinite(v) for v in m.values()), {k: v for k, v in m.items() if not np.isfinite(v)}
        for key in ("loss/policy", "loss/value", "loss/repval", "loss/barlow", "loss/image", "loss/dyn", "loss/rew"):
            assert key in m, key
    assert [m["opt/grad_scale"] for m in mets] == [1.0] * 3  # no update skipped
    _assert_trained(agent, before)
    for name, p in agent.named_parameters():
        assert torch.isfinite(p).all(), name
        if name.startswith("_imag_opp_"):
            assert torch.equal(p, before[name]), name  # the opponent is not trained by the learner's update
    # The frozen copies still share storage with the trained modules.
    for live, frozen in ((agent.rssm, agent._frozen_rssm), (agent.actor, agent._frozen_actor),
                         (agent.reward, agent._frozen_reward), (agent.value, agent._frozen_value)):
        for p, q in zip(live.parameters(), frozen.parameters()):
            assert p.data_ptr() == q.data_ptr()
    if arm == "exact":
        assert "timing/opp_recompute_ms" in agent.update(_buffer(agent))


def test_twohot_mode_gradient_explains_the_float16_overflow():
    """The mechanism: d mode / d logits = p_i (b_i - mode) of the symexp-twohot heads (reward, critic) is up to
    symexp(20) / 255 = 1.9e6 at uniform probabilities, beyond float16's 65504 at loss scale 1; with a zero
    last layer (outscale 0, the initial heads) float16 turns it into NaN (0 * inf) although the true gradient
    with respect to the features is exactly 0 (float32)."""
    import distributions as dists

    agent = _agent("exact", actor_grad="dynamics")
    logits = torch.zeros(1, 255, requires_grad=True)
    (g,) = torch.autograd.grad(dists.symexp_twohot(logits, 255).mode().sum(), logits)
    assert float(g.abs().max()) > 1e6 > torch.finfo(torch.float16).max
    head = agent._frozen_reward
    assert float(head.last.weight.abs().max()) == 0.0  # outscale 0
    feat = torch.randn(8, agent.rssm.feat_size, requires_grad=True)
    (g32,) = torch.autograd.grad(head(feat).mode().sum(), feat)
    assert float(g32.abs().max()) == 0.0
    with autocast(device_type=DEVICE, dtype=torch.float16):
        out = head(feat).mode().sum()
    (g16,) = torch.autograd.grad(out * 16.0, feat)
    assert not torch.isfinite(g16).all()


@pytest.mark.parametrize("arm", ARMS)
def test_dynamics_float16_scale_backs_off_then_trains(arm):
    """From the GPU's initial scale 65536: overflowing updates are skipped and halve the scale until it is workable,
    then every module trains; no inf/NaN reaches the weights."""
    agent = _agent(arm, actor_grad="dynamics", scale=65536.0)
    buf = _buffer(agent)
    mets = _run_updates(agent, buf, n=20)
    scales = [m["opt/grad_scale"] for m in mets]
    print(arm, "grad scale per update:", scales)
    assert scales[0] < 65536.0 and scales[-1] == scales[-2] == scales[-3]  # backed off, then stable (stepping)
    before = {n: p.detach().clone() for n, p in agent.named_parameters()}
    more = _run_updates(agent, buf, n=3, seed=300)
    assert [m["opt/grad_scale"] for m in more] == [scales[-1]] * 3
    _assert_trained(agent, before)
    assert all(torch.isfinite(p).all() for p in agent.parameters())
    assert all(np.isfinite(m["opt/loss"]) for m in more)


def test_float16_overflow_skips_the_whole_update():
    """One GradScaler and one optimizer step serve all modules: an overflow in the float16 backward (with dynamics
    most likely in the imagination's backward through the RSSM) skips the update of the world model too, halves the
    scale and leaves no inf/NaN in the weights; at a workable scale the update proceeds."""
    agent = _agent("exact", actor_grad="dynamics")
    agent._scaler = GradScaler(DEVICE, init_scale=2.0**40)
    buf = _buffer(agent)
    before = {n: p.detach().clone() for n, p in agent.named_parameters()}
    mets = _run_updates(agent, buf, n=1)[0]
    assert mets["opt/grad_scale"] == 2.0**39
    for name, p in agent.named_parameters():
        if not name.startswith(("_slow_value.", "_frozen_slow_value.")):  # the critic's EMA target moves every update
            assert torch.equal(p, before[name]), name
    agent._scaler = GradScaler(DEVICE, init_scale=1.0)
    mets = _run_updates(agent, buf, n=1)[0]
    assert mets["opt/grad_scale"] == 1.0 and np.isfinite(mets["opt/loss"])
    assert any(not torch.equal(p, before[n]) for n, p in agent.named_parameters() if n.startswith("rssm."))
    assert all(torch.isfinite(p).all() for p in agent.parameters())


# ---------------------------------------------------------------------------
# compiled (compile_mode default, the run's reduce-overhead without CUDA graphs)
# ---------------------------------------------------------------------------


def _deterministic_sampling(monkeypatch):
    """Noise-free samples (see tests/test_actor_dynbp.py): compiled graphs may reorder the data-independent noise
    draws, so eager and compiled imaginations only agree without noise."""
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


@pytest.mark.parametrize("arm", ARMS)
def test_dynamics_update_compiled_matches_eager(tmp_path, monkeypatch, arm):
    """The compiled step with dynamics backpropagation (checkpointing on, as the run) gives the eager update: same
    losses (float16 autocast in both) and the same accumulated actor gradient at the optimizer step (compared as
    gradients: LaProp's first steps are ~lr * sign(g), dominated by near-zero elements). Scalar CPU kernels
    (cpp.simdlen 1): torch 2.7's CPU vectorizer emits invalid C++ for the differentiable lambda return's backward
    (CPU backend only)."""
    pytest.importorskip("torch._inductor")
    inductor_config = _private_inductor_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(inductor_config.cpp, "simdlen", 1)
    _deterministic_sampling(monkeypatch)
    out = {}
    for name, agent in (("eager", _agent(arm, actor_grad="dynamics")),
                        ("compiled", _agent(arm, actor_grad="dynamics", compile=True))):
        grads = {}
        step = agent._optimizer.step

        def record(*a, _agent=agent, _grads=grads, _step=step, **k):
            _grads.update({n: p.grad.detach().clone() for n, p in _agent.named_parameters() if n.startswith("actor.")})
            return _step(*a, **k)

        monkeypatch.setattr(agent._optimizer, "step", record)
        out[name] = (_run_updates(agent, _buffer(agent), n=1)[0], grads)
    (m_e, g_e), (m_c, g_c) = out["eager"], out["compiled"]
    for key in ("loss/policy", "loss/value", "loss/repval", "loss/barlow", "loss/image", "loss/dyn", "ret", "opt/loss"):
        assert np.isclose(m_e[key], m_c[key], rtol=2e-2, atol=1e-4), (key, m_e[key], m_c[key])
    assert m_e["opt/grad_scale"] == m_c["opt/grad_scale"]
    assert g_e.keys() == g_c.keys() and len(g_e) > 0
    ve = torch.cat([g_e[n].flatten() for n in g_e])
    vc = torch.cat([g_c[n].flatten() for n in g_e])
    cos = float(torch.nn.functional.cosine_similarity(ve, vc, dim=0))
    print(arm, "actor gradient cosine compiled vs eager", cos, "norms", float(ve.norm()), float(vc.norm()))
    assert float(ve.norm()) > 0 and cos > 0.99, cos
    assert np.isclose(float(vc.norm()), float(ve.norm()), rtol=5e-2)


def _dynamo_counts():
    from torch._dynamo.utils import counters

    breaks = {}
    for group, values in counters.items():
        if "break" in group:
            for reason, count in values.items():
                breaks[f"{group}: {reason}"] = count
    return {"unique_graphs": counters["stats"]["unique_graphs"], "breaks": breaks}


def test_dynamics_compiles_like_reinforce_and_does_not_recompile(tmp_path, monkeypatch):
    """Exact arm (the dynbp run), compiled: dynamics has the same graph-break reasons as reinforce (the ReturnEMA
    quantile's data-dependent aten.equal, GradScaler.scale, Tensor.backward) and at most two more graphs (that
    quantile break sits in the nested _actor_critic_dynbp, so the parent frame is split at the call too); neither
    compiles anything new after the warm-up updates."""
    pytest.importorskip("torch._inductor")
    import torch._dynamo
    from torch._dynamo.utils import counters

    inductor_config = _private_inductor_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(inductor_config.cpp, "simdlen", 1)
    out = {}
    for actor_grad in ("reinforce", "dynamics"):
        torch._dynamo.reset()
        counters.clear()
        agent = _agent("exact", actor_grad=actor_grad, compile=True)
        buf = _buffer(agent)
        per_update = []
        for k in range(4):
            _run_updates(agent, buf, n=1, seed=200 + k)
            per_update.append(_dynamo_counts())
        out[actor_grad] = per_update
        print(actor_grad, per_update[-1])
        # Nothing traced after the warm-up: no new graphs, no new graph breaks.
        assert per_update[3]["unique_graphs"] == per_update[1]["unique_graphs"], per_update
        assert per_update[3]["breaks"] == per_update[1]["breaks"], per_update
    assert set(out["dynamics"][-1]["breaks"]) == set(out["reinforce"][-1]["breaks"]), out
    assert out["reinforce"][-1]["unique_graphs"] <= out["dynamics"][-1]["unique_graphs"] <= out["reinforce"][-1]["unique_graphs"] + 2, out
