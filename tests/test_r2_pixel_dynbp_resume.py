"""A reinforce checkpoint of the fb24636 code resumed with model.actor_grad=dynamics (branch r2-eff-ft-dynbp, 2026-10-14):
the fine-tune r2_pfsp/eff_ft_dynbp continues exact_eff_ft (saved by fb24636, reinforce) from a copy of its latest.pt with
dynamics backpropagation. train_dreamer.py restores it with agent.load_state_dict(..., strict=False) and
tools.recursively_load_optim_state_dict, exactly as below.

Checks on the tiny pixel R2 agent of test_r2_pixel_dynbp.py (exact arm):
  - the fb24636 state dict and optimizer state load into the dynamics agent with no missing and no unexpected keys;
  - every frozen copy used by the differentiable imagination (_frozen_encoder/_rssm/_reward/_cont/_actor/_value/
    _slow_value) shares storage with its trained module, so after the in-place load it holds the restored weights (not
    the dynamics agent's own initialisation), and keeps sharing after optimizer steps;
  - weights, optimizer moments and the scaler state equal the reinforce agent's after the load;
  - dynamics updates from the restored state run without NaN and train the actor and the critic.

CPU; in the Isaac Lab container: cd <r2dreamer> && CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_r2_pixel_dynbp_resume.py
"""

import numpy as np
import torch

import tools
from test_r2_pixel_dynbp import _agent, _buffer, _reference_dreamer_cls, _run_updates

FROZEN = ("encoder", "rssm", "reward", "cont", "actor", "value", "_slow_value")


def _frozen_pairs(agent):
    for name in FROZEN:
        frozen = getattr(agent, "_frozen_" + name.lstrip("_"))
        for (n_orig, p_orig), (n_frozen, p_frozen) in zip(
            getattr(agent, name).named_parameters(), frozen.named_parameters()
        ):
            assert n_orig == n_frozen
            yield name + "." + n_orig, p_orig, p_frozen


def test_reinforce_checkpoint_resumes_into_dynamics(tmp_path):
    ref = _agent("exact", seed=0, cls=_reference_dreamer_cls(tmp_path), actor_grad=None)
    buf = _buffer(ref)
    _run_updates(ref, buf, n=2)
    path = tmp_path / "latest.pt"
    torch.save(
        {
            "agent_state_dict": ref.state_dict(),
            "optims_state_dict": tools.recursively_collect_optim_state_dict(ref),
            "scaler_state_dict": ref._scaler.state_dict(),
            "step": 10404928,
        },
        path,
    )
    ck = torch.load(path, map_location="cpu")

    dyn = _agent("exact", seed=1, actor_grad="dynamics")  # another initialisation: the load must replace it
    assert dyn.actor_grad == "dynamics"
    missing, unexpected = dyn.load_state_dict(ck["agent_state_dict"], strict=False)
    assert list(missing) == [] and list(unexpected) == [], (missing, unexpected)
    tools.recursively_load_optim_state_dict(dyn, ck["optims_state_dict"])
    dyn._scaler.load_state_dict(ck["scaler_state_dict"])

    sd_ref, sd_dyn = ref.state_dict(), dyn.state_dict()
    assert sd_ref.keys() == sd_dyn.keys()
    for name in sd_ref:
        assert torch.equal(sd_ref[name], sd_dyn[name]), name
    opt_ref, opt_dyn = ref._optimizer.state_dict(), dyn._optimizer.state_dict()
    assert len(opt_ref["param_groups"]) == len(opt_dyn["param_groups"])
    for g_ref, g_dyn in zip(opt_ref["param_groups"], opt_dyn["param_groups"]):
        assert g_ref["params"] == g_dyn["params"]
    assert opt_ref["state"].keys() == opt_dyn["state"].keys() and len(opt_dyn["state"]) > 0
    for i in opt_ref["state"]:
        for key in opt_ref["state"][i]:
            assert torch.equal(torch.as_tensor(opt_ref["state"][i][key]), torch.as_tensor(opt_dyn["state"][i][key])), (i, key)
    assert dyn._scaler.get_scale() == ref._scaler.get_scale()

    pairs = list(_frozen_pairs(dyn))
    assert len(pairs) > 0
    for name, p_orig, p_frozen in pairs:
        assert p_frozen.data_ptr() == p_orig.data_ptr(), name
        assert not p_frozen.requires_grad, name
        assert torch.equal(p_frozen, sd_ref[name]), name

    before = {n: p.detach().clone() for n, p in dyn.named_parameters()}
    mets = _run_updates(dyn, buf, n=2, seed=300)
    for m in mets:
        assert all(np.isfinite(v) for v in m.values()), {k: v for k, v in m.items() if not np.isfinite(v)}
        assert "loss/policy" in m and "loss/value" in m
    assert [m["opt/grad_scale"] for m in mets] == [1.0] * 2  # no update skipped
    assert any(not torch.equal(p, before[n]) for n, p in dyn.named_parameters() if n.startswith("actor.")), "actor"
    assert any(not torch.equal(p, before[n]) for n, p in dyn.named_parameters() if n.startswith("value.")), "value"
    for name, p_orig, p_frozen in _frozen_pairs(dyn):
        assert p_frozen.data_ptr() == p_orig.data_ptr() and torch.equal(p_frozen, p_orig), name
    print(f"\nrestored {len(sd_ref)} tensors, {len(opt_dyn['state'])} optimizer states, {len(pairs)} shared frozen parameters; "
          f"dynamics losses after the load: " + ", ".join(f"{k} {v:.3g}" for k, v in mets[-1].items() if k.startswith("loss/")))
