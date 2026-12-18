"""Contact-weighted world-model KL (model.contact_weight).

The per-step dynamics KL (and the representation
KL) of the RSSM is weighted by ``w`` on the transitions from ``before`` steps before to ``after`` steps after each
peg-ball contact of the learner's OWN peg, before the mean over the batch. Off by default: with neither ``enable`` nor
``log`` set, :func:`parse_config` returns None and the agent runs the unchanged v5 code (``rssm.kl_loss``).

Config (all optional; defaults below)::

    model.contact_weight:
      enable: false        # weight the KL terms (implies log)
      log: false           # diagnostics only: the window mask and the KL split are logged, the losses stay v5's
      w: 5.0               # weight inside a window (1 outside)
      before: 10           # window = rows c - before .. c + after around every contact row c
      after: 3
      contacts: own        # own: obs[key][..., 0] (Peg_1 = the learner); either: both pegs; event: the stored 20 ms
                           #   `event` flag (either peg, the replay's anchor flag; misses most fast shots)
      key: contact         # obs key written by env.contact_flag (train_dreamer.ContactFlagWrapper), (B, T, 2) [own, opp]
      kl_terms: [dyn, rep] # the terms that get the weight (a term not listed stays v5's clip(KL, free))
      free_bits:           # per term: clamp_then_weight = w * max(KL, free) (free bits unchanged; gradient only where
        dyn: weight_then_clamp   #   KL > free) | weight_then_clamp = max(w * KL, free) (inside a window the free-bits
        rep: clamp_then_weight   #   threshold becomes free / w; outside unchanged) | unclamped_in_window = w * KL in a
                                 #   window (no free bits there), max(KL, free) outside
      normalize: batch_mean      # batch_mean: divided by the micro-batch's mean weight (the term's total weight per
                                 #   batch = the control's); none: plain mean of w * loss
      exclude_first: true        # is_first rows (no transition: the initial state) keep weight 1
      cross_episodes: false      # a window stops at an episode start inside the sampled slice

Time base: ``contact`` / ``event`` of row t are in true-state time (the env step that produced obs t); the image of row
t shows the state 1-2 steps earlier (camera delay, ObservationDelayWrapper is inside the flag wrappers). The KL of row
t is the surprise of obs t given rows < t. So the contact transition appears in the KL of rows c+1 (delay 1) or c+2
(delay 2) and the release in rows c+2 / c+3: ``after: 3`` covers both delays.

With ``w = 1`` every weight is exactly 1.0 and the normaliser exactly 1.0, so losses and gradients are bit-identical
to ``rssm.kl_loss`` (tests/test_contact_weight.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import distributions as dists
import torch

_MODES = ("clamp_then_weight", "weight_then_clamp", "unclamped_in_window")


@dataclass
class ContactWeightCfg:
    enable: bool = False
    log: bool = True
    w: float = 5.0
    before: int = 10
    after: int = 3
    contacts: str = "own"
    key: str = "contact"
    kl_terms: tuple = ("dyn", "rep")
    free_bits: dict = field(default_factory=lambda: {"dyn": "weight_then_clamp", "rep": "clamp_then_weight"})
    normalize: str = "batch_mean"
    exclude_first: bool = True
    cross_episodes: bool = False
    free: float = 1.0  # model.kl_free (filled in by parse_config)


def _get(raw, name, default):
    if raw is None:
        return default
    if isinstance(raw, dict):
        return raw.get(name, default)
    return getattr(raw, name, default)


def parse_config(raw, kl_free: float):
    """model.contact_weight -> ContactWeightCfg, or None when neither ``enable`` nor ``log`` is set (v5 path)."""
    enable = bool(_get(raw, "enable", False))
    log = bool(_get(raw, "log", False)) or enable
    if not log:
        return None
    d = ContactWeightCfg()
    fb_raw = _get(raw, "free_bits", None)
    free_bits = dict(d.free_bits)
    if fb_raw is not None:
        if isinstance(fb_raw, str):  # one mode for every term
            free_bits = {k: fb_raw for k in free_bits}
        else:
            for k in ("dyn", "rep"):
                v = _get(fb_raw, k, None)
                if v is not None:
                    free_bits[k] = str(v)
    kl_terms = _get(raw, "kl_terms", d.kl_terms)
    kl_terms = (kl_terms,) if isinstance(kl_terms, str) else tuple(str(t) for t in kl_terms)
    cfg = ContactWeightCfg(
        enable=enable, log=True, w=float(_get(raw, "w", d.w)), before=int(_get(raw, "before", d.before)),
        after=int(_get(raw, "after", d.after)), contacts=str(_get(raw, "contacts", d.contacts)),
        key=str(_get(raw, "key", d.key)), kl_terms=kl_terms, free_bits=free_bits,
        normalize=str(_get(raw, "normalize", d.normalize)), exclude_first=bool(_get(raw, "exclude_first", True)),
        cross_episodes=bool(_get(raw, "cross_episodes", False)), free=float(kl_free))
    if cfg.contacts not in ("own", "either", "event"):
        raise ValueError(f"model.contact_weight.contacts must be own | either | event, got {cfg.contacts!r}")
    if not set(cfg.kl_terms) <= {"dyn", "rep"}:
        raise ValueError(f"model.contact_weight.kl_terms must be a subset of [dyn, rep], got {list(cfg.kl_terms)}")
    for k, v in cfg.free_bits.items():
        if v not in _MODES:
            raise ValueError(f"model.contact_weight.free_bits.{k} must be one of {_MODES}, got {v!r}")
    if cfg.normalize not in ("batch_mean", "none"):
        raise ValueError(f"model.contact_weight.normalize must be batch_mean | none, got {cfg.normalize!r}")
    if cfg.before < 0 or cfg.after < 0 or not cfg.w > 0:
        raise ValueError(f"model.contact_weight: before/after must be >= 0 and w > 0 (got {cfg.before}, {cfg.after}, "
                         f"{cfg.w})")
    return cfg


def describe(cfg) -> str:
    if cfg is None:
        return "contact_weight: off (v5 KL)"
    if not cfg.enable:
        return (f"contact_weight: LOG ONLY (losses = v5): windows [-{cfg.before}, +{cfg.after}] around {cfg.contacts} "
                f"contacts (key {cfg.key if cfg.contacts != 'event' else 'event'})")
    return (f"contact_weight: ON, w {cfg.w} on rows [-{cfg.before}, +{cfg.after}] around {cfg.contacts} contacts "
            f"(key {cfg.key if cfg.contacts != 'event' else 'event'}), terms {list(cfg.kl_terms)}, free bits "
            f"{cfg.free_bits}, normalize {cfg.normalize}, exclude_first {cfg.exclude_first}, "
            f"cross_episodes {cfg.cross_episodes}")


def _shift(x: torch.Tensor, d: int, fill) -> torch.Tensor:
    """y[:, t] = x[:, t - d] (fill outside the slice). x: (B, T)."""
    B, T = x.shape
    if d == 0:
        return x
    if abs(d) >= T:
        return torch.full_like(x, fill)
    pad = torch.full((B, abs(d)), fill, dtype=x.dtype, device=x.device)
    if d > 0:
        return torch.cat([pad, x[:, : T - d]], dim=1)
    return torch.cat([x[:, -d:], pad], dim=1)


@torch.no_grad()
def offset_mask(contact: torch.Tensor, is_first: torch.Tensor, lo: int, hi: int, cross_episodes: bool = False):
    """Row t is True when a contact row c with lo <= t - c <= hi exists in the slice (and, unless cross_episodes,
    in the same episode: no is_first in rows c+1..t, or t+1..c). contact, is_first: (B, T) bool."""
    seg = torch.cumsum(is_first.to(torch.int64), dim=1)  # episode index within the slice
    c = contact.to(torch.int64)
    out = torch.zeros_like(contact, dtype=torch.bool)
    for d in range(lo, hi + 1):
        hit = _shift(c, d, 0) > 0
        if not cross_episodes:
            hit = hit & (_shift(seg, d, -1) == seg)
        out = out | hit
    return out


@torch.no_grad()
def window_mask(contact, is_first, before: int, after: int, cross_episodes: bool = False, exclude_first: bool = True):
    """Rows c - before .. c + after around every contact row c (union, no double counting). (B, T) bool."""
    win = offset_mask(contact, is_first, -before, after, cross_episodes)
    if exclude_first:
        win = win & ~is_first
    return win


@torch.no_grad()
def contact_rows(cfg, data, B: int, T: int) -> torch.Tensor:
    if cfg.contacts == "event":
        if "event" not in data.keys():
            raise KeyError("model.contact_weight.contacts 'event' needs the replay's `event` key "
                           "(buffer.prioritized.mode events)")
        return data["event"].reshape(B, T, -1)[..., 0] > 0.5
    if cfg.key not in data.keys():
        raise KeyError(f"model.contact_weight needs the obs key {cfg.key!r} (env.contact_flag.enable: true)")
    f = data[cfg.key].reshape(B, T, -1)
    if cfg.contacts == "own":
        return f[..., 0] > 0.5
    return f.amax(-1) > 0.5


def kl_losses(cfg, post_logit, prior_logit, data, metrics):
    """Per-step (B, T) dyn and rep losses (to be averaged by the caller with torch.mean, as in v5), plus ``cw/*``
    diagnostics in ``metrics``. The raw KLs are computed exactly as in ``rssm.RSSM.kl_loss``."""
    kld = dists.kl
    rep_raw = kld(post_logit, prior_logit.detach()).sum(-1)
    dyn_raw = kld(post_logit.detach(), prior_logit).sum(-1)
    free = cfg.free
    B, T = dyn_raw.shape
    with torch.no_grad():
        contact = contact_rows(cfg, data, B, T)
        is_first = data["is_first"].reshape(B, T, -1)[..., 0] > 0.5
        win = window_mask(contact, is_first, cfg.before, cfg.after, cfg.cross_episodes, cfg.exclude_first)
        ones = torch.ones_like(dyn_raw, dtype=torch.float32)
        weight = torch.where(win, torch.full_like(ones, cfg.w), ones) if cfg.enable else ones
    out = {}
    for name, raw in (("dyn", dyn_raw), ("rep", rep_raw)):
        if not cfg.enable or name not in cfg.kl_terms:
            out[name] = torch.clip(raw, min=free)  # = rssm.kl_loss
            continue
        mode = cfg.free_bits[name]
        if mode == "clamp_then_weight":
            loss = torch.clip(raw, min=free) * weight
        elif mode == "weight_then_clamp":
            loss = torch.clip(raw * weight, min=free)
        else:  # unclamped_in_window
            loss = torch.where(win, raw * weight, torch.clip(raw, min=free))
        if cfg.normalize == "batch_mean":
            loss = loss / weight.mean()
        out[name] = loss
    with torch.no_grad():
        nf = (~is_first).float()
        wf = win.float() * nf
        of = (~win).float() * nf
        cross = offset_mask(contact, is_first, 1, max(cfg.after, 1), cfg.cross_episodes) & ~is_first
        cf = cross.float()
        d = dyn_raw.detach().float()
        r = rep_raw.detach().float()

        def mmean(x, m):
            return (x * m).sum() / m.sum().clamp(min=1.0)

        metrics["cw/contact_rate"] = contact.float().mean()
        metrics["cw/window_share"] = wf.sum() / nf.sum().clamp(min=1.0)
        metrics["cw/weight_mean"] = weight.mean()
        metrics["cw/weight_share_window"] = (weight * win.float()).sum() / weight.sum()
        metrics["cw/dyn_kl_win"] = mmean(d, wf)
        metrics["cw/dyn_kl_out"] = mmean(d, of)
        metrics["cw/dyn_kl_cross"] = mmean(d, cf)  # rows c+1..c+after: the contact and release transitions
        metrics["cw/rep_kl_win"] = mmean(r, wf)
        metrics["cw/rep_kl_out"] = mmean(r, of)
        metrics["cw/dyn_below_free_win"] = mmean((d < free).float(), wf)
        metrics["cw/dyn_below_free_out"] = mmean((d < free).float(), of)
        # share of window rows whose dyn KL is in [free / w, free): no gradient with clamp_then_weight, a gradient
        # with weight_then_clamp (what the free bits hide)
        metrics["cw/dyn_free_band_win"] = mmean(((d >= free / cfg.w) & (d < free)).float(), wf)
    return out["dyn"], out["rep"]
