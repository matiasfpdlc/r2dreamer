import torch
from torch import distributions as torchd
from torch import nn

import distributions as dists
from networks import BlockLinear, LambdaLayer
from tools import rpad, weight_init_


class Deter(nn.Module):
    def __init__(self, deter, stoch, act_dim, hidden, blocks, dynlayers, act="SiLU"):
        super().__init__()
        self.blocks = int(blocks)
        self.dynlayers = int(dynlayers)
        act = getattr(torch.nn, act)
        self._dyn_in0 = nn.Sequential(
            nn.Linear(deter, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_in1 = nn.Sequential(
            nn.Linear(stoch, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_in2 = nn.Sequential(
            nn.Linear(act_dim, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_hid = nn.Sequential()
        in_ch = (3 * hidden + deter // self.blocks) * self.blocks
        for i in range(self.dynlayers):
            self._dyn_hid.add_module(f"dyn_hid_{i}", BlockLinear(in_ch, deter, self.blocks))
            self._dyn_hid.add_module(f"norm_{i}", nn.RMSNorm(deter, eps=1e-04, dtype=torch.float32))
            self._dyn_hid.add_module(f"act_{i}", act())
            in_ch = deter
        self._dyn_gru = BlockLinear(in_ch, 3 * deter, self.blocks)
        self.flat2group = lambda x: x.reshape(*x.shape[:-1], self.blocks, -1)
        self.group2flat = lambda x: x.reshape(*x.shape[:-2], -1)

    def forward(self, stoch, deter, action):
        """Deterministic state transition (block-GRU style)."""
        # (B, S, K), (B, D), (B, A)
        B = action.shape[0]

        # Flatten stochastic state and normalize action magnitude.
        # (B, S*K)
        stoch = stoch.reshape(B, -1)
        action = action / torch.clip(torch.abs(action), min=1.0).detach()
        # (B, U)
        x0 = self._dyn_in0(deter)
        x1 = self._dyn_in1(stoch)
        x2 = self._dyn_in2(action)

        # Concatenate projected inputs and broadcast over blocks.
        # (B, 3*U)
        x = torch.cat([x0, x1, x2], -1)
        # (B, G, 3*U)
        x = x.unsqueeze(-2).expand(-1, self.blocks, -1)

        # Combine per-block deterministic state with per-block inputs.
        # (B, G, D/G + 3*U) -> (B, D + 3*U*G)
        x = self.group2flat(torch.cat([self.flat2group(deter), x], -1))

        # (B, D)
        x = self._dyn_hid(x)
        # (B, 3*D)
        x = self._dyn_gru(x)

        # Split GRU-style gates block-wise.
        # (B, G, 3*D/G)
        gates = torch.chunk(self.flat2group(x), 3, dim=-1)

        # (B, D)
        reset, cand, update = (self.group2flat(x) for x in gates)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        # (B, D)
        return update * cand + (1 - update) * deter


class OpponentLatent(nn.Module):
    """Latent opponent input u_t for the transition (OL-RSSM).

    u_t replaces the opponent's command as an input of the deterministic
    transition h_{t+1} = f(h_t, s_t, [a_t, u_t]). It is a small categorical
    variable (``groups`` x ``classes`` one-hot) with
      - posterior q(u_t | h_t, s_t, a_t, e_{t+1}): inverse dynamics from the next
        observation's embedding, computed in the same filter step as the next
        stochastic state, so training and deployment use the same filter and the
        opponent's command is never needed;
      - prior p(u_t | h_t, s_t): the opponent model, sampled in imagination.
    """

    def __init__(self, config, deter, flat_stoch, act_dim, embed_size, act):
        super().__init__()
        self.groups = int(config.groups)
        self.classes = int(config.classes)
        self.size = self.groups * self.classes
        hidden = int(config.hidden)
        proj = int(getattr(config, "embed_proj", 512))
        act = getattr(torch.nn, act)
        self._embed_proj = nn.Sequential(
            nn.Linear(embed_size, proj, bias=True), nn.RMSNorm(proj, eps=1e-04, dtype=torch.float32), act()
        )
        self._post = nn.Sequential(
            nn.Linear(deter + flat_stoch + act_dim + proj, hidden, bias=True),
            nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32),
            act(),
            nn.Linear(hidden, self.size, bias=True),
        )
        self._prior = nn.Sequential(
            nn.Linear(deter + flat_stoch, hidden, bias=True),
            nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32),
            act(),
            nn.Linear(hidden, self.size, bias=True),
        )

    def post_logit(self, stoch, deter, action, embed):
        # (B, S*K + D + A + P) -> (B, G, C)
        x = torch.cat([deter, stoch.reshape(stoch.shape[0], -1), action, self._embed_proj(embed)], -1)
        return self._post(x).reshape(-1, self.groups, self.classes)

    def prior_logit(self, stoch, deter):
        x = torch.cat([deter, stoch.reshape(stoch.shape[0], -1)], -1)
        return self._prior(x).reshape(-1, self.groups, self.classes)


class RSSM(nn.Module):
    def __init__(self, config, embed_size, act_dim):
        super().__init__()
        self._stoch = int(config.stoch)
        self._deter = int(config.deter)
        self._hidden = int(config.hidden)
        self._discrete = int(config.discrete)
        act = getattr(torch.nn, config.act)
        self._unimix_ratio = float(config.unimix_ratio)
        self._initial = str(config.initial)
        self._device = torch.device(config.device)
        self._act_dim = act_dim
        self._obs_layers = int(config.obs_layers)
        self._img_layers = int(config.img_layers)
        self._dyn_layers = int(config.dyn_layers)
        self._blocks = int(config.blocks)
        self.flat_stoch = self._stoch * self._discrete
        self.feat_size = self.flat_stoch + self._deter
        # Latent opponent input (OL-RSSM). _act_dim stays the own action size; only
        # the transition's action input widens by the one-hot u.
        ol_cfg = getattr(config, "opponent_latent", None)
        self.opponent_latent = bool(ol_cfg is not None and getattr(ol_cfg, "enabled", False))
        self._u = None
        if self.opponent_latent:
            self._u = OpponentLatent(ol_cfg, self._deter, self.flat_stoch, act_dim, embed_size, config.act)
        self.u_size = self._u.size if self.opponent_latent else 0
        self._deter_net = Deter(
            self._deter,
            self.flat_stoch,
            act_dim + self.u_size,
            self._hidden,
            blocks=self._blocks,
            dynlayers=self._dyn_layers,
            act=config.act,
        )

        self._obs_net = nn.Sequential()
        inp_dim = self._deter + embed_size
        for i in range(self._obs_layers):
            self._obs_net.add_module(f"obs_net_{i}", nn.Linear(inp_dim, self._hidden, bias=True))
            self._obs_net.add_module(f"obs_net_n_{i}", nn.RMSNorm(self._hidden, eps=1e-04, dtype=torch.float32))
            self._obs_net.add_module(f"obs_net_a_{i}", act())
            inp_dim = self._hidden
        self._obs_net.add_module("obs_net_logit", nn.Linear(inp_dim, self._stoch * self._discrete, bias=True))
        self._obs_net.add_module(
            "obs_net_lambda",
            LambdaLayer(lambda x: x.reshape(*x.shape[:-1], self._stoch, self._discrete)),
        )

        self._img_net = nn.Sequential()
        inp_dim = self._deter
        for i in range(self._img_layers):
            self._img_net.add_module(f"img_net_{i}", nn.Linear(inp_dim, self._hidden, bias=True))
            self._img_net.add_module(f"img_net_n_{i}", nn.RMSNorm(self._hidden, eps=1e-04, dtype=torch.float32))
            self._img_net.add_module(f"img_net_a_{i}", act())
            inp_dim = self._hidden
        self._img_net.add_module("img_net_logit", nn.Linear(inp_dim, self._stoch * self._discrete))
        self._img_net.add_module(
            "img_net_lambda",
            LambdaLayer(lambda x: x.reshape(*x.shape[:-1], self._stoch, self._discrete)),
        )
        self.apply(weight_init_)

    def initial(self, batch_size):
        """Return an initial latent state."""
        # (B, D), (B, S, K)
        deter = torch.zeros(batch_size, self._deter, dtype=torch.float32, device=self._device)
        stoch = torch.zeros(batch_size, self._stoch, self._discrete, dtype=torch.float32, device=self._device)
        return stoch, deter

    def observe(self, embed, action, initial, reset, aux=False):
        """Posterior rollout using observations.

        With ``aux=True`` also returns a dict with the opponent-latent posterior and
        prior logits ``u_post``/``u_prior`` (B, T, G, C) (OL-RSSM only).
        """
        # (B, T, E), (B, T, A), ((B, S, K), (B, D)) (B, T)
        L = action.shape[1]
        stoch, deter = initial
        stochs, deters, logits = [], [], []
        u_posts, u_priors = [], []
        for i in range(L):
            # (B, S, K), (B, D), (B, S, K)
            stoch, deter, logit, extra = self._obs_step_ext(stoch, deter, action[:, i], embed[:, i], reset[:, i])
            stochs.append(stoch)
            deters.append(deter)
            logits.append(logit)
            if extra is not None:
                u_posts.append(extra["u_post"])
                u_priors.append(extra["u_prior"])
        # (B, T, S, K), (B, T, D), (B, T, S, K)
        stochs = torch.stack(stochs, dim=1)
        deters = torch.stack(deters, dim=1)
        logits = torch.stack(logits, dim=1)
        if not aux:
            return stochs, deters, logits
        extras = {}
        if u_posts:
            extras = {"u_post": torch.stack(u_posts, dim=1), "u_prior": torch.stack(u_priors, dim=1)}
        return stochs, deters, logits, extras

    def obs_step(self, stoch, deter, prev_action, embed, reset):
        """Single posterior step."""
        stoch, deter, logit, _ = self._obs_step_ext(stoch, deter, prev_action, embed, reset)
        return stoch, deter, logit

    def _obs_step_ext(self, stoch, deter, prev_action, embed, reset):
        """Posterior step; also returns the opponent-latent logits (or None)."""
        # (B, S, K), (B, D), (B, A), (B, E), (B,)
        stoch = torch.where(rpad(reset, stoch.dim() - int(reset.dim())), torch.zeros_like(stoch), stoch)
        deter = torch.where(rpad(reset, deter.dim() - int(reset.dim())), torch.zeros_like(deter), deter)
        prev_action = torch.where(
            rpad(reset, prev_action.dim() - int(reset.dim())), torch.zeros_like(prev_action), prev_action
        )

        extra = None
        trans_action = prev_action
        if self.opponent_latent:
            # Infer the opponent input of the transition into this observation
            # (inverse dynamics), before the deterministic step that consumes it.
            u_post = self._u.post_logit(stoch, deter, prev_action, embed)
            u_prior = self._u.prior_logit(stoch, deter)
            u = self.get_dist(u_post).rsample().reshape(prev_action.shape[0], -1)
            # At an episode start the transition comes from the zero state: no input.
            u = torch.where(rpad(reset, u.dim() - int(reset.dim())), torch.zeros_like(u), u)
            trans_action = torch.cat([prev_action, u], -1)
            extra = {"u_post": u_post, "u_prior": u_prior}

        # Deterministic transition then posterior logits conditioned on embed.
        # (B, D)
        deter = self._deter_net(stoch, deter, trans_action)
        # (B, D + E)
        x = torch.cat([deter, embed], dim=-1)
        # (B, S, K)
        logit = self._obs_net(x)

        # Sample discrete stochastic state via straight-through Gumbel-Softmax.
        # (B, S, K)
        stoch = self.get_dist(logit).rsample()
        return stoch, deter, logit, extra

    def img_step(self, stoch, deter, prev_action, u=None):
        """Single prior step (no observation).

        OL-RSSM: the opponent input ``u`` (B, G*C) is sampled from the prior
        (opponent model) unless given.
        """
        if self.opponent_latent:
            if u is None:
                u = self.get_dist(self._u.prior_logit(stoch, deter)).rsample()
            prev_action = torch.cat([prev_action, u.reshape(prev_action.shape[0], -1)], -1)
        # (B, D)
        deter = self._deter_net(stoch, deter, prev_action)
        # (B, S, K)
        stoch, _ = self.prior(deter)
        return stoch, deter

    def prior(self, deter):
        """Compute prior distribution parameters and sample stoch."""

        # (B, S, K)
        logit = self._img_net(deter)
        stoch = self.get_dist(logit).rsample()
        return stoch, logit

    def imagine_with_action(self, stoch, deter, actions):
        """Roll out prior dynamics given a sequence of actions."""
        # (B, S, K), (B, D), (B, T, A)
        L = actions.shape[1]
        if L == 0:
            empty_stochs = stoch.unsqueeze(1)[:, :0]  # (B, 0, S, K)
            empty_deters = deter.unsqueeze(1)[:, :0]  # (B, 0, D)
            return empty_stochs, empty_deters
        stochs, deters = [], []
        for i in range(L):
            stoch, deter = self.img_step(stoch, deter, actions[:, i])
            stochs.append(stoch)
            deters.append(deter)
        # (B, T, S, K), (B, T, D)
        stochs = torch.stack(stochs, dim=1)
        deters = torch.stack(deters, dim=1)
        return stochs, deters

    def get_feat(self, stoch, deter):
        """Flatten stoch and concatenate with deter."""
        # (B, S, K), (B, D)
        # (B, S*K)
        stoch = stoch.reshape(*stoch.shape[:-2], self._stoch * self._discrete)
        # (B, S*K + D)
        return torch.cat([stoch, deter], -1)

    def get_dist(self, logit):
        return torchd.independent.Independent(dists.OneHotDist(logit, unimix_ratio=self._unimix_ratio), 1)

    def kl_loss(self, post_logit, prior_logit, free):
        kld = dists.kl
        rep_loss = kld(post_logit, prior_logit.detach()).sum(-1)
        dyn_loss = kld(post_logit.detach(), prior_logit).sum(-1)
        # Clipped gradients are not backpropagated using torch.clip.
        rep_loss = torch.clip(rep_loss, min=free)
        dyn_loss = torch.clip(dyn_loss, min=free)

        return dyn_loss, rep_loss

    def kl_loss_joint(self, post_logit, prior_logit, u_post, u_prior, u_mask, free):
        """KL terms of the state s and the opponent latent u with JOINT free bits.

        Separate free bits would let s carry the first ``free`` nats per step at no
        cost; the opponent's per-step innovation is small, so u would never be used.
        Here a step's KLs only get gradients when KL_s + KL_u exceeds ``free``.
        ``u_mask`` (B, T) zeroes u at episode starts (no transition input there).
        Returns (dyn_s, rep_s, dyn_u, rep_u, kl_u_raw), each (B, T).
        """
        kld = dists.kl
        rep_s = kld(post_logit, prior_logit.detach()).sum(-1)
        dyn_s = kld(post_logit.detach(), prior_logit).sum(-1)
        rep_u = kld(u_post, u_prior.detach()).sum(-1) * u_mask
        dyn_u = kld(u_post.detach(), u_prior).sum(-1) * u_mask
        active = (rep_s + rep_u).detach() > free
        # Below the shared budget the values are still reported, without gradient.
        gate = lambda x: torch.where(active, x, x.detach())  # noqa: E731
        return gate(dyn_s), gate(rep_s), gate(dyn_u), gate(rep_u), rep_u.detach()
