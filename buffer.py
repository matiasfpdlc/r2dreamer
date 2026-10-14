import json
import os
import shutil
import threading
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from torchrl.data.replay_buffers import LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers.samplers import PrioritizedSliceSampler, SliceSampler

# Replay diagnostics (sampled vs stored episode ends); off unless the path is set.
_REPLAY_DIAG_PATH = os.environ.get("KLASK_REPLAY_DIAG")
_REPLAY_DIAG_EVERY = 100


class SampleIndex(list):
    """``[rows (B, T), envs (B, T)]`` storage indices of a sampled batch.

    ``items`` (or None) describes the sampled sequences for priority write-back:
    bucket, env, write generation at draw time, and whether the draw came from the
    uniform half. Keeping it on the returned object (not on the buffer) means a
    ``sample()`` made elsewhere (e.g. video_pred) never mixes up the write-back.
    """

    items = None


class Buffer:
    def __init__(self, config, sampler=None):
        self.device = torch.device(config.device)
        self.storage_device = torch.device(config.storage_device)
        self.batch_size = int(config.batch_size)
        self.batch_length = int(config.batch_length)
        self.mirror = bool(getattr(config, "mirror", False))
        self.mirror_opp_warm_start = bool(getattr(config, "mirror_opp_warm_start", False))
        # Row t stores obs_t, the own action a_t chosen after obs_t, and the
        # opponent command o_{t-1} that was executed together with a_{t-1}.
        # Legacy timing shifted both actions back one row, so obs_j was paired
        # with (a_{j-1}, o_{j-2}). Aligned timing pairs obs_j with (a_{j-1}, o_{j-1}).
        self.aligned_opponent_action = bool(getattr(config, "aligned_opponent_action", False))
        self._original_batch_size = None
        self._latent_writeback = bool(getattr(config, "latent_writeback", False))
        self.num_eps = 0
        self._lock = threading.Lock()
        # Lock wait timing accumulators (read/reset by trainer for logging).
        self.lock_wait_sample_ns = 0
        self.lock_wait_add_ns = 0
        self.lock_contention_count = 0
        if sampler is None:
            sampler = SliceSampler(
                num_slices=self.batch_size, end_key=None, traj_key="episode", truncated_key=None, strict_length=True
            )
        self._buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=config.max_size, device=self.storage_device, ndim=2),
            sampler=sampler,
            prefetch=0,
            batch_size=self.batch_size * (self.batch_length + 1),  # +1 for context
        )

    def add_transition(self, data):
        # This is batched data and lifted for storage.
        # (B, ...) -> (B, 1, ...)
        _t = time.perf_counter_ns()
        _blocked = not self._lock.acquire(blocking=False)
        if _blocked:
            self.lock_contention_count += 1
            self._lock.acquire()
        self.lock_wait_add_ns += time.perf_counter_ns() - _t
        try:
            self._buffer.extend(data.unsqueeze(1))
        finally:
            self._lock.release()

    def sample(self):
        _t = time.perf_counter_ns()
        self._lock.acquire()
        self.lock_wait_sample_ns += time.perf_counter_ns() - _t
        try:
            try:
                sample_td, info = self._draw_slices()
                if sample_td is None:
                    return None
            except RuntimeError as e:
                if "sufficient length" in str(e):
                    warnings.warn(f"Replay buffer sample skipped: {e}")
                    return None
                raise
        finally:
            self._lock.release()
        # The sampler returns a flattened batch of length B*(T+1).
        # (B*(T+1), ...) -> (B, T+1, ...)
        sample_td = sample_td.view(-1, self.batch_length + 1)
        # Stash the sampled episode IDs for downstream logging.
        self.last_sampled_episodes = sample_td["episode"][:, 0].tolist()
        src_dev = sample_td.device
        if src_dev.type == "cpu" and self.device.type == "cuda":
            sample_td = sample_td.pin_memory().to(self.device, non_blocking=True)
        elif src_dev != self.device:
            sample_td = sample_td.to(self.device, non_blocking=True)
        # The initial ones are used only to extract the latent vector
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        opp_initial = None
        if "opp_stoch" in sample_td.keys():
            opp_initial = (sample_td["opp_stoch"][:, 0], sample_td["opp_deter"][:, 0])
        data = sample_td[:, 1:]
        if _REPLAY_DIAG_PATH:
            self._replay_diag(data)
        # data is a view of sample_td, so shifting in place copies between
        # overlapping memory; clone the source (on CPU the overlap smeared the
        # first value over the whole sequence; CUDA happened to be correct).
        data.set_("action", sample_td["action"][:, :-1].clone())  # action is 1 step back
        if "opponent_action" in sample_td.keys() and not self.aligned_opponent_action:
            data.set_("opponent_action", sample_td["opponent_action"][:, :-1].clone())
        index = SampleIndex(ind.view(-1, self.batch_length + 1)[:, 1:] for ind in info["index"])
        index.items = info.get("items")
        if index.items is not None:
            # Sampled rate of terminal steps (logging only; never used for sampling).
            index.items["term_rate"] = float(data["is_terminal"].float().mean())

        self._original_batch_size = data.shape[0]
        if self.mirror and "opponent_reward" in data.keys():
            data, initial, opp_initial = self._mirror_trajectories(data, initial, opp_initial)

        return data, index, initial, opp_initial

    def _draw_slices(self):
        """Sample ``batch_size`` slices of ``batch_length + 1`` steps (called with the lock held)."""
        return self._buffer.sample(return_info=True)

    def _replay_diag(self, data):
        """Debug only (``KLASK_REPLAY_DIAG=<path>``): how often episode ends and
        rewards reach sampled batches, compared with their rate in storage.

        Appends one JSON line per ``_REPLAY_DIAG_EVERY`` sampled batches.
        """
        diag = getattr(self, "_diag", None)
        if diag is None:
            diag = self._diag = defaultdict(float)
        with torch.no_grad():
            last = data["is_last"].reshape(data.shape).bool()  # (B, T)
            term = data["is_terminal"].reshape(data.shape).bool()
            rew = data["reward"].reshape(data.shape) != 0
            first = data["is_first"].reshape(data.shape).bool()
            episode = data["episode"].reshape(data.shape)
            diag["batches"] += 1
            diag["steps"] += last.numel()
            diag["last"] += last.sum().item()
            diag["term"] += term.sum().item()
            diag["rew"] += rew.sum().item()
            diag["batch_has_last"] += last.any().item()
            diag["batch_has_rew"] += rew.any().item()
            # Episode boundaries inside a slice (strict slicing should give none).
            diag["first_inside"] += first[:, 1:].sum().item()
            diag["episode_change"] += (episode[:, 1:] != episode[:, :-1]).sum().item()
            for pos in last.nonzero()[:, 1].tolist():  # where in the slice the ends fall
                diag[f"last_pos_{pos // 16}"] += 1
        if diag["batches"] < _REPLAY_DIAG_EVERY:
            return
        record = dict(diag)
        self._diag = None
        with self._lock:
            storage = self._buffer.storage
            raw = storage._storage
            valid = storage.shape[0]
            record["stored_steps"] = raw["is_last"][:valid].numel()
            record["stored_last"] = raw["is_last"][:valid].sum().item()
            record["stored_term"] = raw["is_terminal"][:valid].sum().item()
            record["stored_rew"] = (raw["reward"][:valid] != 0).sum().item()
            record["is_full"] = bool(getattr(storage, "_is_full", False))
            record["transitions_added"] = getattr(self, "_transitions_added", None)
        record["time"] = time.time()
        with open(_REPLAY_DIAG_PATH, "a") as stream:
            stream.write(json.dumps(record) + "\n")

    def _mirror_trajectories(self, data, initial, opp_initial=None):
        """Swap player/opponent perspectives to create mirrored copies.

        Doubles the batch: ``[original_0..B-1, mirrored_0..B-1]``.

        When ``mirror_opp_warm_start`` is False (default), mirrored
        trajectories get ``is_first[:, 0] = True`` and zero RSSM initial
        states so the RSSM re-initialises from its learned prior.

        When ``mirror_opp_warm_start`` is True **and** opponent RSSM states
        are available, mirrored trajectories use the opponent's t=0 state as
        the player initial (warm-start), the player's stored per-timestep
        states as the opponent imagination states, and ``is_first[:, 0]`` is
        NOT forced True so the warm initial survives the first ``obs_step``.
        """
        mirror = data.clone()

        # Swap state observations
        mirror.set_("policy", data["opponent"].clone())
        mirror.set_("opponent", data["policy"].clone())

        # Swap images
        if "image" in data.keys() and "opponent_image" in data.keys():
            mirror.set_("image", data["opponent_image"].clone())
            mirror.set_("opponent_image", data["image"].clone())

        # Swap actions
        if "opponent_action" in data.keys():
            mirror.set_("action", data["opponent_action"].clone())
            mirror.set_("opponent_action", data["action"].clone())

        # Swap rewards
        mirror.set_("reward", data["opponent_reward"].clone())
        mirror.set_("opponent_reward", data["reward"].clone())

        # --- Opponent RSSM states for imagination ---
        has_opp = "opp_stoch" in data.keys() and opp_initial is not None
        if has_opp and self.mirror_opp_warm_start:
            # Mirrored "opponent" was the original player → use player's
            # stored per-timestep states as the imagination opponent states.
            mirror.set_("opp_stoch", data["stoch"].clone())
            mirror.set_("opp_deter", data["deter"].clone())
        elif has_opp:
            # Zero opponent states for mirrored half (backward-compatible).
            mirror.set_("opp_stoch", torch.zeros_like(data["opp_stoch"]))
            mirror.set_("opp_deter", torch.zeros_like(data["opp_deter"]))

        # --- is_first handling ---
        if has_opp and self.mirror_opp_warm_start:
            # Keep original is_first — do NOT force True at t=0.
            # The warm initial state (from opponent) must survive the first
            # obs_step; obs_step zeros state when is_first=True.
            pass
        else:
            # Current behaviour: force RSSM re-init for mirrored trajectories.
            mirror["is_first"] = mirror["is_first"].clone()
            mirror["is_first"][:, 0] = True

        # --- Concatenate original + mirrored ---
        combined = torch.cat([data, mirror], dim=0)

        # --- Player initial ---
        stoch_orig, deter_orig = initial
        if has_opp and self.mirror_opp_warm_start:
            # Mirrored "player" was the original opponent → warm-start
            # from the opponent's t=0 RSSM state.
            opp_init_stoch, opp_init_deter = opp_initial
            combined_initial = (
                torch.cat([stoch_orig, opp_init_stoch], dim=0),
                torch.cat([deter_orig, opp_init_deter], dim=0),
            )
        else:
            combined_initial = (
                torch.cat([stoch_orig, torch.zeros_like(stoch_orig)], dim=0),
                torch.cat([deter_orig, torch.zeros_like(deter_orig)], dim=0),
            )

        # --- Opponent initial (for imagination warm-start) ---
        if opp_initial is not None:
            opp_s, opp_d = opp_initial
            if self.mirror_opp_warm_start:
                # Mirrored opponent initial = original player initial.
                combined_opp_initial = (
                    torch.cat([opp_s, stoch_orig], dim=0),
                    torch.cat([opp_d, deter_orig], dim=0),
                )
            else:
                combined_opp_initial = (
                    torch.cat([opp_s, torch.zeros_like(opp_s)], dim=0),
                    torch.cat([opp_d, torch.zeros_like(opp_d)], dim=0),
                )
        else:
            combined_opp_initial = None

        return combined, combined_initial, combined_opp_initial

    def update(self, index, stoch, deter):
        """Write posteriors back to storage: disabled (``buffer.latent_writeback``).

        The original implementation gathered ``self._buffer[envs, rows]`` (a copy of
        every key of all B*T rows, images included, twice, under the lock) and set
        the latents on that copy, so nothing ever reached storage. It is skipped
        unless ``buffer.latent_writeback: true`` restores the old (no-op) behaviour.
        """
        if not self._latent_writeback:
            return
        index = [ind.reshape(-1) for ind in index]
        stoch = stoch.reshape(-1, *stoch.shape[2:])
        deter = deter.reshape(-1, *deter.shape[2:])
        with self._lock:
            self._buffer[index[1], index[0]].set_("stoch", stoch)
            self._buffer[index[1], index[0]].set_("deter", deter)

    def count(self):
        with self._lock:
            if self._buffer.storage.shape is None:
                return 0
            return self._buffer.storage.shape.numel()

    # ------------------------------------------------------------------
    # Checkpointing (storage as memory-mapped files + writer/sampler + own state)
    # ------------------------------------------------------------------

    # Offset for new episode ids after a load, so they never collide with stored ones.
    episode_id_offset = 0

    def save(self, path):
        """Write the replay buffer to ``path`` (a directory), replacing an older save.

        torchrl's ``dumps`` stores the storage as memory-mapped files plus the writer
        cursor and the sampler; the newest-row position (``_last_cursor``, used by the
        crossing sampler) and subclass state are saved next to it. Written to
        ``<path>.tmp`` first and swapped in, so a crash mid-save keeps the old copy.
        """
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        with self._lock:
            if self._buffer.storage.shape is None:
                return False
            if tmp.exists():
                shutil.rmtree(tmp)
            self._buffer.dumps(tmp)
            last_cursor = self._buffer.storage._last_cursor
            if isinstance(last_cursor, torch.Tensor):
                last_cursor = last_cursor.cpu()
            torch.save({"last_cursor": last_cursor, "state": self._extra_state()}, tmp / "klask_buffer_state.pt")
        if path.exists():
            shutil.rmtree(path)
        tmp.rename(path)
        return True

    def load(self, path):
        """Restore a buffer written by :meth:`save` (same config: size, keys, shapes)."""
        path = Path(path)
        extra = torch.load(path / "klask_buffer_state.pt", weights_only=False)
        with self._lock:
            self._buffer.loads(path)
            self._buffer.storage._last_cursor = extra["last_cursor"]
            self._load_extra_state(extra["state"])
            filled = int(self._buffer.storage.shape[0]) if self._buffer.storage.shape is not None else 0
            if filled and "episode" in self._buffer.storage._storage.keys():
                self.episode_id_offset = int(self._buffer.storage._storage["episode"][:filled].max().item()) + 1
        return True

    def _extra_state(self):
        return {}

    def _load_extra_state(self, state):
        pass


class PrioritizedBuffer(Buffer):
    """Prioritized replay buffer with episode-level tagging.

    New transitions start at ``baseline_priority``. At episode end, call
    :meth:`tag_episode` for each matched tag, then :meth:`flush_episode` once.

    Minimal setup outline::

            buffer:
                max_size: 5e5
                batch_size: 64
                batch_length: 128
                prioritized:
                    alpha: 0.7
                    beta: 0.0
                    baseline_priority: 1.0
                    tags:
                        - name: "goal_scored"
                            priority: 20.0
                            termination_term: "goal_scored"

            replay_buffer = PrioritizedBuffer(config.buffer)
            replay_buffer.tag_episode(episode_id, priority=20.0, tag="goal_scored")
            replay_buffer.flush_episode(episode_id)
    """

    def __init__(self, config):
        prioritized = config.prioritized
        self._baseline_priority = float(getattr(prioritized, "baseline_priority", 1.0))
        self._debug_metrics = bool(getattr(prioritized, "debug_metrics", False))
        self._episode_indices: dict[int, list] = defaultdict(list)
        self._episode_max_priority: dict[int, float] = {}
        self._episode_tags: dict[int, set[str]] = defaultdict(set)
        self._transitions_added: int = 0
        # "strict": torchrl slices that stay inside one episode. These sample the
        # last steps of an episode (where goal rewards and terminations sit) at a
        # small fraction of their rate while the buffer fills, and switch between
        # that and boundary-crossing slices on later passes through the buffer.
        # "crossing": DreamerV3-style windows that may span episode boundaries
        # (the RSSM resets at is_first), start positions weighted by priority**alpha.
        self._slice_sampling = str(getattr(config, "slice_sampling", "strict"))
        if self._slice_sampling not in ("strict", "crossing"):
            raise ValueError(f"buffer.slice_sampling must be 'strict' or 'crossing', got {self._slice_sampling!r}")
        self._alpha = float(prioritized.alpha)
        self._priority = None  # (rows, envs) per-step priorities, allocated on the first add
        # "tags": episode-level tag priorities (the old behaviour).
        # "learned": task-agnostic sequence priorities from the training errors
        # (reward loss and |G_t - V_t|), see update_priorities(); tags are then only
        # recorded for logging and never affect sampling.
        # "events": event-anchored windows (1M real-table push runs only): fixed shares of each batch
        # contain a stored goal (terminal step) or a ball-contact onset, the rest is uniform.
        self._mode = str(getattr(prioritized, "mode", "tags"))
        if self._mode not in ("tags", "learned", "events"):
            raise ValueError(f"buffer.prioritized.mode must be 'tags', 'learned' or 'events', got {self._mode!r}")
        if self._mode == "events":
            if self._slice_sampling != "crossing":
                raise ValueError("buffer.prioritized.mode 'events' requires buffer.slice_sampling 'crossing'")
            ev = getattr(prioritized, "events", None)
            self._ev_terminal_frac = float(getattr(ev, "terminal_frac", 0.25))
            self._ev_contact_frac = float(getattr(ev, "contact_frac", 0.65))
            if self._ev_terminal_frac + self._ev_contact_frac > 1.0:
                raise ValueError("buffer.prioritized.events: terminal_frac + contact_frac must be <= 1")
            self._ev_key = str(getattr(ev, "key", "event"))
            self._ev_min_offset = int(getattr(ev, "min_offset", 8))
            self._ev_kind = None  # (rows, envs) int8: 0 none, 1 contact onset, 2 terminal step
            self._ev_prev = None  # (envs,) bool: contact in the env's previous row
        if self._mode == "learned":
            if self._slice_sampling != "crossing":
                raise ValueError("buffer.prioritized.mode 'learned' requires buffer.slice_sampling 'crossing'")
            self._uniform_frac = float(getattr(prioritized, "uniform_frac", 0.5))
            self._stride = int(getattr(prioritized, "bucket_stride", 16))
            self._prio_eps = float(getattr(prioritized, "eps", 1e-3))
            self._stats_decay = float(getattr(prioritized, "stats_decay", 0.99))
            self._reward_agg = tuple(float(x) for x in getattr(prioritized, "reward_agg", (0.5, 0.5)))
            self._value_agg = tuple(float(x) for x in getattr(prioritized, "value_agg", (0.25, 0.75)))
            self._bucket_prio = None  # (num_buckets, envs) priorities p
            self._bucket_scored = None  # (num_buckets, envs) bool: scored since the bucket was rewritten
            self._bucket_gen = None  # (num_buckets,) int64 write generation
            self._row_bucket = None  # (rows,) bucket of each start row
            self._writer_bucket = -1
            # EMA (debiased) of mean and second moment of e_R, e_V, and of the stored p.
            self._ema = {"r1": 0.0, "r2": 0.0, "v1": 0.0, "v2": 0.0, "p": 0.0}
            self._ema_weight = 0.0
            self._p_weight = 0.0
            self._last_draw = {}
        sampler = PrioritizedSliceSampler(
            max_capacity=int(config.max_size),
            alpha=float(prioritized.alpha),
            beta=float(getattr(prioritized, "beta", 0.0)),
            num_slices=int(config.batch_size),
            traj_key="episode",
            strict_length=True,
            end_key=None,
            truncated_key=None,
            cache_values=True,
        )
        # Replace the upstream O(N) Python for-loop in _padded_indices with a
        # vectorized broadcast+gather version (same semantics, constant time).
        sampler._padded_indices = self._padded_indices_vectorized.__get__(sampler)
        super().__init__(config, sampler=sampler)

    @staticmethod
    def _padded_indices_vectorized(self, shapes, arange) -> torch.Tensor:
        """Vectorized replacement for ``PrioritizedSliceSampler._padded_indices``.

        Creates a left-padded 2-D index tensor identical to the upstream
        version, but uses broadcast + gather instead of a Python for-loop.
        """
        max_group_len = int(shapes.max().item())
        shapes_flat = shapes.view(-1)
        pad_lengths = max_group_len - shapes_flat

        group_ends = shapes_flat.cumsum(0)
        group_starts = torch.empty_like(group_ends)
        group_starts[0] = 0
        group_starts[1:] = group_ends[:-1]

        cols = torch.arange(max_group_len, device=arange.device, dtype=arange.dtype)
        flat_idx = group_starts.unsqueeze(1) + cols.unsqueeze(0) - pad_lengths.unsqueeze(1)
        flat_idx = flat_idx.clamp(0, max(len(arange) - 1, 0))

        pad = arange[flat_idx]
        pad[cols.unsqueeze(0) < pad_lengths.unsqueeze(1)] = -1
        return pad

    def add_transition(self, data):
        if self._mode == "learned":
            return self._add_transition_learned(data)
        if self._mode == "events":
            return self._add_transition_events(data)
        # (B, ...) -> (B, 1, ...) as in Buffer; captures storage indices.
        with self._lock:
            indices = self._buffer.extend(data.unsqueeze(1))  # shape (B, 2): [timestep, env]
            # Reset new transitions to baseline priority so they don't inherit the
            # inflated max_priority that results from tagging other episodes.
            self._buffer.update_priority(indices, torch.full((len(indices),), self._baseline_priority))
            if self._priority is None:
                self._priority = torch.zeros(tuple(self._buffer.storage._storage.batch_size[:2]))
            self._priority[indices[:, 0], indices[:, 1]] = self._baseline_priority
            self._transitions_added += len(data)
            # Accumulate indices per episode for later priority update.
            episode_ids = data["episode"].tolist()  # one device sync instead of one per env
            for i, episode_id in enumerate(episode_ids):
                self._episode_indices[episode_id].append(indices[i : i + 1])

    # ------------------------------------------------------------------
    # Event-anchored windows (mode "events")
    # ------------------------------------------------------------------

    def _add_transition_events(self, data):
        _t = time.perf_counter_ns()
        self._lock.acquire()
        self.lock_wait_add_ns += time.perf_counter_ns() - _t
        try:
            indices = self._buffer.extend(data.unsqueeze(1))  # (B, 2): [row, env]
            if self._ev_kind is None:
                rows_cap, num_envs = tuple(self._buffer.storage._storage.batch_size[:2])
                self._ev_kind = torch.zeros((rows_cap, num_envs), dtype=torch.int8)
                self._ev_prev = torch.zeros(num_envs, dtype=torch.bool)
            rows, envs = indices[:, 0].cpu(), indices[:, 1].cpu()
            n = len(rows)
            if self._ev_key in data.keys():
                contact = data[self._ev_key].reshape(n, -1)[:, 0].cpu() > 0
            else:
                contact = torch.zeros(n, dtype=torch.bool)
            first = data["is_first"].reshape(n, -1)[:, 0].cpu().bool()
            term = data["is_terminal"].reshape(n, -1)[:, 0].cpu().bool()
            onset = contact & (first | ~self._ev_prev[envs])  # one anchor per touch, not per touching step
            kind = torch.zeros(n, dtype=torch.int8)
            kind[onset] = 1
            kind[term] = 2
            self._ev_kind[rows, envs] = kind  # overwrites the flags of evicted rows
            self._ev_prev[envs] = contact & ~data["is_last"].reshape(n, -1)[:, 0].cpu().bool()
            self._transitions_added += n
        finally:
            self._lock.release()

    def _draw_events(self):
        """Draw B windows: ``terminal_frac`` of them contain a stored terminal step (a goal), ``contact_frac``
        a ball-contact onset, each at a uniform position in [min_offset, batch_length] of the window
        (clamped at the buffer's ends); the rest, and the share of a kind not yet stored, are uniform.
        Windows never cross the write seam (as in the crossing sampler)."""
        storage = self._buffer.storage
        length = self.batch_length + 1
        if self._ev_kind is None:
            return None, None
        rows_cap, num_envs = self._ev_kind.shape
        filled = int(storage.shape[0])
        if filled < length:
            return None, None
        last_row = int(torch.as_tensor(storage._last_cursor).reshape(-1)[0])
        oldest = (last_row + 1) % rows_cap if storage._is_full else 0
        num_starts = filled - length + 1
        B = self.batch_size
        start_age = torch.randint(num_starts, (B,))  # uniform by default
        env = torch.randint(num_envs, (B,))
        kind_drawn = torch.zeros(B, dtype=torch.int8)
        cells_count = {}
        pos = 0
        for kind, frac in ((2, self._ev_terminal_frac), (1, self._ev_contact_frac)):
            n = int(round(B * frac))
            cells = (self._ev_kind == kind).nonzero()  # (M, 2): [row, env]
            cells_count[kind] = len(cells)
            n = min(n, B - pos)
            if n <= 0 or len(cells) == 0:
                continue
            pick = cells[torch.randint(len(cells), (n,))]
            ev_age = (pick[:, 0] - oldest) % rows_cap
            k = torch.randint(min(self._ev_min_offset, length - 1), length, (n,))
            start_age[pos : pos + n] = (ev_age - k).clamp(0, num_starts - 1)
            env[pos : pos + n] = pick[:, 1]
            kind_drawn[pos : pos + n] = kind
            pos += n
        start = (oldest + start_age) % rows_cap
        rows = (start.unsqueeze(1) + torch.arange(length)) % rows_cap  # (B, length)
        envs_2d = env.unsqueeze(1).expand(-1, length)
        sample_td = storage._storage[rows, envs_2d]
        items = {
            "kind": kind_drawn,
            "terminal_cells": cells_count.get(2, 0),
            "contact_cells": cells_count.get(1, 0),
        }
        self._last_draw = items
        return sample_td.reshape(-1), {"index": (rows.reshape(-1), envs_2d.reshape(-1)), "items": items}

    def event_stats(self):
        """Stored anchors and the last batch's composition (logging only)."""
        d = getattr(self, "_last_draw", None) or {}
        kind = d.get("kind")
        if kind is None:
            return {}
        return {
            "replay/event_terminal_anchors": float(d["terminal_cells"]),
            "replay/event_contact_anchors": float(d["contact_cells"]),
            "replay/event_terminal_share": float((kind == 2).float().mean()),
            "replay/event_contact_share": float((kind == 1).float().mean()),
        }

    def _rebuild_events(self):
        """Event anchors from the stored rows (after a load): contact onsets and terminal steps."""
        storage = self._buffer.storage
        rows_cap, num_envs = tuple(storage._storage.batch_size[:2])
        self._ev_kind = torch.zeros((rows_cap, num_envs), dtype=torch.int8)
        self._ev_prev = torch.zeros(num_envs, dtype=torch.bool)
        filled = int(storage.shape[0]) if storage.shape is not None else 0
        if not filled:
            return
        st = storage._storage
        term = st["is_terminal"][:filled].reshape(filled, num_envs, -1)[..., 0].cpu().bool()
        if self._ev_key in st.keys():
            contact = st[self._ev_key][:filled].reshape(filled, num_envs, -1)[..., 0].cpu() > 0
            first = st["is_first"][:filled].reshape(filled, num_envs, -1)[..., 0].cpu().bool()
            prev = torch.zeros_like(contact)
            prev[1:] = contact[:-1]  # the ring seam can mark one extra onset: harmless
            self._ev_kind[:filled][contact & (first | ~prev)] = 1
        self._ev_kind[:filled][term] = 2

    # ------------------------------------------------------------------
    # Learned sequence priorities (mode "learned")
    # ------------------------------------------------------------------

    def _neutral_priority(self):
        """Priority of an unscored sequence: running mean of the stored p."""
        if self._p_weight > 0:
            return self._ema["p"] / self._p_weight
        return self._prio_eps + float(torch.nn.functional.softplus(torch.tensor(0.0)))

    def _add_transition_learned(self, data):
        _t = time.perf_counter_ns()
        self._lock.acquire()
        self.lock_wait_add_ns += time.perf_counter_ns() - _t
        try:
            indices = self._buffer.extend(data.unsqueeze(1))  # (B, 2): [row, env]
            if self._bucket_prio is None:
                rows_cap, num_envs = tuple(self._buffer.storage._storage.batch_size[:2])
                num_buckets = -(-rows_cap // self._stride)
                self._row_bucket = torch.arange(rows_cap) // self._stride
                self._bucket_prio = torch.full((num_buckets, num_envs), self._neutral_priority())
                self._bucket_scored = torch.zeros((num_buckets, num_envs), dtype=torch.bool)
                self._bucket_gen = torch.zeros(num_buckets, dtype=torch.int64)
            row = int(indices[0, 0])
            bucket = int(self._row_bucket[row])
            if bucket != self._writer_bucket:
                # The writer entered a bucket: its sequences now hold new data.
                self._bucket_prio[bucket] = self._neutral_priority()
                self._bucket_scored[bucket] = False
                self._bucket_gen[bucket] += 1
                self._writer_bucket = bucket
            self._transitions_added += len(data)
        finally:
            self._lock.release()

    def _draw_learned(self):
        """Draw B windows: a ``uniform_frac`` share uniformly over valid start rows,
        the rest by priority over (bucket, env) sequences, then a uniform valid start
        row inside the drawn bucket. Both parts weight a bucket by its number of valid
        start rows (the write seam and the last, shorter bucket). Windows never cross
        the ring buffer's write seam (as in the crossing sampler)."""
        storage = self._buffer.storage
        length = self.batch_length + 1
        if self._bucket_prio is None:
            return None, None
        rows_cap = self._row_bucket.shape[0]
        num_envs = self._bucket_prio.shape[1]
        filled = int(storage.shape[0])
        if filled < length:
            return None, None
        last_row = int(torch.as_tensor(storage._last_cursor).reshape(-1)[0])
        oldest = (last_row + 1) % rows_cap if storage._is_full else 0
        num_starts = filled - length + 1
        valid = torch.zeros(rows_cap, dtype=torch.bool)
        valid[(oldest + torch.arange(num_starts)) % rows_cap] = True
        num_buckets = self._bucket_prio.shape[0]
        counts = torch.bincount(self._row_bucket[valid], minlength=num_buckets).float()  # (num_buckets,)
        B = self.batch_size
        n_uni = int(round(B * self._uniform_frac))
        n_pri = B - n_uni
        starts, envs, uniform = [], [], []
        if n_uni > 0:
            age = torch.randint(num_starts, (n_uni,))
            starts.append((oldest + age) % rows_cap)
            envs.append(torch.randint(num_envs, (n_uni,)))
            uniform.append(torch.ones(n_uni, dtype=torch.bool))
        ess = float("nan")
        if n_pri > 0:
            w = self._bucket_prio.pow(self._alpha) * (counts / self._stride).unsqueeze(1)  # (num_buckets, envs)
            flat_w = w.flatten()
            ess = float(flat_w.sum() ** 2 / (flat_w.pow(2).sum() * max(int((flat_w > 0).sum()), 1)))
            flat = torch.multinomial(flat_w, n_pri, replacement=True)
            bucket, env = flat // num_envs, flat % num_envs
            # Uniform valid start row inside the bucket (rejection; buckets have >= 1).
            row = bucket * self._stride + torch.randint(self._stride, (n_pri,))
            bad = (row >= rows_cap) | ~valid[row.clamp(max=rows_cap - 1)]
            for _ in range(64):
                if not bad.any():
                    break
                row[bad] = bucket[bad] * self._stride + torch.randint(self._stride, (int(bad.sum()),))
                bad = (row >= rows_cap) | ~valid[row.clamp(max=rows_cap - 1)]
            if bad.any():  # practically unreachable: take the first valid row of the bucket
                for i in bad.nonzero().flatten().tolist():
                    b = int(bucket[i])
                    cand = torch.arange(b * self._stride, min((b + 1) * self._stride, rows_cap))
                    row[i] = cand[valid[cand]][0]
            starts.append(row)
            envs.append(env)
            uniform.append(torch.zeros(n_pri, dtype=torch.bool))
        start = torch.cat(starts)
        env = torch.cat(envs)
        bucket = self._row_bucket[start]
        rows = (start.unsqueeze(1) + torch.arange(length)) % rows_cap  # (B, length)
        envs_2d = env.unsqueeze(1).expand(-1, length)
        sample_td = storage._storage[rows, envs_2d]
        age = (start - oldest) % rows_cap
        items = {
            "bucket": bucket,
            "env": env,
            "gen": self._bucket_gen[bucket].clone(),
            "uniform": torch.cat(uniform),
            "age_frac": float(age.float().mean() / max(num_starts, 1)),
            "ess": ess,
        }
        return sample_td.reshape(-1), {"index": (rows.reshape(-1), envs_2d.reshape(-1)), "items": items}

    @torch.no_grad()
    def update_priorities(self, index, stats):
        """Score the sequences of a batch after they were used for training.

        ``stats`` (B or 2B, 6): per row max/sum/count of the per-step reward loss and
        of |G_t - V_t| (rows b and b+B are the original and mirrored view of the same
        stored sequence and are pooled). Then
          e_R = a*max + b*mean (reward_agg), e_V likewise (value_agg),
          z = (e - mu) / (sigma + eps) with running (EMA) mean/std estimated from the
              uniformly drawn sequences only (an unbiased sample of the buffer),
          p = eps + softplus(z_R + z_V).
        p is written under the lock unless the bucket was rewritten meanwhile;
        duplicate draws keep the max. Returns log metrics (``replay/*``).
        """
        items = getattr(index, "items", None)
        if self._mode != "learned" or items is None:
            return {}
        stats = stats.detach().float().cpu()
        B0 = len(items["bucket"])
        if stats.shape[0] == 2 * B0:  # pool the original and mirrored rows
            a, b = stats[:B0], stats[B0:]
            stats = torch.stack(
                [
                    torch.maximum(a[:, 0], b[:, 0]), a[:, 1] + b[:, 1], a[:, 2] + b[:, 2],
                    torch.maximum(a[:, 3], b[:, 3]), a[:, 4] + b[:, 4], a[:, 5] + b[:, 5],
                ],
                dim=-1,
            )
        elif stats.shape[0] != B0:
            raise ValueError(f"priority stats rows {stats.shape[0]} do not match the batch {B0}")
        r_max, r_sum, r_cnt, v_max, v_sum, v_cnt = stats.unbind(-1)
        ok = (r_cnt > 0) & (v_cnt > 0)
        e_r = self._reward_agg[0] * r_max + self._reward_agg[1] * r_sum / r_cnt.clamp(min=1)
        e_v = self._value_agg[0] * v_max + self._value_agg[1] * v_sum / v_cnt.clamp(min=1)
        ref = ok & items["uniform"]
        if self._uniform_frac <= 0:
            ref = ok
        if ref.any():
            d = self._stats_decay
            self._ema_weight = d * self._ema_weight + (1 - d)
            for key, val in (("r1", e_r[ref].mean()), ("r2", e_r[ref].pow(2).mean()),
                             ("v1", e_v[ref].mean()), ("v2", e_v[ref].pow(2).mean())):
                self._ema[key] = d * self._ema[key] + (1 - d) * float(val)
        if self._ema_weight <= 0:
            return {}
        w = self._ema_weight
        mu_r, mu_v = self._ema["r1"] / w, self._ema["v1"] / w
        sd_r = max(self._ema["r2"] / w - mu_r**2, 0.0) ** 0.5
        sd_v = max(self._ema["v2"] / w - mu_v**2, 0.0) ** 0.5
        eps = self._prio_eps
        z_r = (e_r - mu_r) / (sd_r + eps)
        z_v = (e_v - mu_v) / (sd_v + eps)
        p = eps + torch.nn.functional.softplus(z_r + z_v)
        with self._lock:
            fresh = ok & (self._bucket_gen[items["bucket"]] == items["gen"])
            if fresh.any():
                num_envs = self._bucket_prio.shape[1]
                flat = (items["bucket"] * num_envs + items["env"])[fresh]
                new = torch.full((self._bucket_prio.numel(),), -1.0)
                new.scatter_reduce_(0, flat, p[fresh], reduce="amax")
                hit = new >= 0
                self._bucket_prio.view(-1)[hit] = new[hit]
                self._bucket_scored.view(-1)[hit] = True
                d = self._stats_decay
                for val in p[fresh].tolist():
                    self._ema["p"] = d * self._ema["p"] + (1 - d) * val
                    self._p_weight = d * self._p_weight + (1 - d)
            scored_frac = float(self._bucket_scored.float().mean())
            prio_mean = float(self._bucket_prio.mean())
            prio_max = float(self._bucket_prio.max())
        return {
            "replay/prio_mean": prio_mean,
            "replay/prio_max": prio_max,
            "replay/prio_batch_mean": float(p[ok].mean()) if ok.any() else float("nan"),
            "replay/prio_ess_frac": items.get("ess", float("nan")),
            "replay/e_r_mu": mu_r,
            "replay/e_r_sigma": sd_r,
            "replay/e_v_mu": mu_v,
            "replay/e_v_sigma": sd_v,
            "replay/z_r_mean": float(z_r[ok].mean()) if ok.any() else float("nan"),
            "replay/z_v_mean": float(z_v[ok].mean()) if ok.any() else float("nan"),
            "replay/scored_frac": scored_frac,
            "replay/stale_skipped": float((ok & ~fresh).sum()),
            "replay/sampled_age_frac": items.get("age_frac", float("nan")),
            "replay/sampled_term_rate": items.get("term_rate", float("nan")),
        }

    def stored_term_rate(self):
        """Fraction of terminal steps in storage (logging only)."""
        with self._lock:
            storage = self._buffer.storage
            if storage.shape is None:
                return float("nan")
            valid = storage.shape[0]
            return float(storage._storage["is_terminal"][:valid].float().mean())

    def _draw_slices(self):
        if self._mode == "learned":
            return self._draw_learned()
        if self._mode == "events":
            return self._draw_events()
        if self._slice_sampling == "strict":
            return super()._draw_slices()
        storage = self._buffer.storage
        length = self.batch_length + 1
        rows_cap, num_envs = self._priority.shape
        filled = int(storage.shape[0])  # rows written so far (rows_cap once full)
        if filled < length:
            return None, None
        # Rows in time order start at the oldest row; windows must not wrap past
        # the newest row into the oldest one.
        last_row = int(torch.as_tensor(storage._last_cursor).reshape(-1)[0])
        oldest = (last_row + 1) % rows_cap if storage._is_full else 0
        num_starts = filled - length + 1
        start_rows = (oldest + torch.arange(num_starts)) % rows_cap
        weights = self._priority[start_rows].pow(self._alpha).flatten()  # (num_starts * num_envs,)
        flat = torch.multinomial(weights, self.batch_size, replacement=True)
        start_age, env = flat // num_envs, flat % num_envs
        rows = (oldest + start_age.unsqueeze(1) + torch.arange(length)) % rows_cap  # (B, length)
        envs = env.unsqueeze(1).expand(-1, length)
        sample_td = storage._storage[rows, envs]
        return sample_td.reshape(-1), {"index": (rows.reshape(-1), envs.reshape(-1))}

    def tag_episode(self, episode_id: int, priority: float, tag: str | None = None) -> None:
        """Boost sampling priority for every transition in *episode_id*.

        The optional *tag* name is tracked in :attr:`_episode_tags` for
        debug metrics (current tag counts, sampled fractions).
        """
        if self._mode in ("learned", "events"):
            # Tags are logging-only here: they never touch the sampling weights.
            if tag is not None:
                with self._lock:
                    self._episode_tags[episode_id].add(tag)
            return
        with self._lock:
            idx_list = self._episode_indices.get(episode_id, [])
            if not idx_list:
                return
            cur_max = self._episode_max_priority.get(episode_id, 0.0)
            if priority > cur_max:
                all_idx = torch.cat(idx_list)  # (T, 2)
                self._buffer.update_priority(all_idx, torch.full((len(all_idx),), priority))
                self._priority[all_idx[:, 0], all_idx[:, 1]] = priority
                self._episode_max_priority[episode_id] = priority
            if tag is not None:
                self._episode_tags[episode_id].add(tag)

    def flush_episode(self, episode_id: int) -> None:
        """Drop the index accumulator for an untagged (or fully tagged) episode."""
        with self._lock:
            self._episode_indices.pop(episode_id, None)
            self._episode_max_priority.pop(episode_id, None)

    def flush_all_episodes(self) -> None:
        """Clear all accumulators (e.g. before eval resets discard in-progress episodes)."""
        with self._lock:
            self._episode_indices.clear()

    def compute_current_tag_counts(self) -> tuple[dict[str, int], int]:
        """Scan buffer storage for per-tag episode counts.

        Returns ``(tag_counts, unique_episode_count)``.
        Also prunes ``_episode_tags`` of evicted episode IDs.
        O(buffer_size) -- call infrequently (e.g. at eval time).
        """
        with self._lock:
            storage = self._buffer.storage  # LazyTensorStorage
            if storage.shape is None:
                return {}, 0
            raw_td = storage._storage  # underlying TensorDict
            valid_len = storage.shape[0]
            episode_tensor = raw_td["episode"][:valid_len]
            current_ids: set[int] = set(episode_tensor.reshape(-1).unique().tolist())
            current_ids.discard(0)  # uninitialized slots before buffer fills

            tag_counts: dict[str, int] = {}
            for eid in current_ids:
                for tag in self._episode_tags.get(eid, ()):
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1

            # Prune evicted episodes to prevent unbounded growth
            stale = set(self._episode_tags.keys()) - current_ids
            for eid in stale:
                del self._episode_tags[eid]

            return tag_counts, len(current_ids)

    def compute_sampled_tag_fractions(self) -> dict[str, float]:
        """Fraction of last-sampled episodes that carry each tag."""
        with self._lock:
            ep_ids = getattr(self, "last_sampled_episodes", None)
            if not ep_ids:
                return {}
            unique_eps = set(ep_ids)
            tag_hits: dict[str, int] = {}
            for eid in unique_eps:
                for tag in self._episode_tags.get(eid, ()):
                    tag_hits[tag] = tag_hits.get(tag, 0) + 1
            n = max(len(unique_eps), 1)
            return {tag: count / n for tag, count in tag_hits.items()}

    def get_episode_tags(self, episode_id: int) -> set[str]:
        """Return tag names associated with an episode."""
        return self._episode_tags.get(episode_id, set())

    def _extra_state(self):
        state = {
            "transitions_added": self._transitions_added,
            "priority": self._priority,
            "episode_tags": {k: sorted(v) for k, v in self._episode_tags.items()},
        }
        if self._mode == "learned":
            state.update(
                bucket_prio=self._bucket_prio,
                bucket_scored=self._bucket_scored,
                bucket_gen=self._bucket_gen,
                row_bucket=self._row_bucket,
                writer_bucket=self._writer_bucket,
                ema=dict(self._ema),
                ema_weight=self._ema_weight,
                p_weight=self._p_weight,
            )
        return state

    def _load_extra_state(self, state):
        self._transitions_added = state["transitions_added"]
        self._priority = state["priority"]
        self._episode_tags = defaultdict(set, {k: set(v) for k, v in state["episode_tags"].items()})
        # Episodes in progress at the save were cut by the restart (the env resets).
        self._episode_indices.clear()
        self._episode_max_priority.clear()
        if self._mode == "events":
            self._rebuild_events()
        if self._mode == "learned" and "bucket_prio" in state:
            self._bucket_prio = state["bucket_prio"]
            self._bucket_scored = state["bucket_scored"]
            self._bucket_gen = state["bucket_gen"]
            self._row_bucket = state["row_bucket"]
            self._writer_bucket = state["writer_bucket"]
            self._ema = dict(state["ema"])
            self._ema_weight = state["ema_weight"]
            self._p_weight = state["p_weight"]
