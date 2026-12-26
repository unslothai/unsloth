# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallel under any trainer's own loss and rollouts (DPO, KTO, ORPO, GRPO, RLOO, custom compute_loss).

models/pp_env.py runs the causal LM loss through a torch schedule. Every other trainer computes its loss from the
model's output, often of several forwards (policy, reference), and may generate in between. Here the last stage's
rank, which holds lm_head, runs the trainer's unchanged training step, and the decoder it calls is the pipeline:

- the other ranks of the pipeline serve: they wait for a message (over a gloo group, no GPU sync), run their layers
  on the micro-batches it describes, and hand the hidden states on. The driver's decoder returns the final hidden
  states of the whole batch, so the head, the fused losses and the metrics are the one-process code.
- the hidden states enter the driver's autograd graph through one function. Its backward runs the stages backwards:
  the last one first, each sending the gradient of what it received.
- a batch is cut into micro-batches by rows, or a packed row between its documents: all forwards run before the
  first backward (as GPipe), several stages working at once.
- generate: Hugging Face's generate runs on the driver, every stage keeps the KV cache of its own layers.
- at the end of the step the driver's loss and logged metrics go to every rank, whose Trainer loop goes on with the
  clipping, the optimizer step and the checkpoints of models/pp_env.py."""

from __future__ import annotations

import collections
import contextlib
import datetime
import itertools
import os
import types
import weakref

import torch

from . import _decode_graphs

_DRIVER = "_unsloth_pp_driver"
# Trainer attributes a step fills in and a later log() / step on another rank reads.
_MIRRORED = (
    "_metrics",
    "_stored_metrics",
    "_logs",
    "_textual_logs",
    "_total_train_tokens",
    "_step",
    "_current_train_step_time",
)
# Decoder attributes its CausalLM forward sets for the decoder forward (llama.py), read by the first stage.
_DECODER_ATTRS = (
    "_has_no_labels",
    "_unsloth_keep_padding_mask",
    "_unsloth_allow_packed_overlength",
)
# Say where the documents of a packed row are, in other words than packed_seq_lengths.
_PACKED_AGAIN = (
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "seq_idx",
    "cu_seqlens",
)
_WHOLE = ("cache_position",)  # one value for all rows
# Every micro-batch launches every layer again (about 2 ms of processor time per layer and pass, more on older ones).
# Below this many multiply-adds in one layer that costs more than the stages gain by overlapping.
_PIECE_WORK = 4e10
_DROPPED = ("return_dict", "output_attentions", "output_hidden_states", "causal_mask", "labels")


def _dist():
    import torch.distributed as dist
    return dist


def driver_of(model):
    """The PipelineDriver of a model split under a trainer that needs one, else None."""
    if not isinstance(model, torch.nn.Module):
        return None
    from .pp_native import _model_chain

    for level in _model_chain(model):
        found = level.__dict__.get(_DRIVER)
        if found is not None:
            return found
    return None


def driving(model):
    """This rank runs a trainer step of a pipeline parallel model right now (the other stages serve it)."""
    driver = driver_of(model)
    return driver is not None and driver.active


def _to(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {k: _to(v, device) for k, v in value.items()}
    if isinstance(value, collections.deque):
        return collections.deque((_to(v, device) for v in value), value.maxlen)
    if isinstance(value, (list, tuple)) and type(value) in (list, tuple):
        return type(value)(_to(v, device) for v in value)
    return value


def _assign(old, new):
    """`new` in the containers of `old`: trainers keep metrics in defaultdicts and deques."""
    if isinstance(old, dict) and isinstance(new, dict):
        kept = {k: old[k] for k in new if k in old}
        old.clear()
        for key, value in new.items():
            if key in kept:
                old[key] = kept[key]
            elif isinstance(value, (dict, list)) and hasattr(old, "default_factory"):
                old[key]  # the defaultdict's own container
            old[key] = _assign(old.get(key), value)
        return old
    if isinstance(old, collections.deque) and isinstance(new, (list, collections.deque)):
        old.clear()
        old.extend(new)
        return old
    return new


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str, torch.Tensor, torch.dtype)):
        return True
    if isinstance(value, dict):
        return all(_plain(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    return False


# ------------------------------------------------------------------------------------ micro-batches


def _split_sizes(total, parts):
    """`total` rows in at most `parts` groups of equal size (the last may be smaller)."""
    size = -(-total // max(min(parts, total), 1))
    return [min(size, total - start) for start in range(0, total, size)]


def _split_documents(lengths, parts):
    """Runs of consecutive documents, at most `parts`, of about equal token counts: [(documents, tokens)]."""
    parts = max(min(parts, len(lengths)), 1)
    total, out, count, tokens, done = sum(lengths), [], 0, 0, 0
    for i, length in enumerate(lengths):
        left = parts - len(out)
        rest = len(lengths) - i
        if count and left > 1 and (tokens + length / 2 > (total - done) / left or rest < left):
            out.append((count, tokens))
            done, count, tokens = done + tokens, 0, 0
        count, tokens = count + 1, tokens + length
    out.append((count, tokens))
    return out


def _row_dim(name, value, rows):
    """The batch dimension of a decoder argument, None for one shared by all rows; raises LookupError."""
    if name in _WHOLE or value.dim() == 0:
        return None
    if name == "position_ids" and value.dim() == 3:  # M-RoPE: [3 or 4, rows, seq]
        return 1 if value.shape[1] == rows else None if value.shape[1] == 1 else _unknown(name)
    if value.shape[0] == rows:
        return 0
    return None if value.shape[0] == 1 else _unknown(name)


def _unknown(name):
    raise LookupError(name)


def _tensors(kwargs):
    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            yield name, value
        elif isinstance(value, dict):
            for v in value.values():
                if isinstance(v, torch.Tensor):
                    yield name, v
        elif isinstance(value, (list, tuple)) and any(isinstance(v, torch.Tensor) for v in value):
            _unknown(name)


def plan_cuts(kwargs, rows, seq, parts):
    """How a decoder call is cut into micro-batches: ("rows", sizes), ("documents", [(documents, tokens)]) for one
    packed row, or None when an argument does not say how (the batch runs as one micro-batch)."""
    try:
        listed = list(_tensors(kwargs))
        if rows > 1:
            if kwargs.get("packed_seq_lengths") is not None:
                return None
            for name, value in listed:
                _row_dim(name, value, rows)
            sizes = _split_sizes(rows, parts)
            return ("rows", sizes) if len(sizes) > 1 else None
        lengths = _document_lengths(kwargs, seq)
        if lengths is None or len(lengths) < 2:
            return None
        for name, value in listed:
            if name in ("packed_seq_lengths", *_PACKED_AGAIN) or value.dim() == 0:
                continue  # num_items_in_batch reaches the decoder with label smoothing
            if value.shape[-1] != seq:
                return None
        cuts = _split_documents(lengths, parts)
        return ("documents", cuts) if len(cuts) > 1 else None
    except LookupError:
        return None


def _document_lengths(kwargs, seq):
    """The documents of one packed row (their lengths sum to seq), else None."""
    if any(
        kwargs.get(k) is not None for k in ("attention_mask", "past_key_values", "prefix_seg_info")
    ):
        return None
    lengths = kwargs.get("packed_seq_lengths")
    if lengths is not None:
        lengths = [int(x) for x in torch.as_tensor(lengths).reshape(-1).tolist() if x > 0]
        if sum(lengths) < seq:
            lengths.append(seq - sum(lengths))  # the padding tail is a segment of its own
        return lengths if sum(lengths) == seq else None
    from .pp_env import _document_starts

    positions = kwargs.get("position_ids")
    if positions is None or positions.dim() != 2:
        return None
    found = _document_starts(positions)
    return None if found is None else [n for _, n in found[0]]


def cut(kwargs, cuts, rows):
    """The keyword arguments of every micro-batch (plan_cuts)."""
    if cuts is None:
        return [kwargs]
    kind, sizes = cuts
    out = [{} for _ in sizes]
    if kind == "rows":
        for name, value in kwargs.items():
            pieces = _cut_rows(name, value, sizes, rows)
            for part, piece in zip(out, pieces):
                part[name] = piece
        return out
    tokens = [n for _, n in sizes]
    lengths = kwargs.get("packed_seq_lengths")
    for name, value in kwargs.items():
        if name in _PACKED_AGAIN:
            continue
        if name == "packed_seq_lengths" and value is not None:
            lengths = torch.as_tensor(lengths).reshape(-1)
            lengths = lengths[lengths > 0]
            pieces, at = [], 0
            for (count, total), _ in zip(sizes, out):
                piece = lengths[at : at + count]  # shorter by the padding segment in the last one
                pieces.append(piece if len(piece) else lengths.new_tensor([total]))
                at += count
        elif isinstance(value, torch.Tensor) and value.dim():
            pieces = value.split(tokens, dim = -1)
        else:
            pieces = [value] * len(sizes)
        for part, piece in zip(out, pieces):
            part[name] = piece
    return out


def _cut_rows(name, value, sizes, rows):
    if isinstance(value, torch.Tensor):
        dim = _row_dim(name, value, rows)
        return [value] * len(sizes) if dim is None else value.split(sizes, dim = dim)
    if isinstance(value, dict):
        cols = {k: _cut_rows(name, v, sizes, rows) for k, v in value.items()}
        return [{k: v[i] for k, v in cols.items()} for i in range(len(sizes))]
    return [value] * len(sizes)


# ----------------------------------------------------------------------------------------- KV cache


def _pipeline_cache_class():
    from transformers.cache_utils import DynamicCache

    global _CACHE_CLASS
    if _CACHE_CLASS is None:

        class PipelineCache(DynamicCache):
            """What generate passes around: every stage holds the keys and values of its own layers."""

            _unsloth_pp = True  # llama.py's fast generate passes it on as it is

            def __init__(self, driver, number):
                try:
                    super().__init__(config = driver.parts.decoder.config)
                except TypeError:
                    super().__init__()
                self.number, self.length = number, 0
                weakref.finalize(self, driver.dropped_caches.append, number)

            def get_seq_length(self, *args, **kwargs):
                return self.length

            def get_mask_sizes(
                self,
                query,
                layer_idx = 0,
            ):
                """(keys, offset) of an attention mask that a wrapper builds before it calls the decoder."""
                layer = self.layers[layer_idx] if layer_idx < len(self.layers) else None
                if hasattr(
                    layer, "cumulative_length"
                ):  # a sliding window layer keeps its last keys only
                    layer.cumulative_length = self.length
                    return layer.get_mask_sizes(query)
                return self.length + (query if isinstance(query, int) else query.shape[0]), 0

            def __len__(self):
                return 1

            def __bool__(self):
                return True

            def _refuse(self, *args, **kwargs):
                raise NotImplementedError(
                    "Unsloth: generate over pipeline stages supports greedy search and sampling only (no beam "
                    "search, assisted or contrastive generation): their KV caches are spread over the stages."
                )

            crop = reorder_cache = batch_repeat_interleave = batch_select_indices = _refuse

        _CACHE_CLASS = PipelineCache
    return _CACHE_CLASS


_CACHE_CLASS = None


class _LastHiddenState(tuple):
    """`hidden_states` of a pipelined decoder: only the last one exists on the driver."""

    def __getitem__(self, index):
        if index != -1:
            raise IndexError(
                "Unsloth: pipeline parallel keeps the hidden states of the last layer only (hidden_states[-1])."
            )
        return super().__getitem__(-1)


# ------------------------------------------------------------------------------------------ autograd


class _Record:
    """The driver's hold on one forward the stages keep for its backward; dropped with the autograd graph."""

    def __init__(self, driver, number):
        self.driver, self.number = driver, number
        self.finalizer = weakref.finalize(self, driver.dropped_records.append, number)


class _Pipeline(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, record, *outputs):
        ctx.record = record
        return tuple(x.view_as(x) for x in outputs)

    @staticmethod
    def backward(ctx, *grads):
        record = ctx.record
        record.driver.backward(record.number, grads)
        return (None, None) + (None,) * len(grads)


# -------------------------------------------------------------------------------------------- driver


class _StageInput:
    """Stands where a stage after the first would embed the token: the hidden states of the stage before."""

    hidden = None

    def __call__(self, ids):
        return self.hidden

    def parameters(self):
        return ()


class _StageView:
    """A stage's layers with the parts of a model that a decode step and its CUDA graphs read."""

    def modules(self):
        for module in self.held:
            yield from module.modules()

    def parameters(self):
        for module in self.held:
            yield from module.parameters()


class _StageGeneration(_decode_graphs.rl_generation):
    """CUDA-graph decode on this thread, as inside the trainer's rollout on the driver."""

    __slots__ = ()


# What generate passes for one token. The last three follow from the cache's length.
_DECODE_ARGUMENTS = {
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache_position",
    "next_sequence_length",
    "is_first_iteration",
}


def _last_hidden(model, hidden):
    return hidden  # the driver's model computes the logits


class PipelineDriver:
    def __init__(self, stage, trainer):
        dist = _dist()
        self.stage, self.trainer = stage, weakref.ref(trainer)
        self.model, self.ctx, self.parts = stage.model, stage.ctx, stage.parts
        self.is_driver = stage.is_last
        self.active = False
        self.depth = 0
        self.numbers = itertools.count()
        self.records, self.caches = {}, {}
        self.dropped_records, self.dropped_caches = [], []
        self.kv = None
        self.broken = None  # why a forward or backward over the stages broke off on the driver
        self.decoder_forward = None
        self.layer_work = None
        self.decode_step = None
        self.fast_step = False  # every stage has the one-token step in this generate
        self.told_slow = False
        self.view = None
        self.graphs = None  # the scope of a generate whose decode steps may be captured
        self.keeper = next(
            (
                level.__dict__["_unsloth_auto_skip"]
                for level in self._levels()
                if "_unsloth_auto_skip" in level.__dict__
            ),
            None,
        )  # plans which checkpointed layers keep their activations
        self.stats = {
            "steps": 0,
            "forwards": 0,
            "microbatches": 0,
            "backwards": 0,
            "decode_steps": 0,
            "fast_decode_steps": 0,
        }
        stage.__dict__["_unsloth_driver_stats"] = self.stats
        # A gloo group per pipeline for the messages, and one over the drivers (the data parallel world the
        # trainer's own code sees while it runs). Every rank creates all of them, in one order.
        world = [None] * dist.get_world_size()
        dist.all_gather_object(world, list(stage._global_ranks))
        pipelines = sorted({tuple(ranks) for ranks in world})
        forever = datetime.timedelta(days = 7)  # a stage waits as long as the rewards take
        for ranks in pipelines:
            group = dist.new_group(list(ranks), backend = "gloo", timeout = forever)
            if dist.get_rank() in ranks:
                self.control = group
        self.driver_rank = stage._global_ranks[-1]
        # Tensor parallel peers run one pipeline each over their shards of the same rows, and each of their drivers
        # runs the trainer's step: a driver's world is the replicas with its own shard.
        self.tp_group = None if stage.tp_mesh is None else stage.tp_mesh.get_group()
        shard = 0 if self.tp_group is None else dist.get_rank(self.tp_group)
        placed = [None] * dist.get_world_size()
        dist.all_gather_object(placed, (self.driver_rank, shard))
        for index in range(max(at for _, at in placed) + 1):
            drivers = sorted({rank for rank, at in placed if at == index})
            group = dist.new_group(drivers)
            if index == shard:
                self.drivers, self.replicas = group, len(drivers)
                self.replica = drivers.index(self.driver_rank)
        self.previous = stage._global_ranks[stage.stage_index - 1] if not stage.is_first else None
        self.next = stage._global_ranks[stage.stage_index + 1] if not stage.is_last else None

    def _levels(self):
        from .pp_native import _model_chain
        return _model_chain(self.model)

    # ------------------------------------------------------------------------ messages and sessions

    def _tell(self, message):
        """The driver's message to its stages; a stage gets it as the return value."""
        if self.broken is not None:
            # Trainers run a step again after an out of memory error, or go on with a fallback: the other stages still
            # wait for the tensors of the pass that broke off, so both sides would wait forever.
            raise RuntimeError(
                "Unsloth: pipeline parallel cannot go on: a forward or backward broke off on the last stage and the "
                f"other stages still wait for its tensors. The error was: {self.broken}"
            )
        box = [message]
        with self._real_world():
            _dist().broadcast_object_list(
                box, src = self.driver_rank, group = self.control, device = torch.device("cpu")
            )
        return box[0]

    @contextlib.contextmanager
    def _one_pass(self):
        """The driver's part of one forward or backward over the stages: an error in it ends the run."""
        try:
            yield
        except BaseException as error:
            if self.broken is None:
                self.broken = f"{type(error).__name__}: {error}"[:2000]
            raise

    @contextlib.contextmanager
    def _real_world(self):
        """torch.distributed as launched (the trainer's code runs with the drivers as the default group)."""
        if not self.active or _dist().distributed_c10d._world.default_pg is not self.drivers:
            yield
            return
        self._enter_world(self._launched, 0)
        try:
            yield
        finally:
            self._enter_world(self.drivers, 1)

    def _number_ranks(self):
        """Every group's ranks as launched, and with the drivers counted from 0 and all others far above."""
        dist = _dist()
        place = {rank: i for i, rank in enumerate(dist.get_process_group_ranks(self.drivers))}
        world = dist.distributed_c10d._world
        return [
            (group, (ranks, {place.get(rank, (1 << 20) + rank): i for rank, i in ranks.items()}))
            for group, ranks in world.pg_group_ranks.items()
            if ranks and group is not self._launched and group is not self.drivers
        ]

    def _enter_world(self, default, numbering):
        """The default process group, and every group's ranks counted in it, so that get_rank(group),
        get_global_rank and a broadcast's source agree (the tensor parallel group of the last stage)."""
        world = _dist().distributed_c10d._world
        world.default_pg = default
        for group, ranks in self._numbered:
            world.pg_group_ranks[group] = ranks[numbering]

    @contextlib.contextmanager
    def _as_one_process(self):
        """The trainer's code on the driver sees one process per data parallel replica: accelerate's gathers, its
        process count (loss scaling) and torch.distributed's default group leave the other stages out."""
        from accelerate.state import AcceleratorState, DistributedType, PartialState

        values = {
            "num_processes": self.replicas,
            "process_index": self.replica,
            "local_process_index": self.replica,
        }
        if self.replicas == 1:
            values["distributed_type"] = DistributedType.NO
        states = [s._shared_state for s in (PartialState, AcceleratorState)]
        saved = [{k: s[k] for k in values if k in s} for s in states]
        for state, old in zip(states, saved):
            state.update({k: v for k, v in values.items() if k in old})
        world = _dist().distributed_c10d._world
        self._launched = world.default_pg
        self._numbered = self._number_ranks()
        self._enter_world(self.drivers, 1)
        self.active = True
        decoder = self.parts.decoder
        before = decoder.__dict__.get("forward")
        self.decoder_forward = decoder.forward
        decoder.__dict__["forward"] = self.run_decoder
        try:
            yield
        finally:
            if before is None:
                decoder.__dict__.pop("forward", None)
            else:
                decoder.__dict__["forward"] = before
            self.active = False
            self._enter_world(self._launched, 0)
            for state, old in zip(states, saved):
                state.update(old)

    def run(self, call):
        """Every rank: the driver runs `call()` (the trainer's own code), the others serve its model calls. All
        return the driver's result."""
        if self.active:
            return call()  # already inside a step
        trainer = self.trainer()
        if not self.is_driver:
            return self._serve(trainer)
        from .pp_env import release_replica

        release_replica(self.stage)
        try:
            with self._as_one_process():
                result = call()
        except BaseException as error:
            if self.broken is None:  # else no stage listens
                self._tell({"op": "error", "error": f"{type(error).__name__}: {error}"[:2000]})
            raise
        self.records.clear()
        if trainer.__dict__.get("_unsloth_pending_metrics"):
            # GRPO reads its metrics once per log(): the other ranks log them too, so as numbers now.
            from .rl_replacements import _unsloth_grpo_flush_metrics
            _unsloth_grpo_flush_metrics(trainer)
        self._tell(
            {
                "op": "done",
                "result": _to(result, "cpu"),
                "training": self.model.training,
                "adapters": self._adapters(),
                "scale": self._scale(trainer),
                "state": {
                    k: _to(trainer.__dict__[k], "cpu") for k in _MIRRORED if k in trainer.__dict__
                },
            }
        )
        return result

    def _scaler(self, trainer):
        scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
        return scaler if scaler is not None and scaler.is_enabled() else None

    def _scale(self, trainer):
        scaler = self._scaler(trainer)
        return None if scaler is None else float(scaler.get_scale())

    def _serve(self, trainer):
        from .pp_env import release_replica

        release_replica(self.stage)
        while True:
            message = self._tell(None)
            op = message["op"]
            if op == "forward":
                self._drop(message["drop"])
                self._run_stage(message)
            elif op == "decode":
                self._drop(message["drop"])
                self._decode_stage(message)
            elif op == "backward":
                # Checkpointed layers run again in the backward: in the mode and adapters the driver has now, not
                # in those of the last forward (a reference forward with the adapters off).
                self._set_state(message)
                self._backward_stage(message["number"], None)
            elif op == "kv":
                self._drop(message["drop"])
                self._generation(message["on"], message["plan_len"])
            elif op == "error":
                raise RuntimeError(
                    f"Unsloth: pipeline parallel: the trainer step failed on rank {self.driver_rank} (the last "
                    f"stage, which computes the loss): {message['error']}"
                )
            else:
                break
        self.records.clear()
        self._set_state(message)
        for name, value in message["state"].items():
            trainer.__dict__[name] = _assign(trainer.__dict__.get(name), value)
        scaler = self._scaler(trainer)
        if scaler is not None and message["scale"] is not None:
            scaler.scale(torch.zeros((), device = self.stage.device))  # creates the scale tensor
            if float(scaler.get_scale()) != message["scale"]:
                scaler._scale.fill_(message["scale"])
        return _to(message["result"], self.stage.device)

    def _drop(self, drop):
        for number in drop[0]:
            self.records.pop(number, None)
        for number in drop[1]:
            self.caches.pop(number, None)

    def _set_state(self, message):
        self._set_mode(message["training"])
        if message["adapters"] != self._adapters():
            from .pp_env import _apply_adapter_state
            _apply_adapter_state(self.model, message["adapters"])

    def _set_mode(self, training):
        if self.model.training != training:
            self.model.train(training)

    # ------------------------------------------------------------------------------ forward

    def run_decoder(self, *args, **kwargs):
        """The decoder's forward on the driver: the whole batch through all stages."""
        from ._cache_kwarg import CACHE_KWARG_NAMES

        if args:
            kwargs["input_ids"] = args[0]
            if len(args) > 1:
                raise TypeError(
                    "Unsloth: the pipelined decoder takes keyword arguments (input_ids first)."
                )
        want_hidden = kwargs.get("output_hidden_states")
        want_dict = kwargs.get("return_dict")
        if kwargs.get("output_attentions"):
            raise NotImplementedError(
                "Unsloth: pipeline parallel does not return attention weights (output_attentions)."
            )
        kwargs = {k: v for k, v in kwargs.items() if k not in _DROPPED and v is not None}
        cache = [kwargs.pop(name, None) for name in CACHE_KWARG_NAMES]
        cache = next((c for c in cache if c is not None), None)
        use_cache = bool(kwargs.pop("use_cache", False)) and not torch.is_grad_enabled()
        embeds = kwargs.pop("inputs_embeds", None)
        ids = kwargs.get("input_ids")
        if self.ctx.ple is not None:
            # A wrapper looks up its rank's layers only: every stage does it for its own, from the token ids.
            kwargs.pop("per_layer_inputs", None)
        if ids is None:
            ids = self._embedded_ids(embeds)
        elif embeds is not None:
            raise NotImplementedError(
                "Unsloth: pipeline parallel takes input_ids or inputs_embeds, not both."
            )
        kwargs["input_ids"] = ids
        self.stage._refuse_packed_rows(kwargs.get("position_ids"), kwargs.get("attention_mask"))
        odd = sorted(k for k, v in kwargs.items() if not _plain(v))
        if odd:
            raise NotImplementedError(
                f"Unsloth: pipeline parallel cannot hand the decoder argument(s) {odd} to the other stages."
            )
        routers = bool(kwargs.pop("output_router_logits", False))
        if routers and self.ctx.moe is None:
            raise NotImplementedError(
                f"Unsloth: pipeline parallel does not carry the router logits of {type(self.parts.inner).__name__} "
                "between stages: turn its router auxiliary loss off (router_aux_loss_coef = 0.0)."
            )
        pipeline_cache = _pipeline_cache_class()
        if cache is not None and not isinstance(cache, pipeline_cache):
            if _seen_tokens(cache):
                raise NotImplementedError(
                    "Unsloth: pipeline parallel cannot continue from a KV cache its stages did not build."
                )
            cache = None
        if use_cache and cache is None:
            cache = pipeline_cache(self, next(self.numbers))
        rows, seq = ids.shape
        if cache is not None and cache.length and seq == 1:
            done = self._decode(cache, kwargs)
            if done is not None:
                return done
        grad = torch.is_grad_enabled()
        # A decode step is far too small to cut: one pass through the stages.
        parts = 1 if use_cache else self._parts(rows * seq)
        # A cached sequence keeps the rows its prefill was cut into.
        if cache is not None and cache.length:
            cuts = cache.cuts
        else:
            cuts = plan_cuts(kwargs, rows, seq, parts)
            if self.stage.expert_parallel > 1 and self.replicas > 1 and not use_cache:
                cuts = self._agree_on_cuts(cuts, kwargs, rows, seq)
            if cache is not None:
                cache.cuts = cuts = cuts if cuts is None or cuts[0] == "rows" else None
        decoder = self.parts.decoder
        message = {
            "op": "forward",
            "number": next(self.numbers),
            "drop": (self._taken(self.dropped_records), self._taken(self.dropped_caches)),
            "kwargs": _to(kwargs, "cpu"),
            "embeds": embeds is not None,
            "cuts": cuts,
            "shape": (rows, seq),
            "grad": grad,
            "inference": torch.is_inference_mode_enabled(),
            "training": self.model.training,
            "adapters": self._adapters(),
            "autocast": self._autocast(),
            "attrs": {k: getattr(decoder, k) for k in _DECODER_ATTRS if hasattr(decoder, k)},
            "cache": None if cache is None else (cache.number, cache.length),
            "routers": routers,
        }
        self._tell(message)
        self._drop(message["drop"])
        self.stats["forwards"] += 1
        self.stats["decode_steps"] += bool(cache is not None and cache.length)
        with self._one_pass():
            outputs, logits = self._run_stage(message, kwargs)
        count = len(outputs)
        self.stats["microbatches"] += count
        if cache is not None:
            cache.length += seq
        # Per micro-batch: its last hidden states, then the router logits of every stage's layers in order.
        found = [t for out, more in zip(outputs, logits) for t in (_hidden(out), *more)]
        if grad:
            anchor = torch.zeros((), device = found[0].device, requires_grad = True)
            # Detached: the last stage's own graph runs inside _Pipeline.backward, not after it.
            found = _Pipeline.apply(
                anchor, _Record(self, message["number"]), *(t.detach() for t in found)
            )
        width = len(found) // count
        dim = 1 if cuts is not None and cuts[0] == "documents" else 0
        joined = [
            torch.cat(list(found[i::width]), dim = dim if i == 0 else 0) if count > 1 else found[i]
            for i in range(width)
        ]
        return self._output(
            outputs[0],
            joined[0],
            cache,
            want_hidden,
            want_dict,
            tuple(joined[1:]) if routers else None,
        )

    def _agree_on_cuts(self, cuts, kwargs, rows, seq):
        """`cuts` with one count of micro-batches on every replica: the ranks of a stage share its experts, so each
        pass of one of them needs the others. The smallest count wins; a batch that cannot be cut that way lowers
        it again."""
        dist = _dist()
        while True:
            count = 1 if cuts is None else len(cuts[1])
            both = torch.tensor([count, -count], dtype = torch.int64, device = self.stage.device)
            dist.all_reduce(both, op = dist.ReduceOp.MIN, group = self.drivers)
            least, most = int(both[0]), -int(both[1])
            if least == most:
                return cuts
            cuts = plan_cuts(kwargs, rows, seq, least)

    def _parts(self, tokens):
        """Micro-batches of a forward with `tokens` tokens: UNSLOTH_PP_MICROBATCHES when set, else as many as the work
        in one layer pays for, at most the stage's default. The best count grows with the square root of that work."""
        most = self.stage.n_microbatches
        layout = getattr(self.stage, "env_layout", None)
        if layout is None or layout.microbatches:
            return most
        if self.layer_work is None:
            self.layer_work = self._layer_work()
        if not self.layer_work:
            return most
        return min(max(int((tokens * self.layer_work / _PIECE_WORK) ** 0.5), 1), most)

    def _layer_work(self):
        """Multiply-adds per token of one of this stage's layers; of a mixture of experts, those a token visits."""
        layer = self.parts.layers[self.stage.start]
        work = 0
        for name, module in layer.named_modules():
            wide = getattr(module, "in_features", None), getattr(module, "out_features", None)
            if all(isinstance(n, int) for n in wide) and not {
                "lora_A",
                "lora_B",
                "experts",
                "base_layer",
            } & set(name.split(".")):
                work += wide[0] * wide[1]
        if self.ctx.moe is not None:
            config = self.parts.decoder.config
            visits = getattr(config, "num_experts_per_tok", None)
            wide = getattr(config, "moe_intermediate_size", None) or config.intermediate_size
            work += 3 * (visits or 1) * config.hidden_size * wide
        return work

    @staticmethod
    def _taken(numbers):
        taken = list(numbers)
        del numbers[: len(taken)]
        return taken

    def _embedded_ids(self, embeds):
        """The token ids a wrapper embedded itself before it called the decoder (its embedding is a stand-in on
        the driver, which remembers them)."""
        ids = self.parts.embed.__dict__.get("_last_ids")
        if embeds is None or ids is None or tuple(ids.shape) != tuple(embeds.shape[:2]):
            raise NotImplementedError(
                "Unsloth: pipeline parallel needs the token ids of a batch: inputs_embeds built outside the model "
                "cannot reach the first stage."
            )
        return ids

    def _output(
        self,
        first,
        hidden,
        cache,
        want_hidden,
        want_dict,
        routers = None,
    ):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        states = _LastHiddenState((hidden,)) if want_hidden else None
        if want_dict is False:
            return tuple(v for v in (hidden, cache, states, routers) if v is not None)
        cls = type(first) if hasattr(first, "last_hidden_state") else BaseModelOutputWithPast
        out = cls(last_hidden_state = hidden)
        for name, value in (
            ("past_key_values", cache),
            ("hidden_states", states),
            ("router_logits", routers),
        ):
            if value is not None:
                out[name] = value
        return out

    def _adapters(self):
        from .pp_env import _adapter_state
        return _adapter_state(self.model)

    def _autocast(self):
        kind = self.stage.device.type
        return torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind)

    def _run_stage(
        self,
        message,
        kwargs = None,
    ):
        """This rank's layers over every micro-batch of the message. The driver returns the decoder's outputs and,
        per micro-batch, the router logits of all stages (they go straight to the driver)."""
        device = self.stage.device
        rows, seq = message["shape"]
        kwargs = _to(message["kwargs"] if kwargs is None else kwargs, device)
        parts = cut(kwargs, message["cuts"], rows)
        kind = device.type
        enabled, dtype = message["autocast"]
        grad, cache = message["grad"], message["cache"]
        decoder = self.parts.decoder
        if not self.is_driver:
            self._set_state(message)
            for name, value in message["attrs"].items():
                setattr(decoder, name, value)
        forward = self.decoder_forward if self.is_driver else decoder
        record, sent, outputs, logits = [], [], [], []
        with (
            torch.inference_mode(message["inference"]),
            torch.set_grad_enabled(grad),
            torch.autocast(kind, dtype = dtype, enabled = enabled),
            self._real_world(),
        ):
            if grad and self.keeper is not None:
                # Here, not in a hook on the model's forward: the serving stages never call that one.
                shape = parts[0].get("input_ids").shape
                self.keeper.pipeline_pass(len(parts), shape[0], shape)
            for index, part in enumerate(parts):
                received = None
                if not self.stage.is_first:
                    ids = part["input_ids"]
                    received = self._receive(ids.shape[0], ids.shape[1], grad)
                past = None if cache is None else self._past(cache, index, len(parts))
                own = [] if message["routers"] else None
                out = self.stage.module.decoder_forward(
                    forward, decoder, received, part, message["embeds"], past, own
                )
                own = [] if own is None else self._own_routers(own)
                if past is not None:
                    self.caches[cache[0]][index] = past.after(out, self.kv)
                if self.is_driver:
                    outputs.append(out)
                    tokens = part["input_ids"].numel()
                    logits.append(self._others_routers(tokens) + own if message["routers"] else [])
                    out = (_hidden(out),)
                else:
                    sent += self._send(out, self.next)
                    sent += self._send(own, self.driver_rank)
                if grad:
                    record.append((received, out, own))
            for work, _ in sent:
                work.wait()
        if grad:
            self.records[message["number"]] = record
        return outputs, logits

    def _own_routers(self, found):
        """This stage's router logits as float32 [tokens, experts], checked against its layers."""
        moe, stage = self.ctx.moe, self.stage
        want = sum(moe.routers.get(i, 0) for i in range(stage.start, stage.end))
        if len(found) != want:
            raise RuntimeError(
                f"Unsloth: pipeline stage layers [{stage.start}, {stage.end}) ran {len(found)} routers, expected "
                f"{want}: the router auxiliary loss would miss some of them."
            )
        return [t.float().reshape(-1, moe.num_experts) for t in found]

    def _others_routers(self, tokens):
        """On the driver: the router logits of the earlier stages' layers of one micro-batch, in layer order."""
        moe, out = self.ctx.moe, []
        for rank, (start, end) in zip(self.stage._global_ranks[:-1], self.stage.bounds):
            for _ in range(sum(moe.routers.get(i, 0) for i in range(start, end))):
                tensor = torch.empty((tokens, moe.num_experts), device = self.stage.device)
                _dist().recv(tensor, src = rank, group = self.stage.group)
                out.append(tensor)
        return out

    def _return_routers(self, grads):
        """On the driver: the gradients of _others_routers back to their stages; the rest are its own."""
        moe, sent, at = self.ctx.moe, [], 0
        for rank, (start, end) in zip(self.stage._global_ranks[:-1], self.stage.bounds):
            count = sum(moe.routers.get(i, 0) for i in range(start, end))
            sent += self._send(grads[at : at + count], rank)
            at += count
        return sent, grads[at:]

    def _past(self, cache, index, parts):
        number, length = cache
        held = self.caches.setdefault(number, [None] * parts)
        if held[index] is None:
            held[index] = _StagePast(self, length)
        return held[index]

    def _shapes(self, rows, seq, boundary):
        """Shapes and dtypes of what crosses the stage boundary before layer `boundary`."""
        stage = self.stage
        if stage.carry is None:
            out = [((rows, seq, stage.hidden_size), stage.activation_dtype)]
            ple = self.ctx.ple
            if ple is not None:
                out.append(
                    ((rows, seq, (ple.layers - boundary) * ple.width), stage.activation_dtype)
                )
            return out
        import math

        return [
            ((rows, seq, math.prod(shape)), dtype or stage.activation_dtype)
            for shape, dtype in self.ctx.layout(boundary)
        ]

    def _receive(self, rows, seq, grad):
        dist = _dist()
        out = []
        for shape, dtype in self._shapes(rows, seq, self.stage.start):
            tensor = torch.empty(shape, dtype = dtype, device = self.stage.device)
            dist.recv(tensor, src = self.previous, group = self.stage.group)
            out.append(tensor.requires_grad_() if grad else tensor)
        return tuple(out)

    def _send(self, tensors, to):
        dist = _dist()
        out = []
        for tensor in tensors:
            tensor = tensor.detach().contiguous()
            out.append((dist.isend(tensor, dst = to, group = self.stage.group), tensor))
        return out

    # ------------------------------------------------------------------------------ backward

    def backward(self, number, grads):
        """Called by autograd on the driver: the backward of one forward through all stages."""
        self.stats["backwards"] += 1
        self._tell(
            {
                "op": "backward",
                "number": number,
                "training": self.model.training,
                "adapters": self._adapters(),
            }
        )
        with self._one_pass():
            self._backward_stage(number, grads)

    def _backward_stage(self, number, grads):
        record = self.records.pop(number, None)
        if record is None:
            raise RuntimeError(
                "Unsloth: pipeline parallel can run the backward of a forward once (retain_graph is not supported)."
            )
        dist = _dist()
        sent = []
        with self._real_world(), torch.enable_grad():
            width = len(grads) // len(record) if self.is_driver else 0
            for index, (received, outputs, routers) in enumerate(record):
                record[index] = None
                if self.is_driver:
                    mine = grads[index * width : (index + 1) * width]
                    into = [mine[0]]
                    if width > 1:
                        # Outputs the loss does not use come back as zeros, not None (set_materialize_grads).
                        returned, own = self._return_routers(mine[1:])
                        sent += returned
                        into += own
                else:
                    # The driver returns a micro-batch's router gradients before that of its hidden states: with
                    # two stages both come from it, in this order.
                    into = []
                    for out, source in [(o, self.driver_rank) for o in routers] + [
                        (o, self.next) for o in outputs
                    ]:
                        grad = torch.empty_like(out, requires_grad = False)
                        dist.recv(grad, src = source, group = self.stage.group)
                        into.append(grad)
                outputs = (*outputs, *routers) if self.is_driver else (*routers, *outputs)
                pairs = [(o, g) for o, g in zip(outputs, into) if o.requires_grad and g is not None]
                if pairs:
                    torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
                del pairs, outputs, routers, into
                if received is not None:
                    back = [torch.zeros_like(x) if x.grad is None else x.grad for x in received]
                    sent += self._send(back, self.previous)
            for work, _ in sent:
                work.wait()

    # ------------------------------------------------------------------------------ generate

    def _decode_step(self):
        """Unsloth's one-token step over a list of layers, or None: this model runs its whole forward for a token."""
        if self.decode_step is None:
            from .llama import running_forward

            step = getattr(running_forward(self.parts.inner), "_unsloth_decode_step", None)
            supported = (
                self.fast_decoder
                and getattr(step, "_unsloth_graph_attention", None) is not None
                and self.tp_group is None
                and self.stage.carry is None
                and self.ctx.ple is None
                and os.environ.get("UNSLOTH_PP_FAST_DECODE", "1") != "0"
            )
            self.decode_step = step if supported else False
        # Asked every time: offload_layers = "auto" may swap layers after the split.
        if getattr(self.parts.layers, "_unsloth_block_swap", None) is not None:
            return None
        return self.decode_step or None

    def _agree_on_decode(self):
        """Around one generate, on every stage: the one-token step runs on all stages or on none. A stage can have
        swapped layers (offload_layers) where the others have none."""
        dist = _dist()
        mine = (
            self._decode_step() is not None,
            getattr(self.parts.layers, "_unsloth_block_swap", None) is not None,
        )
        found = [None] * dist.get_world_size(self.control)
        with self._real_world():
            dist.all_gather_object(found, mine, group = self.control)
        self.fast_step = all(fast for fast, _ in found)
        if self.is_driver and not self.told_slow and any(swapped for _, swapped in found):
            self.told_slow = True
            print(
                "Unsloth: pipeline generation with layers in host RAM (offload_layers) runs the whole forward for "
                "every token, which is slower."
            )

    def _decode(self, cache, kwargs):
        """One token for every row through the stages, or None when the whole forward has to run it."""
        unknown = {k for k, v in kwargs.items() if v is not None} - _DECODE_ARGUMENTS
        mask = kwargs.get("attention_mask")
        if self.fast_step and unknown and not self.told_slow:
            self.told_slow = True
            print(
                f"Unsloth: pipeline generation passes {sorted(unknown)}, which the fast one-token step does not take: "
                "every token runs the whole forward, which is slower."
            )
        if (
            not self.fast_step
            or unknown
            or torch.is_grad_enabled()
            # A multimodal wrapper hands on masks it has built, one per kind of layer.
            or (mask is not None and not (isinstance(mask, torch.Tensor) and mask.dim() == 2))
        ):
            return None
        ids, positions = kwargs["input_ids"], kwargs.get("position_ids")
        if positions is None:
            positions = torch.full_like(ids, cache.length)
        positions = positions.reshape(-1, positions.shape[-1])[:, -1:].expand(ids.shape[0], 1)
        # One copy to the processor for everything the stages need.
        table = [ids, positions] if mask is None else [ids, positions, mask]
        message = {
            "op": "decode",
            "number": next(self.numbers),
            "drop": (self._taken(self.dropped_records), self._taken(self.dropped_caches)),
            "table": torch.cat([t.to(torch.int64) for t in table], dim = 1).cpu(),
            "inference": torch.is_inference_mode_enabled(),
            "adapters": self._adapters(),
            "autocast": self._autocast(),
            "cache": (cache.number, cache.length),
        }
        self._tell(message)
        self._drop(message["drop"])
        self.stats["forwards"] += 1
        self.stats["microbatches"] += 1
        self.stats["decode_steps"] += 1
        self.stats["fast_decode_steps"] += 1
        with self._one_pass():
            hidden = self._decode_stage(message)
        cache.length += 1
        from transformers.modeling_outputs import BaseModelOutputWithPast

        return BaseModelOutputWithPast(last_hidden_state = hidden, past_key_values = cache)

    def _decode_stage(self, message):
        """This stage's layers for one token, by the one-process decode step: it gets the hidden states of the stage
        before where it would embed the token, and on the last stage alone the final norm."""
        dist, stage, device = _dist(), self.stage, self.stage.device
        table = message["table"].to(device, non_blocking = True)
        ids, positions = table[:, :1], table[:, 1:2]
        mask = table[:, 2:] if table.shape[1] > 2 else None
        if not self.is_driver and message["adapters"] != self._adapters():
            self._set_state({"training": self.model.training, "adapters": message["adapters"]})
        held = self.caches[message["cache"][0]][0]
        enabled, dtype = message["autocast"]
        view = self._stage_view()
        from .llama import _decode_step_mask

        # Read from the table on the processor: a read from the GPU would make every token wait for it.
        end = int(message["table"][:, 1].max()) + 1
        positions._unsloth_position_bound = positions._unsloth_position_end = end
        if mask is not None:
            mask._unsloth_full = bool((message["table"][:, 2:] == 1).all())
        with (
            torch.inference_mode(message["inference"]),
            torch.no_grad(),
            torch.autocast(device.type, dtype = dtype, enabled = enabled),
            self._real_world(),
        ):
            if not stage.is_first:
                hidden = torch.empty(
                    (*ids.shape, view.config.hidden_size), dtype = view.dtype, device = device
                )
                dist.recv(hidden, src = self.previous, group = stage.group)
                view._unsloth_stage_input.hidden = hidden
            step, past = self._decode_step(), held.value[stage.start : stage.end]
            out = None
            if _decode_graphs.enabled():
                out = _decode_graphs.decode_step(
                    view, step, _last_hidden, _decode_step_mask, ids, past, positions, mask
                )
            if out is None:
                out = step(view, ids, past, positions, attention_mask = mask)
                out = out.last_hidden_state, out.past_key_values
            hidden, kept = out
            held.advance_fast(kept)
            if not stage.is_last:
                for work, _ in self._send((hidden,), self.next):
                    work.wait()
        return hidden

    def _stage_view(self):
        """This stage's part of the model as the one-process decode step (and its CUDA graphs) reads a model."""
        if self.view is None:
            from unsloth_zoo.hf_utils import dtype_from_config
            from unsloth_zoo.utils import _get_dtype

            stage, inner, decoder = self.stage, self.parts.inner, self.parts.decoder
            own = list(self.parts.layers[stage.start : stage.end])
            entry = None if stage.is_first else _StageInput()
            view = _StageView()
            view.config = inner.config
            view.dtype = _get_dtype(dtype_from_config(inner.config))
            view.max_seq_length = getattr(inner, "max_seq_length", 1)
            view.model = types.SimpleNamespace(
                embed_tokens = decoder.embed_tokens if stage.is_first else entry,
                layers = own,
                norm = decoder.norm if stage.is_last else None,
                rotary_emb = getattr(decoder, "rotary_emb", None),
            )
            view.held = [*own, *([decoder.embed_tokens] if stage.is_first else ())]
            view.held += [decoder.norm] if stage.is_last else []
            view._unsloth_stage_input = entry
            # On the model itself, where what frees decode memory before training finds it.
            view._unsloth_decode_graphs = _decode_graphs._state(inner)
            self.view = view
        return self.view

    def _graph_plan(self, args, kwargs):
        """The longest sequence of this generate (0: unknown) when its decode steps may be captured, else None."""
        from .llama import _generation_plan_len

        if self._decode_step() is None or not _decode_graphs.enabled():
            return None
        return _generation_plan_len(self.parts.inner, args, kwargs) or 0

    def _tell_generation(self, on, plan_len):
        # Finished caches go now: graphs stay through the training step only when nothing reads their buffers.
        drop = self._taken(self.dropped_records), self._taken(self.dropped_caches)
        self._tell({"op": "kv", "on": on, "plan_len": plan_len, "drop": drop})
        self._drop(drop)
        self._generation(on, plan_len)

    def _generation(self, on, plan_len):
        """Around one generate, on every stage: captured decode steps and buffers sized for the whole call."""
        self._watch_kv(on)
        if on:
            self._agree_on_decode()
        if on and plan_len is not None:
            self.graphs = contextlib.ExitStack()
            self.graphs.enter_context(_StageGeneration())
            # Keeps the padding on the GPU for the whole call. The driver's plan stays as it is.
            self.graphs.enter_context(_decode_graphs.plan_scope(_decode_graphs.call_plan()))
            _decode_graphs.start_generation(plan_len)
        elif not on and self.graphs is not None:
            _decode_graphs.end_generation()
            self.graphs.close()
            self.graphs = None
            _decode_graphs.release_for_training(self.model)

    def _watch_kv(self, on):
        """Unsloth's decoder forward returns each layer's keys and values in a tuple: hooks collect this stage's."""
        if on and self.kv is None:
            self.kv = store = {}
            layers = self.parts.layers

            def keep(index, module, args, kwargs, output):
                if kwargs.get("use_cache") and isinstance(output, tuple) and len(output) > 1:
                    store[index] = output[1]

            import functools

            self._kv_hooks = [
                layers[i].register_forward_hook(functools.partial(keep, i), with_kwargs = True)
                for i in range(self.stage.start, self.stage.end)
            ]
        elif not on and self.kv is not None:
            for hook in self._kv_hooks:
                hook.remove()
            self.kv = None

    @property
    def fast_decoder(self):
        from .llama import LlamaModel_fast_forward, runs_fast_forward
        return runs_fast_forward(self.parts.decoder, LlamaModel_fast_forward)

    def generate(self, *args, **kwargs):
        """Hugging Face's generate on the driver over the pipelined decoder."""
        from transformers import GenerationMixin

        inner, model = self.parts.inner, self.model
        fast = self.fast_decoder
        plan_len = self._graph_plan(args, kwargs) if fast else None
        if self.stage.expert_parallel > 1 and self.replicas > 1:
            # A replica that finished first keeps running: the other ranks of its stages need its passes.
            kwargs["synced_gpus"] = True
        self._tell_generation(fast, plan_len)
        if self.tp_group is not None:
            from .tp_replica import sync_generation_rng
            sync_generation_rng(model)  # the shards sample the same tokens
        training = [(m, m.training) for m in model.modules()] if model.training else None
        flagged = [m for m in model.modules() if "_flag_for_generation" in m.__dict__]
        flags = [m.__dict__.pop("_flag_for_generation") for m in flagged]
        model.eval()
        before = inner.__dict__.get("forward")
        if fast:
            inner.__dict__["forward"] = types.MethodType(
                _causal_forward(inner.forward, self), inner
            )
        kind, dtype = self.stage.device.type, self.stage.activation_dtype
        try:
            with (
                torch.no_grad(),
                torch.autocast(
                    kind,
                    dtype = dtype,
                    enabled = kind != "cpu" and dtype in (torch.float16, torch.bfloat16),
                ),
            ):
                return GenerationMixin.generate(inner, *args, **kwargs)
        finally:
            if before is None:
                inner.__dict__.pop("forward", None)
            else:
                inner.__dict__["forward"] = before
            for module, flag in zip(flagged, flags):
                module.__dict__["_flag_for_generation"] = flag
            for module, mode in training or ():
                module.training = mode
            self._tell_generation(False, None)


def _seen_tokens(cache):
    try:
        return int(cache.get_seq_length())
    except Exception:
        return len(cache) if hasattr(cache, "__len__") else 1


def _hidden(out):
    return out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state


class _StagePast:
    """One micro-batch's keys and values of this stage's layers, in the form its decoder forward takes."""

    def __init__(
        self,
        driver,
        length = 0,
    ):
        self.fast = driver.fast_decoder
        self.layers = len(driver.parts.layers)
        self.owned = range(driver.stage.start, driver.stage.end)
        self.length = length
        self.value = None
        if not self.fast:
            from transformers.cache_utils import DynamicCache
            try:
                self.value = DynamicCache(config = driver.parts.decoder.config)
            except TypeError:
                self.value = DynamicCache()

    def argument(self):
        return self.value

    def stand_in(self, seq):
        """(keys, values) of a layer another stage owns: no elements, only the length the forward reads."""
        empty = torch.empty(0, 0, self.length + seq, 0)
        return empty, empty

    def advance(self, index, seq, device):
        """transformers' cache reads its length off the first layers: a layer another stage owns counts too."""
        try:
            stand_in = torch.zeros((1, 1, seq, 1), dtype = torch.uint8, device = device)
            self.value.update(stand_in, stand_in, index)
        except (NotImplementedError, AttributeError, ValueError):
            pass  # a linear attention layer keeps no keys

    def after(self, out, kv):
        if self.fast:
            length = next(iter(kv.values()))[0].shape[2]
            self.length = length
            empty = torch.empty(0, 0, length, 0)
            self.value = tuple(
                kv[i] if i in self.owned else (empty, empty) for i in range(self.layers)
            )
            kv.clear()
        return self

    def advance_fast(self, owned):
        """After one token by the decode step: `owned` is the keys and values of this stage's layers."""
        self.length += 1
        empty = torch.empty(0, 0, self.length, 0)
        held = iter(owned)
        self.value = tuple(
            next(held) if i in self.owned else (empty, empty) for i in range(self.layers)
        )


def _causal_forward(forward, driver):
    """Unsloth's CausalLM forward for generate: its own cached step runs the layers directly, so the cache is passed
    to the pipelined decoder beside it and every step takes the full decoder path."""
    pipeline_cache = _pipeline_cache_class()

    def _forward(
        self,
        input_ids = None,
        attention_mask = None,
        position_ids = None,
        past_key_values = None,
        use_cache = None,
        logits_to_keep = 0,
        **kwargs,
    ):
        decoder = self.model
        pipelined = decoder.forward
        cache = kwargs.pop("cache", None)  # transformers 5.24's name for past_key_values
        past_key_values = past_key_values if past_key_values is not None else cache

        def with_cache(*args, **inner):
            inner.pop("cache", None)
            inner["past_key_values"] = (
                past_key_values if isinstance(past_key_values, pipeline_cache) else None
            )
            inner["use_cache"] = True
            return pipelined(*args, **inner)

        decoder.__dict__["forward"] = with_cache
        try:
            kwargs.pop("num_logits_to_keep", None)
            return forward(
                input_ids = input_ids,
                attention_mask = attention_mask,
                position_ids = position_ids,
                use_cache = use_cache,
                logits_to_keep = logits_to_keep or 1,
                **kwargs,
            )
        finally:
            decoder.__dict__["forward"] = pipelined

    return _forward


# -------------------------------------------------------------------------------------------- trainer


def _driver_training_step(
    self,
    model,
    inputs,
    num_items_in_batch = None,
    *args,
    **kwargs,
):
    stage = self.__dict__["_unsloth_pipeline_parallel"]
    driver = stage.__dict__[_DRIVER]
    from .pp_env import _note_trained

    _note_trained(stage)
    if not driver.is_driver:  # the driver's own training step sets its modes
        model.train()
        if callable(getattr(self.optimizer, "train", None)):
            self.optimizer.train()
    step = type(self).training_step
    loss = driver.run(lambda: step(self, model, inputs, num_items_in_batch, *args, **kwargs))
    driver.stats["steps"] += 1
    scaler = driver._scaler(self)
    stage._step_scaler = scaler
    if scaler is not None:
        stage._bind_scaler(scaler)
    return loss


def _driver_prediction_step(self, model, inputs, prediction_loss_only, *args, **kwargs):
    stage = self.__dict__["_unsloth_pipeline_parallel"]
    driver = stage.__dict__[_DRIVER]
    step = type(self).prediction_step
    return driver.run(lambda: step(self, model, inputs, prediction_loss_only, *args, **kwargs))


def install(trainer, stage):
    """After Trainer.__init__ on every rank: this trainer's steps run through a PipelineDriver."""
    from .pp_native import _model_chain

    driver = PipelineDriver(stage, trainer)
    stage.__dict__[_DRIVER] = stage.parts.decoder.__dict__[_DRIVER] = driver
    for level in _model_chain(stage.model):
        level.__dict__[_DRIVER] = driver
        prior = level.__dict__.get("generate")
        if prior is None:
            continue

        def generate(
            *args,
            _prior = prior,
            **kwargs,
        ):
            return driver.generate(*args, **kwargs) if driver.active else _prior(*args, **kwargs)

        level.__dict__["generate"] = generate
    for name, method in (
        ("training_step", _driver_training_step),
        ("prediction_step", _driver_prediction_step),
    ):
        trainer.__dict__[name] = types.MethodType(method, trainer)
    # Trainer code that runs the model outside a step (DPO's reference log-probabilities of a whole dataset).
    # Older TRL loops over the batches in get_train_dataloader and calls one of the per batch names; inside a step
    # they run as they are.
    for name in (
        "_precompute_ref_logps",
        "compute_ref_log_probs",
        "compute_reference_log_probs",
    ):
        method = getattr(trainer, name, None)
        if callable(method):
            trainer.__dict__[name] = lambda *a, _m = method, **k: driver.run(lambda: _m(*a, **k))
    return driver
