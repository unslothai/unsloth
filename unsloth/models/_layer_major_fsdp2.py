# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major gradient accumulation windows for sharded FSDP2 units: each unit is gathered once per window forward and
backward and reduce-scattered once per step. Ranks issue the same collectives in order (a rank that stops early drains
the others' gathers). With UNSLOTH_FSDP2_GA_SYNC=skip gradients are bitwise those of standard accumulation; with "each"
they differ only by floating-point summation order."""

import contextlib

import torch

__all__ = [
    "FSDP2LayerMajorProvider",
    "fsdp2_layer_major_blocker",
    "fsdp2_decoder_units",
    "fsdp2_input_units",
    "fsdp2_replicated_grad_hook",
    "FSDP2_STATS",
]

FSDP2_STATS = {"windows": 0, "unit_reduces": 0, "drains": 0, "drained_gathers": 0, "rollbacks": 0}


def _fsdp_module_class():
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except Exception:
            return None
    return FSDPModule


def _training_state_cls():
    # The current module path first, then the older _composable one.
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
        return TrainingState
    except Exception:
        pass
    try:
        from torch.distributed._composable.fsdp._fsdp_common import TrainingState
        return TrainingState
    except Exception:
        return None


def _state_class():
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
        return FSDPState
    except Exception:
        pass
    try:
        from torch.distributed._composable.fsdp._fsdp_state import FSDPState
        return FSDPState
    except Exception:
        return None


def _groups(state):
    """The FSDP param groups of a state: a list on newer torch, a single group (or None) on older."""
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is not None:
        return [g for g in groups if g is not None]
    one = getattr(state, "_fsdp_param_group", None)
    return [one] if one is not None else []


def fsdp2_replicated_grad_hook(param):
    """Whether `param`'s only grad hooks are fsdp2_save's replicated-trainable hooks (synced once in finish)."""
    hooks = getattr(param, "_backward_hooks", None) or {}
    return (
        bool(hooks)
        and getattr(param, "_unsloth_grad_all_reduce", False)
        and all(
            getattr(h, "__qualname__", "").endswith(
                "reduce_unsharded_trainable_grads.<locals>._queue"
            )
            for h in hooks.values()
        )
    )


def _replicated_state(root):
    for module in root.modules():
        params = module.__dict__.get("_unsloth_replicated_grad_params")
        state = module.__dict__.get("_unsloth_replicated_grad_state")
        if params and state is not None:
            return params, state
    return None, None


def fsdp2_decoder_units(root):
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None:
        return None
    best = None
    for module in root.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 1:
            if all(isinstance(child, FSDPModule) for child in module):
                if best is None or len(module) > len(best):
                    best = module
    return best


INPUT_UNIT_MARK = "_unsloth_fsdp2_input_embedding_unit"
ROW_SHARDED_MARK = "_unsloth_fsdp2_row_sharded_embedding"


def fsdp2_input_units(root):
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None:
        return []
    return [
        m
        for m in root.modules()
        if m is not root
        and isinstance(m, FSDPModule)
        and m.__dict__.get(INPUT_UNIT_MARK, False)
        and not m.__dict__.get(ROW_SHARDED_MARK, False)
    ]


def fsdp2_layer_major_blocker(root, layers):
    FSDPModule = _fsdp_module_class()
    TrainingState = _training_state_cls()
    if FSDPModule is None or TrainingState is None or _state_class() is None:
        return "this torch has no FSDP2 (fully_shard)"
    if not isinstance(root, FSDPModule):
        return "the model is not an FSDP2 root"
    for name in (
        "set_reshard_after_backward",
        "set_requires_gradient_sync",
        "set_is_last_backward",
        "unshard",
    ):
        if not hasattr(root, name):
            return f"this torch's FSDPModule has no {name}"
    if layers is None or not len(layers):
        return "no decoder layer list of FSDP2 units"
    try:
        root_state = root._get_fsdp_state()
        states = [layer._get_fsdp_state() for layer in layers]
    except Exception:
        return "FSDP2 state is not readable on this torch"
    if getattr(root_state, "_is_root", None) is not True:
        return "the FSDP2 root has not run a forward yet"
    if not callable(getattr(root_state, "_root_post_backward_final_callback", None)):
        return "this torch's FSDP2 has no root post-backward callback"
    units = {id(layer) for layer in layers} | {id(root)}
    extras = fsdp2_input_units(root)
    for module in root.modules():
        if isinstance(module, FSDPModule) and id(module) not in units:
            if any(module is e for e in extras) or module.__dict__.get(ROW_SHARDED_MARK, False):
                continue
            return "FSDP2 units other than the root, the input embedding and the decoder layers"
    try:
        extra_states = [e._get_fsdp_state() for e in extras]
    except Exception:
        return "FSDP2 state is not readable on this torch"
    try:
        world = torch.distributed.get_world_size()
    except Exception:
        return "torch.distributed is not initialised"
    for layer, state in zip([*layers, *extras], [*states, *extra_states]):
        modules = tuple(getattr(state, "_modules", ()) or ())
        if len(modules) != 1 or modules[0] is not layer:
            return "a decoder unit groups several modules (fully_shard([a, b]))"
        groups = _groups(state)
        if not groups:
            return "a decoder layer with no sharded parameters"
        for group in groups:
            if getattr(group, "_training_state", None) != TrainingState.IDLE:
                return "a decoder unit is inside a forward or backward"
            if not group.is_sharded or getattr(group, "_all_gather_result", None) is not None:
                return "a decoder unit is gathered between steps"
            if getattr(group, "_use_post_forward_mesh", False):
                return "a decoder unit reshards to a smaller mesh after forward (reshard_after_forward = int)"
            if getattr(group, "_is_hsdp", False):
                return "hybrid sharding (HSDP)"
            if not getattr(group, "unshard_in_backward", True) and layer not in extras:
                return "a decoder unit with unshard_in_backward = False"
            try:
                if group._all_gather_process_group.size() != world:
                    return "FSDP2 over a subgroup (other parallel dimensions)"
            except Exception:
                return "FSDP2 process group is not readable"
    for group in _groups(root_state):
        if getattr(group, "_training_state", None) != TrainingState.IDLE:
            return "the FSDP2 root is inside a forward or backward"
        if getattr(group, "_is_hsdp", False):
            return "hybrid sharding (HSDP)"
    return None


def _no_reshard():
    return None


def _half_gather_stats():
    try:
        from . import fsdp2_half_gather
    except Exception:
        return None
    return getattr(fsdp2_half_gather, "_STATS", None)


def _is_half_gather_check(hook):
    return (
        getattr(hook, "__module__", None) == "unsloth.models.fsdp2_half_gather"
        and getattr(hook, "__qualname__", None) == "_check_precision"
    )


class FSDP2LayerMajorProvider:
    vote_before_backward = True
    strict_backward = True

    def __init__(self, root, layers):
        self.root = root
        self.units = list(layers)
        self.root_state = root._get_fsdp_state()
        self.unit_states = [unit._get_fsdp_state() for unit in self.units]
        self.inputs = fsdp2_input_units(root)
        self.input_states = [m._get_fsdp_state() for m in self.inputs]
        self.states = [self.root_state] + self.unit_states + self.input_states
        self._state_ids = {id(s) for s in self.states}
        self.saved = None
        self.manual = False
        self.issued = set()
        self.resharded = set()
        self.reduced = 0
        self.root_was_sharded = all(g.is_sharded for g in _groups(self.root_state))

    def owns_hook(self, hook):
        """Whether a hook is FSDP2's own (bound to our states) or fsdp2_perf's skip-forward-prefetch pre-hook."""
        if id(getattr(hook, "__self__", None)) in self._state_ids:
            return True
        if _is_half_gather_check(hook):
            return True
        return (
            getattr(hook, "__module__", None) == "unsloth.models.fsdp2_perf"
            and getattr(hook, "__qualname__", None)
            == "_skip_forward_prefetch_in_backward.<locals>._pre_forward"
        )

    def begin(self):
        ctx = self.root_state._state_ctx
        self.saved = {
            "last_backward": ctx.is_last_backward,
            "states": [
                (
                    list(state._states_to_forward_prefetch),
                    list(state._states_to_backward_prefetch),
                    getattr(state, "_auto_reshard_after_forward", None),
                    [
                        (
                            g.post_forward_mesh_info,
                            g.reshard_after_backward,
                            g.reduce_grads,
                            g.all_reduce_grads,
                        )
                        for g in _groups(state)
                    ],
                )
                for state in self.states
            ],
        }
        self.issued, self.resharded, self.reduced = set(), set(), 0
        self.window_reduced = []  # groups backward_end already reduced this step
        self.root_was_sharded = all(g.is_sharded for g in _groups(self.root_state))
        stats = _half_gather_stats()
        self.saved["half"] = (
            None if stats is None else stats.get("precision_fallbacks", 0),
            [
                (fp, fp._unsloth_half_candidate)
                for state in self.states
                for g in _groups(state)
                for fp in getattr(g, "fsdp_params", ())
                if hasattr(fp, "_unsloth_half_candidate")
            ],
        )
        # replicated trainables' grads deferred by earlier backwards (none at a step's start)
        _, rstate = _replicated_state(self.root)
        pending = (rstate or {}).get("pending")
        self.saved["replicated_pending"] = (
            None if pending is None else {k: v.clone() for k, v in pending.items()}
        )
        for state in self.states:
            for g in _groups(state):
                g.post_forward_mesh_info = (
                    None  # no post-forward reshard: the provider reshards units itself
                )
                g.reshard_after_backward = False
                g.reduce_grads = False
                g.all_reduce_grads = False
        # not the last backward: FSDP2 would otherwise drop pending gathers / wait on reductions at each layer's end
        ctx.is_last_backward = False
        # torch 2.15+: manual finalization keeps the per-backward callback from finalizing (finish / rollback do)
        self.manual = hasattr(self.root, "set_manual_backward_finalization") and hasattr(
            self.root, "finalize_backward"
        )
        if self.manual:
            self.saved["manual"] = ctx.manual_backward_finalization
            self.root.set_manual_backward_finalization(True)
        # unit l prefetches the units its layout names (fsdp2_perf's depth), else unit l + 1
        L = len(self.unit_states)
        self.forward_ahead, self.backward_behind = [], []
        for i, (unit, state) in enumerate(zip(self.units, self.unit_states)):
            ahead = [
                self._state_of(m) for m in getattr(unit, "_unsloth_forward_prefetch", None) or ()
            ]
            ahead = [a for a in ahead if a is not None] or list(state._states_to_forward_prefetch)
            self.forward_ahead.append(ahead or ([self.unit_states[i + 1]] if i + 1 < L else []))
            behind = list(state._states_to_backward_prefetch)
            self.backward_behind.append(behind or ([self.unit_states[i - 1]] if i > 0 else []))
        chain = [self.root_state, *self.input_states, self.unit_states[0]]
        for state, nxt in zip(chain, chain[1:]):
            state._states_to_forward_prefetch = [nxt]
        for state in self.input_states:
            state._states_to_backward_prefetch = [state]
        for i, state in enumerate(self.unit_states):
            state._states_to_forward_prefetch = list(self.forward_ahead[i])
            state._states_to_backward_prefetch = [state]
        self.root_state._states_to_backward_prefetch = [self.root_state]
        self._pin_root(True)

    def forward_end(self, l):
        self._mark_issued(l + 1)
        before = self.saved["half"][0]
        if before is not None and _half_gather_stats().get("precision_fallbacks", 0) != before:
            # later micro-batches would otherwise gather in float32: abort to the standard step
            from unsloth_zoo.block_swap_layer_major import LayerMajorAbort
            raise LayerMajorAbort(
                "a decoder Linear ran outside float16 autocast with a float16 all-gathered weight"
            )
        if l == 0:
            first = len(self.units) + 1
            for i, module in enumerate(self.inputs, start = first):
                self._mark_issued(i)
                module.reshard()
                self.resharded.add(i)
        if l + 1 < len(self.units):
            self.units[l].reshard()
            self.resharded.add(l + 1)
        # the last unit stays gathered: the backward starts with it

    def backward_start(self):
        for state in self.states:
            state._states_to_forward_prefetch = []  # the recompute's forward must not prefetch units that are done
        for i, state in enumerate(self.unit_states):
            # unit 0 names itself: an empty list falls back to FSDP2's default prefetch
            state._states_to_backward_prefetch = list(self.backward_behind[i]) or [state]
        for state in self.input_states:
            state._states_to_backward_prefetch = [state]

    def backward_end(self, l):
        unit = self.units[l]
        groups = _groups(self.unit_states[l])
        for g in groups:
            g.reduce_grads = True
            g.all_reduce_grads = True
        try:
            # last group first, as FSDP2's callback does
            for g in reversed(groups):
                g.post_backward()
        finally:
            for g in groups:
                g.reduce_grads = False
                g.all_reduce_grads = False
        self.window_reduced.extend(groups)
        unit.reshard()
        self.reduced += 1
        FSDP2_STATS["unit_reduces"] += 1

    def input_backward_end(self, m):
        """Fold root and input-unit input-side grads (no FSDP2 hook sees them) into reduce-dtype accumulators."""
        for g in [g for state in (self.root_state, *self.input_states) for g in _groups(state)]:
            for fsdp_param in getattr(g, "fsdp_params", ()):
                accumulate = getattr(fsdp_param, "accumulate_unsharded_grad_if_needed", None)
                upcast = getattr(fsdp_param, "to_accumulated_grad_if_needed", None)
                # torch 2.15+: autograd accumulates in grad_dtype itself
                if (
                    getattr(fsdp_param, "_unsharded_param", None) is None
                    or accumulate is None
                    or upcast is None
                ):
                    continue
                accumulate()
                upcast()

    def finish(self):
        saved = self.saved
        self._pin_root(False)
        self._restore_flags(saved, reduce = True)
        # A unit the window reduced has nothing left to reduce; with reduce_grads on, the end-of-backward
        # post_backward would zero-fill its (now empty) grads and reduce-scatter them a second time.
        for g in self.window_reduced:
            g.reduce_grads = False
            g.all_reduce_grads = False
        self.root_state._state_ctx.is_last_backward = True
        try:
            if self.manual:
                # groups no window backward reduced (the root) reduce now, then torch's end of backward
                for state in reversed(self.states):
                    for g in reversed(_groups(state)):
                        if g._training_state != _training_state_cls().POST_BACKWARD:
                            g.post_backward()
                self.root.finalize_backward()
            else:
                self.root_state._root_post_backward_final_callback()
            self._sync_replicated()
        finally:
            self._restore_flags(saved)
            self.root_state._state_ctx.is_last_backward = saved["last_backward"]
            if self.manual:
                self.root.set_manual_backward_finalization(saved["manual"])
            self.saved = None
        FSDP2_STATS["windows"] += 1

    def rollback(self):
        saved = self.saved
        if saved is None:
            return
        for i, state in enumerate(self.states):
            groups = _groups(state)
            if (
                (i == 0 and not self.root_was_sharded)
                or i in self.resharded
                or any(
                    g.is_unsharded or getattr(g, "_all_gather_result", None) is not None
                    for g in groups
                )
            ):
                self.issued.add(i)
        FSDP2_STATS["rollbacks"] += 1
        self._pin_root(False)
        try:
            self._restore_flags(saved, reduce = False)
            for state in self.states:
                for g in _groups(state):
                    g.reshard_after_backward = True
            self.root_state._state_ctx.is_last_backward = True
            if self.manual:
                self.root.finalize_backward()
            else:
                self.root_state._root_post_backward_final_callback()
        finally:
            for state in self.states:
                for g in _groups(state):
                    for fsdp_param in getattr(g, "fsdp_params", ()):
                        # unsharded grads of the loss parts / an abandoned backward belong to no step
                        try:
                            fsdp_param.unsharded_accumulated_grad = None
                        except (
                            AttributeError
                        ):  # torch 2.15+: a read-only view of the parameter's grad
                            pass
                        unsharded = getattr(fsdp_param, "_unsharded_param", None)
                        if unsharded is not None:
                            unsharded.grad = None
                    try:
                        g.reshard()
                    except Exception:
                        pass
            self._restore_flags(saved)
            self.root_state._state_ctx.is_last_backward = saved["last_backward"]
            self.root_state._state_ctx.iter_forward_root = None
            if self.manual:
                try:
                    self.root.set_manual_backward_finalization(saved["manual"])
                except RuntimeError:
                    pass
            fallbacks, candidates = saved.get("half", (None, ()))
            for fp, candidate in candidates:
                fp._unsloth_half_candidate = candidate
            if fallbacks is not None:
                _half_gather_stats()["precision_fallbacks"] = fallbacks
            _, rstate = _replicated_state(self.root)
            if rstate is not None:
                rstate["queued"] = False
                rstate.pop("pending", None)
                if saved.get("replicated_pending") is not None:
                    rstate["pending"] = saved["replicated_pending"]
            self.saved = None

    def drain(self):
        """Issue the forward gathers this rank's window did not: root (if it starts sharded), then units in order."""
        FSDP2_STATS["drains"] += 1
        first = len(self.units) + 1
        order = (
            [(0, self.root)]
            + [(i, m) for i, m in enumerate(self.inputs, start = first)]
            + [(i + 1, unit) for i, unit in enumerate(self.units)]
        )
        for i, module in order:
            if i in self.issued or (i == 0 and not self.root_was_sharded):
                continue
            with self._gather_precision(module):
                module.unshard()
            module.reshard()
            FSDP2_STATS["drained_gathers"] += 1
        self.issued = set()

    def _sync_replicated(self):
        """All-reduce the replicated trainables' grads once per step, as the last standard backward does."""
        params, rstate = _replicated_state(self.root)
        if not params:
            return
        from . import fsdp2_save

        rstate["queued"] = False
        fsdp2_save._sync_replicated_grads(
            params,
            fsdp2_save._dist(),
            fsdp2_save.model_mesh(self.root),
            rstate.setdefault("buffers", {}),
            rstate.pop("pending", None),
        )

    def _gather_precision(self, module):
        """Drain under float16 autocast if the unit's last forward gather was float16, to match the windowed ranks."""
        params = [
            fp for g in _groups(self._state_of(module)) for fp in getattr(g, "fsdp_params", ())
        ]
        half = [fp for fp in params if getattr(fp, "_unsloth_half_candidate", False)]
        if half and any(getattr(fp, "_unsloth_half_fwd", False) for fp in half):
            return torch.autocast(half[0].device.type, dtype = torch.float16)
        return contextlib.nullcontext()

    def _state_of(self, module):
        try:
            return module._get_fsdp_state()
        except Exception:
            return None

    def _pin_root(self, on):
        """Make the root's groups ignore reshard() while pinned, so the window keeps the root gathered."""
        for g in _groups(self.root_state):
            if on:
                g.reshard = _no_reshard
            else:
                g.__dict__.pop("reshard", None)

    def _mark_issued(self, i):
        if i < len(self.states):
            self.issued.add(i)

    def _restore_flags(
        self,
        saved,
        reduce = None,
    ):
        for state, (fwd, bwd, auto, groups) in zip(self.states, saved["states"]):
            state._states_to_forward_prefetch = list(fwd)
            state._states_to_backward_prefetch = list(bwd)
            if auto is not None:
                state._auto_reshard_after_forward = auto
            for g, (mesh, rab, red, allred) in zip(_groups(state), groups):
                g.post_forward_mesh_info = mesh
                g.reshard_after_backward = rab
                g.reduce_grads = red if reduce is None else reduce
                g.all_reduce_grads = allred if reduce is None else reduce
