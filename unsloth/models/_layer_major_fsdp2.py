# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major gradient accumulation windows for sharded FSDP2 (ZeRO-3) units.

Sharded FSDP2 gathers every decoder unit in each micro-batch's forward and again for its backward (gradient
checkpointing recompute), so a step with gradient_accumulation_steps = N issues 2 x N x L all-gathers. unsloth_zoo's
layer-major window runs the N micro-batches of the step through one decoder layer at a time; with this provider each
unit is gathered once for the window's forward and once for its backward (2 x L per step), and its gradients are
reduce-scattered once, right after the last micro-batch's backward of that unit.

The provider only changes FSDP2's residency and reduction flags for the window (public FSDPModule setters), and drives
the same internals FSDP2's own end-of-backward callback drives:

* begin: every unit keeps its parameters after forward and backward, nothing reduces, the root's backward is not the
  last one (pending prefetches survive FSDP's per-backward callback), and unit l prefetches unit l + 1 in forward.
  The root stays gathered for the whole window: the micro-batches after the first end their forward after the first
  one's loss part ended its backward, where FSDP2's post-forward would reshard the root unconditionally (its group is
  no longer in the forward state), so the root's reshard waits for finish / rollback;
* forward_end(l): unit l is resharded once the last micro-batch passed it (the last unit stays, as FSDP2 keeps it);
* backward_start: unit l prefetches unit l - 1 (unit 0 nothing), no forward prefetch in the recompute;
* backward_end(l): unit l reduce-scatters its accumulated gradients (FSDP2's post-backward with reduction on) and is
  resharded;
* finish: the flags of the step's last micro-batch (every unit reduces), then FSDP2's root post-backward callback, as
  the standard last micro-batch ends: the root (embeddings, final norm, head) reduce-scatters once, every pending
  reduction is waited on, the iteration state is cleared;
* rollback: nothing reduces, the same callback settles every pending collective, the unsharded gradients the loss
  parts left are dropped, every unit is resharded and every flag put back.

Collective order: the gathers of a window are root, unit 0, ..., unit L - 1 in forward, and units L - 1, ..., 0 with
one reduce-scatter each in backward, on every rank. unsloth_zoo votes before the loss parts (forward), before the
decoder backward and after it (commit); a rank that stops before the forward vote first issues the gathers the other
ranks still issue (drain). An error inside the decoder backward is raised (strict_backward), as a standard step's
would be.

Gradients: with UNSLOTH_FSDP2_GA_SYNC = skip (the sharded LoRA default) standard accumulation also adds the
micro-batches' unsharded gradients in order and reduce-scatters once, so gradients are bitwise those of standard
accumulation. With "each" (the sharded full fine-tune default) standard accumulation reduce-scatters every
micro-batch and adds the shards: the window adds the unsharded micro-batch gradients first and reduces once, the same
sum in another floating-point order.
"""

import torch

__all__ = [
    "FSDP2LayerMajorProvider",
    "fsdp2_layer_major_blocker",
    "fsdp2_decoder_units",
    "fsdp2_replicated_grad_hook",
    "FSDP2_STATS",
]

# Reduce-scatters and gathers the provider issued itself (finish / drain / backward_end), and windows finished.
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
    for name in (
        "torch.distributed.fsdp._fully_shard._fsdp_common",
        "torch.distributed._composable.fsdp._fsdp_common",
    ):
        try:
            module = __import__(name, fromlist = ["TrainingState"])
            return module.TrainingState
        except Exception:
            continue
    return None


def _state_class():
    for name in (
        "torch.distributed.fsdp._fully_shard._fsdp_state",
        "torch.distributed._composable.fsdp._fsdp_state",
    ):
        try:
            module = __import__(name, fromlist = ["FSDPState"])
            return module.FSDPState
        except Exception:
            continue
    return None


def _groups(state):
    """The FSDP param groups of a state: a list on newer torch, a single group (or None) on older."""
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is not None:
        return [g for g in groups if g is not None]
    one = getattr(state, "_fsdp_param_group", None)
    return [one] if one is not None else []


def fsdp2_replicated_grad_hook(param):
    """Whether a trainable parameter's only gradient hooks are fsdp2_save.reduce_unsharded_trainable_grads' (the
    replicated trainables FSDP2 does not manage, float32 norms: all-reduced in one callback per backward unless every
    FSDP2 group defers its reduction, which every window backward does; the provider syncs them once in finish)."""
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
    """(params, state) of fsdp2_save.reduce_unsharded_trainable_grads on this model, or (None, None)."""
    for module in root.modules():
        params = module.__dict__.get("_unsloth_replicated_grad_params")
        state = module.__dict__.get("_unsloth_replicated_grad_state")
        if params and state is not None:
            return params, state
    return None, None


def fsdp2_decoder_units(root):
    """The decoder ModuleList whose every child is its own FSDP2 unit, or None."""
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


def fsdp2_layer_major_blocker(root, layers):
    """Why a layer-major window cannot drive these FSDP2 units, or None."""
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
    for module in root.modules():
        if isinstance(module, FSDPModule) and id(module) not in units:
            # An extra unit (a split embedding table) is gathered in each micro-batch's forward, between the
            # decoder units: the window would issue its gathers in another order on a rank that drains.
            return "FSDP2 units other than the root and the decoder layers"
    try:
        world = torch.distributed.get_world_size()
    except Exception:
        return "torch.distributed is not initialised"
    for layer, state in zip(layers, states):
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
            if type(getattr(group, "offload_policy", None)).__name__ == "CPUOffloadPolicy":
                return "FSDP2 CPU offload"
            if not getattr(group, "unshard_in_backward", True):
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
        if type(getattr(group, "offload_policy", None)).__name__ == "CPUOffloadPolicy":
            return "FSDP2 CPU offload"
    return None


def _no_reshard():
    return None


class FSDP2LayerMajorProvider:
    """unsloth_zoo LayerMajorProvider for an FSDP2 root and its decoder units (see the module docstring)."""

    vote_before_backward = True
    strict_backward = True

    def __init__(self, root, layers):
        self.root = root
        self.units = list(layers)
        self.root_state = root._get_fsdp_state()
        self.unit_states = [unit._get_fsdp_state() for unit in self.units]
        self.states = [self.root_state] + self.unit_states
        self._state_ids = {id(s) for s in self.states}
        self.saved = None
        self.manual = False
        self.issued = set()  # state indices (0 = root) gathered in this window, for drain
        self.resharded = set()
        self.reduced = 0
        self.root_was_sharded = all(g.is_sharded for g in _groups(self.root_state))

    # ---- unsloth_zoo hooks ----
    def owns_hook(self, hook):
        """FSDP2's own forward (pre-)hooks on a unit (bound methods of its FSDPState), and fsdp2_perf's pre-hook that
        clears a unit's forward prefetch inside autograd's backward (the window's recompute runs outside it, with
        the forward prefetch this provider cleared)."""
        if id(getattr(hook, "__self__", None)) in self._state_ids:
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
        self.root_was_sharded = all(g.is_sharded for g in _groups(self.root_state))
        # Replicated trainables' float16 gradients stashed by earlier deferred backwards (none at a step's start).
        _, rstate = _replicated_state(self.root)
        pending = (rstate or {}).get("pending")
        self.saved["replicated_pending"] = (
            None if pending is None else {k: v.clone() for k, v in pending.items()}
        )
        for state in self.states:
            for g in _groups(state):
                g.post_forward_mesh_info = (
                    None  # keep the gathered weights after each micro-batch's forward
                )
                g.reshard_after_backward = False  # and after each backward: the provider reshards
                g.reduce_grads = False  # one reduce-scatter per unit, issued by backward_end
                g.all_reduce_grads = False
        # Each per-layer backward of the window ends with FSDP2's root callback: not the last one, so prefetched
        # gathers are not dropped and pending reductions are not waited on there.
        ctx.is_last_backward = False
        # torch 2.15+: its per-backward callback runs only under an armed finalization mode, and the public manual
        # mode keeps it from finalizing (finish / rollback finalize instead).
        self.manual = hasattr(self.root, "set_manual_backward_finalization") and hasattr(
            self.root, "finalize_backward"
        )
        if self.manual:
            self.saved["manual"] = ctx.manual_backward_finalization
            self.root.set_manual_backward_finalization(True)
        # Forward: the root prefetches unit 0, unit l the units its layout prefetches (fsdp2_perf's explicit
        # depth), else unit l + 1: each gathered while earlier ones run every micro-batch's forward. Backward: the
        # layout's own units behind, else unit l - 1 (set by backward_start).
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
        self.root_state._states_to_forward_prefetch = [self.unit_states[0]]
        for i, state in enumerate(self.unit_states):
            state._states_to_forward_prefetch = list(self.forward_ahead[i])
            state._states_to_backward_prefetch = [
                state
            ]  # no FSDP default prefetch during the forward phase
        self.root_state._states_to_backward_prefetch = [self.root_state]
        self._pin_root(True)

    def forward_end(self, l):
        self._mark_issued(l + 1)
        if l + 1 < len(self.units):
            self.units[l].reshard()
            self.resharded.add(l + 1)
        # The last unit stays gathered: the backward starts with it (FSDP2 keeps it the same way).

    def backward_start(self):
        for state in self.states:
            state._states_to_forward_prefetch = []  # the recompute's forward must not gather the next (done) unit
        for i, state in enumerate(self.unit_states):
            # Unit 0 names itself (already gathered there): an empty list would fall back to FSDP2's default
            # prefetch, which follows the post-forward order of the whole window.
            state._states_to_backward_prefetch = list(self.backward_behind[i]) or [state]

    def backward_end(self, l):
        unit = self.units[l]
        groups = _groups(self.unit_states[l])
        for g in groups:
            g.reduce_grads = True
            g.all_reduce_grads = True
        try:
            # FSDP2's own reduce-scatter of the unit's accumulated gradients, last group first as its callback does
            # (the last group recycles the reduce-scatter buffers).
            for g in reversed(groups):
                g.post_backward()
        finally:
            for g in groups:
                g.reduce_grads = False
                g.all_reduce_grads = False
        unit.reshard()
        self.reduced += 1
        FSDP2_STATS["unit_reduces"] += 1

    def input_backward_end(self, m):
        """Micro-batch m's backward into the input side (embedding gradients, outside any FSDP2 hook): fold the
        root's fresh gradients into its reduce-dtype accumulator, as FSDP2's post-backward does at the end of each
        standard micro-batch's backward (float32 accumulation of bfloat16 / float16 gradients)."""
        for g in _groups(self.root_state):
            for fsdp_param in getattr(g, "fsdp_params", ()):
                accumulate = getattr(fsdp_param, "accumulate_unsharded_grad_if_needed", None)
                upcast = getattr(fsdp_param, "to_accumulated_grad_if_needed", None)
                # torch 2.15+: autograd accumulates in the parameter's grad_dtype itself (nothing to fold).
                if (
                    getattr(fsdp_param, "_unsharded_param", None) is None
                    or accumulate is None
                    or upcast is None
                ):
                    continue
                accumulate()
                upcast()

    def finish(self):
        """Standard accumulation's last micro-batch: every group reduces, then FSDP2's end of backward."""
        saved = self.saved
        self._pin_root(False)
        self._restore_flags(saved, reduce = True)
        self.root_state._state_ctx.is_last_backward = True
        try:
            if self.manual:
                # The groups no window backward reduced (the root): their post-backward with reduction on, then
                # torch's public end of backward (pending reductions waited on, iteration state cleared).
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
            # Settles every pending gather / reduction and resets FSDP2's iteration state; nothing reduces.
            self.root_state._state_ctx.is_last_backward = True
            if self.manual:
                self.root.finalize_backward()
            else:
                self.root_state._root_post_backward_final_callback()
        finally:
            for state in self.states:
                for g in _groups(state):
                    for fsdp_param in getattr(g, "fsdp_params", ()):
                        # The loss parts' (and an abandoned backward's) unsharded gradients belong to no step.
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
        order = [(0, self.root)] + [(i + 1, unit) for i, unit in enumerate(self.units)]
        for i, module in order:
            if i in self.issued or (i == 0 and not self.root_was_sharded):
                continue
            module.unshard()
            module.reshard()
            FSDP2_STATS["drained_gathers"] += 1
        self.issued = set()

    # ---- helpers ----
    def _sync_replicated(self):
        """The replicated trainables' all-reduce, once, as the step's last standard backward runs it (its callback
        deferred in every window backward, all FSDP2 groups having their reduction off there)."""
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

    def _state_of(self, module):
        try:
            return module._get_fsdp_state()
        except Exception:
            return None

    def _pin_root(self, on):
        """The root's groups ignore reshard() while pinned (an instance attribute over the class method)."""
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
