# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""When full finetuning does not fit, step the optimizer inside backward (one process or native FSDP2)."""

import contextlib
import json
import os
import sys
import weakref
from collections.abc import Mapping

import torch

__all__ = [
    "auto_fit_mode",
    "InBackwardOptimizer",
    "install_auto_fit_optimizer",
    "plan_auto_fit",
    "fix_adalomo_state",
    "updates_in_backward",
]

_ENV = "UNSLOTH_AUTO_FIT_OPTIMIZER"
_OFF = ("0", "false", "no", "off")
_FORCED = ("in_backward", "lomo", "adalomo")
_MARK = "_unsloth_updates_in_backward"
_INSTALLED = "_unsloth_auto_fit_installed"
_TIER = "_unsloth_auto_fit_tier"
_TIER_FILE = "unsloth_auto_fit.json"  # in each checkpoint: the optimizer tier it was trained with
_CLIP_ENV = "UNSLOTH_AUTO_FIT_CLIP"
_CLIP_MODES = ("estimate", "exact", "lagged", "per_tensor")


def auto_fit_mode():
    value = os.environ.get(_ENV, "").strip().lower()
    if value in _OFF:
        return "off"
    if value in _FORCED:
        return value
    return "auto"


def clip_mode():
    value = os.environ.get(_CLIP_ENV, "").strip().lower()
    if value in _CLIP_MODES:
        return value
    if os.environ.get("UNSLOTH_AUTO_FIT_EXACT_CLIP", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return "exact"
    return "estimate"


def _optim_name(args):
    """An OptimizerNames enum prints as `OptimizerNames.ADAMW_BNB`, so read its value."""
    optim = getattr(args, "optim", "") or ""
    return str(getattr(optim, "value", optim))


def updates_in_backward(trainer):
    """True when weights change inside every backward, so micro-batches cannot be split or regrouped."""
    if getattr(trainer, _MARK, False):
        return True
    optim = _optim_name(getattr(trainer, "args", None)).lower()
    return "lomo" in optim or "layerwise" in optim


def _unwrap(optimizer):
    seen = set()
    while optimizer is not None and id(optimizer) not in seen:
        seen.add(id(optimizer))
        inner = getattr(optimizer, "optimizer", None)
        if not isinstance(inner, torch.optim.Optimizer):
            return optimizer
        optimizer = inner
    return optimizer


def _bnb_kind(optimizer):
    try:
        from bitsandbytes.optim.optimizer import Optimizer8bit
    except Exception:
        return False
    return isinstance(optimizer, Optimizer8bit) and all(
        callable(getattr(optimizer, name, None))
        for name in ("check_overrides", "to_gpu", "init_state", "prefetch_state", "update_step")
    )


# Each keeps state per parameter with no cross-parameter reduction, so stepping one alone is the same update.
_TORCH_PER_PARAM = (
    "Adam",
    "AdamW",
    "SGD",
    "Adagrad",
    "Adamax",
    "NAdam",
    "RAdam",
    "RMSprop",
    "Adafactor",
)


_TORCHAO_PER_PARAM = ("Adam8bit", "AdamW8bit", "Adam4bit", "AdamW4bit", "AdamFp8", "AdamWFp8")


def _step_kind(optimizer):
    if _bnb_kind(optimizer):
        return "bitsandbytes"
    cls = type(optimizer)
    if cls.__module__.startswith("torch.optim") and cls.__name__ in _TORCH_PER_PARAM:
        return "torch"
    if cls.__module__.startswith("transformers.") and cls.__name__ == "Adafactor":
        return "torch"
    if cls.__module__.startswith("torchao.optim") and cls.__name__ in _TORCHAO_PER_PARAM:
        return "torch"
    if getattr(cls, "_unsloth_per_weight_step", False) is True:
        return "torch"
    return None


def _graph_task():
    graph_task = getattr(torch._C, "_current_graph_task_id", None)
    return graph_task() if graph_task is not None else -1


def _in_backward_pass():
    return _graph_task() != -1


def _compiling():
    # Constant True while dynamo traces: a hook inlined into a compiled region adds no graph break.
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if is_compiling is None:
        is_compiling = getattr(getattr(torch, "_dynamo", None), "is_compiling", None)
    return bool(is_compiling()) if is_compiling is not None else False


def _in_block_trial():
    """A compiled block's first-call trial forward makes no gradient, so it is not a second use of its weights."""
    module = sys.modules.get("unsloth.models._block_compile")
    flag = getattr(module, "_IN_TRIAL", None) if module is not None else None
    return bool(flag[0]) if isinstance(flag, list) and flag else False


def _norms(grads):
    """L2 norms in float32 (float64 for all if any gradient is float64), in one multi-tensor launch if possible."""
    dtype = torch.float64 if any(g.dtype == torch.float64 for g in grads) else torch.float32
    foreach_norm = getattr(torch, "_foreach_norm", None)
    if foreach_norm is not None:
        try:
            return list(foreach_norm(grads, 2.0, dtype = dtype))
        except (TypeError, RuntimeError):
            pass
    return [torch.linalg.vector_norm(g, 2.0, dtype = dtype) for g in grads]


def _queue_callback(callback):
    """Run `callback` when the current backward graph task ends (a reentrant checkpoint's inner backward is its own)."""
    engine = getattr(getattr(torch.autograd, "Variable", None), "_execution_engine", None)
    queue = getattr(engine, "queue_callback", None)
    if queue is None:
        return False
    try:
        queue(callback)
        return True
    except RuntimeError:
        return False


@contextlib.contextmanager
def _no_global_step_hooks():
    """Global optimizer step hooks mean once per training step: the outer step fires them, not each weight."""
    import torch.optim.optimizer as module

    names = ("_global_optimizer_pre_hooks", "_global_optimizer_post_hooks")
    saved = {name: getattr(module, name, None) for name in names}
    try:
        for name, value in saved.items():
            if value is not None:
                setattr(module, name, type(value)())
        yield
    finally:
        for name, value in saved.items():
            if value is not None:
                setattr(module, name, value)


def _sync(p):
    try:
        from bitsandbytes.utils import sync_gpu
        sync_gpu(p)
    except Exception:
        if p.is_cuda:
            torch.cuda.synchronize(p.device)


def _local(t):
    """Norms and clipping read local shards: a DTensor norm launches its own collective per tensor."""
    local = getattr(t, "_local_tensor", None)
    return local if isinstance(local, torch.Tensor) else t


def _is_dtensor(t):
    return isinstance(getattr(t, "_local_tensor", None), torch.Tensor)


def _fsdp_calls_grad_hooks():
    """torch 2.5+ FSDP2 runs post-accumulate-grad hooks on sharded parameters after the reduce-scatter."""
    try:
        major, minor = (int(x) for x in torch.__version__.split(".")[:2])
        return (major, minor) >= (2, 5)
    except Exception:
        return False


def _fsdp_layout(model):
    """Sharded params per FSDP2 group, in the order their hooks run, and the shard process group."""
    groups, pgs = [], []
    seen = set()
    for module in model.modules() if model is not None else ():
        get_state = getattr(module, "_get_fsdp_state", None)
        if not callable(get_state):
            continue
        try:
            state = get_state()
        except Exception:
            continue
        param_groups = getattr(state, "_fsdp_param_groups", None)
        if param_groups is None:
            single = getattr(state, "_fsdp_param_group", None)
            param_groups = [single] if single is not None else []
        for group in param_groups:
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            mesh_info = getattr(group, "mesh_info", None)
            if getattr(mesh_info, "replicate_mesh_dim", None) is not None:
                raise RuntimeError("HSDP (FSDP2 with a replicate dimension)")
            if getattr(group, "_all_reduce_hook", None) is not None:
                raise RuntimeError("an FSDP2 all-reduce hook")
            if any(getattr(fp, "offload_to_cpu", False) for fp in group.fsdp_params):
                raise RuntimeError("FSDP2 CPU offload (the gradients are reduced to the host)")
            groups.append([fp.sharded_param for fp in group.fsdp_params])
            pg = getattr(mesh_info, "shard_process_group", None)
            if pg is not None:
                pgs.append(pg)
    pg = pgs[0] if pgs else None
    if any(q is not pg for q in pgs):
        raise RuntimeError("FSDP2 groups on different process groups")
    return groups, pg


_ACTIVE = weakref.WeakValueDictionary()  # id(param) -> the InBackwardOptimizer that owns its hook


class InBackwardOptimizer(torch.optim.Optimizer):
    """Steps `optimizer` from post-accumulate-grad hooks, sharing its param_groups and state, then frees the gradients."""

    def __init__(
        self,
        optimizer,
        max_grad_norm = 0.0,
        model = None,
        batch_bytes = None,
        clip = None,
        sync_gate = None,
    ):
        kind = _step_kind(optimizer)
        if kind is None:
            raise TypeError(f"{type(optimizer).__name__} cannot be stepped one weight at a time.")
        self.optimizer = optimizer
        self._kind = kind
        self.max_grad_norm = float(max_grad_norm or 0.0)
        self.clip = clip if clip in _CLIP_MODES else clip_mode()
        # Measure the first step's norm with a gradient-only pass (the trainer path runs it).
        self.calibrate = True
        # "first" / "all": under FSDP2 accumulation, keep the first / every step's gradients until optimizer.step().
        self.defer = None
        self._measuring = False
        self._known_sq = None  # this step's exact squared norm, from a measuring pass
        self._prev_sq = {}  # id(param) -> its squared norm in the previous step
        self._prev_total = None  # the previous step's total squared norm
        self._cur_sq = {}
        self._prev_seen = {}  # device -> sum of _prev_sq over the tensors seen this step
        self.measured_steps = 0
        self._sync_gate = sync_gate
        self._model_ref = weakref.ref(model) if model is not None else None
        self._fsdp = False
        self._pg = None
        self._fsdp_last = set()  # id(sharded param) whose hook ends its FSDP2 group's batch
        self._replicated = (
            set()
        )  # id(param) native FSDP2 keeps whole and averages at the end of backward
        self._world = 1
        self._hooked = frozenset()
        self._armed = False
        self._done = set()
        self._norm_sq = {}
        self._handles = []
        self._where = None
        self._where_key = None
        self.hook_steps = 0
        self.late_steps = 0
        self.deferred_steps = 0
        self._calls = {}
        self._skipped = {}
        self._owners = {}
        self._shared = set()
        self._pending = []
        self._pending_ids = set()
        self._pending_bytes = 0
        self._queued = set()
        self._dropped_ids = set()
        groups = list(optimizer.param_groups)
        state = optimizer.state
        # Optimizer.__init__ re-adds the same group dicts through the forwarding properties below.
        super().__init__(groups, optimizer.defaults)
        optimizer.state = state
        if batch_bytes is None:
            # The planner budgets the largest weight's gradient alive next to the one being stepped.
            batch_bytes = max(
                (p.numel() * p.element_size() for g in groups for p in g["params"]), default = 0
            )
        self.batch_bytes = int(batch_bytes)
        self._attach(model)

    def _trainable_ids(self):
        return frozenset(id(p) for g in self.param_groups for p in g["params"] if p.requires_grad)

    def _attach(self, model):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._where = None
        self._fsdp, self._pg, self._fsdp_last, self._replicated, self._world = (
            False,
            None,
            set(),
            set(),
            1,
        )
        trainable = [p for g in self.param_groups for p in g["params"] if p.requires_grad]
        if any(_is_dtensor(p) for p in trainable):
            self._setup_fsdp(model, trainable)
        self._register_hooks()
        if model is not None:
            self._watch_reuse(model)
        self._hooked = self._trainable_ids()

    def _refresh(self):
        """accelerate's FSDP2 prepare replaces the parameters in param_groups after the optimizer is built."""
        if self._trainable_ids() != self._hooked:
            model = self._model_ref() if self._model_ref is not None else None
            self._attach(model)

    def _setup_fsdp(self, model, trainable):
        if model is None:
            raise ValueError(
                "Unsloth: pass the fully_shard model to step the optimizer inside backward under FSDP2."
            )
        if not _fsdp_calls_grad_hooks():
            raise RuntimeError(
                f"Unsloth: torch {torch.__version__}'s FSDP2 does not run post-accumulate-grad hooks on sharded "
                "parameters (torch 2.5 added them), so the optimizer cannot step inside backward."
            )
        try:
            groups, pg = _fsdp_layout(model)
        except RuntimeError as e:
            raise RuntimeError(
                f"Unsloth: stepping the optimizer inside backward does not support {e}."
            ) from None
        mine = {id(p) for p in trainable}
        managed = set()
        for params in groups:
            ids = [id(p) for p in params if id(p) in mine]
            managed.update(ids)
            if ids:
                self._fsdp_last.add(ids[-1])
        unmanaged = [p for p in trainable if id(p) not in managed]
        # native FSDP2 keeps some float32 weights as Replicate DTensors, averaged over ranks after backward
        stray = [
            p
            for p in unmanaged
            if _is_dtensor(p) and not getattr(p, "_unsloth_fsdp2_float32_replicate", False)
        ]
        if unmanaged and (stray or not _is_native_fsdp2(model)):
            raise RuntimeError(
                "Unsloth: stepping the optimizer inside backward under FSDP2 needs every trainable parameter in a "
                "fully_shard group (an unsharded one is averaged over ranks only after backward)."
            )
        # Native FSDP2 keeps these weights whole and averages their gradients after backward: step at optimizer.step().
        self._replicated = {id(p) for p in unmanaged}
        self._pg = pg
        self._fsdp = True
        try:
            import torch.distributed as dist
            self._world = dist.get_world_size(pg) if dist.is_initialized() else 1
        except Exception:
            self._world = 1

    def _all_reduce(self, t):
        """Every rank must call this for the same batches; it sums on the device without a host sync."""
        if not self._fsdp or self._pg is None:
            return t
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return t
        dist.all_reduce(t, op = dist.ReduceOp.SUM, group = self._pg)
        return t

    # Forwarded so wrapper and wrapped optimizer cannot disagree: load_state_dict replaces both.
    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value):
        self.optimizer.param_groups = value

    @property
    def state(self):
        return self.optimizer.state

    @state.setter
    def state(self, value):
        self.optimizer.state = value

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self._where = None
        if isinstance(self.optimizer, torch.optim.SGD) and isinstance(state_dict, dict):
            # For another optimizer's checkpoint, SGD drops its moments and takes only learning rate and weight decay.
            keep = {"momentum_buffer"}
            state = {
                k: {n: v for n, v in s.items() if n in keep}
                for k, s in (state_dict.get("state") or {}).items()
            }
            saved = state_dict.get("param_groups") or []
            groups = []
            for current, group in zip(self.optimizer.param_groups, saved):
                merged = {k: v for k, v in current.items() if k != "params"}
                merged.update(
                    {k: group[k] for k in ("lr", "weight_decay", "initial_lr") if k in group}
                )
                merged["params"] = group["params"]
                groups.append(merged)
            if len(groups) == len(saved):
                state_dict = dict(state_dict, param_groups = groups)
            state_dict = dict(state_dict, state = {k: s for k, s in state.items() if s})
        elif isinstance(state_dict, dict) and state_dict.get("param_groups"):
            # A checkpoint of the SGD tier lacks this optimizer's group options (betas, eps): keep ours for those.
            saved = state_dict["param_groups"]
            if len(saved) == len(self.optimizer.param_groups):
                state_dict = dict(
                    state_dict,
                    param_groups = [
                        {**{k: v for k, v in current.items() if k != "params"}, **group}
                        for current, group in zip(self.optimizer.param_groups, saved)
                    ],
                )
        return self.optimizer.load_state_dict(state_dict)

    def _reset(self):
        self._done = set()
        self._norm_sq = {}
        self._cur_sq = {}
        self._prev_seen = {}
        self._calls = {}
        self._skipped = {}
        self._pending = []
        self._pending_ids = set()
        self._pending_bytes = 0
        self._queued = set()
        self._dropped_ids = set()

    def _abort(self):
        """After an exception, stepped weights stay stepped; bookkeeping is dropped so the next backward starts clean."""
        self._known_sq = None
        self._reset()

    def zero_grad(self, set_to_none = True):
        self._reset()
        return self.optimizer.zero_grad(set_to_none = set_to_none)

    def _register_hooks(self):
        ref = weakref.ref(self)

        def hook(p):
            opt = ref()
            if opt is not None and opt._armed and _ACTIVE.get(id(p)) is opt:
                try:
                    opt._ready(p)
                except BaseException:
                    opt._abort()
                    raise

        for group in self.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                previous = _ACTIVE.get(id(p))
                if previous is not None and previous is not self:
                    previous.close()
                _ACTIVE[id(p)] = self
                self._handles.append(p.register_post_accumulate_grad_hook(hook))

    def _watch_reuse(self, model):
        """Count module calls in the forward: under reentrant checkpointing a reused weight gets one gradient per call."""
        mine = {id(p) for group in self.param_groups for p in group["params"]}
        self._names = {id(p): n for n, p in model.named_parameters() if id(p) in mine}
        paths = {}
        for name, module in model.named_modules(remove_duplicate = False):
            for p in module.parameters(recurse = False):
                if id(p) in mine:
                    paths.setdefault(id(p), set()).add(name)
        self._shared = {k for k, v in paths.items() if len(v) > 1}
        ref = weakref.ref(self)

        def count(module, args):
            if _compiling():
                return
            opt = ref()
            if opt is None or not opt._armed or _in_block_trial():
                return
            if _in_backward_pass():
                if opt._skipped and module is opt._root() and torch.is_grad_enabled():
                    # The backward repeats whole model calls with gradients (GradCache, a checkpoint around the
                    # model): the calls without gradients were uses.
                    for key, n in opt._skipped.items():
                        opt._calls[key] = opt._calls.get(key, 0) + n
                    opt._skipped = {}
                return
            if module is opt._root():
                opt._no_grad = not torch.is_grad_enabled()
            if torch.is_inference_mode_enabled():
                return
            calls = opt._skipped if opt._no_grad else opt._calls
            calls[id(module)] = calls.get(id(module), 0) + 1

        def leave(module, args, output):
            if _compiling():
                return
            opt = ref()
            if opt is not None:
                opt._no_grad = False

        owners, within = {}, {}

        def walk(module, ancestors):
            here = ancestors + (id(module),)
            holds = False
            for p in module.parameters(recurse = False):
                if id(p) in mine:
                    owners.setdefault(id(p), []).append(id(module))
                    within.setdefault(id(p), set()).update(here)
                    holds = True
            for child in module.children():
                holds = walk(child, here) or holds
            if holds:
                self._handles.append(module.register_forward_pre_hook(count))
            return holds

        walk(model, ())
        # GRPO answers and scores without gradients inside the training step: not a second use of the weights.
        # Asked once per model call, since reentrant checkpointing also runs its blocks without gradients.
        self._root, self._no_grad = weakref.ref(model), False
        self._handles.append(model.register_forward_hook(leave, always_call = True))
        self._owners = {k: (tuple(v), tuple(within[k])) for k, v in owners.items()}

    def _reused(self, p):
        if id(p) in self._shared:
            return True
        entry = self._owners.get(id(p))
        if not entry:
            return False
        direct, containing = entry
        calls = self._calls
        if sum(calls.get(m, 0) for m in direct) > 1:
            return True
        return any(calls.get(m, 0) > 1 for m in containing)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        for key in [k for k, v in list(_ACTIVE.items()) if v is self]:
            _ACTIVE.pop(key, None)
        self._armed = False

    @contextlib.contextmanager
    def armed(self):
        previous = self._armed
        if not previous:
            self._refresh()
            # One armed region is one micro-batch: gradient accumulation must not count as module reuse.
            self._calls = {}
            self._skipped = {}
        self._armed = True
        try:
            yield self
        except BaseException:
            self._abort()
            raise
        finally:
            self._armed = previous

    @contextlib.contextmanager
    def measuring(self):
        """Hooks only record norms and free gradients; the exact norm is kept for the stepping pass that follows."""
        previous = self._armed
        if not previous:
            self._refresh()
            self._calls = {}
            self._skipped = {}
        self._armed, self._measuring = True, True
        ok = False
        try:
            yield self
            ok = True
        finally:
            try:
                if ok:
                    self._flush_pending()
                    left = [
                        p
                        for g in self.optimizer.param_groups
                        for p in g["params"]
                        if p.grad is not None
                    ]
                    if left:
                        self._account(left)
                    self._free_grads(left)
                    self._known_sq = self._total_sq()
                    self.measured_steps += 1
            finally:
                self._measuring = False
                self._armed = previous
                self._reset()
                if not ok:
                    self._known_sq = None

    def wants_measure(self):
        if self.max_grad_norm <= 0 or self.clip == "per_tensor" or self.defer is not None:
            return False
        return self.clip == "exact" or (self.calibrate and self._prev_total is None)

    def _locate(self, p):
        groups = self.optimizer.param_groups
        key = (id(groups), tuple(id(g) for g in groups), sum(len(g["params"]) for g in groups))
        if self._where is None or self._where_key != key:
            self._where = {
                id(q): (gi, pi) for gi, g in enumerate(groups) for pi, q in enumerate(g["params"])
            }
            self._where_key = key
        return self._where.get(id(p))

    def _second_gradient(self, p):
        name = getattr(self, "_names", {}).get(id(p), "a weight")
        return RuntimeError(
            "Unsloth: the optimizer steps inside backward (each gradient is used and freed as soon as it "
            f"is ready), but {name} received a second gradient before optimizer.step(): this training "
            "step runs more than one backward (gradient accumulation, a split micro-batch, or a weight "
            "reused across checkpointed blocks). Set UNSLOTH_AUTO_FIT_OPTIMIZER=0 to keep every gradient "
            "until the step."
        )

    def _ready(self, p):
        grad = p.grad
        if grad is None or self._locate(p) is None:
            return
        if self._sync_gate is not None and not self._sync_gate():
            return  # a micro-batch that does not step: the gradient accumulates until the synchronized one
        if id(p) in self._replicated:
            return  # averaged over ranks after its backward: stepped by flush()
        if self.defer == "all" or (self.defer == "first" and self._prev_total is None):
            return  # stepped by flush() with the exact norm
        if self._reused(p):
            return  # more gradients may still arrive: stepped by flush()
        if id(p) in self._done and not self._measuring:
            raise self._second_gradient(p)
        if id(p) in self._pending_ids:
            return  # accumulated again before its batch was stepped: stepped once, with the sum
        local = _local(grad)
        nbytes = local.numel() * local.element_size()
        if self._fsdp:
            # Never split by size: shard sizes differ across ranks, and every rank must all-reduce the same batches.
            self._pending.append(p)
            self._pending_ids.add(id(p))
            self._pending_bytes += nbytes
            if id(p) in self._fsdp_last:
                self._flush_pending()
            return
        if self._pending and self._pending_bytes + nbytes > self.batch_bytes:
            self._flush_pending()  # a batch never exceeds batch_bytes (one larger weight steps alone)
        self._pending.append(p)
        self._pending_ids.add(id(p))
        self._pending_bytes += nbytes
        if self._pending_bytes >= self.batch_bytes or not self._queue_flush():
            self._flush_pending()

    def _queue_flush(self):
        task = _graph_task()
        if task == -1:
            return False
        if task in self._queued:
            return True
        ref = weakref.ref(self)

        def flush_at_end_of_task():
            opt = ref()
            if opt is not None:
                opt._queued.discard(task)
                try:
                    opt._flush_pending()
                except BaseException:
                    opt._abort()
                    raise

        if not _queue_callback(flush_at_end_of_task):
            return False
        self._queued.add(task)
        return True

    def _flush_pending(self):
        pending = self._pending
        if not pending:
            return
        self._pending = []
        self._pending_ids = set()
        self._pending_bytes = 0
        self._step_params(pending)

    def _step_params(self, params):
        params = [p for p in params if p.grad is not None and self._locate(p) is not None]
        if not params:
            return
        if self._measuring:
            self._account(params)
            self._dropped_ids.clear()
            self._free_grads(params)
            return
        for p in params:
            if id(p) in self._done:
                raise self._second_gradient(p)
        info = self._account(params)
        if self._dropped_ids:
            params = [p for p in params if id(p) not in self._dropped_ids]
            self._dropped_ids.clear()
            if not params:
                return
        self._clip(info)
        self._step_only(params)

    def _account(self, params):
        """Under FSDP2 one all-reduce per batch sums the shards' squares. Returns {device: (local grads, norms, squares)}."""
        by_device = {}
        for p in params:
            by_device.setdefault(_local(p.grad).device, []).append(p)
        info = {}
        estimate = (
            self.max_grad_norm > 0
            and self.clip in ("estimate", "exact")
            and self._prev_total is not None
        )
        for device, group in by_device.items():
            # Local shards (FSDP2): a DTensor norm or multiply would launch hidden collectives per tensor.
            grads = [_local(p.grad.detach()) for p in group]
            norms = torch.stack(_norms(grads))
            sq = norms * norms
            key = str(norms.device)
            if self._replicated and any(id(p) in self._replicated for p in group):
                # A replicated weight's gradient is the same on every rank: each counts 1 / world of it in the sums.
                share = [1.0 / self._world if id(p) in self._replicated else 1.0 for p in group]
                sq = sq * torch.tensor(share, dtype = sq.dtype, device = sq.device)
            parts = sq.unbind(0)
            for p, q in zip(group, parts):
                self._cur_sq[id(p)] = (
                    q  # this rank's share: the next step's P is reduced the same way
                )
            # A tensor new this step counts as unchanged.
            prev_vec = (
                torch.stack(
                    [self._prev_sq.get(id(p), q).to(sq.device) for p, q in zip(group, parts)]
                )
                if estimate
                else None
            )
            previous = prev_vec.sum() if prev_vec is not None else None
            if self._fsdp:
                # This batch steps before _finish_unused_vote (end of backward), so vote here.
                fsdp2 = sys.modules.get("unsloth.models.fsdp2_native")
                take = getattr(fsdp2, "_take_unused_pending", None)
                flags, local_unused = take(group) if callable(take) else (None, False)
                if flags is not None:
                    n = len(group)
                    flag_t = torch.tensor(flags, dtype = sq.dtype, device = sq.device)
                    if prev_vec is not None:
                        both = torch.cat([sq, prev_vec, flag_t])
                    else:
                        both = torch.cat([sq, sq.new_zeros(1), flag_t])
                    both = self._all_reduce(both)
                    fsdp2.FSDP2_UNUSED_VOTES[0] += 1
                    sq = both[:n]
                    if prev_vec is not None:
                        prev_reduced = both[n : 2 * n]
                        used_flags = both[2 * n :]
                    else:
                        prev_reduced = None
                        used_flags = both[n + 1 :]
                    dropped = (
                        {i for i, v in enumerate(used_flags.tolist()) if v == 0.0}
                        if local_unused
                        else set()
                    )
                    if dropped:
                        for i in dropped:
                            group[i].grad = None
                            self._cur_sq.pop(id(group[i]), None)
                            self._dropped_ids.add(id(group[i]))
                        fsdp2.FSDP2_UNUSED_SKIPPED[0] += len(dropped)
                        keep = [i for i in range(n) if i not in dropped]
                        if not keep:
                            continue
                        grads = [grads[i] for i in keep]
                        sq = sq[keep]
                        previous = prev_reduced[keep].sum() if prev_reduced is not None else None
                    else:
                        previous = prev_reduced.sum() if prev_reduced is not None else None
                    norms = sq.sqrt()
                else:
                    both = torch.cat(
                        [sq, previous.reshape(1) if previous is not None else sq.new_zeros(1)]
                    )
                    both = self._all_reduce(both)
                    sq, previous = both[:-1], (both[-1] if previous is not None else None)
                    norms = sq.sqrt()
            square = sq.sum()
            self._norm_sq[key] = square if key not in self._norm_sq else self._norm_sq[key] + square
            if previous is not None:
                self._prev_seen[key] = (
                    previous if key not in self._prev_seen else self._prev_seen[key] + previous
                )
            info[key] = (grads, norms, sq)
        return info

    def _total_sq(self):
        squares = list(self._norm_sq.values())
        if not squares:
            return None
        device = squares[0].device
        return torch.stack([v.to(device) for v in squares]).sum()

    def _clip(
        self,
        info,
        final = False,
    ):
        """clip_grad_norm_'s coefficient max / (norm + 1e-6), at most 1; `final`: the global norm is exact."""
        max_norm = self.max_grad_norm
        if max_norm <= 0:
            return
        for key, (grads, norms, sq) in info.items():
            if self.clip == "per_tensor" and self._known_sq is None:
                coef = list(torch.clamp(max_norm / (norms + 1e-6), max = 1.0).unbind(0))
                torch._foreach_mul_(grads, coef)
                continue
            seen = self._total_sq().to(norms.device)  # this step so far, this batch included
            if self._known_sq is not None:
                total = self._known_sq.to(norms.device)
            elif final or self._prev_total is None:
                total = seen
            elif self.clip == "lagged":
                # A non-finite previous norm (float32 squares overflowed) is no reference.
                prev_total = self._prev_total.to(norms.device)
                total = torch.where(
                    torch.isfinite(prev_total), torch.maximum(seen, prev_total), seen
                )
            else:
                # "exact" without a measuring pass estimates the same way as "estimate".
                prev_seen = sum(
                    (v.to(norms.device) for v in self._prev_seen.values()), torch.zeros_like(seen)
                )
                ratio = self._prev_total.to(norms.device) / prev_seen.clamp_min(1e-30)
                # A non-finite ratio (inf / inf) falls back to seen.
                usable = (prev_seen > 0) & torch.isfinite(ratio)
                total = torch.where(usable, torch.maximum(seen, seen * ratio), seen)
            coef = torch.clamp(max_norm / (total.sqrt() + 1e-6), max = 1.0)
            per_tensor = False
            try:
                torch._foreach_mul_(grads, coef)
            except (TypeError, RuntimeError):
                # Retried outside the handler: its traceback holds the frames' tensors.
                per_tensor = True
            if per_tensor:
                for g in grads:
                    g.mul_(coef.to(g.dtype))

    def _step_only(self, params):
        with _no_global_step_hooks():
            if self._kind == "bitsandbytes":
                for p in params:
                    gi, pi = self._locate(p)
                    self._step_bitsandbytes(gi, pi, p)
            else:
                self._step_torch(params)
        # Marked after stepping: a step that raises leaves no weight marked as stepped.
        self._done.update(id(p) for p in params)
        self._free_grads(params)

    def _free_grads(self, params):
        """record_stream keeps FSDP2's reduce-scatter stream from reusing the block before the update has read it."""
        stream = None
        for p in params:
            grad = p.grad
            if grad is None:
                continue
            local = _local(grad)
            if self._fsdp and local.is_cuda:
                if stream is None:
                    stream = torch.cuda.current_stream(local.device)
                local.record_stream(stream)
            p.grad = None

    def _step_torch(self, params):
        base = self.optimizer
        groups = base.param_groups
        by_group = {}
        for p in params:
            by_group.setdefault(self._locate(p)[0], []).append(p)
        try:
            for gi, batch in by_group.items():
                base.param_groups = [dict(groups[gi], params = batch)]
                base.step()
        finally:
            base.param_groups = groups

    def _step_bitsandbytes(self, gi, pi, p):
        # GlobalOptimManager overrides (32-bit embedding state) are keyed by the real (group, index).
        base = self.optimizer
        if not getattr(base, "initialized", False):
            base.check_overrides()
            base.to_gpu()
            base.initialized = True
        group = base.param_groups[gi]
        state = base.state[p]
        if len(state) == 0:
            base.init_state(group, p, gi, pi)
        base.prefetch_state(p)
        base.update_step(group, p, gi, pi)
        # A sync per weight would drain the queued backward kernels; only paged state (async prefetches) needs it.
        if (
            getattr(base, "is_paged", False)
            or os.environ.get("UNSLOTH_BNB_OPTIMIZER_SYNC", "0") == "1"
        ):
            _sync(p)

    def flush(self):
        """Step the weights left for the end, clipped with the exact norm. An exception aborts the step."""
        late, deferred = self.late_steps, self.deferred_steps
        try:
            self._flush()
        except BaseException:
            self.late_steps, self.deferred_steps = late, deferred
            self._abort()
            raise

    def _flush(self):
        left = [p for p in self._pending if p.grad is not None and self._locate(p) is not None]
        waiting = {id(p) for p in left}
        self._pending, self._pending_ids, self._pending_bytes = [], set(), 0
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None or id(p) in waiting:
                    continue
                if id(p) in self._done:
                    raise self._second_gradient(p)
                if self._reused(p) or id(p) in self._replicated:
                    self.deferred_steps += 1
                else:
                    self.late_steps += 1
                left.append(p)
        if not left:
            return
        info = self._account(left)
        if self._dropped_ids:
            left = [p for p in left if id(p) not in self._dropped_ids]
            self._dropped_ids.clear()
            if not left:
                return
        self._clip(info, final = True)
        # Batched: a multi-tensor step's temporaries span its whole batch, and the planner budgets one batch.
        batch, size = [], 0
        for p in left:
            local = _local(p.grad)
            nbytes = local.numel() * local.element_size()
            if batch and size + nbytes > self.batch_bytes:
                self._step_only(batch)
                batch, size = [], 0
            batch.append(p)
            size += nbytes
        self._step_only(batch)

    def total_norm(self):
        """L2 norm over every gradient this step saw (before clipping)."""
        squares = list(self._norm_sq.values())
        if not squares:
            return torch.tensor(0.0)
        device = squares[0].device
        return torch.stack([v.to(device) for v in squares]).sum().sqrt()

    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        try:
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            self.flush()
        except BaseException:
            self._abort()  # the previous step's norms stay the reference
            raise
        self.hook_steps += len(self._done)
        total = self._total_sq()
        if total is not None:
            self._prev_sq, self._prev_total = self._cur_sq, total.detach()
        self._known_sq = None
        self._reset()
        return loss


def _state_size():
    """Loaded by path when this module was loaded without its package, as tests do."""
    if __package__:
        from . import state_size
        return state_size
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_unsloth_auto_fit_state_size",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_size.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bitsandbytes_embedding_ids(model):
    ids = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            ids.add(id(module.weight))
    return ids


def _optimizer_label(optim_name, optimizer_cls):
    torchao = _state_size().torchao_layout_name(optimizer_cls)
    if torchao is not None:
        return torchao
    cls_name = getattr(optimizer_cls, "__name__", "") if optimizer_cls is not None else ""
    label = ((optim_name or "") + " " + cls_name).lower()
    if str(getattr(optimizer_cls, "__module__", "") or "").startswith("bitsandbytes"):
        label += " bnb"
    return label


def _state_bytes(
    optim_name,
    optimizer_cls,
    params,
    model,
    args = None,
    world = 1,
    options = None,
):
    """GPU bytes of the optimizer state for `params` (paged state can live in host RAM: counted as 0)."""
    label = _optimizer_label(optim_name, optimizer_cls)
    if "lomo" in label or "sgd" in label or "adafactor" in label:
        return 0
    state_size = _state_size()
    if state_size.bnb_layout(label) is not None:
        return state_size.total_state_bytes(
            label, params, model, args, world, options, paged_on_host = True
        )
    if "paged" in label:
        return sum(p.numel() * 8 for p in params if p.numel() < 1e5)
    total_state_bytes = state_size.total_state_bytes
    for known in (
        "muon",
        "adamw_4bit_unsloth",
        "adamw_torch_8bit",
        "adamw_torch_4bit",
        "adamw_torch_fp8",
    ):
        if known in label or (known == "muon" and "unslothmuon" in label):
            return total_state_bytes(known, params, model, args, world, options)
    if "adamw4bit" in label:  # AdamW4bit / AdamW4bitFromTrainer passed as optimizer_cls
        return total_state_bytes("adamw_4bit_unsloth", params, model, args, world, options)
    if "8bit" in label or "8_bit" in label:
        embedding = _bitsandbytes_embedding_ids(model) if model is not None else set()
        total = 0
        for p in params:
            n = p.numel()
            if id(p) in embedding or n < 4096:
                total += n * 8  # Trainer keeps embeddings' state in 32 bits; bnb min_8bit_size 4096
            else:
                total += n * 2 + (n // 256 + 1) * 8
        return total
    if "bnb" in label or "32bit" in label:
        return sum(p.numel() * 8 for p in params)
    # AdamWBF16 keeps float32 exp_avg / exp_avg_sq for bfloat16 weights.
    moment_dtype = getattr(optimizer_cls, "_unsloth_moment_dtype", None)
    if isinstance(moment_dtype, torch.dtype):
        return sum(p.numel() * moment_dtype.itemsize * 2 for p in params)
    if "adam" in label:
        # torch Adam / AdamW keep exp_avg and exp_avg_sq in the parameter's dtype.
        return sum(p.numel() * p.element_size() * 2 for p in params)
    return sum(p.numel() * 8 for p in params)


def _seq_and_batch(trainer, model):
    args = getattr(trainer, "args", None)
    seq = None
    for key in ("max_length", "max_seq_length"):
        value = getattr(args, key, None)
        if isinstance(value, int) and value > 0:
            seq = value
            break
    if seq is None:
        seq = getattr(model, "max_seq_length", None) or 2048
    batch = int(getattr(args, "per_device_train_batch_size", 1) or 1)
    return int(seq), batch


def _activation_bytes(model, seq, batch):
    """Must count as unsloth_zoo.block_swap.estimate_training_reserve_bytes does, without its margins."""
    config = getattr(model, "config", None)
    try:
        from unsloth_zoo.block_swap import (
            _ACTIVATION_BYTES_PER_TOKEN_HIDDEN as per_token,
            _text_config,
        )
        text = _text_config(config)
    except Exception:
        per_token = 48
        text = getattr(config, "text_config", None) or config
    hidden = int(
        getattr(text, "hidden_size", None)
        or getattr(text, "n_embd", None)
        or getattr(text, "d_model", None)
        or 0
    )
    vocab = int(getattr(text, "vocab_size", None) or 0)
    tokens = max(1, int(seq)) * max(1, int(batch))
    return tokens * hidden * int(per_token) + min(tokens, 2048) * vocab * 4


def _loop_layer_ids(model):
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    loop = getattr(text, "loop_config", None)
    if isinstance(loop, dict):
        passes, start, end = loop.get("num_passes", 1), loop.get("core_start"), loop.get("core_end")
    elif loop is not None:
        passes = getattr(loop, "num_passes", 1)
        start, end = getattr(loop, "core_start", None), getattr(loop, "core_end", None)
    else:
        passes = getattr(text, "loop_num_passes", 1)
        start = getattr(text, "loop_layer_index_start", None)
        end = getattr(text, "loop_layer_index_end", None)
    try:
        if int(passes or 1) <= 1 or start is None or end is None:
            return set()
        return set(range(int(start), int(end)))
    except (TypeError, ValueError):
        return set()


def _reused_bytes(model, params):
    """Counts only reuse the model's structure shows; reuse only the forward shows is deferred but not budgeted."""
    mine = {id(p): p for p in params}
    reused = {}
    seen = {}
    for name, module in model.named_modules(remove_duplicate = False):
        for p in module.parameters(recurse = False):
            if id(p) in mine:
                seen.setdefault(id(p), set()).add(name)
    for pid, names in seen.items():
        if len(names) > 1:
            reused[pid] = mine[pid]
    loops = _loop_layer_ids(model)
    if loops:
        import re
        for name, p in model.named_parameters():
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if m and int(m.group(1)) in loops and id(p) in mine:
                reused[id(p)] = p
    return sum(p.numel() * p.element_size() for p in reused.values())


def _trainable(model):
    seen, out = set(), []
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def plan_auto_fit(
    trainer,
    model,
    usable_bytes = None,
    optimizer_cls = None,
    cpu_owned = None,
):
    """Predicted bytes one training step needs beyond what is allocated now; per rank under FSDP2."""
    args = getattr(trainer, "args", None)
    params = _trainable(model)
    kind, _ = _distributed(trainer, model)
    world = _world_size() if kind == "fsdp2" else 1
    grads = sum(p.numel() * p.element_size() for p in params) // world
    largest = max((p.numel() for p in params), default = 0) // world
    largest_bytes = max((p.numel() * p.element_size() for p in params), default = 0) // world
    optim_name = _state_size().resolve_optim_name(args) if args is not None else ""
    custom = getattr(trainer, "optimizer_cls_and_kwargs", None)
    options, priced_args = None, args
    if optimizer_cls is None and custom is not None:
        optimizer_cls = custom[0]
        optim_name = ""
        # The Trainer builds it from these kwargs, not from args.optim_args.
        options, priced_args = dict(custom[1] or {}), None
    states = (
        _state_bytes(optim_name, optimizer_cls, params, model, priced_args, world, options) // world
    )
    label = _optimizer_label(optim_name, optimizer_cls)
    # Without the bfloat16 one-pass kernel, torch's foreach AdamW holds a moment-sized temporary over all tensors.
    bnb = _state_size().bnb_layout(label) is not None
    per_weight = (
        bnb
        or "8bit" in label
        or "bnb" in label
        or "paged" in label
        or "fused" in label
        or "4bit" in label
        or "fp8" in label  # torchao low-bit Adam steps weight by weight
        or "muon" in label
        # AdamWBF16: a one-pass update kernel per weight batch, never a moment-sized temporary.
        or isinstance(getattr(optimizer_cls, "_unsloth_moment_dtype", None), torch.dtype)
        or _sr_on(params)
    )
    step_temp = 0 if per_weight else states // 2
    if "muon" in label:
        step_temp = _state_size().muon_workspace_bytes(params, model, priced_args, options, world)
    # The batch being stepped plus the gradients that arrived meanwhile; LOMO also steps float32 copies.
    live = (
        largest_bytes * 2 + (0 if per_weight else largest_bytes) + (step_temp if per_weight else 0)
    )
    live_lomo = largest_bytes * 2 + largest * 8
    seq, batch = _seq_and_batch(trainer, model)
    activations = _activation_bytes(model, seq, batch)
    margin = activations // 16 + (256 << 20)  # split allocator blocks + a fixed safety margin
    # Reused weights keep their gradient until the step in both in-backward tiers.
    deferred = _reused_bytes(model, params) // world
    resident = 0
    if world > 1:
        resident, transient = _fsdp_gathered(trainer, model)
        activations += transient
        # Each FSDP2 group is one batch, never split by size: its local gradient shards are alive together.
        group = max(_fsdp_group_bytes(model), default = 0) // world
        group_numel = max(_fsdp_group_bytes(model, numel = True), default = 0) // world
        live = max(live, group * 2 + (0 if per_weight else group))
        live_lomo = max(live_lomo, group * 2 + group_numel * 8)
    # FSDP2 hooks step on the synchronized micro-batch only; under no_sync the held gradients are unsharded.
    held = held_standard = 0
    accumulation = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
    if world > 1 and accumulation > 1:
        if _fsdp_reduces_every_micro_batch(trainer, model):
            held = grads
        else:
            held = held_standard = grads * world
    standard = grads + states + held_standard + resident + max(activations, step_temp) + margin
    in_backward = states + deferred + held + resident + max(activations, live) + margin
    lomo = deferred + held + resident + max(activations, live_lomo) + margin
    # Unowned weights keep gradient and state on GPU; with clipping at GA 1 the first step holds owned gradients.
    owned = (
        list(cpu_owned)
        if cpu_owned is not None
        else (_cpu_step_owned(model, params) if world == 1 else [])
    )
    owned_bytes = sum(p.numel() * p.element_size() for p in owned)
    owned_ids = {id(p) for p in owned}
    unowned = [p for p in params if id(p) not in owned_ids]
    unowned_bytes = sum(p.numel() * p.element_size() for p in unowned)
    unowned_states = (
        _state_bytes(optim_name, optimizer_cls, unowned, model, priced_args, 1, options)
        if unowned
        else 0
    )
    largest_owned = max((p.numel() * p.element_size() for p in owned), default = 0)
    cpu_run = max(activations, largest_owned * 2)
    cpu_kept = cpu_run + owned_bytes if accumulation > 1 else cpu_run
    if accumulation == 1 and (getattr(args, "max_grad_norm", 0) or 0) > 0:
        cpu_run = cpu_kept = max(cpu_run, owned_bytes)
    cpu_step = (unowned_bytes + unowned_states + cpu_run + margin) if owned else None
    cpu_step_kept = (unowned_bytes + unowned_states + cpu_kept + margin) if owned else None
    if usable_bytes is None:
        usable_bytes = _usable_bytes(params) if world == 1 else _usable_bytes(params, world)
    return dict(
        usable = usable_bytes,
        standard = standard,
        in_backward = in_backward,
        lomo = lomo,
        cpu_step = cpu_step,  # with gradient accumulation offload (GA > 1)
        cpu_step_kept = cpu_step_kept,  # micro-batch gradients kept on the GPU
        grads = grads,
        states = states,
        deferred = deferred,
        held = held,
        resident = resident,
        params = sum(p.numel() for p in params),
        seq = seq,
        batch = batch,
    )


def _cpu_ga_offload_mode():
    try:
        from .cpu_offload_step import ga_offload_mode
    except Exception:
        return "off"
    return ga_offload_mode()


def _cpu_step_owned(model, params):
    """Must match cpu_offload_step's _select_owned rule; the group's Adam kind is checked later."""
    shared = set()
    keep = lambda owned: owned
    try:
        from .cpu_offload_step import MIN_NUMEL, _keep_fraction, _shared_params, cpu_step_fraction
        shared = _shared_params(model)
        keep = lambda owned: _keep_fraction(owned, cpu_step_fraction())
    except Exception:
        MIN_NUMEL = 4096
    owned = [
        (p, None)
        for p in params
        if p.dtype == torch.bfloat16
        and p.numel() >= MIN_NUMEL
        and p.is_contiguous()
        and type(p) in (torch.Tensor, torch.nn.Parameter)
        and id(p) not in shared
    ]
    return [p for p, _ in keep(owned)]


def _cpu_step_host_bytes(
    model,
    owned = None,
    ga_offload = False,
):
    """Host RAM the CPU step pins: bfloat16 master and gradient, moments, and the ring with ga_offload."""
    owned = owned if owned is not None else _cpu_step_owned(model, _trainable(model))
    numel = sum(p.numel() for p in owned)
    try:
        from .cpu_offload_step import _moment_dtype, _slot_dtype, _zoo_sr, moment_bytes
        dtype = _moment_dtype(_zoo_sr(), numel)
        # 4-bit falls back to 8-bit on a weight not a whole number of its blocks.
        moments = sum(p.numel() * moment_bytes(_slot_dtype(p.shape, dtype)) for p in owned)
    except Exception:
        moments = 4 * numel
    ring = 0
    if ga_offload and owned:
        try:
            from .cpu_offload_step import _ring_numel, ga_accumulator_dtype
            sliced = ga_accumulator_dtype(numel) == torch.bfloat16
            ring = 2 * _ring_numel([p.numel() for p in owned], sliced = sliced)
        except Exception:
            ring = 0
    return int(numel * 4 + moments + ring)


def _cpu_step_tier(
    trainer,
    model,
    blocker,
    owned = None,
):
    """owned: the weights the CPU step selected, to check the plan again once the optimizer exists."""
    try:
        from .cpu_offload_step import cpu_optimizer_step_enabled
    except Exception:
        return None
    from .cpu_offload_step import _GA_FLAG

    if hasattr(trainer, "__dict__"):
        trainer.__dict__.pop(_GA_FLAG, None)  # decided again for each new optimizer
    if not cpu_optimizer_step_enabled() or not _full_finetuning(model):
        return None
    if blocker is not None and not str(blocker).startswith("gradient_accumulation"):
        return None
    if blocker is not None and _blocker(trainer, model, False, accumulation_ok = True) is not None:
        return None
    if _distributed(trainer, model) != (None, None):
        return None
    plan = plan_auto_fit(trainer, model, cpu_owned = owned)
    if plan["usable"] is None or plan["standard"] <= plan["usable"] or plan["cpu_step"] is None:
        return None
    accumulation = int(
        getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1) or 1
    )
    mode = _cpu_ga_offload_mode() if accumulation > 1 else "off"
    if mode == "auto":
        offload = plan["cpu_step_kept"] > plan["usable"]
    else:
        offload = mode == "on"
    need = plan["cpu_step"] if offload else plan["cpu_step_kept"]
    if need > plan["usable"]:
        return None
    from .cpu_offload_step import _host_available

    available = _host_available()
    try:
        if (
            available is not None
            and _cpu_step_host_bytes(model, owned, ga_offload = offload) + (4 << 30) > available
        ):
            return None
    except Exception:
        pass
    trainer.__dict__[_GA_FLAG] = offload
    args = getattr(trainer, "args", None)
    optim = _optim_name(args) or "the optimizer"
    held = (
        " and adds every micro-batch's gradients on the host (gradient accumulation offload)"
        if offload
        else ""
    )
    return "cpu_step", (
        f"Unsloth: full finetuning of {plan['params'] / 1e9:.2f}B weights is predicted to run out of memory "
        f"({_gb(plan['standard'])} needed, {_gb(plan['usable'])} free), so UNSLOTH_CPU_OPTIMIZER_STEP=1 steps {optim} "
        f"on the CPU{held} (predicted {_gb(need)})."
    )


def _sr_on(params):
    if os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "1").strip().lower() in _OFF:
        return False
    return any(p.dtype == torch.bfloat16 for p in params)


def _fsdp_reduces_every_micro_batch(trainer, model):
    """True for Unsloth's native FSDP2 GA mode "each" or accelerate's sync_each_batch."""
    if _is_native_fsdp2(model):
        try:
            from ..models.fsdp2_native import _ga_mode
            return _ga_mode(model) == "each"
        except Exception:
            return True
    state = getattr(getattr(trainer, "accelerator", None), "gradient_state", None)
    kwargs = getattr(state, "plugin_kwargs", None) or {}
    return bool(kwargs.get("sync_each_batch", False))


def _fsdp_group_bytes(model, numel = False):
    """Full (unsharded) size of each FSDP2 group's trainable weights, in bytes or element counts."""
    size = (lambda p: p.numel()) if numel else (lambda p: p.numel() * p.element_size())
    if any(_is_dtensor(p) for p in model.parameters()):
        try:
            groups, _ = _fsdp_layout(model)
        except RuntimeError:
            return []
        return [sum(size(p) for p in g if p.requires_grad) for g in groups]
    names = _fsdp_blocks(model)
    inside, out = set(), []
    for name, module in model.named_modules():
        if name in names:
            params = [p for p in module.parameters() if p.requires_grad]
            inside.update(id(p) for p in params)
            out.append(sum(size(p) for p in params))
    out.append(sum(size(p) for p in model.parameters() if p.requires_grad and id(p) not in inside))
    return out


def _fsdp_gathered(trainer, model):
    """(resident, transient) gathered bytes per rank; FSDP2 never reshards the root group after the forward."""

    def full_bytes(params, dtype = None):
        return sum(
            p.numel() * (dtype.itemsize if dtype is not None else p.element_size()) for p in params
        )

    sharded = any(_is_dtensor(p) for p in model.parameters())
    if sharded:
        resident, blocks = 0, []
        root = id(model)
        for module in model.modules():
            get_state = getattr(module, "_get_fsdp_state", None)
            if not callable(get_state):
                continue
            try:
                state = get_state()
            except Exception:
                continue
            groups = getattr(state, "_fsdp_param_groups", None)
            if groups is None:
                single = getattr(state, "_fsdp_param_group", None)
                groups = [single] if single is not None else []
            for group in groups:
                if group is None:
                    continue
                dtype = getattr(getattr(group, "mp_policy", None), "param_dtype", None)
                size = full_bytes([fp.sharded_param for fp in group.fsdp_params], dtype)
                if id(module) == root or getattr(group, "post_forward_mesh_info", None) is None:
                    resident += size
                else:
                    blocks.append(size)
        return resident, 2 * max(blocks, default = 0)
    plugin = _fsdp_plugin(trainer)
    dtype = getattr(getattr(plugin, "mixed_precision_policy", None), "param_dtype", None)
    names = _fsdp_blocks(model)
    inside, block_sizes = set(), []
    for name, module in model.named_modules():
        if name in names:
            params = list(module.parameters())
            inside.update(id(p) for p in params)
            block_sizes.append(full_bytes(params, dtype))
    root_size = full_bytes([p for p in model.parameters() if id(p) not in inside], dtype)
    if getattr(plugin, "reshard_after_forward", True) is False:
        return root_size + sum(block_sizes), 0
    return root_size, 2 * max(block_sizes, default = 0)


def _fsdp_blocks(model):
    import re

    blocks = set()
    for name, _ in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)$", name)
        if m:
            blocks.add(name)
    if not blocks:  # no decoder stack by name: one unit per child that holds weights
        blocks = {
            name for name, child in model.named_children() if any(True for _ in child.parameters())
        }
    return blocks


def _usable_bytes(params, world = 1):
    device = next((_local(p).device for p in params if _local(p).device.type == "cuda"), None)
    if device is None and world > 1 and torch.cuda.is_available():
        device = torch.device(
            "cuda", torch.cuda.current_device()
        )  # accelerate moves and shards the model later
    if device is None:
        return None
    try:
        from ..models._utils import usable_cuda_bytes
        free = usable_cuda_bytes(device)
    except Exception:
        free, _ = torch.cuda.mem_get_info(device)
        free = int(free)
    if world > 1:
        # Weights not sharded yet: 1 / world of them stays on this GPU; those on the host are still to come.
        whole = sum(
            p.numel() * p.element_size() for p in params if not _is_dtensor(p) and p.is_cuda
        )
        host = sum(
            p.numel() * p.element_size() for p in params if not _is_dtensor(p) and not p.is_cuda
        )
        free += whole - whole // world - host // world
        free = _min_over_ranks(free, device)
    return free


def _min_over_ranks(value, device):
    """Every FSDP2 rank must pick the same tier; a failed all_reduce raises, or ranks could hang later."""
    try:
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
            return value
        backend = str(dist.get_backend()).lower()
    except Exception:
        return value
    on = device if "nccl" in backend else torch.device("cpu")
    t = torch.tensor([int(value)], dtype = torch.int64, device = on)
    try:
        dist.all_reduce(t, op = dist.ReduceOp.MIN)
    except Exception as exc:
        raise RuntimeError(
            "Unsloth: the ranks could not agree on the auto-fit memory budget (all_reduce failed), so they could "
            "pick different optimizer tiers."
        ) from exc
    return int(t.item())


def _single_process(trainer):
    args = getattr(trainer, "args", None)
    if int(getattr(args, "world_size", 1) or 1) > 1 or int(getattr(args, "n_gpu", 1) or 1) > 1:
        return False
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return False
    if (
        getattr(trainer, "is_fsdp_xla_enabled", False)
        or getattr(args, "fsdp", None)
        or getattr(args, "deepspeed", None)
    ):
        return False
    try:
        # Also covers FSDP / DeepSpeed plugins and Unsloth's native FSDP2.
        from .flat_adamw8bit import _distributed_wrapper
        if _distributed_wrapper(trainer):
            return False
    except Exception:
        pass
    try:
        from ..models.loader_utils import is_distributed
        if is_distributed():
            return False
    except Exception:
        pass
    dist = getattr(torch, "distributed", None)
    try:
        if dist is not None and dist.is_available() and dist.is_initialized():
            return dist.get_world_size() <= 1
    except Exception:
        return False
    return True


def _is_native_fsdp2(model):
    try:
        from ..models.fsdp2_native import is_native_fsdp2
        return bool(is_native_fsdp2(model))
    except Exception:
        return False


def _fsdp_plugin(trainer):
    state = getattr(getattr(trainer, "accelerator", None), "state", None)
    return getattr(state, "fsdp_plugin", None)


def _env_size(name):
    try:
        return int(os.environ.get(name, "1") or 1)
    except ValueError:
        return 1


def _distributed(trainer, model):
    """(None, None): one process; ("fsdp2", None): accelerate's or native FSDP2; (None, why): refused."""
    if _single_process(trainer):
        return None, None
    args = getattr(trainer, "args", None)
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(args, "deepspeed", None):
        return None, "DeepSpeed (it builds and steps its own optimizer)"
    for name, what in (
        ("UNSLOTH_TP_SIZE", "tensor parallelism"),
        ("UNSLOTH_PP_SIZE", "pipeline parallelism"),
        ("UNSLOTH_CP_SIZE", "context parallelism"),
    ):
        if _env_size(name) > 1:
            return None, f"{what} ({name})"
    # SFTConfig(context_parallel_size = N) alone leaves accelerate's cp_size = 1 under FSDP2.
    manager = trainer.__dict__.get("_context_parallel_manager")
    for size in (getattr(manager, "size", 1), getattr(args, "context_parallel_size", 1)):
        try:
            if int(size or 1) > 1:
                return None, "context parallelism"
        except (TypeError, ValueError):
            pass
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None and accelerator.__dict__.get("_unsloth_pp_stage") is not None:
        return None, "pipeline parallelism"
    config = getattr(accelerator, "parallelism_config", None)
    for attr, what in (
        ("tp_size", "tensor parallelism"),
        ("cp_size", "context parallelism"),
        ("dp_replicate_size", "HSDP (FSDP2 with a replicate dimension)"),
    ):
        if int(getattr(config, attr, 1) or 1) > 1:
            return None, what
    plugin = _fsdp_plugin(trainer)
    native = _is_native_fsdp2(model)
    if native or (plugin is not None and int(getattr(plugin, "fsdp_version", 1) or 1) == 2):
        offload = getattr(plugin, "cpu_offload", None) if plugin is not None else None
        if offload is not None and "CPUOffloadPolicy" in type(offload).__name__:
            return None, "FSDP2 CPU offload (the gradients are reduced to the host)"
        for p in _trainable(model):
            if _is_dtensor(p):
                if _local(p).device.type != "cuda" and torch.cuda.is_available():
                    return None, "FSDP2 CPU offload (the gradients are reduced to the host)"
                mesh = getattr(p, "device_mesh", None)
                if mesh is not None and getattr(mesh, "ndim", 1) > 1:
                    return None, "FSDP2 over a multi-dimensional mesh (HSDP or tensor parallelism)"
        if not _fsdp_calls_grad_hooks():
            return (
                None,
                f"FSDP2 on torch {torch.__version__} (post-accumulate-grad hooks on shards need torch 2.5)",
            )
        return "fsdp2", None
    if (
        plugin is not None
        or getattr(args, "fsdp", None)
        or getattr(trainer, "is_fsdp_enabled", False)
    ):
        return None, "FSDP1 (it reduces flat parameters after backward)"
    return None, "DDP (it all-reduces gradients after backward)"


def _world_size():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:
        pass
    return 1


def _full_finetuning(model):
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        flag = getattr(model, "_unsloth_full_finetuning", None)
        if flag is not None:
            return bool(flag)
        model = (
            getattr(model, "module", None)
            or getattr(model, "_orig_mod", None)
            or getattr(model, "base_model", None)
        )
    return False


def _scaler_active(trainer):
    accelerator = getattr(trainer, "accelerator", None)
    if getattr(accelerator, "scaler", None) is not None:
        return True
    return str(getattr(accelerator, "mixed_precision", "") or "").lower() == "fp16"


def _blocker(
    trainer,
    model,
    forced,
    accumulation_ok = False,
):
    """Why neither tier may engage (None: eligible); accumulation_ok ignores GA > 1."""
    args = getattr(trainer, "args", None)
    kind, why = _distributed(trainer, model)
    if why is not None:
        return f"distributed training: {why}"
    if (
        not accumulation_ok
        and int(getattr(args, "gradient_accumulation_steps", 1) or 1) != 1
        and kind != "fsdp2"
    ):
        # Under FSDP2 the hooks step only on the synchronized micro-batch.
        return "gradient_accumulation_steps > 1 (every micro-batch's gradient must be kept until the step)"
    if getattr(args, "fp16", False) or _scaler_active(trainer):
        return "fp16 mixed precision (the GradScaler skips whole steps on overflow)"
    if not forced and not _full_finetuning(model):
        return "not full finetuning"
    if getattr(args, "auto_find_batch_size", False):
        return "auto_find_batch_size (a retry after running out of memory would start from partly stepped weights)"
    if getattr(args, "enable_jit_checkpoint", False):
        return (
            "enable_jit_checkpoint (a checkpoint taken mid-step would hold partly stepped weights)"
        )
    if getattr(args, "torch_compile", False):
        return "torch_compile over the whole model (its backward returns every gradient at once)"
    if any(getattr(m, "_unsloth_block_swap", None) is not None for m in model.modules()):
        return "block swap (offload_layers) keeps the weights in host RAM"
    devices = {p.device for p in _trainable(model)}
    if len(devices) > 1:
        return "the model is split across devices"
    if os.environ.get("UNSLOTH_OFFLOAD_OPTIMIZER_STATE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return "UNSLOTH_OFFLOAD_OPTIMIZER_STATE"
    if getattr(args, "q_galore_config", None) is not None:
        return "Q-GaLore"
    optim = _optim_name(args).lower()
    if any(
        k in optim
        for k in (
            "galore",
            "apollo",
            "layerwise",
            "lomo",
            "schedule_free",
            "flash",
        )
    ):
        return f"optim = {optim}"
    if "_unsloth_token_budget_splits" in getattr(trainer, "__dict__", {}):
        return "UNSLOTH_TOKEN_BUDGET splits micro-batches"
    return None


def _gb(x):
    return f"{x / 2**30:.1f} GB"


def _lomo_available():
    try:
        import lomo_optim  # noqa: F401
        return True
    except Exception:
        return False


def _builds_model_optimizer(trainer):
    """False for grouped learning rates and custom create_optimizer overrides, which build parameter groups."""
    args = getattr(trainer, "args", None)
    if getattr(args, "embedding_learning_rate", None) is not None:
        return False
    if getattr(args, "loraplus_lr_ratio", None) is not None:
        return False
    if getattr(trainer, "optimizer_cls_and_kwargs", None) is not None:
        return False
    method = getattr(type(trainer), "create_optimizer", None)
    module = getattr(method, "__module__", "") or ""
    return module.startswith(("transformers.", "trl.")) or getattr(method, "__qualname__", "") == (
        "UnslothTrainer.create_optimizer"
    )


_SGD_NOTE = (
    "This changes the optimizer: SGD usually needs a much larger learning_rate than AdamW. Set "
    f"{_ENV}=0 to turn this off."
)


def _decide(
    trainer,
    model,
    mode,
    cpu_step = True,
):
    """(tier, message); tier 'sgd' is LOMO's update, 'cpu_step' is left to UNSLOTH_CPU_OPTIMIZER_STEP."""
    forced = mode in _FORCED
    blocker = _blocker(trainer, model, forced)
    args = getattr(trainer, "args", None)
    if cpu_step and not forced:
        decided = _cpu_step_tier(trainer, model, blocker)
        if decided is not None:
            return decided
    if blocker is not None:
        if not forced:
            if not _full_finetuning(model) or not str(blocker).startswith("gradient_accumulation"):
                return None, None
            plan = plan_auto_fit(trainer, model)
            if plan["usable"] is None or plan["standard"] <= plan["usable"]:
                return None, None
            return None, (
                f"Unsloth: full finetuning is predicted to run out of memory ({_gb(plan['standard'])} needed for "
                f"gradients, optimizer state and activations, {_gb(plan['usable'])} free). With "
                f"gradient_accumulation_steps = 1 (raise per_device_train_batch_size instead) the optimizer can step "
                f"inside backward and never hold every gradient at once."
            )
        return None, f"Unsloth: {_ENV}={mode} ignored: {blocker}."
    if mode == "in_backward":
        return "in_backward", f"Unsloth: the optimizer steps inside backward ({_ENV}=in_backward)."
    if mode == "lomo":
        return "sgd", (
            f"Unsloth: training with LOMO's update, plain SGD stepped inside backward ({_ENV}=lomo). {_SGD_NOTE}"
        )
    if mode == "adalomo":
        if not _lomo_available():
            return None, f"Unsloth: {_ENV}=adalomo needs `pip install lomo-optim`."
        if not _builds_model_optimizer(trainer):
            return None, (
                f"Unsloth: {_ENV}=adalomo ignored: this trainer builds its own parameter groups "
                "(grouped learning rates or a custom optimizer), which AdaLomo cannot take."
            )
        return "adalomo", f"Unsloth: using AdaLomo ({_ENV}=adalomo)."
    plan = plan_auto_fit(trainer, model)
    if plan["usable"] is None or plan["standard"] <= plan["usable"]:
        return None, None
    optim = _optim_name(args) or "the optimizer"
    head = (
        f"Unsloth: full finetuning of {plan['params'] / 1e9:.2f}B weights is predicted to run out of memory: "
        f"{_gb(plan['standard'])} needed for gradients ({_gb(plan['grads'])}), {optim} state "
        f"({_gb(plan['states'])}) and activations, {_gb(plan['usable'])} free."
    )
    clip = (
        f" max_grad_norm = {args.max_grad_norm} clips by the global norm, estimated while gradients arrive"
        f" (the first step measures it; {_CLIP_ENV}=exact measures every step with a second forward and backward)."
        if (getattr(args, "max_grad_norm", 0) or 0) > 0
        else ""
    )
    if plan["in_backward"] <= plan["usable"]:
        return "in_backward", (
            f"{head} So {optim} steps each weight inside backward and frees its gradient at once "
            f"(predicted {_gb(plan['in_backward'])}); the optimizer math is unchanged.{clip} "
            f"Set {_ENV}=0 to turn this off."
        )
    if plan["lomo"] <= plan["usable"]:
        return "sgd", (
            f"{head} Even stepping {optim} inside backward needs {_gb(plan['in_backward'])} for its state, so "
            f"training uses LOMO's update instead: plain SGD stepped inside backward, no optimizer state "
            f"(predicted {_gb(plan['lomo'])}).{clip} {_SGD_NOTE}"
        )
    return None, (
        f"{head} Neither stepping inside backward ({_gb(plan['in_backward'])}) nor LOMO's update "
        f"({_gb(plan['lomo'])}) fits; consider LoRA, a shorter max_length or freezing part of the model."
    )


def fix_adalomo_state(optimizer):
    """lomo-optim AdaLomo sizes its factored state wrongly for weights above 2-D; re-size it as Adafactor does."""
    optimizer = _unwrap(optimizer)
    if type(optimizer).__name__ != "AdaLomo" or getattr(optimizer, "zero3_enabled", False):
        return 0
    rows = getattr(optimizer, "exp_avg_sq_row", None)
    cols = getattr(optimizer, "exp_avg_sq_col", None)
    full = getattr(optimizer, "exp_avg_sq", None)
    model = getattr(optimizer, "model", None)
    if not isinstance(rows, dict) or not isinstance(cols, dict) or model is None:
        return 0
    fixed = 0
    for name, p in model.named_parameters():
        shape = tuple(p.shape)
        if len(shape) > 1:
            for table, want in ((rows, shape[:-1]), (cols, shape[:-2] + shape[-1:])):
                value = table.get(name)
                if value is None or tuple(value.shape) != want or value.device != p.device:
                    table[name] = torch.zeros(want, dtype = torch.float32, device = p.device)
                    fixed += 1
        elif len(shape) == 1 and isinstance(full, dict):
            value = full.get(name)
            if value is None or value.device != p.device:
                full[name] = torch.zeros(shape, dtype = torch.float32, device = p.device)
                fixed += 1
    return fixed


def _set_optim(args, name):
    try:
        from transformers.training_args import OptimizerNames
        value = OptimizerNames(name)
    except Exception:
        value = name
    try:
        args.optim = value
    except Exception:
        object.__setattr__(args, "optim", value)


def _wrap_clip(trainer):
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None or getattr(accelerator.clip_grad_norm_, "_unsloth_in_backward", False):
        return
    original = accelerator.clip_grad_norm_
    trainer_ref = weakref.ref(trainer)

    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type = 2,
        *args,
        **kwargs,
    ):
        trainer = trainer_ref()
        wrapper = getattr(trainer, "_unsloth_in_backward_optimizer", None)
        if wrapper is None or float(norm_type) != 2.0:
            return original(parameters, max_norm, norm_type, *args, **kwargs)
        # The weights were already stepped (each clipped by its own norm); report the step's global norm.
        wrapper.flush()
        return wrapper.total_norm()

    clip_grad_norm_._unsloth_in_backward = True
    clip_grad_norm_.__wrapped__ = original
    accelerator.clip_grad_norm_ = clip_grad_norm_


_GENERATING = (
    "GRPO",
    "RLOO",
    "OnlineDPO",
    "PPO",
    "XPO",
    "NashMD",
    "GKD",
    "GOLD",
    "MiniLLM",
    "Distillation",
)


def _can_repeat_step(trainer):
    """False when the step generates its own inputs (GRPO / RLOO, online trainers): a repeat would differ."""
    try:
        from transformers import Trainer
    except Exception:
        return False
    cls = type(trainer)
    if getattr(cls, "_prepare_inputs", None) is not getattr(Trainer, "_prepare_inputs", None):
        return False
    if hasattr(trainer, "_generate_and_score_completions"):
        return False
    return not any(any(k in klass.__name__ for k in _GENERATING) for klass in cls.__mro__)


_BUFFER_COPY_BYTES = 256 << 20


def _snapshot_buffers(model):
    """Inference tensors and buffers past _BUFFER_COPY_BYTES in total are not copied."""
    out, budget = [], _BUFFER_COPY_BYTES
    if model is None:
        return out
    for module in model.modules():
        for name, buffer in list(module._buffers.items()):
            if buffer is None:
                continue
            try:
                version = buffer._version
            except Exception:
                version = None
            nbytes = buffer.numel() * buffer.element_size()
            copy = None
            if version is not None and nbytes <= budget:
                copy = buffer.detach().clone()
                budget -= nbytes
            cache = {}
            if name == "inv_freq" or name.endswith("_inv_freq"):
                # RoPE growth/reset changes inv_freq and the attrs that gate its rebuild.
                prefix = name[: -len("inv_freq")]
                for attr in {
                    "max_seq_len_cached",
                    "attention_scaling",
                    f"{prefix}max_seq_len_cached",
                    f"{prefix}attention_scaling",
                }:
                    cache[attr] = (hasattr(module, attr), getattr(module, attr, None))
            out.append((module, name, buffer, version, copy, cache))
    return out


def _restore_buffers(saved):
    """False when a buffer changed in place without a copy to restore it from."""
    complete = True
    for module, name, buffer, version, copy, cache in saved:
        if module._buffers.get(name) is not buffer:
            module._buffers[name] = buffer
        if copy is not None:
            # Always: batch_norm updates its running statistics without bumping _version.
            with torch.no_grad():
                buffer.copy_(copy)
        elif version is not None and buffer._version != version:
            complete = False
        for attr, (existed, value) in cache.items():
            if existed:
                setattr(module, attr, value)
            elif hasattr(module, attr):
                delattr(module, attr)
    return complete


@contextlib.contextmanager
def _repeatable(trainer, model):
    """Leaves RNG state, buffers, counters and metrics unchanged; yields [False] if a buffer was not restored."""
    devices = (
        sorted({p.device.index or 0 for p in model.parameters() if p.device.type == "cuda"})
        if model is not None
        else []
    )
    cpu = torch.random.get_rng_state()
    cuda = [(d, torch.cuda.get_rng_state(d)) for d in devices]
    numbers = {k: v for k, v in trainer.__dict__.items() if type(v) in (int, float)}
    buffers = _snapshot_buffers(model)
    restored = [True]
    metrics = trainer.__dict__.get("_metrics")
    # TRL's {mode: defaultdict(list)}: keep the dict objects and types, restore only their contents.
    saved = None
    if isinstance(metrics, dict):
        saved = {
            k: (dict(v), {kk: list(vv) for kk, vv in v.items() if isinstance(vv, list)})
            if isinstance(v, dict)
            else (v, None)
            for k, v in metrics.items()
        }
    try:
        yield restored
    finally:
        torch.random.set_rng_state(cpu)
        for d, state in cuda:
            torch.cuda.set_rng_state(state, d)
        restored[0] = _restore_buffers(buffers)
        del buffers
        for k, v in numbers.items():
            trainer.__dict__[k] = v
        if saved is not None:
            for k in [k for k in metrics if k not in saved]:
                del metrics[k]
            for k, (value, lists) in saved.items():
                if lists is None:
                    metrics[k] = value
                    continue
                inner = metrics.get(k)
                if not isinstance(inner, dict):
                    metrics[k] = inner = dict(value)
                inner.clear()
                inner.update(value)
                for kk, items in lists.items():
                    inner[kk][:] = items


def _fresh_views(obj):
    """detach(), not view(): a view keeps `_base`, and torch.compile guards on it would recompile every graph."""
    if isinstance(obj, torch.Tensor):
        # An input that requires grad keeps its autograd link (a view): detaching it would change the backward.
        return obj.view(obj.shape) if obj.requires_grad else obj.detach()
    if isinstance(obj, (list, tuple)) and type(obj) in (list, tuple):
        return type(obj)(_fresh_views(o) for o in obj)
    if isinstance(obj, Mapping):
        return {k: _fresh_views(v) for k, v in obj.items()}
    return obj


def _arm_training_step(trainer, wrapper):
    original = trainer.training_step
    if getattr(original, "_unsloth_in_backward", False):
        previous = getattr(original, "_unsloth_previous", None)
        original = original.__wrapped__
    else:
        previous = trainer.__dict__.get("training_step")  # another instance-level wrapper, or None
    wrapper_ref = weakref.ref(wrapper)
    trainer_ref = weakref.ref(trainer)
    repeatable = _can_repeat_step(trainer)
    accumulates = (
        int(getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1) or 1) > 1
    )
    if accumulates and wrapper.max_grad_norm > 0 and wrapper.clip != "per_tensor":
        # FSDP2 with gradient accumulation: defer to optimizer.step() for the exact norm.
        wrapper.calibrate = False
        wrapper.defer = "all" if wrapper.clip == "exact" else "first"
        repeatable = False
    if not repeatable:
        wrapper.calibrate = False
        if wrapper.max_grad_norm > 0 and wrapper.clip == "exact" and not accumulates:
            wrapper.clip = "estimate"
            print(
                f"Unsloth: {_CLIP_ENV}=exact needs to run each training step twice, but this trainer generates "
                "its inputs inside the step, so max_grad_norm uses the estimated global norm instead."
            )

    def training_step(*args, **kwargs):
        opt = wrapper_ref()
        if opt is None:
            return original(*args, **kwargs)
        if repeatable and opt.wants_measure():
            # Measures the exact global norm only; the class's method skips instance wrappers that count batches.
            owner = trainer_ref()
            model = args[0] if args else kwargs.get("model")
            with _repeatable(owner, model) as restored, opt.measuring():
                type(owner).training_step(
                    owner,
                    *(args[:1] + tuple(_fresh_views(a) for a in args[1:])),
                    **{k: v if k == "model" else _fresh_views(v) for k, v in kwargs.items()},
                )
            if not restored[0]:
                # A buffer too large to copy changed in the forward and now holds two updates for this batch: stop measuring.
                opt.calibrate = False
                if opt.clip == "exact":
                    opt.clip = "estimate"
                print(
                    "Unsloth: the model's forward updates a large buffer in place, so max_grad_norm is no longer "
                    "measured with a second pass; it uses the estimated global norm."
                )
        with opt.armed():
            return original(*args, **kwargs)

    training_step._unsloth_in_backward = True
    training_step._unsloth_previous = previous
    training_step.__wrapped__ = original
    trainer.training_step = training_step


def _sgd_from(optimizer):
    """Without momentum, SGD's p -= lr * (g + wd * p) is LOMO's p * (1 - lr * wd) - lr * g."""
    groups = []
    for group in optimizer.param_groups:
        keep = {k: group[k] for k in ("lr", "weight_decay", "initial_lr") if k in group}
        lr = keep.get("lr", optimizer.defaults.get("lr", 1e-3))
        keep["lr"] = float(lr) if not torch.is_tensor(lr) else lr
        groups.append(dict(keep, params = list(group["params"])))
    return torch.optim.SGD(groups, lr = groups[0]["lr"] if groups else 1e-3, momentum = 0.0)


def _drop_previous(trainer):
    previous = trainer.__dict__.pop("_unsloth_in_backward_optimizer", None)
    if previous is not None:
        previous.close()
    trainer.__dict__.pop(_MARK, None)
    step = trainer.__dict__.get("training_step")
    if getattr(step, "_unsloth_in_backward", False):
        previous = getattr(step, "_unsloth_previous", None)
        if previous is None:
            trainer.__dict__.pop("training_step", None)
        else:
            trainer.training_step = previous


def _convert(
    trainer,
    optimizer,
    message,
    tier = "in_backward",
):
    base = _unwrap(optimizer)
    if isinstance(base, InBackwardOptimizer):
        return optimizer
    if tier == "sgd":
        base = _sgd_from(base)
    if _step_kind(base) is None:
        name = type(base).__name__
        print(f"Unsloth: not stepping {name} inside backward: it is not a per-weight optimizer.")
        return optimizer
    max_norm = float(getattr(trainer.args, "max_grad_norm", 0) or 0)
    model = getattr(trainer, "model", None)
    sync_gate = None
    if _distributed(trainer, model)[0] == "fsdp2":
        # Unsloth's native FSDP2 can reduce-scatter every micro-batch: step only on the synchronized one.
        accelerator_ref = weakref.ref(trainer.accelerator)

        def sync_gate():
            accelerator = accelerator_ref()
            return accelerator is None or bool(getattr(accelerator, "sync_gradients", True))

    wrapper = InBackwardOptimizer(base, max_grad_norm = max_norm, model = model, sync_gate = sync_gate)
    setattr(trainer, _MARK, True)
    setattr(trainer, _TIER, tier)
    trainer._unsloth_in_backward_optimizer = wrapper
    _wrap_clip(trainer)
    _arm_training_step(trainer, wrapper)
    if message:
        print(message)
    return wrapper


def _resume_dir(trainer):
    resume = trainer.__dict__.get("_unsloth_resume_from_checkpoint")
    if not resume:
        return None
    if isinstance(resume, bool):
        try:
            from transformers.trainer_utils import get_last_checkpoint
            return get_last_checkpoint(trainer.args.output_dir)
        except Exception:
            return None
    return str(resume)


def _recorded_tier(trainer):
    """(tier, resuming?); a checkpoint without the file was trained with the standard step."""
    folder = _resume_dir(trainer)
    if not folder:
        return None, False
    try:
        with open(os.path.join(folder, _TIER_FILE), encoding = "utf-8") as f:
            return json.load(f).get("tier") or "standard", True
    except FileNotFoundError:
        return "standard", True
    except Exception:
        return None, True


def _keep_family_on_resume(trainer, model, mode, tier, message):
    """An SGD-tier checkpoint resumes with the SGD tier, and an AdamW checkpoint never switches to it."""
    recorded, resuming = _recorded_tier(trainer)
    if not resuming or mode != "auto" or recorded is None:
        return tier, message
    if recorded == "sgd":
        if _blocker(trainer, model, False) is not None:
            return tier, message
        return "sgd", (
            "Unsloth: this checkpoint was trained with LOMO's update (plain SGD stepped inside backward), so the "
            f"resumed run keeps it. Set {_ENV}=0 to turn this off."
        )
    if tier == "sgd":
        optim = _optim_name(getattr(trainer, "args", None)) or "the optimizer"
        return None, (
            f"Unsloth: full finetuning would need LOMO's update to fit, but this checkpoint was trained with {optim}, "
            f"so the resumed run keeps {optim} ({_ENV}=lomo forces the switch)."
        )
    return tier, message


def _install_tier_record(trainer):
    try:
        from transformers import TrainerCallback
    except Exception:
        return
    ref = weakref.ref(trainer)

    class _RecordTier(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            trainer = ref()
            tier = getattr(trainer, _TIER, None) if trainer is not None else None
            root = args.output_dir
            run_dir = getattr(trainer, "_get_output_dir", None) if trainer is not None else None
            if callable(run_dir):
                try:  # hyperparameter search trials save under output_dir/run-<id>
                    root = run_dir(trial = getattr(trainer, "_trial", None))
                except Exception:
                    root = args.output_dir
            folder = os.path.join(root, f"checkpoint-{state.global_step}")
            if tier in (None, "standard") or not os.path.isdir(folder):
                return
            try:
                with open(os.path.join(folder, _TIER_FILE), "w", encoding = "utf-8") as f:
                    json.dump({"tier": tier}, f)
            except OSError:
                pass

    try:
        trainer.add_callback(_RecordTier())
    except Exception:
        pass


def install_auto_fit_optimizer(trainer):
    """Idempotent; transformers 4.x reaches create_optimizer via create_optimizer_and_scheduler, 5.x directly."""
    if getattr(trainer, _INSTALLED, False):
        return True
    original = getattr(trainer, "create_optimizer", None)
    if original is None:
        return False

    def create_optimizer(*args, **kwargs):
        model = getattr(trainer, "model", None)
        if getattr(trainer, "optimizer", None) is not None or model is None:
            result = original(*args, **kwargs)
            fix_adalomo_state(getattr(trainer, "optimizer", None) or result)
            return result
        _drop_previous(trainer)
        mode = auto_fit_mode()
        tier, message = (None, None) if mode == "off" else _decide(trainer, model, mode)
        tier, message = _keep_family_on_resume(trainer, model, mode, tier, message)
        setattr(trainer, _TIER, "adalomo" if tier == "adalomo" else "standard")
        if tier == "adalomo":
            _set_optim(trainer.args, tier)
            setattr(trainer, _MARK, True)
        if message and tier not in ("in_backward", "sgd", "cpu_step"):
            print(message)
        result = original(*args, **kwargs)
        optimizer = getattr(trainer, "optimizer", None) or result
        fix_adalomo_state(optimizer)
        if tier == "cpu_step":
            from .cpu_offload_step import (
                _blocker as cpu_step_blocker,
                _innermost,
                _keep_fraction,
                _select_owned,
                cpu_step_fraction,
            )

            selected = _select_owned(_innermost(optimizer), model)
            owned = (
                [p for p, _ in _keep_fraction(selected, cpu_step_fraction())]
                if optimizer is not None and cpu_step_blocker(trainer, optimizer) is None
                else []
            )
            # The plan used the weights' shapes; plan again on what the optimizer's groups really own.
            checked = (
                _cpu_step_tier(trainer, model, _blocker(trainer, model, False), owned = owned)
                if owned
                else None
            )
            if checked is not None:
                print(checked[1])
                return result
            tier, message = _decide(trainer, model, mode, cpu_step = False)
            tier, message = _keep_family_on_resume(trainer, model, mode, tier, message)
            if message and tier not in ("in_backward", "sgd"):
                print(message)
        if tier not in ("in_backward", "sgd") or optimizer is None:
            return result
        trainer.optimizer = _convert(trainer, optimizer, message, tier)
        return trainer.optimizer

    create_optimizer.__wrapped__ = original
    trainer.create_optimizer = create_optimizer
    train = getattr(trainer, "train", None)
    if train is not None:

        def train_and_record_resume(*args, **kwargs):
            resume = kwargs.get("resume_from_checkpoint", args[0] if args else None)
            trainer.__dict__["_unsloth_resume_from_checkpoint"] = resume
            return train(*args, **kwargs)

        train_and_record_resume.__wrapped__ = train
        trainer.train = train_and_record_resume
    _install_tier_record(trainer)
    setattr(trainer, _INSTALLED, True)
    return True
