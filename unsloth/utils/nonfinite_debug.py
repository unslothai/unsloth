# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Flags sync once per optimizer step, never per module. Under reentrant checkpointing, backward
covers only the non-checkpointed parts. Gradients inside a compiled region are checked once an eager hook
runs after it (not under a whole-model compile); a torch checkpoint inside a fullgraph region rejects the
hooks' side effects. Sharded (DTensor) outputs are checked per rank, without a collective.
"""

import os

import torch

__all__ = [
    "nonfinite_debug_mode",
    "NonFiniteTracker",
    "install_nonfinite_debug",
]

_ENV = "UNSLOTH_DEBUG_NONFINITE"


def nonfinite_debug_mode():
    value = os.environ.get(_ENV, "0").strip().lower()
    if value in ("", "0", "false", "off", "no"):
        return None
    return "raise" if value == "raise" else "log"


def _first_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
        return None
    if isinstance(output, dict):
        for item in output.values():
            if torch.is_tensor(item):
                return item
        return None
    for key in ("loss", "logits", "last_hidden_state"):
        item = getattr(output, key, None)
        if torch.is_tensor(item):
            return item
    return None


def _nonfinite_flag(tensor):
    if callable(getattr(tensor, "to_local", None)):
        tensor = tensor.to_local()  # DTensor: this rank's shard, no collective
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return None
    with torch.no_grad():
        return ~torch.isfinite(tensor.detach()).all()


class NonFiniteTracker:
    def __init__(
        self,
        model,
        mode = "log",
        check_backward = True,
    ):
        self.model = model
        self.mode = mode
        self.check_backward = check_backward
        self.handles = []
        self.forward_events = []
        self.backward_events = []
        self.pending_grad_hooks = []
        self.root_depth = 0
        self.reported = False
        self.report = None
        self._register()

    def _register(self):
        root = self.model
        self.handles.append(root.register_forward_pre_hook(self._root_pre, with_kwargs = False))
        # always_call: a forward that raises (OOM, then a smaller retry) must still unwind root_depth.
        self.handles.append(root.register_forward_hook(self._root_post, always_call = True))
        for name, module in root.named_modules():
            if module is root or not name:
                continue
            is_leaf = next(module.children(), None) is None
            self.handles.append(module.register_forward_hook(self._make_hook(name, is_leaf)))

    def _root_pre(self, module, args):
        self.root_depth += 1

    def _root_post(self, module, args, output):
        self._flush_pending()
        # The root's own output last: a loss computed in the root (fused CE, no lm_head call) has no child.
        if self.root_depth == 1 and not self.reported and self.model.training:
            tensor = _first_tensor(output)
            flag = None if tensor is None else _nonfinite_flag(tensor)
            if flag is not None:
                self.forward_events.append((type(module).__name__, False, flag))
        self.root_depth = max(0, self.root_depth - 1)

    def _make_hook(self, name, is_leaf):
        def hook(module, args, output):
            self._flush_pending()
            if self.reported or self.root_depth == 0 or not self.model.training:
                return
            tensor = _first_tensor(output)
            if tensor is None:
                return
            flag = _nonfinite_flag(tensor)
            if flag is None:
                return
            self.forward_events.append((name, is_leaf, flag))
            if self.check_backward and not is_leaf and tensor.requires_grad:
                if torch.compiler.is_compiling():
                    # A grad hook registered while traced breaks fullgraph; the next eager hook registers it on
                    # the real output, which the replayed append hands over.
                    self.pending_grad_hooks.append((name, tensor))
                else:
                    self._add_grad_hook(name, tensor)

        return hook

    def _add_grad_hook(self, name, tensor):
        events = self.backward_events

        def grad_hook(grad):
            if grad is not None and grad.is_floating_point():
                events.append((name, _nonfinite_flag(grad)))

        tensor.register_hook(grad_hook)

    def _flush_pending(self):
        if torch.compiler.is_compiling() or not self.pending_grad_hooks:
            return
        pending, self.pending_grad_hooks = self.pending_grad_hooks, []
        for name, tensor in pending:
            self._add_grad_hook(name, tensor)

    @staticmethod
    def _first_true(flags):
        if not flags:
            return -1
        device = flags[0].device
        stacked = torch.stack([f.to(device) for f in flags])
        hits = stacked.nonzero()
        return int(hits[0, 0]) if hits.numel() else -1

    def resolve(self, step):
        forward_events, self.forward_events = self.forward_events, []
        backward_events, self.backward_events = self.backward_events, []
        self.pending_grad_hooks = []
        if self.reported:
            return None
        report = None
        index = self._first_true([e[2] for e in forward_events])
        if index >= 0:
            # Leaves count too: an overflowing embedding or lm_head must not be blamed on the next container.
            name, is_leaf, _ = forward_events[index]
            module, leaf = name, None
            if is_leaf:
                parents = [e[0] for e in forward_events if not e[1] and name.startswith(e[0] + ".")]
                if parents:
                    module, leaf = max(parents, key = len), name
            report = {
                "phase": "forward",
                "step": step,
                "module": module,
                "leaf": leaf,
            }
        else:
            backward_events = [e for e in backward_events if e[1] is not None]
            index = self._first_true([e[1] for e in backward_events])
            if index >= 0:
                report = {
                    "phase": "backward",
                    "step": step,
                    "module": backward_events[index][0],
                    "leaf": None,
                }
        if report is None:
            return None
        self.reported = True
        self.report = report
        leaf = f" (first leaf: {report['leaf']})" if report["leaf"] else ""
        what = "output" if report["phase"] == "forward" else "output gradient"
        rank = ""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = f" (rank {torch.distributed.get_rank()})"
        message = (
            f"Unsloth: step {step}{rank}: first non-finite {what} (NaN/Inf) came from "
            f"`{report['module']}`{leaf}. Set {_ENV}=0 to turn this check off."
        )
        if self.mode == "raise":
            self.remove()
            raise FloatingPointError(message)
        # print, not logger.warning: Unsloth's logger is often unconfigured and this must be seen.
        print(message, flush = True)
        self.remove()
        return report

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.forward_events, self.backward_events, self.pending_grad_hooks = [], [], []


def install_nonfinite_debug(trainer, mode = None):
    mode = mode or nonfinite_debug_mode()
    if mode is None or getattr(trainer, "_unsloth_nonfinite_tracker", None) is not None:
        return None
    model = getattr(trainer, "model", None)
    if model is None:
        return None
    tracker = NonFiniteTracker(model, mode = mode)
    trainer._unsloth_nonfinite_tracker = tracker

    from transformers import TrainerCallback

    class _UnslothNonFiniteCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if not tracker.handles and not tracker.reported:
                tracker.root_depth = 0
                tracker._register()

        def on_step_end(self, args, state, control, **kwargs):
            tracker.resolve(int(state.global_step))

        def on_train_end(self, args, state, control, **kwargs):
            # Nothing drains the flags after train(): a later trainer on this model must not keep paying for them.
            tracker.remove()

    trainer.add_callback(_UnslothNonFiniteCallback())
    return tracker
