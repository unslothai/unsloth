# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Opt-in UNSLOTH_DEBUG_NONFINITE=1: name the first module whose output (or output grad) went NaN/Inf.

Off (the default) registers nothing, so default runs pay nothing. On, every module gets a forward
hook that queues a device-side "has non-finite" flag; flags are resolved once per optimizer step
(one host sync), so the forward itself does not sync per module.

The report names the first module whose output was non-finite in forward execution order. Modules
finish after their children, so that is where the bad value was produced. A leaf (e.g.
`model.layers.2.mlp.down_proj`) is reported inside its enclosing hooked container (e.g.
`model.layers.2.mlp`); a leaf with none (a top level `lm_head`) is reported by itself.

Forward hooks only record while the root module's own forward is running in training mode, so a
gradient-checkpointing recompute during backward (which calls the layers, not the root) and
eval / generation passes are ignored. Output-gradient checks use tensor hooks on container
outputs that require grad; under reentrant checkpointing those outputs are detached in the first
pass, so backward reports cover only the non-checkpointed parts (lm_head, final norm, loss side).
Compiled or fused regions report at their boundary only.

UNSLOTH_DEBUG_NONFINITE=raise raises FloatingPointError at the end of the step instead of logging.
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
    """None when off, else "log" or "raise"."""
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
    # ModelOutput and similar: prefer loss, then logits, then the first tensor field.
    for key in ("loss", "logits", "last_hidden_state"):
        item = getattr(output, key, None)
        if torch.is_tensor(item):
            return item
    return None


def _nonfinite_flag(tensor):
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return None
    with torch.no_grad():
        return ~torch.isfinite(tensor.detach()).all()


class NonFiniteTracker:
    """Hooks every submodule of `model`; `resolve(step)` returns the first hit and reports it once."""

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
        self.forward_events = []  # (name, is_leaf, flag)
        self.backward_events = []  # (name, flag), appended in backward order
        self.root_depth = 0
        self.reported = False
        self.report = None
        self._register()

    def _register(self):
        root = self.model
        self.handles.append(root.register_forward_pre_hook(self._root_pre, with_kwargs = False))
        self.handles.append(root.register_forward_hook(self._root_post))
        for name, module in root.named_modules():
            if module is root or not name:
                continue
            is_leaf = next(module.children(), None) is None
            self.handles.append(module.register_forward_hook(self._make_hook(name, is_leaf)))

    def _root_pre(self, module, args):
        self.root_depth += 1

    def _root_post(self, module, args, output):
        self.root_depth = max(0, self.root_depth - 1)

    def _make_hook(self, name, is_leaf):
        def hook(module, args, output):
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
                events = self.backward_events

                def grad_hook(grad):
                    if grad is not None and grad.is_floating_point():
                        events.append((name, _nonfinite_flag(grad)))

                tensor.register_hook(grad_hook)

        return hook

    @staticmethod
    def _first_true(flags):
        if not flags:
            return -1
        device = flags[0].device
        stacked = torch.stack([f.to(device) for f in flags])
        hits = stacked.nonzero()
        return int(hits[0, 0]) if hits.numel() else -1

    def resolve(self, step):
        """Look at everything recorded since the last call; report the first non-finite module once."""
        forward_events, self.forward_events = self.forward_events, []
        backward_events, self.backward_events = self.backward_events, []
        if self.reported:
            return None
        report = None
        index = self._first_true([e[2] for e in forward_events])
        if index >= 0:
            # First in execution order, leaves included: an embedding or top level lm_head that
            # overflows must not be blamed on the next container that inherits its NaN.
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
        message = (
            f"Unsloth: step {step}: first non-finite {what} (NaN/Inf) came from "
            f"`{report['module']}`{leaf}. Set {_ENV}=0 to turn this check off."
        )
        if self.mode == "raise":
            self.remove()
            raise FloatingPointError(message)
        # print, not logger.warning: Unsloth's logger is often unconfigured and this must be seen.
        print(message, flush = True)
        # The first hit is the useful one; later steps only repeat it, so stop paying for hooks.
        self.remove()
        return report

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.forward_events, self.backward_events = [], []


def install_nonfinite_debug(trainer, mode = None):
    """Attach a NonFiniteTracker to trainer.model and resolve it at every optimizer step end."""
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
        def on_step_end(self, args, state, control, **kwargs):
            tracker.resolve(int(state.global_step))

    trainer.add_callback(_UnslothNonFiniteCallback())
    return tracker
