"""Limit legacy attention and causal-mask hooks to the attached generation model."""

from contextlib import contextmanager
from contextvars import ContextVar
import sys

from .streaming_backend import Backend


_INHERITED = object()


class GenerationBackend(Backend):
    quarantined = []

    def __init__(self, model, stage):
        self._phase = ContextVar("unsloth_private_decoder_phase", default = "reference")
        self._attention_layers = frozenset(
            id(m) for m in model.modules() if type(m).__name__ == "Qwen3Attention"
        )
        self._model_ids = frozenset(
            id(m) for m in model.modules() if type(m).__name__ == "Qwen3Model"
        )
        self._original_attention_methods = [
            (m, vars(m).get("forward", _INHERITED))
            for m in model.modules()
            if id(m) in self._attention_layers
        ]
        try:
            super().__init__(model, stage, stage, grpo = True)
        except BaseException as primary:
            try:
                self._rollback_init()
            except BaseException as secondary:
                primary.add_note(f"Decoder initialization cleanup also failed: {secondary!r}")
                self.quarantined.append((self, model))
            raise
        self.phase_name = "reference"

    def _restore_attention_methods(self):
        for module, previous in reversed(self._original_attention_methods):
            current = vars(module).get("forward", _INHERITED)
            if current is previous:
                continue
            if previous is _INHERITED:
                del module.forward
            else:
                module.forward = previous

    def _rollback_init(self):
        # If a native owner cannot drain, keep all references and the factory lease.
        # The base constructor already restored its shared Python namespace hooks.
        for name in ("qknorm", "operators", "decode_runtime", "runtime"):
            runtime = getattr(self, name, None)
            if runtime is not None:
                runtime.drain()
        qknorm = getattr(self, "qknorm", None)
        if qknorm is not None:
            qknorm.restore()
        self._restore_attention_methods()
        uninstall = getattr(self, "restore_operators", None)
        if uninstall is not None:
            uninstall()

    def restore(self):
        super().restore()
        self._restore_attention_methods()

    @property
    def phase_name(self):
        return self._phase.get()

    @phase_name.setter
    def phase_name(self, value):
        self._phase.set(value)

    @contextmanager
    def phase(self, name):
        if name not in ("reference", "generation"):
            raise ValueError("decoder backend only supports reference and generation")
        token = self._phase.set(name)
        try:
            yield
        finally:
            self._phase.reset(token)

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        if self.phase_name != "generation" or id(module) not in self._attention_layers:
            return self.native_attention(module, q, k, v, mask, *args, **kwargs)
        return super().attention(module, q, k, v, mask, *args, **kwargs)

    def _mask_factory(self, original):
        generation_mask = super()._mask_factory(original)

        def scoped_mask(*args, **kwargs):
            # Pinned HF Qwen3Model.forward calls this module global directly.
            # Two distinct Qwen3 instances can deliberately share one config.
            if (
                self.phase_name != "generation"
                or id(sys._getframe(1).f_locals.get("self")) not in self._model_ids
            ):
                return original(*args, **kwargs)
            return generation_mask(*args, **kwargs)

        return scoped_mask
