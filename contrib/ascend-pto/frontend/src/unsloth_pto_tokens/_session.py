"""Opt-in, token-only HF generation for a prepared v79 Qwen3 graph controller."""

from contextlib import contextmanager
from functools import wraps
from threading import RLock, get_ident, local
from weakref import WeakSet

import torch
from torch.nn.modules import module as module_api
from transformers import DynamicCache, GenerationConfig, GenerationMixin, Qwen3ForCausalLM

# A closed interface prevents a caller from passing a callback, an external cache
# or a generation algorithm with different cache ownership.
# Retain graphs, cache views and their backend after a device/guard failure.
# The failed execution and any pending device owners die with the process.
_QUARANTINED = []

_PUBLIC_OPTIONS = frozenset(
    {
        "attention_mask",
        "generation_config",
        "max_new_tokens",
        "do_sample",
        "temperature",
        "top_p",
        "top_k",
        "eos_token_id",
        "pad_token_id",
        "bos_token_id",
        "disable_compile",
        "use_cache",
        "cache_implementation",
        "return_dict_in_generate",
    }
)
_CONFIG_FIELDS = _PUBLIC_OPTIONS | {
    "max_length",
    "transformers_version",
    "_from_model_config",
    "min_p",
    "repetition_penalty",
}
_HF_METHODS = (
    "_prepare_generation_config",
    "_prepare_cache_for_generation",
    "_sample",
    "prepare_inputs_for_generation",
    "_update_model_kwargs_for_generation",
    "_get_logits_processor",
    "_get_stopping_criteria",
)


class PrivateTokenGeneration:
    """Serialize opt-in calls. The owner cache exists only between entry and exit."""

    def __init__(self, controller):
        from ._registration import RegistrationHooks

        names = tuple(
            key for key in vars(module_api) if key.startswith("_global_") and key.endswith("hooks")
        )
        self.global_hooks = RegistrationHooks(module_api, names)
        self.controller = controller
        self.base = controller.model.get_base_model()
        self.lock = RLock()
        self.owner = None
        self.cache = None
        self.failed = False
        self.ready = controller.runtime is not None
        self.maintaining = False
        self.local = local()
        self.private_caches = WeakSet()
        self.original_generate = controller.model.generate
        self.original_base_generate = self.base.generate
        self.bindings = []
        self._bind_native_routes()

    def _bind_native_routes(self):
        # Start with an idle model during explicit controller construction.
        # Instance bindings intercept both normal PEFT and bare HF .generate.
        missing = object()
        models = [self.controller.model]
        if self.base is not self.controller.model:
            models.append(self.base)
        try:
            for model in models:
                previous = vars(model).get("generate", missing)
                original = model.generate
                if getattr(original, "_pto_generation_lease", False):
                    raise RuntimeError("this model already has a token controller")

                @wraps(original)
                def route(
                    *args,
                    _original = original,
                    **kwargs,
                ):
                    # Check before waiting too. An arriving native call may hold
                    # the active cache while another thread owns the model.
                    external = kwargs.get("past_key_values")
                    if self.is_private(external):
                        raise ValueError(
                            "private generation cache cannot be handed to another call"
                        )
                    with self.lock:
                        if self.maintaining:
                            raise RuntimeError("decoder preparation or shutdown is in progress")
                        if self.failed:
                            raise RuntimeError("private decoder quarantined; restart the worker")
                        old = getattr(self.local, "native", False)
                        self.local.native = True
                        try:
                            return _original(*args, **kwargs)
                        finally:
                            self.local.native = old

                route._pto_generation_lease = True
                model.generate = route
                self.bindings.append((model, route, previous, missing))
        except BaseException:
            self.detach()
            raise

    def detach(self):
        for model, bound, previous, missing in reversed(self.bindings):
            if vars(model).get("generate") is bound:
                if previous is missing:
                    delattr(model, "generate")
                else:
                    model.generate = previous
        self.bindings.clear()

    @contextmanager
    def maintenance(self):
        with self.lock:
            if self.owner is not None or getattr(self.local, "native", False) or self.maintaining:
                raise RuntimeError(
                    "cannot change a model from within its active generation or maintenance"
                )
            if self.failed:
                raise RuntimeError(
                    "quarantined private decoder; retain graph owners until worker exit"
                )
            self.maintaining = True
            try:
                yield
            finally:
                self.maintaining = False

    def is_private(self, cache):
        return type(cache) is DynamicCache and cache in self.private_caches

    def _standard_wrapper(self):
        from peft import PeftModelForCausalLM

        outer = self.controller.model
        if type(outer) is not PeftModelForCausalLM:
            return False
        return (
            getattr(self.original_generate, "__func__", None) is PeftModelForCausalLM.generate
            and getattr(self.original_base_generate, "__func__", None) is GenerationMixin.generate
            and getattr(outer.prepare_inputs_for_generation, "__func__", None)
            is PeftModelForCausalLM.prepare_inputs_for_generation
            and outer.generation_config is self.base.generation_config
            and not outer.active_peft_config.is_prompt_learning
            and getattr(outer.active_peft_config, "peft_type", None) == "LORA"
            and not getattr(outer.active_peft_config, "alora_invocation_tokens", None)
        )

    def has_hooks(self):
        if not self.global_hooks.valid():
            return True
        from ._official_hooks import supported_hook

        outer = self.controller.model
        for module in outer.modules():
            for registry in (
                "_forward_pre_hooks",
                "_forward_hooks",
                "_backward_pre_hooks",
                "_backward_hooks",
            ):
                for key, hook in getattr(module, registry).items():
                    if not supported_hook(outer, self.base, module, registry, key, hook):
                        return True
        return False

    def owns(self, cache):
        return (
            self.owner == get_ident()
            and self.cache is not None
            and cache is self.cache
            and not getattr(self.local, "native", False)
        )

    def _supported_inputs(self, ids, mask):
        return (
            type(ids) is torch.Tensor
            and ids.device.type == "npu"
            and ids.device.index == 0
            and ids.dtype == torch.long
            and ids.ndim == 2
            and ids.shape[0] == 4
            and ids.shape[1] > 0
            and type(mask) is torch.Tensor
            and mask.device == ids.device
            and mask.shape == ids.shape
            and mask.dtype in (torch.long, torch.bool)
            and bool(mask.eq(1).all().item())
        )

    def _configuration(self, ids, kwargs):
        c = self.controller
        if (
            self.failed
            or not self.ready
            or c.closed
            or c.runtime is None
            or set(kwargs) - _PUBLIC_OPTIONS
            or type(self.base) is not Qwen3ForCausalLM
            or not self._standard_wrapper()
            or self.has_hooks()
            or not self._supported_inputs(ids, kwargs.get("attention_mask"))
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled(ids.device.type)
            or type(self.base.lm_head) is not torch.nn.Linear
            or "forward" in vars(self.base.lm_head)
        ):
            return None
        if any(
            getattr(getattr(self.base, name), "__func__", None)
            is not getattr(GenerationMixin, name)
            for name in _HF_METHODS
        ):
            return None
        if any(name in vars(self.base) for name in (*_HF_METHODS, "forward")):
            return None
        requested = kwargs.get("generation_config")
        if (requested is not None and type(requested) is not GenerationConfig) or type(
            self.base.generation_config
        ) is not GenerationConfig:
            return None
        opts = {k: v for k, v in kwargs.items() if k not in ("generation_config", "attention_mask")}
        config, unused = GenerationMixin._prepare_generation_config(self.base, requested, **opts)
        defaults = GenerationConfig().to_dict()
        if unused or any(
            k not in _CONFIG_FIELDS and value != defaults.get(k)
            for k, value in config.to_dict().items()
        ):
            return None
        if (
            config.return_dict_in_generate
            or not config.use_cache
            or config.cache_implementation not in (None, "dynamic")
            or type(config.max_new_tokens) is not int
            or config.max_new_tokens < 2
            or ids.shape[1] + 1 < c.min_key_length
            or ids.shape[1] + config.max_new_tokens > c.max_key_length
        ):
            return None
        return config

    def _quarantine(self):
        if not self.failed:
            self.failed = True
            self.ready = False
            _QUARANTINED.append((self.controller, self.cache))

    def _synchronize(self):
        torch.npu.synchronize(0)

    def __call__(self, input_ids, **kwargs):
        with self.lock:
            c = self.controller
            if self.maintaining:
                raise RuntimeError("decoder preparation or shutdown is in progress")
            if self.failed:
                raise RuntimeError(
                    "private decoder quarantined after a failed execution; restart the worker"
                )
            if self.owner is not None or getattr(self.local, "native", False):
                return c.model.generate(input_ids, **kwargs)
            config = self._configuration(input_ids, kwargs)
            if config is None:
                c.counts["private_native_fallbacks"] += 1
                return c.model.generate(input_ids, **kwargs)
            cache = DynamicCache(config = self.base.config)
            # HF forbids passing both an explicit cache and cache_implementation.
            # _prepare_generation_config produced a copy, so the caller's settings survive.
            config.cache_implementation = None
            self.private_caches.add(cache)
            self.owner, self.cache = get_ident(), cache
            primary_error = None
            try:
                with torch.no_grad(), c.backend.phase("generation"):
                    output = GenerationMixin.generate(
                        self.base,
                        input_ids,
                        attention_mask = kwargs["attention_mask"],
                        generation_config = config,
                        use_model_defaults = False,
                        past_key_values = cache,
                    )
                    if type(output) is not torch.Tensor or output.dtype != torch.long:
                        raise RuntimeError("token-only generation contract violated")

            except BaseException as error:
                primary_error = error
                self._quarantine()
                raise
            finally:
                try:
                    self._synchronize()
                except BaseException as cleanup_error:
                    self._quarantine()
                    if primary_error is None:
                        raise
                    primary_error.add_note(
                        f"Private decoder synchronization also failed: {cleanup_error!r}"
                    )
                finally:
                    self.owner = self.cache = None
                    c.current_cache = c.last_key_length = None
            c.counts["private_token_calls"] += 1
            return output
