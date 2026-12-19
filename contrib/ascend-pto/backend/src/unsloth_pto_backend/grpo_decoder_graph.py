"""Exact-length W8 Qwen3 generation decoder graphs; original prefill/sampling/training fallback."""

from pathlib import Path
from collections import Counter
import inspect, types, weakref, time, torch, torch_npu
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from torch.nn.modules import module as module_api
from torch.utils._python_dispatch import _get_current_dispatch_mode
from .grpo_decoder_runtime import Runtime, load
from .w8a16 import W8A16Linear, FrozenLinearFunction, _NO_GRAD_CONTEXT

_GLOBAL_HOOK_NAMES = tuple(
    k for k in vars(module_api) if k.startswith("_global_") and k.endswith("hooks")
)


class Controller:
    def __init__(
        self,
        model,
        backend,
        entry,
        *,
        token_only = False,
    ):
        config = model.config
        shape = (
            config.model_type,
            config.hidden_size,
            config.intermediate_size,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            getattr(config, "head_dim", 128),
            config.vocab_size,
        )
        if shape not in (
            ("qwen3", 1024, 3072, 28, 16, 8, 128, 151936),
            ("qwen3", 2048, 6144, 28, 16, 8, 128, 151936),
        ):
            raise ValueError("selected0.6B/1.7B W8 Qwen3 full graph geometry only")
        self.model = model
        self.decoder = model.get_base_model().model
        self.backend = backend
        self.entry = Path(entry)
        self.original = self.decoder.forward
        self.original_restore = backend.restore
        self.counts = Counter()
        self.bundles = {}
        self.runtime = None
        self.closed = False
        self.token = None
        self.state = None
        self.current_cache = None
        self.last_key_length = None
        self.first_call = None
        self.modules = ()
        self.w8 = ()
        self.linear = torch.nn.functional.linear
        self.quant = torch_npu.npu_weight_quant_batchmatmul
        self.generate_tokens = None
        self._had_backend_restore_override = "restore" in vars(backend)
        self.native = load(
            "_pto_live_admission_v1",
            self.entry / "build/live-admission-v1/_pto_live_admission_v1.so",
        )
        self.state_native = load(
            "_pto_model_state_v1", self.entry / "build/model-state-v1/_pto_model_state_v1.so"
        )

        def forward(
            module,
            input_ids = None,
            attention_mask = None,
            position_ids = None,
            past_key_values = None,
            inputs_embeds = None,
            use_cache = None,
            cache_position = None,
            **kwargs,
        ):
            return self.forward(
                input_ids,
                attention_mask,
                position_ids,
                past_key_values,
                inputs_embeds,
                use_cache,
                cache_position,
                kwargs,
            )

        self._had_forward_override = "forward" in vars(self.decoder)
        self.wrapper = types.MethodType(forward, self.decoder)
        self.decoder.forward = self.wrapper
        if token_only:
            from unsloth_pto_tokens._session import PrivateTokenGeneration
            try:
                self.generate_tokens = PrivateTokenGeneration(self)
            except BaseException:
                if self._had_forward_override:
                    self.decoder.forward = self.original
                else:
                    del self.decoder.forward
                raise

        def restore():
            if self.generate_tokens is None:
                self.close()
                return self.original_restore()
            return self.close(_restore_backend = True)

        try:
            backend.restore = restore
        except BaseException:
            if self.generate_tokens is not None:
                self.generate_tokens.detach()
            if self._had_forward_override:
                self.decoder.forward = self.original
            else:
                del self.decoder.forward
            raise

    def arm(self):
        self.modules = (
            (self.decoder, self.decoder.layers)
            + tuple(m for layer in self.decoder.layers for m in layer.modules())
            + (self.decoder.norm, self.decoder.rotary_emb)
        )
        self.w8 = tuple(m for m in self.modules if type(m) is W8A16Linear)
        assert len(self.w8) == 196
        excluded = {
            m: tuple(k for k in ("calls", "grad_calls", "phase_calls") if k in m.__dict__)
            for m in self.w8
        }
        for m in self.modules:
            if "_pto_amp_input_cast_stats" in m.__dict__:
                excluded[m] = excluded.get(m, ()) + ("_pto_amp_input_cast_stats",)
            if "_gradient_checkpointing_func" in m.__dict__:
                if getattr(m, "gradient_checkpointing", False):
                    raise ValueError("generation capture requires checkpoint branch disabled")
                excluded[m] = excluded.get(m, ()) + ("_gradient_checkpointing_func",)
        self.state = self.state_native.capture(self.modules, self.decoder.config, excluded)
        classes = set(type(m) for m in self.modules) | {
            torch.Tensor,
            torch.nn.Parameter,
            type(self.decoder.config),
            Counter,
            type(_NO_GRAD_CONTEXT),
        }
        functions = set()

        def add(fn):
            if isinstance(fn, types.MethodType):
                fn = fn.__func__
            if not isinstance(fn, types.FunctionType) or fn in functions:
                return
            functions.add(fn)
            for v in fn.__defaults__ or ():
                if isinstance(v, types.FunctionType):
                    add(v)
            for cell in fn.__closure__ or ():
                try:
                    v = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(v, types.FunctionType):
                    add(v)

        for m in self.modules:
            add(m.forward)
            for v in m.__dict__.values():
                add(v)
        add(FrozenLinearFunction.forward)
        for cls in tuple(classes):
            for base in cls.__mro__:
                for value in vars(base).values():
                    if isinstance(value, (staticmethod, classmethod)):
                        value = value.__func__
                    add(value)
        self.token = self.native.capture_types(
            tuple(classes),
            tuple(functions),
            {
                torch.nn.Module: ("__init__", "__setstate__", "___needs_generation_tag_patch"),
                torch.Tensor: ("__slotnames__",),
            },
        )

    def valid(self):
        if (
            self.closed
            or self.decoder.forward is not self.wrapper
            or self.backend.phase_name != "generation"
            or torch.nn.functional.linear is not self.linear
            or torch_npu.npu_weight_quant_batchmatmul is not self.quant
        ):
            return False
        if not self.native.valid_types(self.token) or not self.state_native.valid(self.state):
            return False
        if self.generate_tokens is not None:
            return not self.generate_tokens.has_hooks()
        return not any(getattr(module_api, key) for key in _GLOBAL_HOOK_NAMES)

    def prepare(self, processed, tokenizer, options):
        lengths = [
            len(
                tokenizer(
                    r["prompt"],
                    add_special_tokens = False,
                    truncation = True,
                    max_length = options.max_prompt_length,
                )["input_ids"]
            )
            for r in processed
        ]
        first = tokenizer(processed[0]["prompt"], add_special_tokens = False)["input_ids"][0]
        return self.prepare_token_range(
            min(lengths) + 1, max(lengths) + options.max_completion_length, first
        )

    def prepare_token_range(self, min_key_length, max_key_length, first_token):
        from contextlib import nullcontext
        session = self.generate_tokens
        with session.maintenance() if session is not None else nullcontext():
            if self.closed or self.runtime is not None:
                raise RuntimeError("decoder must be fresh to prepare")
            if not (
                type(min_key_length) is int
                and type(max_key_length) is int
                and 2 <= min_key_length <= max_key_length <= 768
            ):
                raise ValueError("unsupported exact key lengths")
            if (
                type(first_token) is not int
                or not 0 <= first_token < self.decoder.config.vocab_size
            ):
                raise ValueError("vocabulary token required")
            self.min_key_length = min_key_length
            self.max_key_length = max_key_length
            if session is not None and session.has_hooks():
                self.counts["private_prepare_skipped_hooks"] += 1
                self.preparation_seconds = 0.0
                self.preparation_w8_python_calls = 0
                return False
            was_checkpoint = self.model.is_gradient_checkpointing
            primary = None
            try:
                if was_checkpoint:
                    self.model.gradient_checkpointing_disable()
                start = time.perf_counter()
                before = sum(m.calls for m in self.model.modules() if type(m) is W8A16Linear)
                with (
                    torch.no_grad(),
                    torch.autocast("npu", enabled = False),
                    self.backend.phase("generation"),
                ):
                    # Retain the provisional owner before its constructor can mutate the backend
                    # or allocate/queue work. A partial initialization is never published ready.
                    self.runtime = Runtime.__new__(Runtime)
                    Runtime.__init__(
                        self.runtime,
                        self.model,
                        self.backend,
                        self.entry,
                        self.entry,
                        self.max_key_length,
                    )
                    for pair in self.runtime.kv:
                        for t in pair:
                            t.zero_()
                    ids = torch.full((4, 1), first_token, device = "npu", dtype = torch.long)
                    embedding = self.decoder.embed_tokens
                    # Preparing the synthetic capture input is outside public generation.
                    # Ordinary embedding __call__ still runs on prefill and every real replay.
                    x = (
                        embedding.forward(ids)
                        if session is not None and type(embedding) is torch.nn.Embedding
                        else embedding(ids)
                    ).detach()
                    for length in range(self.min_key_length, self.max_key_length + 1):
                        past = tuple(
                            tuple(t.narrow(2, 0, length - 1) for t in pair)
                            for pair in self.runtime.kv
                        )
                        position = torch.full((4, 1), length - 1, device = "npu", dtype = torch.long)
                        cos, sin = self.decoder.rotary_emb(x, position)
                        self.bundles[length] = self.runtime.capture(x, past, cos, sin)
                        self.counts["prepared_exact_key_lengths"] += 1
                    self.arm()
                torch.npu.synchronize()
                self.preparation_seconds = time.perf_counter() - start
                self.preparation_w8_python_calls = (
                    sum(m.calls for m in self.model.modules() if type(m) is W8A16Linear) - before
                )
            except BaseException as error:
                primary = error
                if session is not None:
                    session._quarantine()
                raise
            finally:
                if was_checkpoint:
                    try:
                        self.model.gradient_checkpointing_enable()
                    except BaseException as error:
                        if session is not None:
                            session._quarantine()
                        if primary is None:
                            raise
                        primary.add_note(f"gradient checkpoint restoration also failed: {error!r}")
            if session is not None:
                session.ready = True
            return True

    def fallback(self, ids, mask, pos, past, embeds, use_cache, cache_pos, kwargs):
        self.current_cache = None
        self.last_key_length = None
        self.counts[
            "generation_fallback_calls"
            if self.backend.phase_name == "generation"
            else "policy_reference_original_calls"
        ] += 1
        return self.original(
            input_ids = ids,
            attention_mask = mask,
            position_ids = pos,
            past_key_values = past,
            inputs_embeds = embeds,
            use_cache = use_cache,
            cache_position = cache_pos,
            **kwargs,
        )

    def forward(self, ids, mask, pos, past, embeds, use_cache, cache_pos, kwargs):
        fallback = lambda: self.fallback(ids, mask, pos, past, embeds, use_cache, cache_pos, kwargs)
        if self.generate_tokens is not None and not self.generate_tokens.owns(past):
            if self.generate_tokens.is_private(past):
                raise ValueError("private decoder cache belongs to another generation")
            with self.generate_tokens.lock:
                if self.generate_tokens.failed:
                    raise RuntimeError("quarantined private decoder; restart the worker")
                if self.generate_tokens.maintaining:
                    raise RuntimeError("decoder preparation or shutdown is in progress")
                self.counts["private_original_decoder_calls"] += 1
                return self.original(
                    input_ids = ids,
                    attention_mask = mask,
                    position_ids = pos,
                    past_key_values = past,
                    inputs_embeds = embeds,
                    use_cache = use_cache,
                    cache_position = cache_pos,
                    **kwargs,
                )
        if self.backend.phase_name != "generation" or torch.is_grad_enabled():
            return fallback()
        if (
            self.first_call is None
            and isinstance(ids, torch.Tensor)
            and ids.ndim == 2
            and ids.shape[1] == 1
        ):
            self.first_call = {
                "shape": list(ids.shape),
                "use_cache": use_cache,
                "config_cache": self.decoder.config.use_cache,
                "checkpoint": self.decoder.gradient_checkpointing,
                "kwargs": {k: str(type(v)) for k, v in kwargs.items()},
                "valid_types": self.native.valid_types(self.token),
                "valid_fields": self.state_native.valid(self.state),
            }
        if (
            self.closed
            or self.runtime is None
            or type(ids) is not torch.Tensor
            or tuple(ids.shape) != (4, 1)
            or ids.device.type != "npu"
            or embeds is not None
            or type(past) is not DynamicCache
            or use_cache is not True
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled("npu")
            or torch._C._are_functorch_transforms_active()
            or torch._C._get_tracing_state() is not None
            or torch._C._is_torch_function_mode_enabled()
            or _get_current_dispatch_mode() is not None
        ):
            return fallback()
        if any(
            k
            not in (
                "output_attentions",
                "output_hidden_states",
                "return_dict",
                "num_items_in_batch",
            )
            or (
                k in ("output_attentions", "output_hidden_states")
                and v is not None
                and v is not False
            )
            or (k == "return_dict" and v is False)
            or (k == "num_items_in_batch" and v is not None)
            for k, v in kwargs.items()
        ):
            return fallback()
        n = past.get_seq_length()
        length = n + 1
        b = self.bundles.get(length)
        if (
            b is None
            or len(past.layers) != 28
            or any(type(layer) is not DynamicLayer for layer in past.layers)
        ):
            return fallback()
        if mask is not None:
            if (
                type(mask) is not torch.Tensor
                or tuple(mask.shape) != (4, length)
                or not all(v == 1 for row in mask.detach().cpu().tolist() for v in row)
            ):
                return fallback()
        if pos is None:
            pos = torch.full((4, 1), n, device = ids.device, dtype = torch.long)
        if (
            type(pos) is not torch.Tensor
            or tuple(pos.shape) not in ((1, 1), (4, 1))
            or any(v != n for row in pos.detach().cpu().tolist() for v in row)
        ):
            return fallback()
        if cache_pos is not None and (
            type(cache_pos) is not torch.Tensor
            or tuple(cache_pos.shape) != (1,)
            or cache_pos.item() != n
        ):
            return fallback()
        if not self.valid():
            self.counts["live_admission_fallbacks"] += 1
            if not hasattr(self, "first_admission_failure"):
                self.first_admission_failure = {
                    "types": self.native.valid_types(self.token),
                    "fields": self.state_native.diagnose(self.state),
                }
            return fallback()
        # All original local/global hooks in captured layers were empty at prepare;
        # the complete dictionaries remain live-checked. Embedding executes normally.
        x = self.decoder.embed_tokens(ids)
        cos, sin = self.decoder.rotary_emb(x, pos)
        if cos.shape[0] == 1:
            cos = cos.expand(4, -1, -1).contiguous()
            sin = sin.expand(4, -1, -1).contiguous()
        values = tuple((layer.keys, layer.values) for layer in past.layers)
        if any(
            type(t) is not torch.Tensor
            or tuple(t.shape) != (4, 8, n, 128)
            or t.dtype != torch.bfloat16
            or t.device != x.device
            or t.is_inference()
            for pair in values
            for t in pair
        ):
            return fallback()
        same = (
            self.generate_tokens is None
            and self.current_cache is not None
            and self.current_cache() is past
            and self.last_key_length == n
        )
        if same:
            same = all(
                t.data_ptr() == owned.data_ptr() and t.stride() == owned.narrow(2, 0, n).stride()
                for pair, own in zip(values, self.runtime.kv)
                for t, owned in zip(pair, own)
            )
        if not same:
            self.backend.drain()
            self.runtime.seed(x, values, cos, sin)
            self.counts["live_rollout_kv_initializations"] += 1
        else:
            self.runtime.x.copy_(x)
            self.runtime.cos.copy_(cos)
            self.runtime.sin.copy_(sin)
        b["graph"].replay()
        self.runtime.check(b)
        self.state_native.record_generation(self.w8)
        for layer, pair in zip(past.layers, self.runtime.kv):
            keys, values = (t.narrow(2, 0, length) for t in pair)
            if self.generate_tokens is not None:
                # An externally accessible model can expose cache tensors. Its graph
                # workspace must not alias anything accessible to another caller.
                keys, values = keys.clone(), values.clone()
            layer.keys, layer.values = keys, values
        self.current_cache = weakref.ref(past)
        self.last_key_length = length
        self.counts["actual_decode_graph_replays"] += 1
        return BaseModelOutputWithPast(last_hidden_state = b["hidden"].clone(), past_key_values = past)

    def summary(self):
        return dict(
            counts = dict(self.counts),
            prepared_key_range = [self.min_key_length, self.max_key_length],
            preparation_seconds = self.preparation_seconds,
            preparation_w8_python_calls = self.preparation_w8_python_calls,
            first_decode_call = self.first_call,
            original_sampling_and_natural_eos = True,
            closed = self.closed,
            first_admission_failure = getattr(self, "first_admission_failure", None),
        )

    def close(self, *, _restore_backend = False):
        from contextlib import nullcontext
        session = self.generate_tokens
        with session.maintenance() if session is not None else nullcontext():
            if session is not None:
                session.ready = False
            try:
                if not self.closed:
                    if self.runtime is not None:
                        self.runtime.close()
                    if self.token is not None:
                        self.native.close_types(self.token)
                    if self.state is not None:
                        self.state_native.close(self.state)
                    if (
                        session is not None
                        and self.runtime is not None
                        and hasattr(self.runtime, "old_caps")
                    ):
                        self.backend.operators.host, self.backend.operators.cap = (
                            self.runtime.old_caps
                        )
                    self.bundles.clear()
                    self.modules = ()
                    self.w8 = ()
                    self.current_cache = None
                    if getattr(self, "_had_forward_override", True):
                        self.decoder.forward = self.original
                    else:
                        del self.decoder.forward
                    if session is not None:
                        self.runtime = None
                    self.closed = True
                if _restore_backend:
                    self.original_restore()
                    if getattr(self, "_had_backend_restore_override", True):
                        self.backend.restore = self.original_restore
                    else:
                        del self.backend.restore
                if session is not None:
                    session.detach()
            except BaseException:
                if session is not None:
                    session._quarantine()
                raise
