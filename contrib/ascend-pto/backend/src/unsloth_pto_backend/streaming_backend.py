"""Scoped Qwen3 integration with compact training masks and explicit decode path."""

from pathlib import Path
from collections import Counter
from contextlib import contextmanager
import inspect, math, sys, weakref
import torch
from .general_streaming_runtime import Runtime


class MaskVersion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, mask):
        ctx.save_for_backward(mask)
        return out

    @staticmethod
    def backward(ctx, dy):
        _ = ctx.saved_tensors
        return dy, None


class Backend:
    def __init__(
        self,
        model,
        stage,
        runtime,
        grpo = False,
    ):
        self.qkv_host = None
        self.rope = None
        self.phase_name = "policy"
        self.fixed = None
        self.decode_runtime = None
        self.counts = Counter()
        self.layer_counts = Counter()
        self.shape_counts = Counter()
        self.originals = []
        self.mask_cache = {}
        self.runtime = Runtime(stage, stage)
        family = model.config.model_type
        names = {
            "qwen3": ("Qwen3DecoderLayer", "Qwen3Model"),
            "qwen2": ("Qwen2DecoderLayer", "Qwen2Model"),
            "llama": ("LlamaDecoderLayer", "LlamaModel"),
        }
        if family not in names:
            raise ValueError("unsupported streaming architecture")
        head_dim = (
            getattr(model.config, "head_dim", None)
            or model.config.hidden_size // model.config.num_attention_heads
        )
        qwen2_decode = (
            family == "qwen2"
            and model.config.num_attention_heads == 12
            and model.config.num_key_value_heads == 2
            and head_dim == 128
        )
        d64_decode = head_dim == 64 and (
            (
                family == "qwen2"
                and (model.config.num_attention_heads, model.config.num_key_value_heads) == (14, 2)
            )
            or (
                family == "llama"
                and (model.config.num_attention_heads, model.config.num_key_value_heads)
                in ((9, 3), (15, 5))
            )
        )
        if grpo and family != "qwen3" and not (qwen2_decode or d64_decode):
            raise ValueError("This architecture/geometry PTO decode is not yet qualified")
        layer_name, model_name = names[family]
        layers = [m for m in model.modules() if type(m).__name__ == layer_name]
        if len(layers) != model.config.num_hidden_layers:
            raise ValueError("dense geometry/layer coverage mismatch")
        if grpo and (
            qwen2_decode
            or d64_decode
            or (
                family == "qwen3"
                and model.config.num_attention_heads in (16, 32, 40, 64)
                and model.config.num_key_value_heads == 8
            )
        ):
            from .decode_attention import DecodeRuntime
            self.decode_runtime = DecodeRuntime(stage, head_dim = head_dim)
        namespaces = {}
        mask_namespaces = {}
        for layer in layers:
            fn = inspect.unwrap(
                getattr(layer.self_attn.forward, "__func__", layer.self_attn.forward)
            )
            ns = fn.__globals__
            if "eager_attention_forward" in ns:
                namespaces[id(ns)] = ns
        for module in model.modules():
            if type(module).__name__ == model_name:
                fn = inspect.unwrap(getattr(module.forward, "__func__", module.forward))
                ns = fn.__globals__
                if "create_causal_mask" in ns:
                    mask_namespaces[id(ns)] = ns
        if not namespaces or not mask_namespaces:
            raise RuntimeError("scoped dense attention/mask hooks not located")
        self.native_attention = next(iter(namespaces.values()))["eager_attention_forward"]
        try:
            if family in ("qwen2", "llama") or (family == "qwen3" and not grpo):
                from .rope_runtime import Runtime as RopeRuntime
                self.rope = RopeRuntime(stage)
                for ns in namespaces.values():
                    old = ns.get("apply_rotary_pos_emb")
                    if old is None:
                        raise RuntimeError("Dense rotary hook not found")
                    self.originals.append((ns, "apply_rotary_pos_emb", old))
                    ns["apply_rotary_pos_emb"] = self._rope_factory(old)
            for ns in namespaces.values():
                self.originals.append(
                    (ns, "eager_attention_forward", ns["eager_attention_forward"])
                )
                ns["eager_attention_forward"] = self.attention
            for ns in mask_namespaces.values():
                old = ns["create_causal_mask"]
                self.originals.append((ns, "create_causal_mask", old))
                ns["create_causal_mask"] = self._mask_factory(old)
            from .grpo_decoder_runtime import load

            native_operators = load(
                "_unsloth_decoder_native_operators",
                Path(stage) / "operators-v1/source/native_operators.py",
            )
            Operators, install = native_operators.Runtime, native_operators.install
            self.operators = Operators("v17", host_build = "native-v3", queue_build = "queue-v1")
            self.operators.use_provider = lambda: self.phase_name != "reference"
            self.restore_operators, self.coverage = install(
                model, self.operators, groups = ["norm", "mlp"]
            )
            self.qkv = None
            self.qknorm = None
            if (
                grpo
                and family == "qwen3"
                and self.decode_runtime is not None
                and model.config.num_key_value_heads == 8
                and (
                    model.config.hidden_size,
                    model.config.num_attention_heads,
                    model.config.num_hidden_layers,
                )
                in ((1024, 16, 28), (2048, 16, 28), (2560, 32, 36), (4096, 32, 36), (5120, 40, 40))
            ):
                from .qknorm_rope_runtime import Runtime as QKNorm
                self.qknorm = QKNorm(model, self, stage)
            if family in ("qwen2", "llama") or (family == "qwen3" and not grpo):
                from .qkv_host_runtime import Runtime as QKVHost
                self.qkv_host = QKVHost(
                    Path(stage) / "build/qkv-host-v1/_pto_qkv_host_v1.so",
                    Path(stage) / "build/qkv-host-v1/manifest.json",
                    self,
                )
                self.qkv_host.install(model)
        except BaseException:
            for ns, key, old in reversed(self.originals):
                ns[key] = old
            raise

    def _rope_factory(self, original):
        def rotary(
            q,
            k,
            cos,
            sin,
            position_ids = None,
            unsqueeze_dim = 1,
        ):
            if self.phase_name == "reference":
                return original(q, k, cos, sin, position_ids, unsqueeze_dim)
            if unsqueeze_dim != 1:
                raise ValueError("PTO RoPE requires BHSD inputs")
            out = self.rope.apply(q, k, cos, sin)
            self.counts["pto_rope_calls"] += 1
            return out

        return rotary

    @contextmanager
    def phase(self, name):
        if name not in ("policy", "generation", "reference"):
            raise ValueError("unknown phase")
        old = self.phase_name
        self.phase_name = name
        try:
            yield
        finally:
            self.phase_name = old

    def _intervals(self, mask, b, s):
        if mask is None:
            return None
        if type(mask) is not torch.Tensor or mask.ndim != 2 or tuple(mask.shape) != (b, s):
            raise ValueError(
                "streaming requires compact [B,S] padding mask; additive masks unsupported"
            )
        cached = self.mask_cache.get(id(mask))
        if cached and cached[0]() is mask and cached[1] == mask._version and cached[2] == (b, s):
            return cached[3]
        rows = mask.detach().cpu().tolist()
        spans = []
        for row in rows:
            if any(x not in (0, 1) for x in row):
                raise ValueError("binary padding required")
            nonzero = [i for i, x in enumerate(row) if x]
            a, z = (nonzero[0], nonzero[-1] + 1) if nonzero else (0, 0)
            if sum(row) != z - a:
                raise ValueError("padding must be one contiguous valid interval")
            spans.append((a, z))
        intervals = None if all(x == (0, s) for x in spans) else tuple(spans)
        if len(self.mask_cache) >= 32:
            self.mask_cache.clear()
        self.mask_cache[id(mask)] = (weakref.ref(mask), mask._version, (b, s), intervals)
        self.counts["compact_mask_validations"] += 1
        return intervals

    def _mask_factory(self, original):
        def create(*args, **kwargs):
            if self.phase_name == "reference":
                return original(*args, **kwargs)
            bound = inspect.signature(original).bind(*args, **kwargs).arguments if args else kwargs
            past = bound.get("past_key_values")
            if past is not None and past.get_seq_length() > 0:
                self.counts["native_cached_mask_calls"] += 1
                return original(*args, **kwargs)
            if (
                bound.get("or_mask_function") is not None
                or bound.get("and_mask_function") is not None
            ):
                raise ValueError("custom masking unsupported")
            embeds = bound.get("input_embeds")
            mask = bound.get("attention_mask")
            if embeds is None:
                raise ValueError("missing self-attention shape")
            b, s = embeds.shape[:2]
            intervals = self._intervals(mask, b, s)
            pos = bound.get("position_ids")
            if pos is not None and s > 1:
                positions = pos.detach().cpu().tolist()
                for batch, (a, z) in enumerate(intervals or [(0, s)] * b):
                    row = positions[0 if len(positions) == 1 else batch][a:z]
                    if any(y != x + 1 for x, y in zip(row, row[1:])):
                        raise ValueError("packed/reset position masks unsupported")
            self.counts["compact_causal_mask_calls"] += 1
            return mask

        return create

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        self.shape_counts[
            (self.phase_name, bool(torch.is_grad_enabled()), tuple(q.shape), tuple(k.shape))
        ] += 1
        if self.phase_name == "reference":
            self.counts["native_reference_attention_calls"] += 1
            return self.native_attention(module, q, k, v, mask, *args, **kwargs)
        if (
            args
            or kwargs.get("dropout", 0) != 0
            or kwargs.get("sliding_window") is not None
            or kwargs.get("output_attentions", False)
        ):
            raise ValueError("unsupported streaming attention options")
        d = q.shape[-1]
        if (
            d not in (64, 128)
            or abs(float(kwargs.get("scaling", 1 / math.sqrt(d))) - 1 / math.sqrt(d)) > 1e-12
        ):
            raise ValueError("attention head scale mismatch")
        if q.shape[2] != k.shape[2]:
            if self.phase_name != "generation" or q.shape[2] != 1:
                raise ValueError("unsupported non-self attention")
            if self.decode_runtime is None:
                self.counts["explicit_native_decode_geometry_calls"] += 1
                return self.native_attention(module, q, k, v, mask, **kwargs)
            out = self.decode_runtime.decode(q, k, v, mask)
            self.counts["pto_generation_decode_calls"] += 1
        else:
            intervals = self._intervals(mask, q.shape[0], q.shape[2])
            out = self.runtime.attention(q, k, v, intervals)
            if mask is not None:
                out = MaskVersion.apply(out, mask)
            self.counts["streaming_attention_calls"] += 1
        self.layer_counts[int(module.layer_idx)] += 1
        return out.transpose(1, 2).contiguous(), None

    def drain(self):
        if self.rope:
            self.rope.drain()
        if self.qkv:
            self.qkv.drain()
        self.runtime.drain()
        self.operators.drain()
        if self.decode_runtime:
            self.decode_runtime.drain()
        if self.qknorm:
            self.qknorm.drain()
        self.mask_cache.clear()

    def summary(self):
        return dict(
            qkv_host = self.qkv_host.summary() if self.qkv_host else None,
            rope = self.rope.summary() if self.rope else None,
            qkv = self.qkv.summary() if self.qkv else None,
            qknorm = self.qknorm.summary() if self.qknorm else None,
            shape_histogram = [
                dict(phase = k[0], grad_enabled = k[1], q_shape = k[2], k_shape = k[3], count = v)
                for k, v in self.shape_counts.items()
            ],
            attention = self.runtime.summary(),
            decode = self.decode_runtime.summary() if self.decode_runtime else None,
            operators = self.operators.summary(),
            counts = dict(self.counts),
            layer_counts = dict(self.layer_counts),
            operator_modules = self.coverage,
            fixed_fast_path = "streaming",
            decode_policy = "PTO D128 KV8/G2,4,5,8 or KV2/G6; D64 KV2/G7 or KV3,5/G3; reference uses native eager",
        )

    def restore(self):
        if self.qkv_host:
            self.qkv_host.restore()
        self.drain()
        if self.qknorm:
            self.qknorm.restore()
        if self.qkv:
            self.qkv.restore()
        self.restore_operators()
        for ns, key, old in reversed(self.originals):
            ns[key] = old
