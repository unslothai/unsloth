"""Opt-in generation Q/K norm+RoPE hook; caller owns and drains the native queue.

No installation at import time. Train mode is allowed only within no-grad generation; Q/K norm and RoPE have no train/eval branch, and projections/attention retain their original training behavior. Exact attention source is checked before rewriting
only the Q/K normalization and RoPE expressions. Cache and attention code remain
from the inspected installed Transformers source.
"""

import ast
import hashlib
import inspect
import textwrap
import types
from collections import Counter

# Filled from the inspected local Qwen3Attention.forward AST, not a package version.
EXPECTED_FORWARD_AST = "7cb8283c1bc2ae126e84620f45cc6c238278f943aeaaaec2e2300baf08bbbcd1"


def _normalized(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))))
    node = tree.body[0]
    node.decorator_list = []
    return tree, node, hashlib.sha256(ast.dump(node, include_attributes = False).encode()).hexdigest()


def install(model, backend, host, cap):
    import torch
    from torch.nn.modules import module as module_hooks

    records = []
    counts = Counter()
    modules = [m for m in model.modules() if type(m).__name__ == "Qwen3Attention"]
    if len(modules) != model.config.num_hidden_layers:
        raise ValueError("Qwen3 attention module count disagrees with configuration")

    def hooked(m):
        return any(
            getattr(m, name, {})
            for name in (
                "_forward_hooks",
                "_forward_pre_hooks",
                "_backward_hooks",
                "_backward_pre_hooks",
            )
        )

    def eligible(m, hidden, positions, kwargs, norms):
        if backend.phase_name != "generation" or torch.is_grad_enabled():
            return False
        if "past_key_value" in kwargs or tuple(hidden.shape[:2]) != (4, 1) or hidden.ndim != 3:
            return False
        if hidden.dtype != torch.bfloat16 or hidden.device.type != "npu" or hidden.is_inference():
            return False
        if (
            m.head_dim != 128
            or m.config.num_attention_heads not in (16, 32, 40)
            or m.config.num_key_value_heads != 8
        ):
            return False
        if not isinstance(positions, (tuple, list)) or len(positions) != 2:
            return False
        if any(hooked(x) for x in (m.q_norm, m.k_norm, m.q_proj, m.k_proj, m.v_proj)):
            return False
        if any(
            getattr(module_hooks, name, {})
            for name in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
            )
        ):
            return False
        if m.q_norm.forward != norms[0] or m.k_norm.forward != norms[1]:
            return False
        if m.q_norm.variance_epsilon != m.k_norm.variance_epsilon:
            return False
        values = (m.q_norm.weight, m.k_norm.weight, *positions)
        return (
            all(
                v.dtype == torch.bfloat16
                and v.device == hidden.device
                and v.is_contiguous()
                and not v.requires_grad
                and not v.is_inference()
                and v.data_ptr() % 32 == 0
                for v in values
            )
            and tuple(positions[0].shape) in ((1, 1, 128), (4, 1, 128))
            and positions[1].shape == positions[0].shape
        )

    def pair(m, q, k, cos, sin):
        # Projections have already run once in their original Q,K,V order.
        # Any unexpected projection layout falls back locally without rerunning them.
        if (
            tuple(q.shape) != (4, 1, m.config.num_attention_heads, 128)
            or tuple(k.shape) != (4, 1, 8, 128)
            or any(not x.is_contiguous() or x.data_ptr() % 32 for x in (q, k))
        ):
            counts["projection_layout_fallback"] += 1
            normq = m.q_norm(q).transpose(1, 2)
            normk = m.k_norm(k).transpose(1, 2)
            return module_namespaces[id(m)]["apply_rotary_pos_emb"](normq, normk, cos, sin)
        qo, ko, publication = host.qknorm_rope(
            cap, q, k, m.q_norm.weight, m.k_norm.weight, cos, sin, m.q_norm.variance_epsilon
        )
        stream = torch.npu.current_stream(q.device)
        host.consume(cap, publication, stream.device.index, stream.stream_id, [qo, ko])
        counts["fused_pairs"] += 1
        return qo, ko

    module_namespaces = {}
    try:
        for m in modules:
            original = m.forward
            fn = inspect.unwrap(getattr(original, "__func__", original))
            tree, node, digest = _normalized(fn)
            if digest == "30713bfb46163c25742a5f0018e0df5084f253783b377eb6925b2650055c337a":
                # Fixed official wrapper delegates all arguments to this generated function.
                # Keep its V-to-Q dtype guard and the complete cache/attention tail.
                inner = inspect.unwrap(fn.__globals__["Qwen3Attention_forward"])
                tree, node, digest = _normalized(inner)
                if digest != "d1b59a3d723123b53be4280e5948e53fb44184087bbb518a50aa15629f6b8a6c":
                    raise ValueError(
                        "Official generated attention body differs from inspected source"
                    )
                fn = inner
                node.name = "forward"
            elif digest != EXPECTED_FORWARD_AST:
                raise ValueError("Attention forward differs from inspected source")
            norms = (m.q_norm.forward, m.k_norm.forward)
            if any(
                getattr(n, "__func__", n).__qualname__ != "install.<locals>.norm_forward"
                for n in norms
            ):
                raise ValueError("Expected retained PTO norm implementation")
            # The AST identity above gates these exact source edits.
            node.args.kwonlyargs.append(ast.arg(arg = "_pto_qkv_outputs"))
            node.args.kw_defaults.append(ast.Constant(value = None))
            source = ast.unparse(node)
            changes = {
                "self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)": "_pto_qkv_outputs[0].view(hidden_shape)",
                "self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)": "_pto_qkv_outputs[1].view(hidden_shape)",
                "self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)": "_pto_qkv_outputs[2].view(hidden_shape).transpose(1, 2)",
                "apply_rotary_pos_emb(query_states, key_states, cos, sin)": "_pto_pair(self, query_states, key_states, cos, sin)",
            }
            for old, new in changes.items():
                if source.count(old) != 1:
                    raise ValueError("Attention rewrite anchor changed")
                source = source.replace(old, new)
            namespace = dict(fn.__globals__)
            module_namespaces[id(m)] = fn.__globals__
            namespace["_pto_pair"] = pair
            # Resolve the live backend dispatcher; do not capture a stale global hook.
            namespace["eager_attention_forward"] = lambda *a, _ns = fn.__globals__, **kw: _ns[
                "eager_attention_forward"
            ](*a, **kw)
            exec(compile(source, __file__ + ":generated_forward", "exec"), namespace)
            selected = namespace["forward"]

            def forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values = None,
                cache_position = None,
                _original = original,
                _selected = selected,
                _norms = norms,
                **kwargs,
            ):
                if not eligible(self, hidden_states, position_embeddings, kwargs, _norms):
                    counts["original_fallback"] += 1
                    return _original(
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values = past_key_values,
                        cache_position = cache_position,
                        **kwargs,
                    )
                runtime = getattr(backend, "qkv", None)
                outputs = runtime.project(self, hidden_states) if runtime is not None else None
                if (
                    outputs is None
                    and runtime is None
                    and self.config.hidden_size in (1024, 2048, 2560, 4096, 5120)
                ):
                    # Explicit B4/S1/H16,H32,H40/KV8/D128 generation geometries.
                    # W8A16 4B uses original PEFT projections; BF16 retains packed runtime.
                    # Keep each live PEFT module's original projection implementation.
                    outputs = (
                        self.q_proj(hidden_states),
                        self.k_proj(hidden_states),
                        self.v_proj(hidden_states),
                    )
                    counts["original_projection_blocks"] += 1
                if outputs is None:
                    counts["qkv_original_fallback"] += 1
                    return _original(
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values = past_key_values,
                        cache_position = cache_position,
                        **kwargs,
                    )
                if runtime is not None:
                    counts["qkv_blocks"] += 1
                return _selected(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    past_key_values = past_key_values,
                    cache_position = cache_position,
                    _pto_qkv_outputs = outputs,
                    **kwargs,
                )

            records.append((m, original))
            m.forward = types.MethodType(forward, m)
    except BaseException:
        for m, original in reversed(records):
            m.forward = original
        raise

    def restore():
        host.drain(cap)
        for m, original in reversed(records):
            m.forward = original
        records.clear()
        module_namespaces.clear()

    return counts, restore
