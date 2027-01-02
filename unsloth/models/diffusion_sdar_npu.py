# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit graph replay for the frozen BF16 JetLM/SDAR-1.7B-Chat block runner.

    with SDARNPUGraphs() as graphs:
        text = FastDiffusionModel.generate_text(
            model, tokenizer, prompt=prompt, max_new_tokens=32, sdar_npu_graphs=graphs
        )

Use torch 2.6.0, torch-npu 2.6.0.post3 and Transformers 4.56.2 (tested on CANN 8.5).
Keep the unmodified model on one Ascend910_9362 and reserve that device for the session.
Only batch 1, block size 4 and up to 256 total tokens are supported.
Other requests use the regular sampler. A failed capture raises and disables reuse
until the session is closed. Check graphs.replays to tell if replay ran.
Capture is lazy and costs time and memory for each new (start, end) pair.
The regular sampler owns selection, stopping and the public return value.
"""

from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import threading

import torch

from .diffusion_infer import capture_lock

# The runner inlines the remote code's attention and residual order. Decline
# unrecognized revisions, even if they advertise the same configuration.
# JetLM/SDAR-1.7B-Chat 14fcc4b796f05b9a11aa565b2353199af757d079
_MODELING = "1b274a20da0952ea3f2d07274669da8a94a70f6c3c1614366b4d8e5128c9eb7a"
_CAPACITY = 256


def _fits(ids, block, budget):
    return (
        ids.dtype == torch.long
        and ids.ndim == 2
        and ids.size(0) == 1
        and ids.size(1) > 0
        and block == 4
        and 0 < budget <= _CAPACITY - ids.size(1)
    )


def _supported(base, ids, block, budget):
    if (
        ids.device.type != "npu"
        or not _fits(ids, block, budget)
        or torch.is_grad_enabled()
        or not hasattr(torch, "npu")
        or torch.is_autocast_enabled("npu")
        or type(base).__name__ != "SDARForCausalLM"
    ):
        return False
    cfg = getattr(base, "config", None)
    fields = (
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "vocab_size",
        "hidden_act",
        "_attn_implementation",
    )
    if tuple(getattr(cfg, k, None) for k in fields) != (
        "sdar",
        2048,
        28,
        16,
        8,
        128,
        6144,
        151936,
        "silu",
        "sdpa",
    ):
        return False
    if (
        getattr(cfg, "rope_scaling", None)
        or getattr(cfg, "sliding_window", None)
        or getattr(cfg, "output_attentions", False)
        or getattr(base, "is_quantized", False)
        or any(
            not hasattr(torch.npu, k)
            for k in ("NPUGraph", "graph_pool_handle", "is_current_stream_capturing")
        )
        or ids.device.index != torch.npu.current_device()
        or torch.npu.get_device_name(ids.device.index) != "Ascend910_9362"
        or torch.npu.is_current_stream_capturing()
    ):
        return False
    # Match the validated attention and cache APIs before bypassing the model's forward.
    import torch_npu
    import transformers

    if (
        torch.__version__.split("+")[0],
        torch_npu.__version__.split("+")[0],
        transformers.__version__,
    ) != ("2.6.0", "2.6.0.post3", "4.56.2"):
        return False
    try:
        if hashlib.sha256(Path(inspect.getfile(type(base))).read_bytes()).hexdigest() != _MODELING:
            return False
    except (OSError, TypeError):
        return False
    if any(
        p.device != ids.device
        or p.dtype != torch.bfloat16
        or p.requires_grad
        or type(p) is not torch.nn.Parameter
        for p in base.parameters()
    ):
        return False
    if any(b.device != ids.device for b in base.buffers()):
        return False
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return False
    return not any(
        m.training
        or m._forward_hooks
        or m._forward_pre_hooks
        or "forward" in vars(m)
        or getattr(m, "_compiled_call_impl", None) is not None
        or hasattr(m, "lora_A")
        or hasattr(m, "_hf_hook")
        for m in base.modules()
    )


class SDARNPUGraphs:
    """Single-thread, single-model session. Other requests use the regular runner."""

    def __init__(self):
        self._owner = self._model = self._signature = None
        self._busy = False
        self._entries = {}
        self.replays = 0

    def __enter__(self):
        if self._owner is not None:
            raise RuntimeError("SDAR session is already active")
        self._owner = threading.get_ident()
        self._failed = False
        self.replays = 0
        return self

    def __exit__(self, *exc):
        if self._busy or threading.get_ident() != self._owner:
            raise RuntimeError("Close the SDAR session on its owner thread between requests")
        try:
            if self._model is not None:
                self._stream.synchronize()
                for graph, _, _ in reversed(self._entries.values()):
                    graph.reset()
        finally:
            self._entries.clear()
            self._signature = self._model = self._owner = None
            self._kv = self._pool = self._stream = self._rotate = None

    @contextmanager
    def request(self, base, ids, block, budget):
        if (
            self._owner != threading.get_ident()
            or self._busy
            or self._failed
            or (self._model is not None and self._model is not base)
            or not _supported(base, ids, block, budget)
        ):
            yield None
            return
        # Captures read fixed addresses. Reject moved weights and module replacements.
        signature = (
            torch.is_inference_mode_enabled(),
            tuple(id(m) for m in base.modules()),
            tuple(
                (id(p), p.data_ptr(), p.shape, p.stride(), p.dtype)
                for p in (*base.parameters(), *base.buffers())
            ),
        )
        if self._model is None:
            self._rotate = getattr(inspect.getmodule(type(base)), "apply_rotary_pos_emb", None)
            if not callable(self._rotate):
                yield None
                return
            self._stream = torch.npu.Stream()
            self._pool = torch.npu.graph_pool_handle()
            self._kv = torch.empty(
                (28, 2, 1, 8, _CAPACITY, 128), device = ids.device, dtype = torch.bfloat16
            )
            self._kv.record_stream(self._stream)
            self._signature = signature
            self._model = base
        elif self._signature != signature:
            yield None
            return
        self._committed = 0
        self._busy = True
        try:
            yield self._run
        except BaseException:
            # Never replay another request in a potentially invalidated pool.
            self._failed = True
            raise
        finally:
            self._busy = False

    def _forward(self, ids, pos, exclude, start, end):
        import torch_npu

        net = self._model.model
        n = end - start
        x = net.embed_tokens(ids)
        cos, sin = net.rotary_emb(x, pos)
        for i, layer in enumerate(net.layers):
            z = layer.input_layernorm(x)
            m = layer.self_attn
            q = m.q_norm(m.q_proj(z).view(1, n, 16, 128)).transpose(1, 2)
            k = m.k_norm(m.k_proj(z).view(1, n, 8, 128)).transpose(1, 2)
            v = m.v_proj(z).view(1, n, 8, 128).transpose(1, 2)
            q, k = self._rotate(q, k, cos, sin)
            self._kv[i, 0, :, :, start:end].copy_(k)
            self._kv[i, 1, :, :, start:end].copy_(v)
            if start:
                k = self._kv[i, 0, :, :, :end].contiguous()
                v = self._kv[i, 1, :, :, :end].contiguous()
            a = torch_npu.npu_fusion_attention(
                q,
                k,
                v,
                16,
                "BNSD",
                atten_mask = exclude,
                scale = m.scaling,
                keep_prob = 1.0,
                pre_tockens = 2147483647,
                next_tockens = 2147483647,
                sparse_mode = 0,
                gen_mask_parallel = False,
                sync = True,
            )[0]
            x = x + m.o_proj(a.transpose(1, 2).reshape(1, n, -1).contiguous())
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self._model.lm_head(net.norm(x)).float()

    def _capture(self, ids, positions, mask, start, end):
        # The sampler constructs identical block-causal masks and positions for
        # each span. A four-token denoising step can attend to the whole prefix.
        inputs = (
            ids.contiguous().clone(),
            positions.contiguous().clone(),
            None if end - start == 4 else ~mask.contiguous(),
        )
        with capture_lock(ids.device):
            self._forward(*inputs, start, end)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            graph.capture_begin(pool = self._pool)
            try:
                output = self._forward(*inputs, start, end)
            finally:
                graph.capture_end()
        self._entries[start, end] = (graph, inputs, output)
        return graph, inputs, output

    def _run(self, base, ids, mask, positions, cache, store_kv):
        # The sampler still crops its empty DynamicCache. The private bank stores
        # a committed prefix followed by four slots overwritten on every step.
        end = mask.size(-1)
        n = ids.size(-1)
        start = end - n
        if (
            not self._busy
            or base is not self._model
            or self._committed != start
            or end > _CAPACITY
            or n < 4
            or n % 4
            or store_kv != (n > 4)
            or (start and n not in (4, 8))
        ):
            raise RuntimeError("Unexpected SDAR block transition")
        current = torch.npu.current_stream()
        self._stream.wait_stream(current)
        try:
            with torch.npu.stream(self._stream):
                for tensor in (ids, mask, positions):
                    tensor.record_stream(self._stream)
                entry = self._entries.get((start, end))
                if entry is None:
                    entry = self._capture(ids, positions, mask, start, end)
                graph, inputs, output = entry
                inputs[0].copy_(ids)
                graph.replay()
                result = output.clone()
                self.replays += 1
        finally:
            current.wait_stream(self._stream)
        result.record_stream(current)
        if store_kv:
            self._committed = end - 4
        return result
