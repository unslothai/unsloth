"""Experimental autograd admission around PTO's bounded streaming kernels.

Reuses the qualified native transaction ledger (callbacks/events/guards/versions).
Managed packing admits compact contiguous valid intervals, including left/right
padding. This preparation cost is deliberately included in future model timings.
"""

from pathlib import Path
from collections import Counter
import ctypes, hashlib, json, sys, weakref
import torch, torch_npu

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT
from .dynamic_attention import Runtime as LegacyRuntime
from .native_ticket_queue import Queue


class ForwardArgs(ctypes.Structure):
    _fields_ = [
        (x, ctypes.c_uint32) for x in ("version", "bytes", "b", "h", "kv", "n", "valid", "flags")
    ] + [
        (x, ctypes.c_uint64)
        for x in ("q", "k", "v", "saved", "workspace", "workspace_bytes", "saved_bytes", "reserved")
    ]


class BackwardArgs(ctypes.Structure):
    _fields_ = [
        (x, ctypes.c_uint32) for x in ("version", "bytes", "b", "h", "kv", "n", "valid", "flags")
    ] + [
        (x, ctypes.c_uint64)
        for x in ("q", "k", "v", "dy", "saved", "dq", "dk", "dv", "workspace", "workspace_bytes")
    ]


assert ctypes.sizeof(ForwardArgs) == 96 and ctypes.sizeof(BackwardArgs) == 112
_QUARANTINE = []


class Runtime:
    _stream = LegacyRuntime._stream

    def _guarded(self, shape, dtype, value, device):
        # The native ABI checks exactly 128 elements on each side of the
        # payload. Shift the guard view inside its owned allocation so the
        # workspace (not the guard) is 512-byte aligned. The queue retains
        # and accounts the full backing storage via this contiguous view.
        if dtype != torch.uint8 or value not in (83, 87):
            return LegacyRuntime._guarded(self, shape, dtype, value, device)
        import math

        count = math.prod(shape)
        storage = torch.empty((count + 256 + 511,), device = device, dtype = dtype)
        prefix_shift = (-(storage.data_ptr() + 128)) % 512
        guard = storage[prefix_shift : prefix_shift + count + 256]
        payload = guard[128:-128].view(shape)
        if payload.data_ptr() % 512:
            raise RuntimeError("workspace alignment contract")
        self.counts["aligned_workspace_allocations"] += 1
        return payload, (guard, value)

    def __init__(
        self,
        legacy_stage = LEGACY,
        kernel_stage = ROOT,
    ):
        self.stage = Path(legacy_stage)
        self.kernel_stage = Path(kernel_stage)
        self.counts = Counter()
        self._mask_template = None
        self._packed_mask_cpu = None
        self.poisoned = False
        self._stream_wrappers = {}
        self.saved = weakref.WeakValueDictionary()
        path = self.kernel_stage / "build/streaming_ticket_general.so"
        manifest = json.loads((path.parent / "streaming_ticket_general-manifest.json").read_text())
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest["returncode"] or self.sha != manifest["artifact_sha256"]:
            raise RuntimeError("streaming build identity mismatch")
        acl = ctypes.CDLL("libascendcl.so")
        query = acl.aclrtGetDeviceInfo
        query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        query.restype = ctypes.c_int
        cores = ctypes.c_int64()
        if query(torch.npu.current_device(), 102, ctypes.byref(cores)) or cores.value != 20:
            raise RuntimeError("verified20Cube/40Vector device required")
        self.library = ctypes.CDLL(str(path))
        forward_path = self.kernel_stage / "build/general-optimized-forward-v23/candidate.so"
        forward_manifest = json.loads((forward_path.parent / "build-manifest.json").read_text())
        self.forward_sha = hashlib.sha256(forward_path.read_bytes()).hexdigest()
        if (
            forward_manifest["returncode"]
            or self.forward_sha != forward_manifest["artifact_sha256"]
        ):
            raise RuntimeError("candidate forward identity mismatch")
        self.forward_library = ctypes.CDLL(str(forward_path))
        self.forward_workspace_query = self.forward_library.streaming_forward256_prefetch_workspace
        self.forward_workspace_query.argtypes = [ctypes.c_uint32] * 3
        self.forward_workspace_query.restype = ctypes.c_uint64
        self.f = self.forward_library.streaming_forward_ticket
        self.f.argtypes = [ctypes.c_void_p, ctypes.POINTER(ForwardArgs)]
        self.f.restype = ctypes.c_int
        self.original_forward = self.library.streaming_forward_ticket
        self.original_forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(ForwardArgs)]
        self.original_forward.restype = ctypes.c_int
        self.b = self.library.streaming_backward_ticket
        self.b.argtypes = [ctypes.c_void_p, ctypes.POINTER(BackwardArgs)]
        self.b.restype = ctypes.c_int
        self.workspace_query = self.library.streaming_kv256_selected_workspace
        self.workspace_query.argtypes = [ctypes.c_uint32] * 3
        self.workspace_query.restype = ctypes.c_uint64
        backward_path = self.kernel_stage / "build/general-ordered-backward-v23/candidate.so"
        backward_manifest = json.loads((backward_path.parent / "build-manifest.json").read_text())
        self.backward_sha = hashlib.sha256(backward_path.read_bytes()).hexdigest()
        if (
            backward_manifest["returncode"]
            or self.backward_sha != backward_manifest["artifact_sha256"]
        ):
            raise RuntimeError("ordered backward identity mismatch")
        self.backward_library = ctypes.CDLL(str(backward_path))
        self.ordered_b = self.backward_library.general_ordered_backward_ticket
        self.ordered_b.argtypes = [ctypes.c_void_p, ctypes.POINTER(BackwardArgs)]
        self.ordered_b.restype = ctypes.c_int
        self.ordered_workspace_query = self.backward_library.streaming_kv256_workspace
        self.ordered_workspace_query.argtypes = [ctypes.c_uint32] * 3
        self.ordered_workspace_query.restype = ctypes.c_uint64
        self.queue = Queue(self, _QUARANTINE, max_tickets = 8, max_bytes = 512 * 1024 * 1024)
        # The native ledger must retain the NEW callback library even after a
        # Python exception/GC, including quarantined transactions.
        paths = [
            "build/prepare-v1b/libpto_attention_prepare_v1.so",
            "operators-v1/build/v17/libpto_elementwise_v1.so",
            "build/attention-key128-v5/libpto_attention_forward_v5.so",
            "build/backward-causal-v5/libpto_attention_backward_v5.so",
            "build/decode-key128-v3/libpto_decode_forward_v3.so",
        ]
        paths.append("build/guard-semantics-v1/libpto_guard_semantics_v1.so")
        self.queue.cap = self.queue.native.create(
            [str(self.stage / x) for x in paths]
            + [str(path), str(forward_path), str(backward_path)],
            8,
            512 * 1024 * 1024,
        )
        self.pending = self.queue.pending

    def _validate(self, q, k, v):
        if any(type(t) is not torch.Tensor for t in (q, k, v)):
            raise TypeError("ordinary tensors required")
        if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
            raise ValueError("BHSD query and matching key/value required")
        b, h, s, d = q.shape
        kv = k.shape[1]
        if (
            b not in (1, 2, 4)
            or not 1 <= s <= 8192
            or d != 128
            or not 1 <= kv <= 8
            or not 1 <= h <= 64
            or h % kv
            or (h // kv not in (2, 4, 5, 8) and (h, kv) != (12, 2))
            or ((h, kv) == (12, 2) and s > 2048)
        ):
            raise ValueError("unsupported streaming geometry")
        if k.shape != (b, kv, s, 128):
            raise ValueError("Q/K/V shape mismatch")
        for t in (q, k, v):
            if (
                t.device != q.device
                or t.device.type != "npu"
                or t.dtype != torch.bfloat16
                or torch_npu.get_npu_format(t) not in (0, 2)
            ):
                raise ValueError("same-device base-format BF16 required")
            if t.is_inference():
                raise ValueError("inference tensors lack required version tracking")
        self._stream(q.device)

    def attention(
        self,
        q,
        k,
        v,
        intervals = None,
        *,
        causal = True,
        dropout_p = 0.0,
        return_weights = False,
    ):
        self._validate(q, k, v)
        if causal is not True or dropout_p != 0 or return_weights:
            raise ValueError("causal, dropout=0, no attention weights required")
        if intervals is None:
            return Attention.apply(q, k, v, self, 0, q.shape[2])
        if not isinstance(intervals, (tuple, list)) or len(intervals) != q.shape[0]:
            raise ValueError("one compact valid interval per batch required")
        for span in intervals:
            if (
                not isinstance(span, (tuple, list))
                or len(span) != 2
                or any(type(x) is not int for x in span)
                or not 0 <= span[0] <= span[1] <= q.shape[2]
            ):
                raise ValueError("invalid compact padding interval")
        return torch.cat(
            [
                Attention.apply(q[i : i + 1], k[i : i + 1], v[i : i + 1], self, a, z)
                for i, (a, z) in enumerate(intervals)
            ],
            dim = 0,
        )

    def _pack(self, t, start, end, n):
        span = t[:, :, start:end]
        if end - start == n:
            return span.contiguous()
        packed = torch.zeros((t.shape[0], t.shape[1], n, 128), device = t.device, dtype = t.dtype)
        packed[:, :, : end - start].copy_(span)
        self.counts["managed_padded_copies"] += 1
        return packed

    def _pack_many(self, tensors, start, end, n):
        result = self.queue._call("policy_pack_many", tensors, [(start, end, n)] * len(tensors))
        if result is None:
            self.counts["native_pack_fallbacks"] += 1
            return tuple(self._pack(t, start, end, n) for t in tensors)
        self.counts["native_pack_groups"] += 1
        self.counts["native_packed_tensors"] += len(tensors)
        if end - start != n:
            self.counts["managed_padded_copies"] += len(tensors)
        return result

    def forward(self, q, k, v, start, end):
        valid = end - start
        b, h, s, d = q.shape
        kv = k.shape[1]
        n = (valid + 255) // 256 * 256
        stream = self._stream(q.device)
        optimized = (kv == 8 and h in (16, 32, 40, 64)) or (h, kv) == (12, 2)
        rows = b * h * n
        saved_bytes = rows * 8 + 327680 + rows * 256 + (131072 if optimized else 0)
        ws_bytes = (
            int(self.forward_workspace_query(b, h, n))
            if optimized
            else min(b * h * (n // 128), 20) * 460800
        )
        self.queue.reserve(saved_bytes + ws_bytes + (b * (h + 2 * kv) * n * 128 * 2) + 4096)
        versions = [(t, t._version) for t in (q, k, v)]
        qq, kk, vv = self._pack_many((q, k, v), start, end, n)
        buffers = (
            self.queue._call("policy_forward_buffers", q, saved_bytes, ws_bytes, n)
            if optimized
            else None
        )
        if buffers is None:
            saved, sg = self._guarded((saved_bytes,), torch.uint8, 53, q.device)
            ws, wg = self._guarded((ws_bytes,), torch.uint8, 83, q.device)
            out = (
                saved[rows * 8 + 327680 : rows * 8 + 327680 + rows * 256]
                .view(torch.bfloat16)
                .view(b, h, n, 128)
            )
            self.counts["native_forward_buffer_fallbacks"] += 1
        else:
            saved, sg, ws, wg, out = buffers
            self.counts["native_forward_buffer_groups"] += 1
            self.counts["aligned_workspace_allocations"] += 1
        if not optimized:
            if self._mask_template is None:
                triangles = [
                    torch.full((128, 128), -torch.inf, device = "cpu").triu_(1),
                    torch.full((128, 256), -torch.inf, device = "cpu").triu_(1),
                    torch.full((128, 256), -torch.inf, device = "cpu").triu_(129),
                ]
                self._mask_template = torch.cat([x.flatten() for x in triangles]).view(torch.uint8)
                self.counts["cpu_mask_template_builds"] += 1
            saved[rows * 8 : rows * 8 + 327680].copy_(self._mask_template, non_blocking = False)
            self.counts["cpu_mask_template_copies"] += 1
        args = ForwardArgs(
            1,
            96,
            b,
            h,
            kv,
            n,
            valid,
            0,
            qq.data_ptr(),
            kk.data_ptr(),
            vv.data_ptr(),
            saved.data_ptr(),
            ws.data_ptr(),
            ws.numel(),
            saved.numel(),
            0,
        )
        if optimized:
            args._policy_saved = saved
            self.counts["device_mask_prepare_calls"] += 1
        pub = self.queue.submit(
            "forward",
            self.f if optimized else self.original_forward,
            args,
            [q, k, v, qq, kk, vv, saved, ws, sg[0], wg[0]],
            [sg, wg],
            versions,
            stream,
        )
        self.saved[id(saved)] = saved
        self.queue.consume(pub, stream, (saved,))
        if start == 0 and end == s:
            result = out[:, :, :valid]
        else:
            result = torch.zeros_like(q)
            result[:, :, start:end].copy_(out[:, :, :valid])
        self.counts["streaming_forward"] += 1
        self.counts["optimized_general_forward" if optimized else "original_general_forward"] += 1
        return result, (qq, kk, vv, saved), versions, pub

    def backward(self, dy, saved, shape, start, end, pub):
        q, k, v, state = saved
        b, h, n, _ = q.shape
        kv = k.shape[1]
        valid = end - start
        stream = self._stream(q.device)
        if (
            type(dy) is not torch.Tensor
            or tuple(dy.shape) != tuple(shape)
            or dy.dtype != q.dtype
            or dy.device != q.device
        ):
            raise ValueError("invalid output gradient")
        ordered = ((kv == 8 and h in (16, 32, 40, 64)) or (h, kv) == (12, 2)) and n <= 2048
        ws_bytes = int((self.ordered_workspace_query if ordered else self.workspace_query)(b, h, n))
        self.queue.reserve(ws_bytes + state.numel() + b * (h + 2 * kv) * n * 128 * 4 + 4096)
        self.queue.consume(pub, stream, saved)
        (grad,) = self._pack_many((dy,), start, end, n)
        buffers = self.queue._call("policy_backward_buffers", q, k, v, ws_bytes)
        if buffers is None:
            self.counts["native_backward_buffer_fallbacks"] += 1
            outputs = []
            guards = []
            for t in (q, k, v):
                out, g = self._guarded(tuple(t.shape), t.dtype, 23, t.device)
                outputs.append(out)
                guards.append(g)
            ws, wg = self._guarded((ws_bytes,), torch.uint8, 87, q.device)
            guards.append(wg)
        else:
            outputs, guards, ws = buffers
            self.counts["aligned_workspace_allocations"] += 1
            self.counts["native_backward_buffer_groups"] += 1
        versions = [(t, t._version) for t in (q, k, v, state, dy, grad)]
        args = BackwardArgs(
            1,
            112,
            b,
            h,
            kv,
            n,
            valid,
            0,
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            grad.data_ptr(),
            state.data_ptr(),
            *(t.data_ptr() for t in outputs),
            ws.data_ptr(),
            ws.numel(),
        )
        consumed = self.queue.submit(
            "backward",
            self.ordered_b if ordered else self.b,
            args,
            [q, k, v, state, dy, grad, ws] + outputs + [g[0] for g in guards],
            guards,
            versions,
            stream,
        )
        pub.consumer_event = consumed.event
        self.queue.consume(consumed, stream, outputs)
        restored = []
        for out in outputs:
            if start == 0 and end == shape[2]:
                restored.append(out[:, :, :valid])
            else:
                r = torch.zeros(
                    (b, out.shape[1], shape[2], 128), device = out.device, dtype = out.dtype
                )
                r[:, :, start:end].copy_(out[:, :, :valid])
                restored.append(r)
        self.counts["streaming_backward"] += 1
        self.counts["ordered_general_backward" if ordered else "original_general_backward"] += 1
        return tuple(restored)

    def drain(self):
        self.queue.drain()

    def summary(self):
        state = self.queue.summary()
        return dict(
            counts = dict(self.counts),
            pending = state["pending"],
            poisoned = self.poisoned,
            quarantined = state["quarantined"],
            queue = state,
            live_saved_bytes = sum(t.numel() for t in self.saved.values()),
            kernel_sha256 = self.sha,
            backward_kernel_sha256 = self.backward_sha,
            forward_kernel_sha256 = self.forward_sha,
            attention_impl = "streaming-wide256-kv256-selected",
            backward_reduction = "fixed key-partition then GQA head order; linear FP32 partial workspace",
        )


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, runtime, start, end):
        ctx.runtime = runtime
        ctx.shape = q.shape
        ctx.start = start
        ctx.end = end
        if start == end:
            ctx.save_for_backward(q, k, v)
            ctx.empty = True
            return torch.zeros_like(q)
        output, saved, versions, pub = runtime.forward(q, k, v, start, end)
        ctx.empty = False
        ctx.versions = versions
        ctx.pub = pub
        ctx.save_for_backward(q, k, v, *saved)
        return output

    @staticmethod
    def backward(ctx, dy):
        tensors = ctx.saved_tensors
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order streaming gradients unsupported")
        if ctx.empty:
            return *(torch.zeros_like(t) for t in tensors), None, None, None
        if any(t._version != v for t, v in ctx.versions):
            raise RuntimeError("attention input mutated since forward")
        grads = ctx.runtime.backward(dy, tensors[-4:], ctx.shape, ctx.start, ctx.end, ctx.pub)
        return *grads, None, None, None
