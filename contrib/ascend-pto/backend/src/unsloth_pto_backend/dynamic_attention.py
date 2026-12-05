"""Compact dynamic PTO Autograd with bounded checked asynchronous publication.

Producer events order saved values, backward tickets own real consumers,
all guards/versions retire before microbatch data commit. No buffer pooling.
"""

from pathlib import Path
import ctypes, json, hashlib, weakref, threading
from collections import Counter
import torch, torch_npu


class ForwardArgs(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_uint32)
        for n in [
            "version",
            "struct_bytes",
            "batch",
            "sequence",
            "padded_sequence",
            "storage_columns",
            "query_rows",
            "causal",
        ]
    ] + [
        (n, ctypes.c_uint64)
        for n in [
            "q",
            "k",
            "v",
            "mask",
            "output",
            "saved_probability",
            "workspace",
            "workspace_bytes",
        ]
    ]


class BackwardArgs(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_uint32)
        for n in [
            "version",
            "struct_bytes",
            "batch",
            "sequence",
            "padded_sequence",
            "storage_columns",
            "query_rows",
            "causal",
        ]
    ] + [
        (n, ctypes.c_uint64)
        for n in [
            "q",
            "k",
            "v",
            "grad_output",
            "saved_probability",
            "grad_q",
            "grad_k",
            "grad_v",
            "workspace",
            "workspace_bytes",
        ]
    ]


assert ctypes.sizeof(ForwardArgs) == 96 and ctypes.sizeof(BackwardArgs) == 112
_QUARANTINE = []


class Runtime:
    def __init__(self, stage):
        self.stage = Path(stage)
        self.counts = Counter()
        self._stream_wrappers = {}
        acl = ctypes.CDLL("libascendcl.so")
        query = acl.aclrtGetDeviceInfo
        query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        query.restype = ctypes.c_int
        cores = ctypes.c_int64()
        if query(torch.npu.current_device(), 102, ctypes.byref(cores)) or cores.value != 20:
            raise RuntimeError("candidate requires verified20Cube/40Vector device")
        self.pending = {}
        self.saved = weakref.WeakValueDictionary()
        self.lock = threading.RLock()
        self.poisoned = False
        self.serial = 0

        def library(directory, name):
            p = self.stage / "build" / directory / name
            m = json.loads((p.parent / "manifest.json").read_text())
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if m["returncode"] or h != m["artifact_sha256"]:
                raise RuntimeError("dynamic attention artifact identity mismatch")
            return ctypes.CDLL(str(p)), h

        self.forward_lib, self.forward_sha = library(
            "attention-key128-v5", "libpto_attention_forward_v5.so"
        )
        self.backward_lib, self.backward_sha = library(
            "backward-causal-v5", "libpto_attention_backward_v5.so"
        )
        self.f = self.forward_lib.pto_attention_forward_v5
        self.f.argtypes = [ctypes.c_void_p, ctypes.POINTER(ForwardArgs)]
        self.f.restype = ctypes.c_int
        self.b = self.backward_lib.pto_attention_backward_v5
        self.b.argtypes = [ctypes.c_void_p, ctypes.POINTER(BackwardArgs)]
        self.b.restype = ctypes.c_int
        self.ws = self.forward_lib.pto_attention_workspace_total_v4
        self.ws.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        self.ws.restype = ctypes.c_uint64
        self.bws = self.backward_lib.pto_attention_backward_workspace_v5
        self.bws.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self.bws.restype = ctypes.c_uint64
        from .mask_preparation import MaskPreparation

        self.mask_preparation = MaskPreparation(self.counts)
        from .device_preparation import Preparation

        self.preparation = Preparation(self.stage, self.counts)
        from .guard_batch import GuardBatch

        self.guard_batch = GuardBatch(self.stage, self.counts)
        from .native_ticket_queue import Queue

        self.queue = Queue(self, _QUARANTINE, max_bytes = 1280 * 1024 * 1024)
        self.pending = self.queue.pending
        from functools import partial

        self.mask_preparation.native_clear = partial(
            self.queue.native.clear_decode_cache, self.queue.cap
        )

    def summary(self):
        queue_summary = self.queue.summary()
        counts = Counter(self.counts)
        counts.update(queue_summary["counts"])
        return {
            "counts": dict(counts),
            "pending": len(self.pending),
            "quarantined": queue_summary["quarantined"],
            "poisoned": self.poisoned,
            "live_saved_probability_bytes": sum(
                t.numel() * t.element_size() for t in self.saved.values()
            ),
            "preparation_sha256": self.preparation.sha,
            "guard_copy_sha256": self.guard_batch.sha,
            "forward_sha256": self.forward_sha,
            "backward_sha256": self.backward_sha,
            "device_math": "PTO QK/softmax/PV and dP/dS/dQ/dK/dV; native host mask/packing",
            "publication": "bounded producer events; actual consumer frontier and batched guards/versions before data commit",
            "queue": queue_summary,
            "mask_preparation": self.mask_preparation.summary(),
        }

    def attention(
        self,
        q,
        k,
        v,
        mask = None,
        causal_hint = False,
    ):
        save_probability = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
        return Attention.apply(q, k, v, mask, self, causal_hint, save_probability)

    def _stream(self, device):
        if self.poisoned:
            raise RuntimeError("dynamic attention runtime quarantined")
        if device.type != "npu" or device.index != torch.npu.current_device():
            raise ValueError("current NPU device mismatch")
        # Query live metadata on EVERY call. Only the immutable wrapper is reused;
        # versions, mutable inputs, record_stream and completion are never cached.
        key = tuple(torch_npu._C._npu_getCurrentStream(device.index))
        self.counts["live_stream_queries"] += 1
        if key[1] != device.index:
            raise RuntimeError("returned stream device mismatch")
        stream = self._stream_wrappers.get(key)
        if stream is None:
            stream = torch.npu.Stream(stream_id = key[0], device_index = key[1], device_type = key[2])
            if stream.device != device:
                raise RuntimeError("returned stream device mismatch")
            if len(self._stream_wrappers) >= 8:
                self._stream_wrappers.pop(next(iter(self._stream_wrappers)))
            self._stream_wrappers[key] = stream
            self.counts["stream_wrapper_misses"] += 1
        else:
            self.counts["stream_wrapper_hits"] += 1
        return stream

    def _validate(self, q, k, v):
        if any(type(t) is not torch.Tensor for t in [q, k, v]):
            raise TypeError("ordinary tensors required")
        if q.ndim != 4:
            raise ValueError("BHSD rank4 required")
        b, h, s, d = q.shape
        if (
            b not in (1, 2, 4)
            or h != 32
            or d != 128
            or not 1 <= s <= (2048 if b == 1 else 1024 if b == 2 else 768)
        ):
            raise ValueError("unsupported dynamic attention shape")
        if tuple(k.shape) != (b, 8, s, 128) or v.shape != k.shape:
            raise ValueError("Q/K/V shape mismatch")
        for t in [q, k, v]:
            if (
                t.device != q.device
                or t.device.type != "npu"
                or t.dtype != torch.bfloat16
                or torch_npu.get_npu_format(t) not in (0, 2)
            ):
                raise ValueError("same-device base-format BF16 Q/K/V required")
        return b, s, (s + 63) // 64 * 64

    def _guarded(self, shape, dtype, value, device):
        import math
        base = torch.empty((math.prod(shape) + 256,), device = device, dtype = dtype)
        return base[128:-128].view(shape), (base, value)

    def _submit(
        self,
        kind,
        fn,
        args,
        owners,
        guards,
        versions,
        stream,
        checks = (),
    ):
        return self.queue.submit(kind, fn, args, owners, guards, versions, stream, checks)

    def drain(self):
        self.queue.drain()
        self.mask_preparation.clear()

    def forward(
        self,
        q,
        k,
        v,
        mask,
        causal_hint = False,
        save_probability = True,
    ):
        b, s, n = self._validate(q, k, v)
        stream = self._stream(q.device)
        original = [q, k, v]
        checks = []
        query_rows = 128 if n % 128 == 0 else 64
        self.queue.reserve(
            self.ws(b, n, query_rows)
            + (b * 32 * n * n * 4 if save_probability else 512)
            + b * 192 * n * 128 * 2
            + b * n * n * 4
            + 16384
        )
        if mask is not None:
            if type(mask) is not torch.Tensor or mask.device != q.device:
                raise ValueError("ordinary same-device mask tensor required")
            original.append(mask)
        versions = [(t, t._version) for t in original]
        prepared = []
        copies = []
        for t in [q, k, v]:
            z, desc = self.preparation.allocate(t, (b, t.shape[1], n, 128))
            prepared.append(z)
            copies.append(desc)
        full, checks = self.mask_preparation.prepare(mask, b, s, n, n, stream, q.device)
        causal = self.mask_preparation.causal_eligible(s) if causal_hint else False
        self.counts["causal_work_skipped" if causal else "general_mask_work"] += 1
        out, og = self._guarded((b, 32, n, 128), q.dtype, 17, q.device)
        p32, pg = self._guarded(
            (b, 32, n, n) if save_probability else (128,), torch.float32, 19, q.device
        )
        ws, wg = self._guarded((self.ws(b, n, query_rows),), torch.uint8, 83, q.device)
        qq, kk, vv = prepared
        args = ForwardArgs(
            6,
            96,
            b,
            s,
            n,
            n,
            query_rows,
            int(causal) | (0 if save_probability else 2),
            qq.data_ptr(),
            kk.data_ptr(),
            vv.data_ptr(),
            full.data_ptr(),
            out.data_ptr(),
            p32.data_ptr(),
            ws.data_ptr(),
            ws.numel(),
        )
        args._prepare_copies = copies
        publication = self._submit(
            "forward",
            self.f,
            args,
            original + prepared + [full, out, p32, ws, og[0], pg[0], wg[0]],
            [og, pg, wg],
            versions,
            stream,
            checks,
        )
        publication.causal = causal
        if save_probability:
            self.saved[id(p32)] = p32
        self.counts[
            "full_probability_saves" if save_probability else "no_backward_probability_save_elided"
        ] += 1
        return out[:, :, :s], (qq, kk, vv, p32), versions, publication

    def backward(self, dy, saved, s, publication):
        q, k, v, p32 = saved
        b, _, n, _ = q.shape
        stream = self._stream(q.device)
        self.queue.reserve(self.bws(b, n) + b * 192 * n * 128 * 2 + p32.numel() * 4 + 16384)
        self.queue.consume(publication, stream, saved)
        if (
            type(dy) is not torch.Tensor
            or dy.device != q.device
            or dy.dtype != q.dtype
            or tuple(dy.shape) != (b, 32, s, 128)
        ):
            raise ValueError("gradient shape/dtype/device mismatch")
        versions = [(t, t._version) for t in [q, k, v, p32, dy]]
        grad, copy = self.preparation.allocate(dy, tuple(q.shape))
        outputs = []
        guards = []
        for t in [q, k, v]:
            out, g = self._guarded(tuple(t.shape), t.dtype, 23, t.device)
            outputs.append(out)
            guards.append(g)
        ws, wg = self._guarded((self.bws(b, n),), torch.uint8, 87, q.device)
        guards.append(wg)
        args = BackwardArgs(
            5,
            112,
            b,
            s,
            n,
            n,
            64,
            int(publication.causal),
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            grad.data_ptr(),
            p32.data_ptr(),
            *(t.data_ptr() for t in outputs),
            ws.data_ptr(),
            ws.numel(),
        )
        args._prepare_copies = [copy]
        consumed = self._submit(
            "backward",
            self.b,
            args,
            [q, k, v, p32, dy, grad, ws] + outputs + [g[0] for g in guards],
            guards,
            versions,
            stream,
        )
        publication.consumer_event = consumed.event
        return tuple(t[:, :, :s] for t in outputs)


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, runtime, causal_hint, save_probability):
        output, saved, versions, publication = runtime.forward(
            q, k, v, mask, causal_hint, save_probability
        )
        ctx.publication = publication
        ctx.runtime = runtime
        ctx.sequence = q.shape[2]
        ctx.original_versions = versions
        ctx.save_for_backward(q, k, v, *(() if mask is None else (mask,)), *saved)
        ctx.has_mask = mask is not None
        return output

    @staticmethod
    def backward(ctx, dy):
        tensors = ctx.saved_tensors  # PyTorch checks all saved input versions here.
        if any(t._version != v for t, v in ctx.original_versions):
            raise RuntimeError("attention input mutated since forward")
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order attention gradients unsupported")
        dq, dk, dv = ctx.runtime.backward(dy, tensors[-4:], ctx.sequence, ctx.publication)
        return dq, dk, dv, None, None, None, None
