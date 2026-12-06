"""Independent inference-only PTO decode with one query and arbitrary key mask."""

import ctypes, hashlib, json
import torch, torch_npu
from .dynamic_attention import Runtime


class DecodeArgs(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_uint32)
        for n in [
            "version",
            "struct_bytes",
            "batch",
            "key_length",
            "padded_key_length",
            "storage_columns",
            "query_rows",
        ]
    ] + [
        (n, ctypes.c_uint64)
        for n in [
            "q",
            "k",
            "v",
            "mask",
            "output",
            "probability_scratch",
            "workspace",
            "workspace_bytes",
        ]
    ]


assert ctypes.sizeof(DecodeArgs) == 96


class DecodeRuntime(Runtime):
    def __init__(
        self,
        stage,
        head_dim = 128,
    ):
        if head_dim not in (64, 128):
            raise ValueError("decode head dimension")
        self.head_dim = head_dim
        super().__init__(stage)
        from .native_gqa_prepare import NativeGQAPrepare

        self.native_prepare = NativeGQAPrepare(stage, self.counts)
        self.queue.max_tickets = 32  # At most192 guard chunks for private decode; native queue also enforces actual256-chunk capacity.
        p = self.stage / "build/decode-gqa-v13/libpto_decode_gqa_v13.so"
        m = json.loads((p.parent / "manifest.json").read_text())
        self.decode_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if m["returncode"] or self.decode_sha != m["artifact_sha256"]:
            raise RuntimeError("decode library identity mismatch")
        self.decode_lib = ctypes.CDLL(str(p))
        self.decode_fn = self.decode_lib.pto_decode_gqa_forward_v13
        self.decode_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(DecodeArgs)]
        self.decode_fn.restype = ctypes.c_int
        p = self.stage / (
            "build/decode-d64-v1/libpto_decode_fused_v16.so"
            if head_dim == 64
            else "build/decode-fused-v16/libpto_decode_fused_v16.so"
        )
        m = json.loads((p.parent / "manifest.json").read_text())
        self.fused_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if m["returncode"] or self.fused_sha != m["artifact_sha256"]:
            raise RuntimeError("fused decode library identity mismatch")
        self.fused_lib = ctypes.CDLL(str(p))
        self.fused_fn = self.fused_lib.pto_decode_fused_forward_v16

    def summary(self):
        out = super().summary()
        out.update(
            fused_decode_sha256 = self.fused_sha,
            native_prepare_sha256 = self.native_prepare.sha,
            decode_sha256 = self.decode_sha,
            decode_device_math = "PTO QK/softmax/PV; D128 KV8/G2,4,5,8 or KV2/G6; D64 KV2/G7 or KV3,5/G3 in M16, compact actual KV stride; KV up to768",
            head_dim = self.head_dim,
            inference_only = True,
        )
        return out

    def decode(
        self,
        q,
        k,
        v,
        mask = None,
    ):
        if torch.is_grad_enabled() and any(t.requires_grad for t in [q, k, v]):
            raise ValueError("decode is inference-only")
        if any(type(t) is not torch.Tensor for t in [q, k, v]):
            raise TypeError("ordinary tensors required")
        if q.ndim != 4 or k.ndim != 4:
            raise ValueError("BHSD rank4 required")
        b, h, qs, d = q.shape
        kv = k.shape[1]
        s = k.shape[2]
        n = (s + 63) // 64 * 64
        if (
            b not in (1, 2, 4)
            or not (
                (d == 128 and ((kv == 8 and h in (16, 32, 40, 64)) or (kv == 2 and h == 12)))
                or (d == 64 and (h, kv) in ((14, 2), (9, 3), (15, 5)))
            )
            or (qs, d) != (1, self.head_dim)
            or not 1 <= s <= 768
            or tuple(k.shape) != (b, kv, s, d)
            or v.shape != k.shape
        ):
            raise ValueError(
                f"unsupported decode shape: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}; KV limit768"
            )
        for t in [q, k, v]:
            if t.device != q.device or t.device.type != "npu" or t.dtype != torch.bfloat16:
                raise ValueError("same-device base-format BF16 required")
        stream = self._stream(q.device)
        original = [q, k, v]
        checks = []
        if self.native_prepare.enabled:
            fn = ctypes.cast(self.fused_fn, ctypes.c_void_p).value
            out = self.queue._call(
                "decode_cached_hit", q, k, v, mask, n, fn, stream.device.index, stream.stream_id
            )
            if out is None:
                state = self.queue._call("prepare_decode_state", q, k, v, mask, n)
                if state is not None:
                    full, checks = self.mask_preparation.prepare(
                        mask, b, s, n, 16, stream, q.device, decode = True, decode_rows = h // kv
                    )
                    out = self.queue._call(
                        "submit_decode_cached",
                        state,
                        full,
                        checks,
                        fn,
                        stream.device.index,
                        stream.stream_id,
                    )
            if out is not None:
                self.counts["native_gqa_arenas"] += 1
                self.counts["device_prepared_copies"] += 3
                self.counts["gqa_grouped_decode_calls"] += 1
                self.counts["fused_owned_copy_decode_calls"] += 1
                self.counts["native_decode_state_calls"] += 1
                return out
        if d != 128 or kv != 8:
            raise ValueError(
                "Expanded decode requires native-preparable aligned Q/K/V; no native fallback"
            )
        self.queue.reserve(
            b * 8 * (16 * n * 6 + 16 * 128 * 4) + b * 32 * 16 * n * 4 + b * 64 * n * 128 * 2 + 16384
        )
        if mask is not None:
            if type(mask) is not torch.Tensor or mask.device != q.device:
                raise ValueError("ordinary same-device mask required")
            original.append(mask)
        versions = [(t, t._version) for t in original]
        native = self.native_prepare.prepare(q, k, v, n)
        if native is None and h != 32:
            raise ValueError("generalized decode requires native-preparable aligned Q/K/V strides")
        if native is None:
            qq = torch.zeros((b, 8, 16, 128), device = q.device, dtype = q.dtype)
            qq[:, :, :4].copy_(q[:, :, 0, :].reshape(b, 8, 4, 128))
            from .device_preparation import CopyDesc

            cq = CopyDesc()
            kk, ck = self.preparation.allocate(k, (b, 8, n, 128))
            vv, cv = self.preparation.allocate(v, (b, 8, n, 128))
            ob = torch.empty(b * 32 * 128 + 384, dtype = q.dtype, device = q.device)[128:]
            out = ob[128:-128].view(b, 32, 1, 128)
            og = (ob, 17)
            prob, pg = self._guarded((b, 8, 16, n), torch.float32, 19, q.device)
            ws, wg = self._guarded(
                (b * 8 * (16 * n * 6 + 16 * 128 * 4),), torch.uint8, 83, q.device
            )
        else:
            qq, kk, vv, out, prob, ws, ob, pb, wb, copies = native
            og = (ob, 17)
            pg = (pb, 19)
            wg = (wb, 83)
        if out.data_ptr() % 512:
            raise RuntimeError("GQA output must be 512-byte aligned")
        full, checks = self.mask_preparation.prepare(
            mask, b, s, n, 16, stream, q.device, decode = True, decode_rows = h // kv
        )
        args = DecodeArgs(
            13,
            96,
            b,
            s,
            n,
            n,
            16,
            qq.data_ptr(),
            kk.data_ptr(),
            vv.data_ptr(),
            full.data_ptr(),
            out.data_ptr(),
            prob.data_ptr(),
            ws.data_ptr(),
            ws.numel(),
        )
        args._prepare_copies = [cq, ck, cv] if native is None else copies
        self._submit(
            "decode_fused" if native is not None else "decode",
            self.fused_fn if native is not None else self.decode_fn,
            args,
            original + [qq, kk, vv, full, out, prob, ws, og[0], pg[0], wg[0]],
            [og, pg, wg],
            versions,
            stream,
            checks,
        )
        self.counts["gqa_grouped_decode_calls"] += 1
        self.counts[
            "fused_owned_copy_decode_calls"
            if native is not None
            else "unfused_layout_fallback_calls"
        ] += 1
        return out[:, :, :1]
