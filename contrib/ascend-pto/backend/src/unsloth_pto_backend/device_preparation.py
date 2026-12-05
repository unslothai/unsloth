"""One ordered device preparation launch, registered before raw work starts."""

import ctypes, json, hashlib, struct
import torch


class CopyDesc(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_uint64)
        for n in ["src", "dst", "batch", "heads", "sequence", "padded", "sb", "sh", "ss"]
    ]


class GuardDesc(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ["base", "elements", "kind", "value"]]


class PrepareArgs(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("bytes", ctypes.c_uint32),
        ("copies", CopyDesc * 3),
        ("guards", GuardDesc * 4),
    ]


assert ctypes.sizeof(PrepareArgs) == 352


def guard_bits(dtype, value):
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    return bits if dtype == torch.float32 else bits >> 16 if dtype == torch.bfloat16 else int(value)


class Preparation:
    def __init__(self, stage, counts):
        path = stage / "build/prepare-v1b/libpto_attention_prepare_v1.so"
        m = json.loads((path.parent / "manifest.json").read_text())
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if m["returncode"] or self.sha != m["artifact_sha256"]:
            raise RuntimeError("preparation library identity mismatch")
        self.library = ctypes.CDLL(str(path))
        self.fn = self.library.pto_attention_prepare_v1
        self.fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PrepareArgs)]
        self.fn.restype = ctypes.c_int
        self.counts = counts

    def allocate(self, t, shape):
        out = torch.empty(shape, dtype = t.dtype, device = t.device)
        if (
            t.stride(-1) == 1
            and t.data_ptr() % 32 == 0
            and t.stride(2) <= 65535
            and all(x % 16 == 0 for x in t.stride()[:3])
        ):
            desc = CopyDesc(
                t.data_ptr(),
                out.data_ptr(),
                shape[0],
                shape[1],
                t.shape[2],
                shape[2],
                *t.stride()[:3],
            )
            self.counts["device_prepared_copies"] += 1
        else:
            # Keep arbitrary valid tensor views through genuine managed copies.
            if shape[2] > t.shape[2]:
                out[:, :, t.shape[2] :].zero_()
            out[:, :, : t.shape[2]].copy_(t)
            desc = CopyDesc()
            self.counts["managed_stride_copy_fallbacks"] += 1
        return out, desc

    def wrap(self, fn, args, guards):
        copies = getattr(args, "_prepare_copies", [])
        assert len(copies) <= 3 and len(guards) <= 4
        descriptors = [
            GuardDesc(
                base.data_ptr(),
                base.numel(),
                {torch.uint8: 0, torch.bfloat16: 1, torch.float32: 2}[base.dtype],
                guard_bits(base.dtype, value),
            )
            for base, value in guards
        ]
        prep = PrepareArgs(1, 352, (CopyDesc * 3)(*copies), (GuardDesc * 4)(*descriptors))
        # Queue owns args before invoking this closure; retain all raw argument data.
        args._preparation_owner = (prep, self.library)

        def submit(stream, ptr):
            rc = self.fn(stream, ctypes.byref(prep))
            self.counts["device_preparation_submissions"] += 1
            if rc:
                return rc
            return fn(stream, ptr)

        return submit
