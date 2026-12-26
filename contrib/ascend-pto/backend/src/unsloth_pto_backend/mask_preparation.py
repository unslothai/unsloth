"""One real, versioned mask copy shared by layers; cleared at checked drain.

Identity includes root tensor object, view geometry, version, shape and device.
A cache hit never aliases the user's input. Cross-stream consumers wait for the
actual preparation event and record the owned copied mask on their stream.
"""

import weakref
import torch


class MaskPreparation:
    def __init__(self, counts):
        self.counts = counts
        self.entry = None

    def clear(self):
        callback = getattr(self, "native_clear", None)
        if callback is not None:
            callback()
        self.entry = None

    def summary(self):
        return {
            "entries": int(self.entry is not None),
            "owned_bytes": self.entry["full"].numel() * 4 if self.entry else 0,
        }

    def causal_eligible(self, s):
        entry = self.entry
        if "causal" not in entry:
            full = entry["full"]
            n = full.shape[-1]
            row = torch.arange(s, device = full.device)[:, None]
            col = torch.arange(n, device = full.device)[None, :]
            upper = col > row
            # A first valid key excludes all-masked finite-min rows whose softmax is uniform.
            # This is one checked decision per actual copied mask, shared by all layers.
            flag = (full[:, :s, 0] == 0).all() & (
                (full[:, :s, :] <= torch.finfo(torch.bfloat16).min) | ~upper
            ).all()
            entry["causal"] = bool(flag.item())
            self.counts["causal_eligibility_checks"] += 1
        return entry["causal"]

    def prepare(
        self,
        mask,
        b,
        s,
        n,
        rows,
        stream,
        device,
        decode = False,
        decode_rows = 1,
    ):
        root = None
        if mask is not None:
            if type(mask) is not torch.Tensor or mask.device != device:
                raise ValueError("ordinary same-device mask tensor required")
            root = mask
            while root._base is not None:
                root = root._base
            geometry = (
                tuple(mask.shape),
                tuple(mask.stride()),
                mask.storage_offset(),
                mask.dtype,
                mask.device,
                mask._version,
            )
        else:
            geometry = None
        key = (b, s, n, rows, decode, decode_rows, geometry)
        old = self.entry
        if (
            old is not None
            and old["key"] == key
            and (
                root is None
                and old["root"] is None
                or root is not None
                and old["root"] is not None
                and old["root"]() is root
            )
        ):
            if stream != old["stream"]:
                stream.wait_event(old["event"])
                self.counts["mask_cross_stream_waits"] += 1
            old["full"].record_stream(stream)
            for flag in old["checks"]:
                flag.record_stream(stream)
            self.counts["mask_cache_hits"] += 1
            return old["full"], old["checks"]
        full = torch.full((b, rows, n), -float("inf"), device = device, dtype = torch.float32)
        checks = []
        if decode:
            full[:, :, 0] = 0
            if mask is None:
                full[:, 0, :s] = 0
            elif mask.ndim == 2:
                if tuple(mask.shape) != (b, s):
                    raise ValueError("binary nonempty [B,K] decode mask required")
                checks.extend([((mask == 0) | (mask == 1)).all(), ~(mask.sum(-1) == 0).any()])
                full[:, 0, :s] = torch.where(mask.bool(), 0.0, torch.finfo(torch.bfloat16).min)
            elif mask.ndim == 4:
                if (
                    tuple(mask.shape) not in ((b, 1, 1, s), (1, 1, 1, s))
                    or not mask.dtype.is_floating_point
                ):
                    raise ValueError("additive [B,1,1,K] decode mask required")
                full[:, 0, :s].copy_(mask[:, 0, 0].expand(b, s))
                checks.extend(
                    [
                        ~torch.isnan(mask).any(),
                        ~torch.isposinf(mask).any(),
                        ~torch.isneginf(mask).all(-1).any(),
                    ]
                )
            else:
                raise ValueError("unsupported decode mask")
        elif mask is not None and mask.ndim == 4:
            if (
                tuple(mask.shape) not in ((b, 1, s, s), (1, 1, s, s))
                or not mask.dtype.is_floating_point
            ):
                raise ValueError("additive [B,1,S,S] mask required")
            full[:, :s, :s].copy_(mask[:, 0].expand(b, s, s))
            checks.extend(
                [
                    ~torch.isnan(full[:, :s, :s]).any(),
                    ~torch.isposinf(full[:, :s, :s]).any(),
                    ~torch.isneginf(full[:, :s, :s]).all(-1).any(),
                ]
            )
        else:
            row = torch.arange(s, device = device)[:, None]
            col = torch.arange(s, device = device)[None, :]
            allowed = (col <= row).expand(b, s, s)
            if mask is not None:
                if tuple(mask.shape) != (b, s):
                    raise ValueError("binary nonempty [B,S] key mask required")
                checks.extend([((mask == 0) | (mask == 1)).all(), ~(mask.sum(-1) == 0).any()])
                allowed = allowed & mask[:, None, :].bool()
            full[:, :s, :s].fill_(torch.finfo(torch.bfloat16).min)
            full[:, :s, :s].masked_fill_(allowed, 0)
        if decode and decode_rows > 1:
            full[:, 1:decode_rows, :].copy_(full[:, :1, :].expand(b, decode_rows - 1, n))
        if not decode and n > s:
            full[:, s:, 0] = 0
        event = torch.npu.Event()
        event.record(stream)
        self.entry = {
            "key": key,
            "root": weakref.ref(root) if root is not None else None,
            "full": full,
            "checks": tuple(checks),
            "stream": stream,
            "event": event,
        }
        self.counts["mask_copies"] += 1
        return full, tuple(checks)
