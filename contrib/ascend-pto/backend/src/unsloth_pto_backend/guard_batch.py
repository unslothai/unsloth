"""Pack every byte of actual attention guards using the qualified PTO copy ABI.

The library copies 64-byte chunks, independent of original dtype. No guard is
sampled: all128elements at both ends are checked after real consumer frontiers.
"""

import ctypes, json, hashlib
import torch


class GuardBatch:
    def __init__(self, stage, counts):
        path = stage / "operators-v1/build/v17/libpto_elementwise_v1.so"
        m = json.loads((path.parent / "manifest.json").read_text())
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if m["returncode"] or self.sha != m["artifact_sha256"]:
            raise RuntimeError("guard copy device identity mismatch")
        self.library = ctypes.CDLL(str(path))
        self.fn = self.library.pto_guard_copy_v1
        self.fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        self.fn.restype = ctypes.c_int
        self.counts = counts
        self.patterns = {}
        self.references = {}

    def launch(self, tickets, stream):
        signature = tuple(
            (base.dtype, value) for ticket in tickets for base, value in ticket["guards"]
        )
        reference = self.references.get(signature)
        pointers = []
        expected = []
        for ticket in tickets:
            for base, value in ticket["guards"]:
                size = 128 * base.element_size()
                assert size % 64 == 0
                key = (base.dtype, value)
                if key not in self.patterns:
                    self.patterns[key] = torch.full((128,), value, dtype = base.dtype).view(
                        torch.uint8
                    )
                pattern = self.patterns[key]
                first = base.data_ptr()
                last = first + base.numel() * base.element_size() - size
                for offset in range(0, size, 64):
                    pointers.extend([first + offset, last + offset])
                    if reference is None:
                        expected.extend(
                            [pattern[offset : offset + 64], pattern[offset : offset + 64]]
                        )
        count = len(pointers) // 2
        if not 0 < count <= 256:
            raise RuntimeError("guard copy admission capacity exceeded")
        cpu = torch.tensor(pointers, dtype = torch.int64)
        device = tickets[0]["owners"][0].device
        addresses = torch.empty(cpu.shape, dtype = torch.int64, device = device)
        packed = torch.empty((count * 128,), dtype = torch.uint8, device = device)
        if reference is None:
            reference = torch.cat(expected)
            self.references[signature] = reference
            self.counts["guard_reference_templates"] += 1
        else:
            self.counts["guard_reference_template_hits"] += 1
        # Retain host argument source, addresses and destination before the first copy.
        for ticket in tickets:
            ticket["guard_copy_owners"] = (cpu, addresses, packed, reference, self.library)
        addresses.record_stream(stream)
        packed.record_stream(stream)
        addresses.copy_(cpu, non_blocking = True)
        rc = self.fn(addresses.data_ptr(), packed.data_ptr(), count, stream._as_parameter_)
        if rc:
            raise RuntimeError(f"guard pack submission failed {rc}")
        self.counts["guard_pack_submissions"] += 1
        self.counts["guard_bytes_checked"] += count * 128
        return packed, reference
