"""Thin compatibility surface for native-owned attention transactions."""

from pathlib import Path
from collections import Counter
import ctypes, hashlib, json, importlib.util


class Publication:
    def __init__(self, queue, handle):
        self.queue = queue
        self.handle = handle
        self._consumer_event = None

    @property
    def checked(self):
        return bool(self.queue.native.checked(self.handle))

    @property
    def event(self):
        return self.handle

    @property
    def consumer_event(self):
        return self.handle if self.checked else self._consumer_event

    @consumer_event.setter
    def consumer_event(self, value):
        self._consumer_event = value


class Pending:
    def __init__(self, queue):
        self.queue = queue

    def __len__(self):
        return self.queue._summary()["pending"]

    def values(self):
        rows = self.queue.native.debug(self.queue.cap)
        for row in rows:
            row["publication"] = Publication(self.queue, row.pop("publication_handle"))
        return rows

    def __iter__(self):
        return iter(x["id"] for x in self.values())


class Queue:
    def __init__(
        self,
        runtime,
        quarantine,
        max_tickets = 4,
        max_bytes = 384 * 1024 * 1024,
    ):
        self.runtime = runtime
        self.quarantine = quarantine
        self._max_tickets = max_tickets
        self._max_bytes = max_bytes
        self.fault = 0
        self.pending = Pending(self)
        p = Path(runtime.stage) / "build/native-combined-v16/_pto_attention_queue_v13.so"
        m = json.loads((p.parent / "manifest.json").read_text())
        self.sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if m["returncode"] or self.sha != m["artifact_sha256"]:
            raise RuntimeError("native attention build identity mismatch")
        import sys, types

        namespace = (
            "_ascend_pto_native_"
            + self.sha[:16]
            + "_"
            + hashlib.sha256(str(p.resolve()).encode()).hexdigest()[:12]
        )
        if namespace not in sys.modules:
            package = types.ModuleType(namespace)
            package.__path__ = []
            sys.modules[namespace] = package
        module_name = namespace + "._pto_attention_queue_v13"
        if module_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(module_name, p)
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            sys.modules[module_name] = loaded
        self.native = sys.modules[module_name]
        paths = [
            "build/prepare-v1b/libpto_attention_prepare_v1.so",
            "operators-v1/build/v17/libpto_elementwise_v1.so",
            "build/attention-key128-v5/libpto_attention_forward_v5.so",
            "build/backward-causal-v5/libpto_attention_backward_v5.so",
            "build/decode-key128-v3/libpto_decode_forward_v3.so",
        ]
        paths.append("build/decode-gqa-v13/libpto_decode_gqa_v13.so")
        paths.append("build/decode-fused-v16/libpto_decode_fused_v16.so")
        paths.append("build/decode-d64-v1/libpto_decode_fused_v16.so")
        guard_path = Path(runtime.stage) / "build/guard-semantics-v1/libpto_guard_semantics_v1.so"
        guard_manifest = json.loads((guard_path.parent / "manifest.json").read_text())
        if (
            guard_manifest["returncode"]
            or hashlib.sha256(guard_path.read_bytes()).hexdigest()
            != guard_manifest["artifact_sha256"]
        ):
            raise RuntimeError("fused guard device identity mismatch")
        paths.append("build/guard-semantics-v1/libpto_guard_semantics_v1.so")
        self.cap = self.native.create(
            [str(Path(runtime.stage) / x) for x in paths], max_tickets, max_bytes
        )

    def _call(self, name, *args):
        try:
            return getattr(self.native, name)(self.cap, *args)
        except BaseException:
            self.runtime.poisoned = True
            self.runtime._stream_wrappers.clear()
            # The native ledger, not this Python exception, owns submitted resources.
            raise

    def _summary(self):
        return self.native.summary(self.cap)

    @property
    def counts(self):
        return Counter(self._summary()["counts"])

    @property
    def max_tickets(self):
        return self._max_tickets

    @max_tickets.setter
    def max_tickets(self, value):
        self.native.configure(self.cap, value, self._max_bytes, self.fault)
        self._max_tickets = value

    @property
    def max_bytes(self):
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value):
        self.native.configure(self.cap, self._max_tickets, value, self.fault)
        self._max_bytes = value

    @property
    def bytes(self):
        return self._summary()["pending_bytes"]

    @property
    def peak_bytes(self):
        return self._summary()["peak_pending_bytes"]

    @property
    def peak_tickets(self):
        return self._summary()["peak_pending_tickets"]

    def set_fault(self, value):
        self.native.configure(self.cap, self._max_tickets, self._max_bytes, value)
        self.fault = value

    def check_healthy(self):
        if self.runtime.poisoned:
            raise RuntimeError("quarantined native attention queue; owners retained")

    def reserve(self, estimate):
        self.check_healthy()
        return self._call("reserve", estimate)

    def submit(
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
        self.check_healthy()
        descriptors = getattr(args, "_prepare_copies", ())
        copies = (
            descriptors
            if isinstance(descriptors, bytes)
            else b"".join(bytes(x) for x in descriptors)
        )
        handle = self._call(
            "submit",
            kind,
            ctypes.cast(fn, ctypes.c_void_p).value,
            bytes(args),
            copies,
            owners,
            guards,
            versions,
            checks,
            stream.device.index,
            stream.stream_id,
            *((args._policy_saved,) if hasattr(args, "_policy_saved") else ()),
        )
        return Publication(self, handle)

    def consume(self, publication, stream, tensors):
        self.check_healthy()
        return self._call(
            "consume", publication.handle, stream.device.index, stream.stream_id, tensors
        )

    def drain(self):
        self.check_healthy()
        return self._call("drain")

    def summary(self):
        r = self._summary()
        r.update(
            native_owned = True,
            native_library_sha256 = self.sha,
            single_oversize_policy = "isolated synchronous checked completion",
            saved_owner_policy = "native publication -> saved Autograd tensors -> actual consuming ticket",
        )
        return r
