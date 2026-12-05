"""Native Autograd/transaction adapter, retaining the verified device and queue ABI."""

from pathlib import Path
from collections import Counter
import hashlib, json, importlib.util, sys

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT


def checked(path):
    m = json.loads((path.parent / "manifest.json").read_text())
    if m["returncode"] or hashlib.sha256(path.read_bytes()).hexdigest() != m["artifact_sha256"]:
        raise RuntimeError("native runtime build identity mismatch")
    return m["artifact_sha256"]


class Runtime:
    def __init__(self, *args, **kwargs):
        build = kwargs.pop("native_build", "build/native-align-v1")
        if (
            args not in ((), ("v17",))
            or kwargs.get("host_build") not in (None, "native-v3")
            or kwargs.get("queue_build") not in (None, "queue-v1")
        ):
            raise ValueError("unsupported native runtime build selection")
        if set(kwargs) - {"host_build", "queue_build"}:
            raise ValueError("unsupported native runtime options")
        library = ROOT / build / "_pto_native_autograd_v1.so"
        self.host_identity = checked(library)
        device = OPS / "build/v17/libpto_elementwise_v1.so"
        queue = OPS / "build/queue-v1/libpto_elementwise_queue_v1.so"
        self.identity = checked(device)
        self.queue_identity = checked(queue)
        spec = importlib.util.spec_from_file_location("_pto_native_autograd_v1", library)
        self.host = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.host)
        self.cap = self.host.create(str(device), str(queue))
        self.enabled = True
        self.use_provider = None
        self._counts = Counter()
        self.max_pending = 128
        self.pending_byte_limit = 536870912

    def active(self):
        return self.enabled and (self.use_provider is None or self.use_provider())

    @property
    def counts(self):
        for k, v in self.host.summary(self.cap)["counts"].items():
            self._counts[k] = v
        return self._counts

    @property
    def pending(self):
        return range(self.host.summary(self.cap)["pending"])

    @property
    def poison(self):
        return self.host.summary(self.cap)["poisoned"]

    def norm(self, x, w, eps):
        return self.host.norm(self.cap, x, w, eps)

    def silu(self, x, up):
        return self.host.silu(self.cap, x, up)

    def launch(
        self,
        op,
        x,
        w,
        g = None,
        eps = 1e-6,
    ):
        try:
            return self.host.launch(self.cap, op, x, w, g, eps)
        except RuntimeError as e:
            if not self.poison:
                raise ValueError(str(e)) from e
            raise

    def drain(self):
        return self.host.drain(self.cap)

    def summary(self):
        r = self.host.summary(self.cap)
        r["poisoned"] = bool(r["poisoned"])
        r["counts"] = {**self._counts, **r["counts"]}
        r.update(
            library_sha256 = self.identity,
            host_library_sha256 = self.host_identity,
            queue_library_sha256 = self.queue_identity,
            max_pending = 128,
            pending_byte_limit = 536870912,
            native_autograd = True,
            ordered_device_guard_init = True,
            device_implementation = "manual PTO-ISA",
            norm_weight_gradient_supported = False,
        )
        return r

    def set_fault(self, value):
        self.host.fault(self.cap, value)

    def corrupt_guard(self):
        self.host.corrupt(self.cap)

    def global_summary(self):
        return self.host.global_summary()


class Norm:
    @staticmethod
    def apply(x, w, eps, rt):
        return rt.norm(x, w, eps)


class SiluUp:
    @staticmethod
    def apply(x, up, rt):
        return rt.silu(x, up)


_spec = importlib.util.spec_from_file_location(
    "_native_install_methods", OPS / "source/module_install.py"
)
_methods = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_methods)
_methods.Norm = Norm
_methods.SiluUp = SiluUp
install = _methods.install
