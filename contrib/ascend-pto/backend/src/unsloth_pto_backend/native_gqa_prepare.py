from pathlib import Path
import hashlib, json, importlib.util
from .device_preparation import CopyDesc


class NativeGQAPrepare:
    def __init__(self, stage, counts):
        p = Path(stage) / "build/native-gqa-prepare-v16/_v13_gqa_prepare.so"
        m = json.loads((p.parent / "manifest.json").read_text())
        self.sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if m["returncode"] or self.sha != m["artifact_sha256"]:
            raise RuntimeError("native decode preparation identity mismatch")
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
        module_name = namespace + "._v13_gqa_prepare"
        if module_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(module_name, p)
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            sys.modules[module_name] = loaded
        self.module = sys.modules[module_name]
        self.counts = counts
        self.enabled = True

    def prepare(self, q, k, v, n):
        if not self.enabled:
            import torch_npu
            if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (q, k, v)):
                raise ValueError("same-device base-format BF16 required")
            return None
        out = self.module.prepare(q, k, v, n)
        if out is None:
            self.counts["native_decode_layout_fallbacks"] += 1
            return None
        copies = out[9]
        self.counts["native_gqa_arenas"] += 1
        self.counts["device_prepared_copies"] += 3
        return (*out[:9], copies)
