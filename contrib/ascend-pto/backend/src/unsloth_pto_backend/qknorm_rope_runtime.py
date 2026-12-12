from pathlib import Path
import json, hashlib
from .native_ticket_queue import Queue
from .qknorm_rope_hook import install


class Runtime:
    def __init__(self, model, backend, stage):
        self.stage = Path(stage)
        self.poisoned = False
        self._stream_wrappers = {}
        self.queue = Queue(self, [], max_tickets = 32)
        p = self.stage / "build/qknorm-rope-v1/candidate.so"
        m = json.loads((p.parent / "manifest.json").read_text())
        self.sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if m["returncode"] or self.sha != m["artifact_sha256"]:
            raise RuntimeError("qknorm build identity mismatch")
        self.queue.native.load_qknorm_rope(self.queue.cap, str(p))
        self.counts, self.restore_hook = install(model, backend, self.queue.native, self.queue.cap)

    def drain(self):
        self.queue.drain()

    def summary(self):
        return dict(counts = dict(self.counts), queue = self.queue.summary(), device_sha256 = self.sha)

    def restore(self):
        self.restore_hook()
        self.restore_hook = None
