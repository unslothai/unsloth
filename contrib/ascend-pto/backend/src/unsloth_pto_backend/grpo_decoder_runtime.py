"""Component: fixed external KV buffers and exact-length full decoder graph pool."""

from pathlib import Path
import importlib.util, torch
from transformers import DynamicCache


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Graph:
    def __init__(self, host, driver, pool):
        self.host = host
        self.cap = host.create_graph(driver)
        self.private_pool = pool

    def __enter__(self):
        self.host.begin(self.cap, self.private_pool)
        return self

    def __exit__(self, *args):
        self.host.end(self.cap)

    def pool(self):
        return self.host.pool(self.cap)

    def replay(self):
        self.host.replay(self.cap)

    def reset(self):
        self.host.reset(self.cap)


class Runtime:
    def __init__(
        self,
        model,
        backend,
        entry,
        libraries,
        max_length = 412,
    ):
        self.model = model
        self.decoder = model.get_base_model().model
        self.backend = backend
        self.entry = Path(entry)
        self.libraries = Path(libraries)
        self.N = load(
            "_pto_native_autograd_v1",
            self.entry / "operators-v1/build/native-align-v1/_pto_native_autograd_v1.so",
        )
        self.D = load(
            "_pto_graph_driver_v1", self.entry / "build/decoder-graph-v1/_pto_graph_driver_v1.so"
        )
        self.driver = self.D.create_driver(0)
        self.pool = self.D.pool_handle()
        self.graphs = []
        self.bundles = []
        self.closed = False
        self.old_caps = (backend.operators.host, backend.operators.cap)
        backend.drain()
        backend.operators.host = self.N
        backend.operators.cap = self.N.create(
            str(self.entry / "operators-v1/build/v17/libpto_elementwise_v1.so"),
            str(self.entry / "operators-v1/build/queue-v1/libpto_elementwise_queue_v1.so"),
        )
        self.checker = self.N.create_guard_checker(
            str(self.entry / "operators-v1/build/v17/libpto_elementwise_v1.so")
        )
        self.x = torch.empty(
            (4, 1, self.decoder.config.hidden_size), dtype = torch.bfloat16, device = "npu"
        )
        self.cos = torch.empty((4, 1, 128), dtype = torch.bfloat16, device = "npu")
        self.sin = torch.empty_like(self.cos)
        self.kv = tuple(
            tuple(
                torch.empty((4, 8, max_length, 128), dtype = torch.bfloat16, device = "npu")
                for _ in range(2)
            )
            for _ in range(28)
        )
        self.max_length = max_length

    def cache(self, past_length):
        cache = DynamicCache(config = self.decoder.config)
        for layer, pair in zip(cache.layers, self.kv):
            layer.keys = pair[0].narrow(2, 0, past_length)
            layer.values = pair[1].narrow(2, 0, past_length)
            layer.dtype = torch.bfloat16
            layer.device = self.x.device
        return cache

    def forward_eager(self, x, cache, cos, sin, position):
        hidden = x
        for layer in self.decoder.layers:
            hidden = layer(
                hidden,
                attention_mask = None,
                position_ids = position.unsqueeze(0),
                past_key_values = cache,
                use_cache = True,
                cache_position = position,
                position_embeddings = (cos, sin),
            )
            if isinstance(hidden, tuple):
                hidden = hidden[0]
        return (self.decoder.norm(hidden),) + tuple(
            t for pair in cache.to_legacy_cache() for t in pair
        )

    def seed(self, x, past, cos, sin):
        self.x.copy_(x)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        for dst, src in zip(self.kv, past):
            for a, b in zip(dst, src):
                a.narrow(2, 0, b.shape[2]).copy_(b)

    def capture(self, x, past, cos, sin):
        n = past[0][0].shape[2]
        assert 0 < n < self.max_length
        self.seed(x, past, cos, sin)
        position = torch.tensor([n], device = "npu", dtype = torch.long)
        # Prime the original primitives once. Subsequent exact-length captures still
        # execute their complete original graph, replay, pool proof and all guards.
        # No captured parameter, validation result or guard content is cached here.
        if not self.bundles:
            warm = self.forward_eager(self.x, self.cache(n), self.cos, self.sin, position)
            self.backend.drain()
            del warm
        else:
            self.backend.drain()
        cache = self.cache(n)
        graph = Graph(self.D, self.driver, self.pool)
        self.graphs.append(graph)
        with graph:
            captured = self.forward_eager(self.x, cache, self.cos, self.sin, position)
            # Original cat and existing attention math precede copies. Every exact-length
            # graph shares stable external KV storage; no frozen KV or derived weights.
            for pair, out_pair in zip(self.kv, cache.to_legacy_cache()):
                for dst, src in zip(pair, out_pair):
                    dst.narrow(2, 0, n + 1).copy_(src)
        N = self.N
        ops = self.backend.operators
        lease = N.hold_graph_tickets(ops.cap)
        queues = (self.backend.qknorm.queue, self.backend.decode_runtime.queue)
        records = [r for q in queues for r in q.native.debug(q.cap)]
        pairs = [p for r in records for p in r["guards"]]
        publications = [r["publication_handle"] for r in records]
        graph.replay()
        torch.npu.synchronize()
        N.retire_graph_tickets(lease)
        for q in queues:
            q.drain()
        N.check_graph_guards(lease)
        N.check_tensor_guards(self.checker, pairs)
        owners = (
            tuple(p.detach() for p in self.model.parameters())
            + tuple(p.detach() for p in self.model.buffers())
            + (self.x, self.cos, self.sin, position)
            + tuple(t for pair in self.kv for t in pair)
        )
        before = torch.npu.memory_allocated()
        N.release_graph_tensor_owners(lease, graph, owners)
        attention = N.seal_tensor_guards(self.checker, pairs, graph)
        bundle = {
            "key_length": n + 1,
            "graph": graph,
            "hidden": captured[0].detach(),
            "norm": lease,
            "attention": attention,
            "events": publications,
            "owners": owners,
            "allocated_before_release": before,
        }
        self.bundles.append(bundle)
        del cache, captured, pairs, records
        bundle["allocated_after_release"] = torch.npu.memory_allocated()
        return bundle

    def check(self, b):
        self.N.check_graph_guards(b["norm"])
        self.N.check_guard_lease(b["attention"])

    def replay(self, b, x, past, cos, sin):
        self.seed(x, past, cos, sin)
        b["graph"].replay()
        self.check(b)

    def owned_outputs(self, b):
        return self.D.clone_many(
            (b["hidden"],)
            + tuple(t.narrow(2, 0, b["key_length"]) for pair in self.kv for t in pair)
        )

    def close(self):
        if self.closed:
            return
        torch.npu.synchronize()
        for graph in self.graphs:
            graph.reset()
        self.bundles.clear()
        self.graphs.clear()
        self.closed = True
