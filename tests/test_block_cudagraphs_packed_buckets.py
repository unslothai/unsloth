# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Packed rows in block CUDA graphs, CPU only: bucketed lengths, static cu_seqlens, auto mode probing across them."""

import importlib.util
import os
import sys
import types
import weakref

import pytest
import torch

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_packed_buckets", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()
_platform_reason = bc._auto_platform_reason


class _Layer(torch.nn.Module):
    pass


class _Model(torch.nn.Module):
    class config:
        pad_token_id = 7


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_BLOCK_CUDAGRAPHS"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 0.0)
    monkeypatch.setattr(bc, "_auto_platform_reason", lambda: None)
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 4)
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", True)
    for key in bc.BUCKET_STATS:
        monkeypatch.setitem(bc.BUCKET_STATS, key, 0)
    bc._WRAPPED_CLASSES.add(_Layer)


def _packed(lengths = (60, 40), flash = False):
    total = sum(lengths)
    ids = torch.randint(10, 50, (1, total))
    labels = ids.clone()
    position_ids = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
    batch = {
        "input_ids": ids,
        "labels": labels,
        "position_ids": position_ids,
        "packed_seq_lengths": torch.tensor(lengths, dtype = torch.int32),
    }
    if flash:
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype = torch.int32)
        cu = torch.cat([cu, cu[-1:].expand(-cu.numel() % 16)])
        batch.update(
            cu_seq_lens_q = cu,
            cu_seq_lens_k = cu.clone(),
            max_length_q = max(lengths),
            max_length_k = max(lengths),
        )
    return batch


@pytest.mark.parametrize(
    "count, bucket", [(1, 4), (3, 4), (4, 4), (5, 8), (8, 8), (9, 16), (33, 64), (100, 128)]
)
def test_doc_buckets(count, bucket):
    assert bc.graph_doc_bucket(count) == bucket
    assert bc.graph_doc_bucket(bucket) == bucket


def test_packed_row_padded_with_one_pad_document():
    batch = _packed()
    out = bc.bucket_training_inputs(_Model().train(), batch)
    assert out["input_ids"].shape == (1, 112)
    assert torch.equal(out["input_ids"][:, :100], batch["input_ids"])
    assert (out["input_ids"][:, 100:] == 7).all()
    assert (out["labels"][:, 100:] == -100).all()
    assert torch.equal(out["labels"][:, :100], batch["labels"])
    assert torch.equal(out["position_ids"][0, 100:], torch.arange(12))
    assert torch.equal(out["position_ids"][:, :100], batch["position_ids"])
    assert out["packed_seq_lengths"].tolist() == [60, 40, 12]
    assert out["packed_seq_lengths"].dtype == torch.int32
    assert "attention_mask" not in out
    assert bc.BUCKET_STATS["packed"] == 1 and bc.BUCKET_STATS["extra_tokens"] == 12


@pytest.mark.parametrize("why", ["ROCm", "torch < 2.13"])
def test_auto_mode_never_pads_where_graphs_cannot_turn_on(monkeypatch, why):
    monkeypatch.setattr(bc, "_auto_platform_reason", lambda: why)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] != "off"
    assert not bc.graph_buckets_wanted()
    for batch in (_packed(), _packed(flash = True)):
        out = bc.bucket_training_inputs(_Model().train(), batch)
        assert out["input_ids"].shape == (1, 100)
        assert out["packed_seq_lengths"].tolist() == [60, 40]
    assert bc.BUCKET_STATS["padded"] == 0 and bc.BUCKET_STATS["extra_tokens"] == 0
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    assert bc.graph_buckets_wanted()


def test_auto_mode_never_pads_without_a_cuda_device(monkeypatch):
    monkeypatch.setattr(bc, "_auto_platform_reason", _platform_reason)
    monkeypatch.setattr(bc, "is_rocm_torch", lambda _torch: False)
    monkeypatch.setattr(bc, "_AUTO_MIN_TORCH", "2.0")
    monkeypatch.setattr(bc.torch.cuda, "is_available", lambda: False)
    out = bc.bucket_training_inputs(_Model().train(), _packed())
    assert out["input_ids"].shape == (1, 100) and bc.BUCKET_STATS["extra_tokens"] == 0
    monkeypatch.setattr(bc.torch.cuda, "is_available", lambda: True)
    assert bc.graph_buckets_wanted()


def test_auto_mode_never_pads_under_context_parallel(monkeypatch):
    """Context parallel turns auto graphs off at the first probed block: the batches before it stay unpadded too."""
    manager = types.ModuleType("unsloth.context_parallel")
    manager.get_cp_manager = lambda: object()
    monkeypatch.setitem(sys.modules, "unsloth.context_parallel", manager)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] != "off"
    out = bc.bucket_training_inputs(_Model().train(), _packed())
    assert out["input_ids"].shape == (1, 100) and out["packed_seq_lengths"].tolist() == [60, 40]
    ids = torch.randint(10, 50, (2, 100))
    padded = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    assert bc.bucket_training_inputs(_Model().train(), padded)["input_ids"].shape == (2, 100)
    assert bc.BUCKET_STATS["extra_tokens"] == 0


@pytest.mark.parametrize(
    "session, moe, env, length",
    [
        ({"kind": "DDP", "why": None}, False, True, 112),
        ({"why": None}, False, True, 112),
        ({"kind": "FSDP2", "why": None}, False, True, 112),
        ({"kind": "FSDP2", "why": "FSDP2 CPU offload"}, False, True, 100),
        ({"kind": "DeepSpeed", "why": None}, False, True, 100),
        ({"kind": "DDP", "why": None}, True, True, 100),
        ({"kind": "DDP", "why": None}, False, False, 100),
        (None, False, True, 100),
    ],
)
def test_several_ranks_pad_packed_rows_only_where_graphs_may_follow(
    monkeypatch, session, moe, env, length
):
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    monkeypatch.setattr(bc, "_AUTO_DIST_PACKED", env)
    trainer = type("SFTTrainer", (), {})()
    monkeypatch.setattr(bc, "_TRAINER", [weakref.ref(trainer)])
    bc._CUDAGRAPH_STATE["auto"].update(ddp = session, moe = moe)
    out = bc.bucket_training_inputs(_Model().train(), _packed())
    assert out["input_ids"].shape == (1, length)
    assert out["packed_seq_lengths"].tolist() == [60, 40] + [12] * (length == 112)
    # Rows packed inside the model: DPO and KTO pad them, GRPO does not.
    for name, inside in (("DPOTrainer", length), ("KTOTrainer", length), ("GRPOTrainer", 100)):
        other = type(name, (), {})()
        monkeypatch.setattr(bc, "_TRAINER", [weakref.ref(other)])
        assert bc.packed_row_bucket()(100) == inside
    monkeypatch.setattr(bc, "_TRAINER", [weakref.ref(trainer)])
    ids = torch.randint(10, 50, (2, 100))
    padded = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    assert bc.bucket_training_inputs(_Model().train(), padded)["input_ids"].shape == (2, 112)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    assert bc.bucket_training_inputs(_Model().train(), _packed())["input_ids"].shape == (1, 112)


def test_packed_row_flash_kwargs_follow_the_pad_document():
    batch = _packed(flash = True)
    out = bc.bucket_training_inputs(_Model().train(), batch)
    for key in ("cu_seq_lens_q", "cu_seq_lens_k"):
        cu = out[key]
        assert cu[:4].tolist() == [0, 60, 100, 112]
        assert (cu[4:] == 112).all() and cu.numel() == batch[key].numel() + 1
    assert out["max_length_q"] == out["max_length_k"] == 60


@pytest.mark.parametrize(
    "case", ["packed_off", "tail_outside_documents", "exact", "auto_off", "eval"]
)
def test_packed_rows_left_alone(monkeypatch, case):
    model = _Model().train()
    batch = _packed()
    if case == "packed_off":
        monkeypatch.setattr(bc, "_PACKED_GRAPHS", False)
    elif case == "tail_outside_documents":
        batch["packed_seq_lengths"] = torch.tensor([60, 30], dtype = torch.int32)
    elif case == "exact":
        batch = _packed((60, 52))
    elif case == "auto_off":
        bc._CUDAGRAPH_STATE["auto"]["phase"] = "off"
    elif case == "eval":
        model.eval()
    assert bc.bucket_training_inputs(model, batch) is batch


def test_padding_free_collator_wrapped_only_with_packed_graphs(monkeypatch):
    class Collator:
        padding_free = True

        def __call__(self, features):
            return _packed()

    class Args:
        dataloader_num_workers = 0

    class Trainer:
        pass

    trainer = Trainer()
    trainer.args = Args()
    trainer.model = _Model().train()
    trainer.data_collator = Collator()
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", False)
    assert not bc.install_bucket_collator(trainer)
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", True)
    assert bc.install_bucket_collator(trainer)
    assert trainer.data_collator([{}])["input_ids"].shape == (1, 112)


def test_packed_graph_layout_follows_buckets_and_graph_state(monkeypatch):
    assert bc.packed_graph_layout(112) and not bc.packed_graph_layout(100)
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", False)
    assert not bc.packed_graph_layout(112)
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", True)
    bc._CUDAGRAPH_STATE["auto"]["phase"] = "off"
    assert not bc.packed_graph_layout(112)


def test_bucketed_shape_accepts_packed_key():
    assert bc._bucketed_shape((1, 112, 8, 5))
    assert not bc._bucketed_shape((1, 112, 8, 6))
    assert not bc._bucketed_shape((1, 100, 8, 5))


def _dispatch_stub(monkeypatch):
    marked = [None]
    stub = types.SimpleNamespace(
        packed_row_static = lambda cu: marked[0] is not None and marked[0]() is cu
    )
    monkeypatch.setitem(sys.modules, bc._DISPATCH_MODULE, stub)
    return marked


def _harness(
    monkeypatch,
    host = 3e-3,
    gpu = 1e-3,
    forced = False,
):
    calls = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_auto_static_reason", lambda layer, hs: None)
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), host, gpu))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 * 2**30, 80 * 2**30))

    class PackedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    options = dict(bc._COMPILE_OPTIONS)
    if forced:
        options["triton.cudagraphs"] = True
    bc._wrap(PackedDecoderLayer, options)
    layers = torch.nn.ModuleList([PackedDecoderLayer(), PackedDecoderLayer()]).train()
    return layers, calls


def _step(
    layers,
    calls,
    marked,
    total,
    docs,
    static = True,
):
    calls.clear()
    cu = torch.zeros(docs + 1, dtype = torch.int32)
    marked[0] = weakref.ref(cu) if static else None
    kwargs = {bc._PACKED_BLOCK_KWARG: (cu, torch.empty(total, dtype = torch.uint8))}
    x = torch.randn(1, total, 8, requires_grad = True)
    h = x
    for layer in layers:
        h = layer(h, **kwargs)
    h.sum().backward()
    return list(calls)


def test_auto_static_packed_rows_probe_across_layouts_and_turn_on(monkeypatch):
    marked = _dispatch_stub(monkeypatch)
    layers, calls = _harness(monkeypatch)
    layouts = [(128, 4), (160, 8), (128, 8), (192, 4), (128, 4), (160, 8), (128, 4), (192, 8)]
    seen = [_step(layers, calls, marked, *layout) for layout in layouts]
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "on", auto
    assert seen[-1] == ["graphs", "graphs"]
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_auto_unbucketed_packed_rows_still_turn_graphs_off(monkeypatch):
    marked = _dispatch_stub(monkeypatch)
    layers, calls = _harness(monkeypatch)
    _step(layers, calls, marked, 128, 4, static = False)
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "off" and auto["why"] == "packed / padding-free rows"


def test_forced_graphs_keep_static_packed_rows_and_drop_plain_ones(monkeypatch):
    marked = _dispatch_stub(monkeypatch)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    layers, calls = _harness(monkeypatch, forced = True)
    assert _step(layers, calls, marked, 128, 4) == ["graphs", "graphs"]
    assert bc._CUDAGRAPH_STATE["off"] is None
    _step(layers, calls, marked, 128, 4, static = False)
    assert bc._CUDAGRAPH_STATE["off"] == "packed"


def test_new_graph_shape_needs_free_memory(monkeypatch):
    """Each new batch shape records more graphs into the shared pool: graphs turn off under the memory margin."""
    marked = _dispatch_stub(monkeypatch)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    layers, calls = _harness(monkeypatch, forced = True)
    room = [True]
    monkeypatch.setattr(bc, "_graph_memory_ok", lambda device, growth = 0: room[0])
    assert _step(layers, calls, marked, 128, 4) == ["graphs", "graphs"]
    room[0] = False
    assert _step(layers, calls, marked, 128, 4) == ["graphs", "graphs"]
    assert bc._CUDAGRAPH_STATE["off"] is None
    assert "graphs" not in _step(layers, calls, marked, 160, 8)
    assert bc._CUDAGRAPH_STATE["off"] == "memory"


@pytest.mark.parametrize(
    "free_gb, idle_gb, total_gb, env, ok",
    [
        (12, 0, 80, None, True),
        (6, 0, 80, None, False),
        (6, 3, 80, None, True),
        (2.5, 0, 16, None, True),
        (1.5, 0, 16, None, False),
        (1.5, 0, 16, "1", True),
    ],
)
def test_graph_memory_margin(monkeypatch, free_gb, idle_gb, total_gb, env, ok):
    G = 2**30
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device = None: (int(free_gb * G), int(total_gb * G))
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: int((1 + idle_gb) * G))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: G)
    monkeypatch.setattr(bc, "_GRAPH_FREE_GB", None if env is None else float(env))
    assert bc._graph_memory_ok(types.SimpleNamespace(type = "cuda", index = 0)) is ok
    assert bc._graph_memory_ok(torch.device("cpu")) is True


def _padded(lengths = (100, 60), L = 100):
    ids = torch.randint(10, 50, (len(lengths), L))
    mask = torch.zeros(len(lengths), L, dtype = torch.long)
    for i, n in enumerate(lengths):
        mask[i, :n] = 1
    labels = torch.where(mask.bool(), ids, torch.full_like(ids, -100))
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def test_padded_rows_become_one_packed_row(monkeypatch):
    monkeypatch.setattr(bc, "_PACK_PADDED", True)
    batch = _padded()
    out = bc.bucket_training_inputs(_Model().train(), batch, pack_padded = True)
    assert out["input_ids"].shape == (1, 160)
    assert "attention_mask" not in out
    assert out["packed_seq_lengths"].tolist() == [100, 60]
    assert torch.equal(out["input_ids"][0, :100], batch["input_ids"][0])
    assert torch.equal(out["input_ids"][0, 100:], batch["input_ids"][1, :60])
    assert torch.equal(out["position_ids"][0], torch.cat([torch.arange(100), torch.arange(60)]))
    assert out["labels"][0, 100] == -100
    assert torch.equal(out["labels"][0, 101:], batch["labels"][1, 1:60])
    assert bc.BUCKET_STATS["converted"] == 1


@pytest.mark.parametrize("verdict", [True, False, None])
def test_collator_packs_padded_rows_only_where_the_trainer_allows_packing(monkeypatch, verdict):
    monkeypatch.setattr(bc, "_PACK_PADDED", True)

    class Args:
        dataloader_num_workers = 0

    class Trainer:
        pass

    trainer = Trainer()
    trainer.args = Args()
    if verdict is not None:
        trainer.args._unsloth_pack_padded_ok = verdict
    trainer.model = _Model().train()
    trainer.data_collator = lambda features: _padded((100, 50))
    assert bc.install_bucket_collator(trainer)
    out = trainer.data_collator([{}])
    if verdict:
        assert out["packed_seq_lengths"].tolist() == [100, 50, 10]
    else:
        assert "packed_seq_lengths" not in out and out["input_ids"].shape[0] == 2
        assert bc.BUCKET_STATS["converted"] == 0


@pytest.mark.parametrize("where", ["config", "text_config", "call", "off"])
def test_packed_rows_with_router_aux_loss_keep_their_length(monkeypatch, where):
    """The router load balancing loss counts every packed_seq_lengths token: no pad document then."""
    model = _Model().train()
    batch = _packed()
    if where == "config":
        model.config = types.SimpleNamespace(output_router_logits = True)
    elif where == "text_config":
        text = types.SimpleNamespace(output_router_logits = True)
        model.config = types.SimpleNamespace(get_text_config = lambda: text)
    elif where == "call":
        batch["output_router_logits"] = True
    out = bc.bucket_training_inputs(model, batch)
    if where == "off":
        assert (
            out["packed_seq_lengths"].sum()
            == out["input_ids"].shape[1]
            > batch["input_ids"].shape[1]
        )
    else:
        assert out is batch


@pytest.mark.parametrize("aux", [True, False])
def test_router_aux_loss_turned_on_by_the_trainer_keeps_the_row(monkeypatch, aux):
    batch = _packed()

    class Collator:
        padding_free = True

        def __call__(self, features):
            return batch

    class Trainer:
        pass

    monkeypatch.setattr(bc, "_TRAINER", [None])
    trainer = Trainer()
    trainer.args = types.SimpleNamespace(dataloader_num_workers = 0)
    trainer.model, trainer.data_collator, trainer.aux_loss_enabled = (
        _Model().train(),
        Collator(),
        aux,
    )
    assert bc.install_bucket_collator(trainer)
    out = trainer.data_collator([{}])
    if aux:
        assert out is batch
    else:
        assert out["packed_seq_lengths"].tolist() == [60, 40, 12]


def test_packed_padded_rows_pad_only_the_total(monkeypatch):
    monkeypatch.setattr(bc, "_PACK_PADDED", True)
    out = bc.bucket_training_inputs(_Model().train(), _padded((100, 50)), pack_padded = True)
    assert out["input_ids"].shape == (1, 160)
    assert out["packed_seq_lengths"].tolist() == [100, 50, 10]
    assert (out["labels"][0, 150:] == -100).all()


@pytest.mark.parametrize(
    "case",
    ["off", "left_padded", "empty_row", "shift_labels", "one_row", "class_labels", "pixel_values"],
)
def test_padded_rows_not_packed(monkeypatch, case):
    monkeypatch.setattr(bc, "_PACK_PADDED", case != "off")
    batch = _padded()
    if case == "left_padded":
        batch["attention_mask"] = batch["attention_mask"].flip(1)
    elif case == "empty_row":
        batch["attention_mask"][1] = 0
    elif case == "shift_labels":
        batch["shift_labels"] = batch["labels"].clone()
    elif case == "one_row":
        batch = _padded((60,), L = 100)
    elif case == "class_labels":
        batch["labels"] = torch.tensor([1, 0])
    elif case == "pixel_values":
        batch["pixel_values"] = torch.zeros(2, 3, 8, 8)
    out = bc.bucket_training_inputs(_Model().train(), batch, pack_padded = True)
    assert "packed_seq_lengths" not in out
    assert bc.BUCKET_STATS["converted"] == 0


@pytest.mark.parametrize("varlen", ["compiled", "stock", "none"])
def test_padded_rows_stay_packed_after_graphs_turn_off(monkeypatch, varlen):
    """Graphs off (GPU-bound): padded rows still pack, but only while packed rows run the compiled varlen block."""
    monkeypatch.setattr(bc, "_PACK_PADDED", True)
    bc._CUDAGRAPH_STATE["auto"]["phase"] = "off"
    assert not bc.graph_buckets_wanted()
    stats = {"compiled": 0, "eager": 0, "static": 0}
    if varlen == "compiled":
        stats["compiled"] = 3
    elif varlen == "stock":
        stats.update(compiled = 3, eager = 1)
    monkeypatch.setitem(
        sys.modules, bc._DISPATCH_MODULE, types.SimpleNamespace(PACKED_BLOCK_STATS = stats)
    )
    out = bc.bucket_training_inputs(_Model().train(), _padded((100, 50)), pack_padded = True)
    if varlen == "compiled":
        assert out["input_ids"].shape == (1, 150)
        assert out["packed_seq_lengths"].tolist() == [100, 50]
        assert bc.BUCKET_STATS["converted"] == 1 and bc.BUCKET_STATS["packed"] == 0
    else:
        assert out["input_ids"].shape == (2, 100) and "packed_seq_lengths" not in out
        assert bc.BUCKET_STATS["converted"] == 0
    monkeypatch.setattr(bc, "_PACK_PADDED", False)
    plain = _padded((100, 50))
    assert bc.bucket_training_inputs(_Model().train(), plain) is plain


def test_packed_row_buckets_past_max_seq_length(monkeypatch):
    """Packed metadata lets the fast forward take an overlong row, so the limit is per document."""
    monkeypatch.setattr(bc, "_PACK_PADDED", True)
    model = _Model().train()
    model.max_seq_length = 100
    out = bc.bucket_training_inputs(model, _padded((100, 50)), pack_padded = True)
    assert out["input_ids"].shape == (1, 160)
    padded = bc.bucket_training_inputs(model, _padded((90, 60), L = 90), pack_padded = True)
    assert padded["input_ids"].shape == (1, 160)


@pytest.mark.parametrize(
    "major, hip, version, padded",
    [
        (7, None, "2.10.0+cu128", False),
        (8, None, "2.10.0+cu128", True),
        (9, "7.1", "2.10.0+rocm7.1", False),
        (11, None, "2.10.0+rocm7.1", False),
    ],
)
def test_packed_rows_unpadded_where_flash_varlen_cannot_run(
    monkeypatch, major, hip, version, padded
):
    """A T4 / V100 / ROCm device (also a +rocm wheel leaving torch.version.hip unset) never graphs a static packed row."""
    monkeypatch.setattr(bc, "_PACKED_FLASH_DEVICE", {}, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda index = None: (major, 5 if major == 7 else 0)
    )
    monkeypatch.setattr(
        torch.backends.cuda, "is_flash_attention_available", lambda: True, raising = False
    )
    for batch in (_packed(), _packed(flash = True)):
        out = bc.bucket_training_inputs(_Model().train(), batch)
        assert out["input_ids"].shape == ((1, 112) if padded else (1, 100))
        assert out["packed_seq_lengths"].tolist() == ([60, 40, 12] if padded else [60, 40])
    assert (bc.BUCKET_STATS["extra_tokens"] > 0) == padded
