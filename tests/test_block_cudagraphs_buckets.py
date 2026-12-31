# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
import torch

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_buckets", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()


class _Layer(torch.nn.Module):
    pass


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_BLOCK_CUDAGRAPHS"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_auto_platform_reason", lambda: None)
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 4)
    for key in bc.BUCKET_STATS:
        monkeypatch.setitem(bc.BUCKET_STATS, key, 0)
    bc._WRAPPED_CLASSES.add(_Layer)


@pytest.mark.parametrize(
    "length, bucket",
    [
        (1, 64),
        (64, 64),
        (65, 80),
        (100, 112),
        (128, 128),
        (129, 160),
        (300, 320),
        (513, 640),
        (1000, 1024),
        (1025, 1280),
        (2048, 2048),
        (2049, 2304),
        (4097, 4352),
    ],
)
def test_bucket_lengths(length, bucket):
    assert bc.graph_bucket_length(length) == bucket
    assert bc.graph_bucket_length(bucket) == bucket


def test_bucket_padding_bounded_and_few_shapes():
    lengths = range(65, 4097)
    shapes = {bc.graph_bucket_length(n) for n in lengths}
    assert len(shapes) == 28 <= bc._BUCKET_MAX_SHAPES
    worst = max((bc.graph_bucket_length(n) - n) / n for n in lengths)
    assert worst < 0.25
    assert max(bc.graph_bucket_length(n) - n for n in range(65, 16385)) < 256


def test_uncapped_step_keeps_octave_buckets(monkeypatch):
    monkeypatch.setattr(bc, "_BUCKET_MAX_STEP", 0)
    assert bc.graph_bucket_length(2049) == 2560
    assert len({bc.graph_bucket_length(n) for n in range(65, 4097)}) == 24


def test_buckets_off_keeps_length(monkeypatch):
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 0)
    assert bc.graph_bucket_length(300) == 300
    assert not bc._bucketed_shape((2, 320, 8))


class _Model(torch.nn.Module):
    class config:
        pad_token_id = 7


def _batch(B = 2, L = 100):
    ids = torch.randint(10, 50, (B, L))
    mask = torch.ones(B, L, dtype = torch.long)
    mask[1, 60:] = 0
    labels = ids.clone()
    labels[mask == 0] = -100
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def test_pads_training_batch_to_bucket():
    model = _Model().train()
    batch = _batch()
    batch["position_ids"] = torch.arange(100).expand(2, 100).clone()
    out = bc.bucket_training_inputs(model, batch)
    assert out["input_ids"].shape == (2, 112)
    assert torch.equal(out["input_ids"][:, :100], batch["input_ids"])
    assert (out["input_ids"][:, 100:] == 7).all()
    assert (out["attention_mask"][:, 100:] == 0).all()
    assert (out["labels"][:, 100:] == -100).all()
    assert torch.equal(out["position_ids"][0], torch.arange(112))
    assert bc.BUCKET_STATS["padded"] == 1 and bc.BUCKET_STATS["extra_tokens"] == 24


@pytest.mark.parametrize(
    "case", ["eval", "off", "auto_off", "packed", "mask4d", "no_mask", "exact"]
)
def test_leaves_other_batches_alone(monkeypatch, case):
    model = _Model().train()
    batch = _batch()
    if case == "eval":
        model.eval()
    elif case == "off":
        monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "off")
    elif case == "auto_off":
        bc._CUDAGRAPH_STATE["auto"]["phase"] = "off"
    elif case == "packed":
        batch["packed_seq_lengths"] = torch.tensor([60, 40])
    elif case == "mask4d":
        batch["attention_mask"] = torch.ones(2, 1, 100, 100)
    elif case == "no_mask":
        batch.pop("attention_mask")
    elif case == "exact":
        batch = _batch(L = 112)
    out = bc.bucket_training_inputs(model, batch)
    assert out is batch


def test_shift_labels_padded_with_ignore_index():
    batch = _batch()
    batch["shift_labels"] = batch["labels"].clone()
    out = bc.bucket_training_inputs(_Model().train(), batch)
    assert out["shift_labels"].shape == (2, 112)
    assert (out["shift_labels"][:, 100:] == -100).all()


@pytest.mark.parametrize("limit, expected", [(100, 100), (111, 100), (112, 112), (2048, 112)])
def test_bucket_never_exceeds_max_seq_length(limit, expected):
    model = _Model().train()
    model.max_seq_length = limit
    out = bc.bucket_training_inputs(model, _batch())
    assert out["input_ids"].shape[1] == expected
    assert out["labels"].shape[1] == expected


def test_forced_graphs_off_stops_padding():
    bc._CUDAGRAPH_STATE["off"] = "shapes"
    batch = _batch()
    assert bc.bucket_training_inputs(_Model().train(), batch) is batch


def test_collator_wraps_and_forwards(monkeypatch):
    class Collator:
        padding_free = False
        pad_to_multiple_of = None

        def __call__(self, features):
            return _batch()

    class Args:
        dataloader_num_workers = 0

    class Trainer:
        pass

    trainer = Trainer()
    trainer.args = Args()
    trainer.model = _Model().train()
    trainer.data_collator = Collator()
    assert bc.install_bucket_collator(trainer)
    assert not bc.install_bucket_collator(trainer)  # once
    assert trainer.data_collator.pad_to_multiple_of is None
    assert trainer.data_collator([{}])["input_ids"].shape[1] == 112
    # The Trainer fetches the next batches after an evaluation, before model.train().
    trainer.model.eval()
    assert trainer.data_collator([{}])["input_ids"].shape[1] == 112


@pytest.mark.parametrize("split", ["cp", "tp", "pp", "pp beside", None])
def test_no_padding_for_a_layout_that_never_records_graphs(monkeypatch, split):
    class Trainer:
        pass

    trainer = Trainer()
    trainer.args = None
    trainer.model = _Model().train()
    trainer.data_collator = lambda features: _batch()
    if split in ("pp", "pp beside"):
        stages = 2 if split == "pp" else 1
        trainer._unsloth_pipeline_parallel = types.SimpleNamespace(num_stages = stages)
    kept = _batch()["input_ids"].shape[1]
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "graph_buckets_wanted", lambda: True)
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    monkeypatch.setattr(
        bc, "_auto_cp_reason", lambda: "context parallel" if split == "cp" else None
    )
    tensor = types.SimpleNamespace(is_tensor_parallel = lambda model: split == "tp")
    monkeypatch.setitem(sys.modules, "unsloth.models.tp_native", tensor)
    assert bc.install_bucket_collator(trainer)
    padded = trainer.data_collator([{}])["input_ids"].shape[1] != kept
    assert padded == (split in ("pp", None))


def _own_loss(
    outputs,
    labels,
    num_items_in_batch = None,
):
    return None


def _own_loss_60(
    outputs,
    labels,
    num_items_in_batch = None,
    ignore_index = 60,
):
    return None


@pytest.mark.parametrize(
    "smoother, loss, masked, fill",
    [
        (None, None, False, -100),
        (-100, None, False, -100),
        (60, None, False, 60),
        (None, _own_loss, True, -100),
        (None, _own_loss, False, None),
        (None, _own_loss_60, False, None),
    ],
)
def test_added_labels_are_the_ones_the_loss_skips(smoother, loss, masked, fill):
    batch = _batch()
    batch["labels"] = torch.ones_like(batch["input_ids"])
    if masked:
        batch["labels"][:, 0] = -100
    length = batch["labels"].shape[1]

    class Trainer:
        data_collator = staticmethod(lambda features: dict(batch))
        args = type("Args", (), {"dataloader_num_workers": 0})()
        label_smoother = smoother and type("LabelSmoother", (), {"ignore_index": smoother})()
        compute_loss_func = staticmethod(loss) if loss else None

    trainer = Trainer()
    trainer.model = _Model().train()
    assert bc.install_bucket_collator(trainer)
    out = trainer.data_collator([{}])
    assert torch.equal(out["labels"][:, :length], batch["labels"])
    assert out["labels"].shape == out["input_ids"].shape == out["attention_mask"].shape
    if fill is None:
        assert out["labels"].shape[1] == length
    else:
        assert out["labels"].shape[1] == 112 and out["labels"][:, length:].eq(fill).all()
        assert out["attention_mask"][:, length:].eq(0).all()


def test_document_starts_take_the_index_too():
    ids = torch.arange(10, 22).view(2, 6)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    for index in (-100, 60):
        out = bc._padded_to_packed({"input_ids": ids, "labels": ids.clone()}, ids, mask, index)
        assert out["labels"].tolist() == [[index, 11, 12, 13, index, 17, 18, 19, 20, 21]]


def _dataloader_hook():
    import ast

    path = os.path.join(_DIR, "_utils.py")
    source = open(path, encoding = "utf-8").read()
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "_install_bucket_dataloader_hook"
    )
    import functools

    namespace = {"functools": functools, "sys": sys}
    exec(ast.get_source_segment(source, node), namespace)
    return namespace["_install_bucket_dataloader_hook"]


def test_train_batches_after_evaluation_stay_bucketed(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    datasets = pytest.importorskip("datasets")
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)

    def collate(features):
        length = max(len(f["input_ids"]) for f in features)
        ids = torch.tensor(
            [f["input_ids"] + [0] * (length - len(f["input_ids"])) for f in features]
        )
        mask = torch.tensor(
            [[1] * len(f["input_ids"]) + [0] * (length - len(f["input_ids"])) for f in features]
        )
        labels = ids.masked_fill(mask == 0, -100)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    seen, eval_seen = [], []

    class Trainer(transformers.Trainer):
        def training_step(self, model, inputs, *args, **kwargs):
            seen.append(inputs["input_ids"].shape[1])
            return super().training_step(model, inputs, *args, **kwargs)

        def prediction_step(self, model, inputs, *args, **kwargs):
            eval_seen.append(inputs["input_ids"].shape[1])
            return super().prediction_step(model, inputs, *args, **kwargs)

    _dataloader_hook()(Trainer)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        pad_token_id = 0,
    )
    torch.manual_seed(0)
    lengths = [70, 75, 81, 86, 90, 93, 97, 99] * 4
    rows = [{"input_ids": [1 + (i * 7 + j) % 63 for j in range(n)]} for i, n in enumerate(lengths)]
    args = transformers.TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        gradient_accumulation_steps = 2,
        max_steps = 6,
        eval_strategy = "steps",
        eval_steps = 2,
        save_strategy = "no",
        report_to = [],
        use_cpu = True,
        disable_tqdm = True,
    )
    trainer = Trainer(
        model = transformers.LlamaForCausalLM(config),
        args = args,
        train_dataset = datasets.Dataset.from_list(rows),
        eval_dataset = datasets.Dataset.from_list(rows[:3]),
        data_collator = collate,
    )
    trainer.train()
    assert len(seen) == 12 and eval_seen
    assert all(bc.graph_bucket_length(n) == n for n in seen), seen
    assert trainer.data_collator is collate
    # Eval batches keep their own length.
    assert any(bc.graph_bucket_length(n) != n for n in eval_seen), eval_seen


@pytest.mark.parametrize("why", ["padding_free", "workers", "graphs_off"])
def test_collator_not_wrapped(monkeypatch, why):
    class Collator:
        padding_free = why == "padding_free"

        def __call__(self, features):
            return _batch()

    class Args:
        dataloader_num_workers = 2 if why == "workers" else 0

    class Trainer:
        pass

    if why == "graphs_off":
        monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "off")
    # Padding-free collators wrap only while packed graphs are on (see the packed buckets test).
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", False)
    trainer = Trainer()
    trainer.args = Args()
    trainer.data_collator = collator = Collator()
    assert not bc.install_bucket_collator(trainer)
    assert trainer.data_collator is collator


def _harness(
    monkeypatch,
    host = 3e-3,
    gpu = 1e-3,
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

    class BucketDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    bc._wrap(BucketDecoderLayer, dict(bc._COMPILE_OPTIONS))
    layers = torch.nn.ModuleList([BucketDecoderLayer(), BucketDecoderLayer()]).train()
    return layers, calls


def _step(layers, calls, L):
    calls.clear()
    x = torch.randn(2, L, 8, requires_grad = True)
    h = x
    for layer in layers:
        h = layer(h)
    h.sum().backward()
    return list(calls)


def test_auto_probes_across_bucket_shapes_and_turns_on(monkeypatch):
    layers, calls = _harness(monkeypatch)
    lengths = [128, 160, 128, 192, 224, 128, 160, 192]
    seen = [_step(layers, calls, L) for L in lengths]
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "on", auto
    assert seen[-1] == ["graphs", "graphs"]
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_auto_unbucketed_length_change_still_turns_off(monkeypatch):
    layers, calls = _harness(monkeypatch)
    _step(layers, calls, 128)
    _step(layers, calls, 130)
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "off" and auto["why"] == "batch shape changed"


def test_auto_gpu_bound_stops_padding(monkeypatch):
    layers, calls = _harness(monkeypatch, host = 1e-3, gpu = 3e-3)
    for L in [128, 160, 128, 160, 128, 160]:
        _step(layers, calls, L)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "off"
    batch = _batch()
    assert bc.bucket_training_inputs(_Model().train(), batch) is batch


def test_bucketed_loss_and_grads_match_unpadded():
    """Right-padding to the bucket under a causal mask leaves the loss and every gradient unchanged."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 256,
        pad_token_id = 0,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).float().train()
    batch = _batch(B = 3, L = 70)
    batch["input_ids"] = batch["input_ids"].clamp(max = 63)
    batch["labels"] = torch.where(batch["labels"] == -100, batch["labels"], batch["input_ids"])

    def run(inputs):
        model.zero_grad(set_to_none = True)
        loss = model(**inputs).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}

    padded = bc.bucket_training_inputs(model, batch)
    assert padded["input_ids"].shape[1] == 80
    loss0, grads0 = run(batch)
    loss1, grads1 = run(padded)
    torch.testing.assert_close(loss1, loss0, rtol = 0, atol = 1e-6)
    for name in grads0:
        torch.testing.assert_close(
            grads1[name],
            grads0[name],
            rtol = 1e-5,
            atol = 1e-6,
            msg = lambda m, name = name: f"{name}: {m}",
        )
