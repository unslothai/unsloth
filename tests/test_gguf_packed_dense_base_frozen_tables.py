# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The dense base must carry the decoded frozen engram table."""

import json
import os
import sys

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _saved(directory):
    index = json.load(open(os.path.join(directory, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for name, fn in index.items():
        with safe_open(os.path.join(directory, fn), "pt") as f:
            out[name] = f.get_tensor(name)
    return out


def _reload_matches(model, directory, vocab, token_map):
    from transformers import AutoModelForCausalLM

    ids = torch.randint(3, vocab, (1, 12), generator = torch.Generator().manual_seed(5))
    with torch.no_grad():
        want = model(input_ids = ids).logits.float()
    for mode in ("gpu", "disk"):
        previous = os.environ.get("UNSLOTH_FROZEN_TABLE")
        os.environ["UNSLOTH_FROZEN_TABLE"] = mode
        try:
            loaded = AutoModelForCausalLM.from_pretrained(directory, dtype = torch.float32).eval()
        finally:
            if previous is None:
                os.environ.pop("UNSLOTH_FROZEN_TABLE", None)
            else:
                os.environ["UNSLOTH_FROZEN_TABLE"] = previous
        if token_map is not None:
            loaded.bind_token_map(token_map)
        with torch.no_grad():
            got = loaded(input_ids = ids).logits.float()
        assert float((got - want).abs().max() / want.abs().max()) < 1e-4, mode


def test_deepseek_v41_dense_base_keeps_the_engram_tables(tmp_path):
    import test_gguf_packed_deepseek_v41 as t

    t._skip_unless_supported()
    from unsloth.models import gguf_packed as gp

    paths, dense, engram_rows, config = t._build(tmp_path)
    model = t._gguf_load(paths)
    out = str(tmp_path / "dense_base")
    gp.write_gguf_dense_base(model, out)
    saved = _saved(out)
    for layer_id in engram_rows:
        key = f"model.engram_tables.{layer_id}.weight"
        assert key in saved, sorted(k for k in saved if "engram" in k)
        live = model.model.engram_tables[str(layer_id)]._decode_all()
        assert torch.equal(saved[key].float(), live.float()), key
    _reload_matches(model, out, t._VOCAB, t._TOKEN_MAP)


@pytest.mark.parametrize("little_ram", [False, True])
def test_qwen4exp_dense_base_keeps_the_ngram_table(tmp_path, monkeypatch, little_ram):
    import test_gguf_packed_qwen4exp as t

    t._skip_unless_supported()
    import unsloth  # noqa: F401
    from unsloth.models import gguf_packed as gp

    config, reference, state, tensors = t._build()
    kv, _ = t._metadata(config, reference)
    paths = t._write_split(tmp_path, kv, tensors)
    model = t._gguf_load(paths)
    out = str(tmp_path / "dense_base")
    if little_ram:
        from unsloth_zoo import frozen_table_store as fts

        if not hasattr(fts, "decoded_table_buffer"):
            pytest.skip(reason = "needs an unsloth_zoo with decoded_table_buffer")
        monkeypatch.setattr(fts, "_available_host_bytes", lambda: 1000)
        monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
        files, temporary = [], fts.tempfile.TemporaryFile
        monkeypatch.setattr(
            fts.tempfile, "TemporaryFile", lambda **kw: files.append(kw["dir"]) or temporary(**kw)
        )
    gp.write_gguf_dense_base(model, out)
    if little_ram:
        assert files == [out]
        monkeypatch.undo()
    saved = _saved(out)
    table_name = next(n for n in state if n.endswith("ngram_embedding.weight"))
    ngram = next(m for m in model.modules() if hasattr(m, "ngram_heads_offsets"))
    # The checkpoint's sharded layout (llama.cpp's qwen4exp converter cannot map a fused table, #22973).
    shards = _ngram_shards(saved, table_name)
    config = json.load(open(os.path.join(out, "config.json")))
    assert config["split_ngram_parts"] == len(shards)
    assert torch.equal(
        torch.cat([saved[k] for k in shards]).float(), ngram.ngram_embedding._decode_all().float()
    )
    _reload_matches(t._dense_experts(model), out, t._VOCAB, None)


def _ngram_shards(saved, table_name):
    prefix = table_name[: -len("weight")]
    assert table_name not in saved, "the fused n-gram table name is not one the GGUF converter maps"
    found = [k for k in saved if "ngram_embedding" in k and k.endswith("weight")]
    assert found and all(k.startswith(prefix + "shard_") for k in found), found
    return sorted(found, key = lambda k: int(k[len(prefix + "shard_") : -len(".weight")]))


@pytest.mark.parametrize("parts", [1, 3, 512])
def test_qwen4exp_dense_base_writes_the_configured_ngram_shards(tmp_path, parts):
    import test_gguf_packed_qwen4exp as t

    t._skip_unless_supported()
    import unsloth  # noqa: F401
    from unsloth.models import gguf_packed as gp

    config, reference, state, tensors = t._build()
    kv, _ = t._metadata(config, reference)
    model = t._gguf_load(t._write_split(tmp_path, kv, tensors))
    model.config.split_ngram_parts = parts
    out = str(tmp_path / "dense_base")
    # A small shard size spreads the table's shards over several files.
    gp.write_gguf_dense_base(model, out, max_shard_bytes = 1 << 16)
    saved = _saved(out)
    table_name = next(n for n in state if n.endswith("ngram_embedding.weight"))
    shards = _ngram_shards(saved, table_name)
    rows = next(m for m in model.modules() if hasattr(m, "ngram_heads_offsets")).ngram_embedding
    # torch.chunk, as transformers' save: never more shards than asked, and the config states how many there are.
    assert 1 <= len(shards) <= parts
    assert json.load(open(os.path.join(out, "config.json")))["split_ngram_parts"] == len(shards)
    assert sum(saved[k].shape[0] for k in shards) == rows.num_embeddings
    assert torch.equal(torch.cat([saved[k] for k in shards]).float(), rows._decode_all().float())
    _reload_matches(t._dense_experts(model), out, t._VOCAB, None)


def test_dense_base_refuses_a_table_too_big_for_ram_before_writing(tmp_path, monkeypatch):
    import test_gguf_packed_qwen4exp as t

    t._skip_unless_supported()
    import unsloth  # noqa: F401
    from unsloth.models import gguf_packed as gp
    from unsloth_zoo import frozen_table_store

    config, reference, state, tensors = t._build()
    kv, _ = t._metadata(config, reference)
    model = t._gguf_load(t._write_split(tmp_path, kv, tensors))
    monkeypatch.setattr(frozen_table_store, "_available_host_bytes", lambda: 1024)
    out = tmp_path / "dense_base"
    with pytest.raises(RuntimeError, match = "free host RAM"):
        gp.write_gguf_dense_base(model, str(out), max_shard_bytes = 1)
    assert not list(out.glob("*.safetensors"))


@pytest.mark.parametrize("parts", [1, 3])
def test_ngram_table_shards_are_views_safetensors_can_save(tmp_path, parts):
    from safetensors.torch import load_file, save_file

    from unsloth.models import gguf_packed as gp

    table = torch.randn(7, 4).to(torch.bfloat16)
    pieces = dict(
        gp._ngram_table_shards("model.ple_embedding.ngram_embedding.weight", table, parts)
    )
    assert len(pieces) == parts
    start, end = table.data_ptr(), table.data_ptr() + table.numel() * table.element_size()
    assert all(start <= piece.data_ptr() < end for piece in pieces.values()), "copied into RAM"
    save_file(pieces, str(tmp_path / "t.safetensors"))
    saved = load_file(str(tmp_path / "t.safetensors"))
    assert torch.equal(torch.cat([saved[k] for k in pieces]), table)


def test_dense_base_refuses_tables_that_together_overfill_the_disk(tmp_path, monkeypatch):
    import shutil
    import types

    from unsloth.models import gguf_packed as gp
    from unsloth_zoo import frozen_table_store as fts

    if not hasattr(fts, "decoded_table_buffer"):
        pytest.skip(reason = "needs an unsloth_zoo with decoded_table_buffer")
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 1000)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    free = [4000]
    monkeypatch.setattr(shutil, "disk_usage", lambda _: types.SimpleNamespace(free = free[0]))
    with fts.decoded_tables_beside(tmp_path):
        gp._check_disk_room([1000, 1000, 1000])
        free[0] = 3999
        with pytest.raises(RuntimeError, match = "3 decoded lookup tables"):
            gp._check_disk_room([1000, 1000, 1000])
        free[0] = 2400  # 800 fits in RAM: no room needed for a temporary copy
        gp._check_disk_room([800, 800, 800])
        free[0] = 2399
        with pytest.raises(RuntimeError, match = "3 decoded lookup tables"):
            gp._check_disk_room([800, 800, 800])


@pytest.mark.parametrize("little_ram", [False, True])
def test_dense_base_frees_each_table_file_before_the_next(tmp_path, monkeypatch, little_ram):
    import weakref

    import torch.nn as nn
    from safetensors.torch import save_file
    from transformers import LlamaConfig

    from unsloth.models import gguf_packed as gp
    from unsloth_zoo import frozen_table_store as fts

    if not hasattr(fts, "decoded_table_buffer"):
        pytest.skip(reason = "needs an unsloth_zoo with decoded_table_buffer")
    base = nn.Module()
    base.config = LlamaConfig()
    base.tables = nn.ModuleList()
    rows = [torch.randn(19, 16).to(torch.bfloat16) for _ in range(3)]
    for i, table in enumerate(rows):
        path = str(tmp_path / f"table{i}.safetensors")
        save_file({"emb.weight": table}, path)
        module = fts.UnslothFrozenTableEmbedding(19, 16, dtype = torch.bfloat16, table_name = "emb")
        module.frozen_table_store = fts.FrozenTableStore.from_checkpoint(
            path, {"weight": ["emb.weight"]}, mode = "disk"
        )
        module.export_decoded = "weight"
        base.tables.append(module)
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 500 if little_ram else 1 << 40)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    alive, others, buffer = [], [], gp._decoded_table_buffer

    def counted(shape, dtype):
        others.append(sum(ref() is not None for ref in alive))
        value = buffer(shape, dtype)
        alive.append(weakref.ref(value))
        return value

    monkeypatch.setattr(gp, "_decoded_table_buffer", counted)
    out = str(tmp_path / "dense_base")
    gp.write_gguf_dense_base(base, out, dtype = torch.bfloat16)
    if little_ram:
        assert others == [0, 0, 0]
    files = [f for f in os.listdir(out) if f.endswith(".safetensors")]
    assert len(files) == (3 if little_ram else 1)
    saved = _saved(out)
    for i, table in enumerate(rows):
        assert torch.equal(saved[f"tables.{i}.weight"], table)
        base.tables[i].frozen_table_store.close()


def test_dense_base_decodes_a_frozen_table_in_byte_bounded_tiles(tmp_path, monkeypatch):
    import torch.nn as nn
    from safetensors.torch import save_file

    from unsloth.models import gguf_packed as gp
    from unsloth_zoo.frozen_table_store import FrozenTableStore, UnslothFrozenTableEmbedding

    table = torch.randn(19, 16).to(torch.bfloat16)
    path = str(tmp_path / "table.safetensors")
    save_file({"emb.weight": table}, path)
    module = UnslothFrozenTableEmbedding(19, 16, dtype = torch.bfloat16, table_name = "emb")
    module.frozen_table_store = FrozenTableStore.from_checkpoint(
        path, {"weight": ["emb.weight"]}, mode = "disk"
    )
    module.export_decoded = "weight"
    base = nn.Module()
    base.emb = module
    sizes = []
    gather = module.frozen_table_store.gather

    def counted(ids, *args, **kwargs):
        sizes.append(ids.numel())
        return gather(ids, *args, **kwargs)

    monkeypatch.setattr(module.frozen_table_store, "gather", counted)
    for limit, want in ((256, [8, 8, 3]), (1, [1] * 19)):
        sizes.clear()
        monkeypatch.setattr(gp, "_FROZEN_EXPORT_TILE_BYTES", limit, raising = False)
        items = dict(gp._base_state_items(base, torch.bfloat16))
        assert sizes == want
        assert torch.equal(items["emb.weight"], table)
    module.frozen_table_store.close()


@pytest.mark.parametrize("parts", [None, 1, 3, 8, 512])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_stream_frozen_table_needs_disk_for_one_copy(tmp_path, monkeypatch, parts, dtype):
    import shutil
    import types

    from safetensors.torch import save_file
    from transformers import LlamaConfig

    from unsloth.models import gguf_packed as gp
    from unsloth_zoo import frozen_table_store as fts

    if sys.byteorder != "little" or not hasattr(fts, "decoded_table_buffer"):
        pytest.skip("needs the little-endian table writer and disk-backed Zoo")
    table = torch.arange(1031 * 16).reshape(1031, 16).to(dtype)
    path = str(tmp_path / "table.safetensors")
    save_file({"emb.weight": table}, path)
    module = fts.UnslothFrozenTableEmbedding(len(table), 16, dtype = dtype, table_name = "emb")
    module.frozen_table_store = fts.FrozenTableStore.from_checkpoint(
        path, {"weight": ["emb.weight"]}, mode = "disk"
    )
    module.export_decoded = "weight"
    base = torch.nn.Module()
    base.config = LlamaConfig()
    if parts is None:
        base.emb = module
    else:
        base.config.split_ngram_parts = parts
        base.model = torch.nn.Module()
        base.model.ple_embedding = torch.nn.Module()
        base.model.ple_embedding.ngram_embedding = module
    monkeypatch.delenv("UNSLOTH_GGUF_STREAM_TABLES", raising = False)
    monkeypatch.setattr(gp, "_FROZEN_STREAM_BYTES", 0, raising = False)
    monkeypatch.setattr(gp, "_FROZEN_EXPORT_TILE_BYTES", 1024)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 1000)
    free = [table.nbytes + table.nbytes // 2]
    monkeypatch.setattr(shutil, "disk_usage", lambda _: types.SimpleNamespace(free = free[0]))
    out = tmp_path / "dense"
    try:
        gp.write_gguf_dense_base(base, out, dtype = dtype, max_shard_bytes = 8192)
        saved = _saved(out)
        if parts is None:
            assert torch.equal(saved["emb.weight"], table)
        else:
            keys = _ngram_shards(saved, "model.ple_embedding.ngram_embedding.weight")
            pieces = table.chunk(parts)
            assert json.loads((out / "config.json").read_text())["split_ngram_parts"] == len(pieces)
            assert len(keys) == len(pieces)
            assert all(torch.equal(saved[k], piece) for k, piece in zip(keys, pieces))
        assert all(t.dtype == dtype for t in saved.values())
        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert index["metadata"]["total_size"] == table.nbytes
        free[0] = table.nbytes - 1
        with pytest.raises(RuntimeError, match = "free disk space"):
            gp.write_gguf_dense_base(base, tmp_path / "short", dtype = dtype)
        assert not list((tmp_path / "short").glob("*.safetensors"))
    finally:
        module.frozen_table_store.close()
