# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A LoRA GGUF exported from a packed GGUF model names the GGUF it was trained on, and nothing else in it changes."""

import os

import numpy as np
import pytest
import torch
from torch import nn

gguf = pytest.importorskip("gguf")

from unsloth.models import gguf_packed  # noqa: E402


def _value(field):
    return gguf_packed._gguf_field_value(field, gguf)


def _write_lora_gguf(
    path,
    base_model_url = None,
    alignment = None,
):
    writer = gguf.GGUFWriter(str(path), arch = "qwen3")
    if alignment is not None:
        writer.add_custom_alignment(alignment)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 32.0)
    writer.add_string("general.name", "Lora_Gguf")
    writer.add_array("general.tags", ["unsloth", "llama.cpp"])
    writer.add_key_value(
        gguf.Keys.Adapter.ALORA_INVOCATION_TOKENS,
        [7, 8, 9],
        gguf.GGUFValueType.ARRAY,
        sub_type = gguf.GGUFValueType.UINT32,
    )
    if base_model_url is not None:
        writer.add_uint32("general.base_model.count", 1)
        writer.add_string("general.base_model.0.name", "Folder")
        writer.add_string("general.base_model.0.repo_url", base_model_url)
    rng = np.random.default_rng(0)
    tensors = {
        "blk.0.attn_q.weight.lora_a": rng.standard_normal((16, 64)).astype(np.float16),
        "blk.0.attn_q.weight.lora_b": rng.standard_normal((64, 16)).astype(np.float16),
        "blk.0.ffn_down.weight.lora_a": rng.standard_normal((16, 96)).astype(np.float32),
    }
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


def _fields(path):
    reader = gguf.GGUFReader(str(path))
    fields = {name: _value(f) for name, f in reader.fields.items() if not name.startswith("GGUF.")}
    tensors = {t.name: np.array(t.data) for t in reader.tensors}
    types = {name: [int(x) for x in f.types] for name, f in reader.fields.items()}
    return fields, tensors, types


@pytest.mark.parametrize(
    "base_model_id, repo",
    [
        ("unsloth/Qwen3-0.6B-GGUF", "unsloth/Qwen3-0.6B-GGUF"),
        ("/home/someone/private/q3_06b", None),
    ],
)
def test_stamp_names_the_trained_gguf_and_keeps_everything_else(tmp_path, base_model_id, repo):
    path = tmp_path / "adapter-lora-f16.gguf"
    leaked = "https://huggingface.co//home/someone/private/q3_06b"
    tensors = _write_lora_gguf(path, base_model_url = leaked)
    before, _, before_types = _fields(path)
    identity = {"file": "Qwen3-0.6B-Q4_K_M.gguf", "size": 396705472, "sha256": "a" * 64}

    assert gguf_packed.stamp_lora_gguf_base(path, identity, base_model_id) is True

    after, after_tensors, after_types = _fields(path)
    assert not os.path.exists(str(path) + ".stamp")
    for name, data in tensors.items():
        assert after_tensors[name].dtype == data.dtype
        np.testing.assert_array_equal(after_tensors[name].reshape(data.shape), data)
    for key, value in before.items():
        if key.startswith("general.base_model."):
            continue
        assert after[key] == value, key
        assert after_types[key] == before_types[key], key
    assert after["adapter.alora.invocation_tokens"] == [7, 8, 9]
    assert after["general.base_model.count"] == 1
    assert after["general.base_model.0.name"] == "Qwen3-0.6B-Q4_K_M"
    assert after["adapter.unsloth.base_gguf"] == "Qwen3-0.6B-Q4_K_M.gguf"
    assert after["adapter.unsloth.base_gguf.size"] == 396705472
    assert after["adapter.unsloth.base_gguf.sha256"] == "a" * 64
    if repo is None:
        # A local base: the folder path the converter put in the URL is gone, and no repo is claimed.
        assert "general.base_model.0.repo_url" not in after
        assert "adapter.unsloth.base_gguf.repo" not in after
        assert all("/home/someone" not in str(v) for v in after.values())
    else:
        assert after["general.base_model.0.repo_url"] == f"https://huggingface.co/{repo}"
        assert after["adapter.unsloth.base_gguf.repo"] == repo


def test_stamping_twice_keeps_one_record(tmp_path):
    path = tmp_path / "a.gguf"
    _write_lora_gguf(path)
    first = {"file": "M-Q8_0.gguf", "size": 10}
    second = {"file": "M-Q4_K_M.gguf", "size": 5}
    assert gguf_packed.stamp_lora_gguf_base(path, first, "org/M-GGUF")
    assert gguf_packed.stamp_lora_gguf_base(path, second, "org/M-GGUF")
    fields, _, _ = _fields(path)
    assert fields["adapter.unsloth.base_gguf"] == "M-Q4_K_M.gguf"
    assert "adapter.unsloth.base_gguf.sha256" not in fields
    assert fields["general.base_model.count"] == 1


def test_stamp_keeps_a_custom_alignment(tmp_path):
    path = tmp_path / "aligned.gguf"
    tensors = _write_lora_gguf(path, alignment = 512)
    assert gguf_packed.stamp_lora_gguf_base(
        path, {"file": "M-Q4_K_M.gguf", "size": 5}, "org/M-GGUF"
    )
    fields, after, _ = _fields(path)
    assert fields["general.alignment"] == 512
    for name, data in tensors.items():
        np.testing.assert_array_equal(after[name].reshape(data.shape), data)


@pytest.mark.parametrize("endian", ["LITTLE", "BIG"])
def test_stamp_keeps_tensor_values_of_either_byte_order(tmp_path, endian):
    path = tmp_path / f"{endian.lower()}.gguf"
    endianess = getattr(gguf.GGUFEndian, endian)
    writer = gguf.GGUFWriter(str(path), arch = "qwen3", endianess = endianess)
    writer.add_type(gguf.GGUFType.ADAPTER)
    data = np.array([[1.0, 2.0], [3.0, -4.5]], dtype = np.float32)
    writer.add_tensor("blk.0.attn_q.weight.lora_a", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    before = np.array(gguf.GGUFReader(str(path)).tensors[0].data)
    assert gguf_packed.stamp_lora_gguf_base(path, {"file": "M-Q4_K_M.gguf", "size": 5}, None)
    reader = gguf.GGUFReader(str(path))
    assert reader.endianess == endianess
    assert _value(reader.fields["adapter.unsloth.base_gguf"]) == "M-Q4_K_M.gguf"
    np.testing.assert_array_equal(np.array(reader.tensors[0].data), before)


@pytest.mark.skipif(os.name == "nt", reason = "POSIX file modes")
def test_stamp_keeps_the_file_mode_and_leaves_no_temporary(tmp_path):
    path = tmp_path / "a.gguf"
    _write_lora_gguf(path)
    os.chmod(path, 0o644)
    planted = tmp_path / "a.gguf.stamp"
    planted.write_bytes(b"someone else's file")
    assert gguf_packed.stamp_lora_gguf_base(
        path, {"file": "M-Q4_K_M.gguf", "size": 5}, "org/M-GGUF"
    )
    assert os.stat(path).st_mode & 0o777 == 0o644
    assert planted.read_bytes() == b"someone else's file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.gguf", "a.gguf.stamp"]


def test_a_file_the_reader_cannot_parse_is_left_as_it_was(tmp_path, capsys):
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"not a gguf file")
    assert gguf_packed.stamp_lora_gguf_base(path, {"file": "x.gguf", "size": 1}) is False
    assert path.read_bytes() == b"not a gguf file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["broken.gguf"]
    assert "could not record the base GGUF" in capsys.readouterr().out


def test_record_reads_the_sha256_of_a_hub_download_without_hashing(tmp_path):
    blob = "0123456789abcdef" * 4
    blobs = tmp_path / "models--org--M-GGUF" / "blobs"
    snapshot = tmp_path / "models--org--M-GGUF" / "snapshots" / "rev"
    blobs.mkdir(parents = True)
    snapshot.mkdir(parents = True)
    (blobs / blob).write_bytes(b"x" * 123)
    link = snapshot / "M-Q4_K_M.gguf"
    try:
        os.symlink(blobs / blob, link)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    model = nn.Linear(2, 2)
    gguf_packed._record_gguf_base(model, str(link))
    assert model._unsloth_gguf_base == {"file": "M-Q4_K_M.gguf", "size": 123, "sha256": blob}


def test_record_of_a_local_and_a_split_file(tmp_path):
    local = tmp_path / "M-Q8_0.gguf"
    local.write_bytes(b"y" * 7)
    model = nn.Linear(2, 2)
    gguf_packed._record_gguf_base(model, str(local))
    assert model._unsloth_gguf_base == {"file": "M-Q8_0.gguf", "size": 7}

    shards = [tmp_path / f"M-Q4_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
    for i, shard in enumerate(shards):
        shard.write_bytes(b"z" * (i + 3))
    split = nn.Linear(2, 2)
    gguf_packed._record_gguf_base(split, str(shards[0]))
    assert split._unsloth_gguf_base == {"file": shards[0].name, "size": 7}


def test_the_export_note_names_the_file_and_the_other_quantizations():
    note = gguf_packed.lora_gguf_base_note({"file": "M-UD-IQ1_S.gguf", "size": 1})
    assert "M-UD-IQ1_S.gguf" in note and "adapter.unsloth.base_gguf" in note
    assert "other quantizations" in note
