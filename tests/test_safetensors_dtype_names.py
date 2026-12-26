# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Every dtype name a safetensors header can hold: one tiny file each, read by the sharded (tensor / pipeline parallel,
FSDP2) loader. Before, a bitsandbytes 4-bit checkpoint with an FP8 lookup table stopped with KeyError: 'F8_E4M3'."""

import ast
import json
import os
import struct

import pytest
import torch

pytest.importorskip("safetensors")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# name: (torch type, bits per value)
DTYPES = {
    "BOOL": ("bool", 8),
    "U8": ("uint8", 8),
    "I8": ("int8", 8),
    "U16": ("uint16", 16),
    "I16": ("int16", 16),
    "U32": ("uint32", 32),
    "I32": ("int32", 32),
    "U64": ("uint64", 64),
    "I64": ("int64", 64),
    "F4": ("float4_e2m1fn_x2", 4),
    "F8_E4M3": ("float8_e4m3fn", 8),
    "F8_E5M2": ("float8_e5m2", 8),
    "F8_E4M3FNUZ": ("float8_e4m3fnuz", 8),
    "F8_E5M2FNUZ": ("float8_e5m2fnuz", 8),
    "F8_E8M0": ("float8_e8m0fnu", 8),
    "F16": ("float16", 16),
    "BF16": ("bfloat16", 16),
    "F32": ("float32", 32),
    "F64": ("float64", 64),
    "C64": ("complex64", 64),
}
SIX_BIT = ("F6_E2M3", "F6_E3M2")  # torch has no type for these


def _write(path, tensors):
    """{key: (dtype name, shape, bytes)} as a safetensors file, without the library's own table."""
    header, data = {}, b""
    for key, (name, shape, raw) in tensors.items():
        header[key] = {
            "dtype": name,
            "shape": shape,
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    head = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + data)
    return str(path)


def _raw(
    name,
    bits,
    values = 32,
):
    count = values * bits // 8
    return bytes((i * 7) % 2 if name == "BOOL" else (i * 7 + 3) % 60 for i in range(count))


def _reader(path, *keys):
    from unsloth.models.tp_native import _SliceReader
    return _SliceReader({key: path for key in keys})


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8).flatten()


@pytest.mark.parametrize("name", list(DTYPES))
def test_the_sharded_loader_reads_every_dtype(name, tmp_path):
    from unsloth.models.bnb_sharded_load import meta_state_dict

    attr, bits = DTYPES[name]
    dtype = getattr(torch, attr, None)
    if dtype is None:
        pytest.skip(f"this torch has no {attr}")
    raw = _raw(name, bits)
    path = _write(tmp_path / "x.safetensors", {"x": (name, [4, 8], raw)})
    try:
        from safetensors import safe_open
        with safe_open(path, framework = "pt") as f:
            f.get_tensor("x")
    except Exception as error:
        pytest.skip(f"this safetensors cannot read {name}: {error}")
    reader = _reader(path, "x")
    want = torch.frombuffer(bytearray(raw), dtype = torch.uint8)
    shape = (4, 4) if name == "F4" else (4, 8)
    assert reader.shape("x") == shape
    [(key, meta)] = meta_state_dict(reader).items()
    assert (key, meta.dtype, tuple(meta.shape)) == ("x", dtype, shape)
    whole = reader.full_to("x", dtype, "cpu")
    assert whole.dtype == dtype and tuple(whole.shape) == shape
    assert torch.equal(_bytes(whole), want)
    row = reader.rows_to("x", 1, 3, dtype, "cpu")
    assert torch.equal(_bytes(row), want[len(raw) // 4 : 3 * len(raw) // 4])


@pytest.mark.parametrize("name", ["F8_E4M3", "F8_E5M2", "F8_E8M0"])
def test_fp8_values_become_the_model_dtype(name, tmp_path):
    dtype = getattr(torch, DTYPES[name][0], None)
    if dtype is None:
        pytest.skip("this torch lacks the type")
    raw = _raw(name, 8)
    reader = _reader(_write(tmp_path / "x.safetensors", {"x": (name, [4, 8], raw)}), "x")
    want = torch.frombuffer(bytearray(raw), dtype = dtype).view(4, 8).float()
    assert torch.equal(reader.full_to("x", torch.float32, "cpu"), want)


@pytest.mark.parametrize("name", SIX_BIT)
def test_a_dtype_torch_lacks_names_the_tensor(name, tmp_path):
    from unsloth.models.bnb_sharded_load import meta_state_dict
    path = _write(tmp_path / "x.safetensors", {"layers.0.table.weight": (name, [4, 8], bytes(24))})
    with pytest.raises(ValueError, match = f"layers.0.table.weight.*{name}"):
        meta_state_dict(_reader(path, "layers.0.table.weight"))


def _table(path, name):
    """A module level dict literal, read without importing the module."""
    with open(os.path.join(REPO, path), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return ast.literal_eval(node.value)
    raise AssertionError(f"{path} has no {name}")


@pytest.mark.parametrize(
    "path,name",
    [
        ("unsloth/parallel_auto.py", "_DTYPE_BYTES"),
        ("studio/backend/core/inference/diffusion_comfy_components.py", "_HEADER_DTYPE_BYTES"),
        ("studio/backend/core/inference/diffusion_comfy_quant.py", "_DTYPE_BYTES"),
        ("studio/backend/core/inference/diffusion_modelopt_fp8.py", "_DTYPE_BYTES"),
        ("studio/backend/core/inference/diffusion_lora.py", "_SAFETENSORS_DTYPE_BYTES"),
    ],
)
def test_size_tables_know_the_fp8_and_unsigned_names(path, name):
    table = _table(path, name)
    for dtype in (
        "F8_E4M3",
        "F8_E5M2",
        "F8_E8M0",
        "U16",
        "U32",
        "U64",
        "BF16",
        "F16",
        "F32",
        "I64",
    ):
        assert table.get(dtype) == DTYPES[dtype][1] / 8, (path, dtype, table.get(dtype))
    for dtype, size in table.items():
        assert dtype in SIX_BIT or size == DTYPES[dtype][1] / 8, (path, dtype, size)
