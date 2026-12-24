# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A llama.cpp from December 2026 or later stores 4 dimensions for every tensor of a GGUF: (4096, 2048) became
(4096, 2048, 1, 1). Every Studio reader must answer the same for the file as it was written before and after."""

import ast
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from utils.gguf_dims import drop_padded_dims, read_padded_ggufs  # noqa: E402

T = gguf.GGMLQuantizationType
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def pad_gguf_dims(raw: bytes) -> bytes:
    """The same file as a new llama.cpp stores it."""
    pos, alignment = 24, 32
    n_tensors, n_kv = struct.unpack_from("<QQ", raw, 8)

    def number(fmt):
        nonlocal pos
        value = struct.unpack_from(fmt, raw, pos)[0]
        pos += struct.calcsize(fmt)
        return value

    def text():
        nonlocal pos
        size = number("<Q")
        pos += size
        return raw[pos - size : pos]

    def skip(kind):
        nonlocal pos
        if kind == 8:
            text()
        elif kind == 9:
            item, count = number("<I"), number("<Q")
            for _ in range(count):
                skip(item)
        else:
            pos += _SIZES[kind]

    for _ in range(n_kv):
        key, kind = text(), number("<I")
        if key == b"general.alignment":
            alignment = struct.unpack_from("<I", raw, pos)[0]
        skip(kind)
    out = bytearray(raw[:pos])
    for _ in range(n_tensors):
        start = pos
        text()
        out += raw[start:pos]
        dims = [number("<Q") for _ in range(number("<I"))]
        assert len(dims) <= 4
        out += struct.pack("<I4Q", 4, *dims, *[1] * (4 - len(dims)))
        out += raw[pos : pos + 12]
        pos += 12
    out += b"\0" * (-len(out) % alignment)
    return bytes(out) + raw[pos + -pos % alignment :]


def _write(
    path,
    tensors,
    arch = "llama",
):
    """``tensors``: {name: (rows first shape, type)}."""
    rng = np.random.default_rng(0)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_block_count(1)
    writer.add_embedding_length(64)
    writer.add_context_length(128)
    writer.add_head_count(4)
    writer.add_head_count_kv(4)
    for name, (shape, kind) in tensors.items():
        data = gguf.quants.quantize(rng.standard_normal(shape).astype(np.float32), kind)
        writer.add_tensor(name, data, raw_dtype = kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _both(
    tmp_path,
    tensors,
    arch = "llama",
):
    """(the file as older versions wrote it, the padded one)."""
    short = _write(tmp_path / "short.gguf", tensors, arch)
    padded = tmp_path / "padded.gguf"
    padded.write_bytes(pad_gguf_dims(short.read_bytes()))
    return str(short), str(padded)


LLM = {
    "token_embd.weight": ((96, 64), T.Q8_0),
    "blk.0.attn_q.weight": ((64, 64), T.Q4_0),
    "blk.0.attn_norm.weight": ((64,), T.F32),
    "blk.0.ffn_gate_exps.weight": ((4, 64, 64), T.Q4_0),
    "blk.0.ffn_up_exps.weight": ((4, 64, 64), T.Q8_0),
    "blk.0.ffn_down.weight": ((64, 64), T.Q8_0),
    "blk.0.ffn_down.scale": ((1,), T.F32),
    "per_layer_token_embd.weight": ((96, 64), T.Q8_0),
    "output.weight": ((96, 64), T.Q8_0),
}


def _training_sizes(path):
    from core.training.parallel_plan import gguf_packed_sizes
    return gguf_packed_sizes(path)


def _offload_layout(path):
    from core.inference.offload_layout import layout_from_gguf
    return layout_from_gguf(path)


def _launch_scan(path):
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._gguf_scan_tensor_bytes(path, also = lambda name: True)


def _weight_types(path):
    from core.inference.llama_cpp import _gguf_file_bytes_by_type, _gguf_weight_types
    return _gguf_weight_types(path), _gguf_file_bytes_by_type(path, os.path.getsize(path), 0)


def _lookup_table(path):
    from hub.utils.gguf_lookup_tables import header_of_local
    return header_of_local(path)


def _named_tensor(path):
    from utils.models.gguf_metadata import _gguf_has_classifier_head, _parse_gguf_has_named_tensor
    return _gguf_has_classifier_head(path), _parse_gguf_has_named_tensor(path, "output.weight")


@pytest.mark.parametrize(
    "read",
    [_training_sizes, _offload_layout, _launch_scan, _weight_types, _lookup_table, _named_tensor],
)
@pytest.mark.parametrize("arch", ["llama", "gemma4", "qwen4exp"])
def test_language_model_readers(tmp_path, read, arch):
    short, padded = _both(tmp_path, LLM, arch)
    answer = read(short)
    assert answer
    if read is _training_sizes:  # the vocabulary and LoRA parameters the estimate multiplies
        assert answer["vocab"] == 96 and answer["lora_in_out"] > 0
    assert read(padded) == answer


def test_qwen4_mtp_head_is_recognised(tmp_path):
    from core.inference.llama_cpp import _QWEN4_MTP_HEAD_TENSOR, _qwen4_mtp_head_sha256

    name = _QWEN4_MTP_HEAD_TENSOR.decode()
    short, padded = _both(tmp_path, {name: ((128,), T.F32), "output_norm.weight": ((8,), T.F32)})
    assert len(_qwen4_mtp_head_sha256(short, 0, 0)) == 64
    assert _qwen4_mtp_head_sha256(padded, 0, 0) == _qwen4_mtp_head_sha256(short, 0, 0)


def test_header_only_update_of_a_requantized_file(tmp_path):
    """The Hub re-upload differs in its header alone, so only that is downloaded."""
    from hub.utils.gguf_header_delta import _layout_of_local

    old, new = (_layout_of_local(Path(path), 1 << 20) for path in _both(tmp_path, LLM))
    assert old.tensors == new.tensors
    assert old.data_offset != new.data_offset


FLUX1 = {
    "double_blocks.0.img_attn.qkv.weight": ((96, 32), T.Q8_0),
    "single_blocks.0.linear1.weight": ((64, 32), T.Q8_0),
    "vector_in.in_layer.weight": ((32, 32), T.F16),
    "guidance_in.in_layer.weight": ((32, 32), T.F16),
    "img_in.weight": ((32, 64), T.F16),
    "img_in.bias": ((32,), T.F32),
}
FLUX2 = {
    "double_stream_modulation_img.lin.weight": ((64, 6144), T.F16),
    "single_stream_modulation.lin.weight": ((64, 6144), T.F16),
    "img_in.weight": ((6144, 8), T.F16),
    "img_in.bias": ((16,), T.F32),
}


@pytest.mark.parametrize(
    "tensors, family", [(FLUX1, "flux.1"), (FLUX2, "flux.2-dev")], ids = ["flux1", "flux2"]
)
def test_image_model_is_recognised(tmp_path, tensors, family):
    from core.inference import diffusion_content, diffusion_families

    short, padded = _both(tmp_path, tensors, "flux")
    assert diffusion_content.inspect_checkpoint(short).family == family
    assert diffusion_content.inspect_checkpoint(padded) == diffusion_content.inspect_checkpoint(
        short
    )
    inner = diffusion_families.gguf_flux2_inner_dim(short)
    assert diffusion_families.gguf_flux2_inner_dim(padded) == inner
    # The same file before it is downloaded: its tensor table alone.
    tables = [
        [(t.name, list(t.shape)) for t in diffusion_families._gguf_header_tensors(raw)]
        for raw in (Path(short).read_bytes(), Path(padded).read_bytes())
    ]
    assert tables[0] == tables[1]


def test_a_real_4d_shape_is_kept(tmp_path):
    from core.inference.diffusion_content import _read_gguf_header

    tensors = {
        "patch.weight": ((8, 1, 3, 3), T.F32),
        "one_in.weight": ((1, 8, 3, 3), T.F32),
        "row.weight": ((1, 32), T.F32),
        "bias": ((8,), T.F32),
    }
    short, padded = _both(tmp_path, tensors)
    want = {name: list(shape) for name, (shape, _kind) in tensors.items()}
    assert _read_gguf_header(short)[0] == want
    # What an older llama-quantize wrote for the same weights: it dropped ones at the end as well.
    want |= {"one_in.weight": [8, 3, 3], "row.weight": [32]}
    assert _read_gguf_header(padded)[0] == want


def test_whole_pipeline_memory_estimate(tmp_path):
    from core.inference.diffusion_gguf_pipeline import whole_pipeline_gguf_resident_mib

    prefix = "model.diffusion_model."
    tensors = {
        f"{prefix}a.weight": ((1024, 2048), T.Q4_0),
        f"{prefix}conv.weight": ((8, 4, 3, 3), T.F16),
        "first_stage_model.b.weight": ((512, 1024), T.Q8_0),
    }
    short, padded = _both(tmp_path, tensors)
    assert whole_pipeline_gguf_resident_mib(short) == 2
    assert whole_pipeline_gguf_resident_mib(padded) == 2


@pytest.mark.parametrize("mapped", ["1", "0"])
def test_diffusers_gets_the_real_shapes(tmp_path, monkeypatch, mapped):
    torch = pytest.importorskip("torch")
    mlu = pytest.importorskip("diffusers.models.model_loading_utils")
    from core.inference import diffusion_gguf_mmap as gm

    tensors = {**FLUX1, "conv.weight": ((8, 4, 3, 3), T.F16), "bf16.weight": ((8, 32), T.BF16)}
    short, padded = _both(tmp_path, tensors, "flux")
    monkeypatch.setenv(gm.GGUF_MMAP_ENV, mapped)  # "0" is also what Windows does
    gm.install_gguf_mmap()
    try:
        states = [mlu.load_gguf_checkpoint(path) for path in (short, padded)]
    finally:
        gm.uninstall_gguf_mmap()
    assert states[0]["img_in.bias"].shape == (32,)
    for name, value in states[0].items():
        assert value.shape == states[1][name].shape, name
        assert torch.equal(
            value.as_subclass(torch.Tensor), states[1][name].as_subclass(torch.Tensor)
        ), name


def test_mlx_conversion_writes_the_same_file(tmp_path):
    from core.inference import mlx_diffusion_convert as conv

    tensors = {
        "layers.0.attention.qkv.weight": ((192, 64), T.Q4_0),
        "layers.0.feed_forward.w1.weight": ((96, 64), T.Q8_0),
        "layers.0.attention.q_norm.weight": ((64,), T.F32),
        "context_refiner.0.feed_forward.w2.weight": ((32, 64), T.BF16),
        "cap_pad_token": ((64,), T.F32),
    }
    files = []
    for path in _both(tmp_path, tensors, "z-image"):
        out = tmp_path / (path[-8:] + "-out")
        assert conv.planned_output_bytes(path)[4] < conv.planned_output_bytes(path)[0]
        conv.convert_gguf_to_mflux(path, out, dense_bits = 4)
        raw = (out / "transformer" / conv.OUTPUT_FILENAME).read_bytes()
        files.append(raw.replace(b"short.gguf", b"").replace(b"padded.gguf", b""))
    size = [struct.unpack("<Q", raw[:8])[0] for raw in files]
    assert files[0][8:].split(b"}", 1)[1].strip() and size[0] - size[1] in range(-8, 9)
    assert files[0][8:].replace(b" ", b"") == files[1][8:].replace(b" ", b"")


def test_minimax_h3_conditioner_loads(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from core.inference import video_minimax_h3_te as te

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(64, 32, bias = False)
            self.norm = torch.nn.Parameter(torch.zeros(64))
            self.patch = torch.nn.Parameter(torch.zeros(4, 2, 2, 3, 3))

    tensors = {
        "proj.weight": ((32, 64), T.Q4_0),
        "norm": ((64,), T.F32),
        "patch": ((8, 2, 3, 3), T.F32),
    }
    states = []
    for path in _both(tmp_path, tensors):
        encoder = Encoder()
        state, quantized, _swapped = te._h3_gguf_state(encoder, path, torch.float32)
        assert quantized == {"proj"} and state["norm"].shape == (64,)
        states.append({**state, "proj": encoder.proj.weight.as_subclass(torch.Tensor)})
    assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])


def test_the_npu_converter_process_reads_the_real_shapes(tmp_path):
    """The Q4NX converter is a download, so a stand-in with its two entry points prints what it is given."""
    from core.export import q4nx

    package = tmp_path / "q4nx"
    package.mkdir()
    (package / "gguf_tensor.py").write_text("class GGUFTensor:\n    unpack = None\n")
    (package / "__init__.py").write_text(
        "import gguf, types\n"
        "def create_converter(path, family):\n"
        "    shapes = [(t.name, t.shape.tolist(), t.data.shape) for t in gguf.GGUFReader(path).tensors]\n"
        "    return types.SimpleNamespace(convert = lambda **kw: print(shapes))\n"
    )
    printed = [
        subprocess.run(
            [sys.executable, "-c", q4nx._RUN_CONVERTER, path, str(tmp_path)],
            cwd = tmp_path,
            capture_output = True,
            text = True,
            check = True,
        ).stdout
        for path in _both(tmp_path, LLM)
    ]
    assert "('blk.0.attn_norm.weight', [64], (64,))" in printed[0]
    assert printed[1] == printed[0]


def test_only_a_file_written_that_way_loses_its_ones(tmp_path):
    padded = [(16, 32, 1, 1), (16, 1, 1, 1), (3, 3, 1, 8), (1, 1, 1, 1)]
    assert drop_padded_dims(padded) == [(16, 32), (16,), (3, 3, 1, 8), (1,)]
    older = [(16, 32), (3, 3, 8, 1)]
    assert drop_padded_dims(older) == older
    read_padded_ggufs()
    patched = gguf.GGUFReader._build_tensors
    read_padded_ggufs()
    assert gguf.GGUFReader._build_tensors is patched  # once per process
    short, padded = (gguf.GGUFReader(path) for path in _both(tmp_path, LLM))
    for a, b in zip(short.tensors, padded.tensors):
        assert (a.shape.tolist(), a.data.shape) == (b.shape.tolist(), b.data.shape)
        assert (a.data == b.data).all()


def test_core_has_the_same_rule():
    core = Path(__file__).resolve().parents[3] / "unsloth" / "_gguf_load.py"
    tree = ast.parse(core.read_text(encoding = "utf-8"))
    rule = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "drop_padded_dims"]
    if not rule:
        pytest.skip("this Core has no drop_padded_dims yet")
    space = {"_GGML_MAX_DIMS": 4}
    exec(compile(ast.Module(rule, []), str(core), "exec"), space)
    for shapes in (
        [(16, 32, 1, 1), (3, 3, 8, 1), (1, 1, 1, 1)],
        [(16, 32), (3, 3, 8, 1)],
        [],
    ):
        assert space["drop_padded_dims"](shapes) == drop_padded_dims(shapes)
