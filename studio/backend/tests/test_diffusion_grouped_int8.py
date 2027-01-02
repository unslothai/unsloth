# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
nn = torch.nn

import core.inference.diffusion_comfy_quant as cq  # noqa: E402
import core.inference.diffusion_grouped_int8 as gi  # noqa: E402
from core.inference.diffusion_convrot import build_convrot_hadamard  # noqa: E402

from .test_diffusion_comfy_quant import DIM, GROUP, _conf, _convert, _save, _sfm, _Tiny  # noqa: E402

# 16 levels as 4-bit files carry them: sorted, inside [-1, 1].
BOOK = torch.tensor(
    [
        -0.98,
        -0.79,
        -0.64,
        -0.5,
        -0.38,
        -0.26,
        -0.16,
        -0.05,
        0.05,
        0.16,
        0.27,
        0.38,
        0.5,
        0.64,
        0.79,
        0.98,
    ]
)


def _reference_int8(qdata, s_rel, codebook, group, bits):
    """Decodes straight from the format description, independent of the vectorised decode."""
    raw = qdata.view(torch.uint8).to(torch.int64)
    rows, groups = s_rel.shape
    k = groups * group
    out = torch.empty(rows, k, dtype = torch.int8)
    steps = s_rel.view(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    for c in range(k):
        byte = raw[:, c // 2]
        code = (byte >> 4) & 0xF if c % 2 else byte & 0xF
        if bits == 6:
            code = code | (((raw[:, k // 2 + c // 4] >> (2 * (c % 4))) & 0x3) << 4)
        level = (
            codebook[code]
            if codebook is not None
            else code.to(torch.float32) - float(1 << (bits - 1))
        )
        out[:, c] = (
            (level.to(torch.float32) * steps[:, c // group]).round().clamp(-127, 127).to(torch.int8)
        )
    return out


@pytest.mark.parametrize("bits", [4, 6])
def test_pack_unpack_round_trip(bits):
    torch.manual_seed(0)
    codes = torch.randint(0, 1 << bits, (5, 64), dtype = torch.int32)
    packed = gi.pack_codes(codes, bits)
    assert packed.dtype == torch.int8 and tuple(packed.shape) == (5, 64 * bits // 8)
    assert torch.equal(gi.unpack_codes(packed, 64, bits), codes)


def test_bit_order_is_low_nibble_first_then_the_two_bit_plane():
    # column 0 = code 0x2A (low nibble 0xA, top bits 2), column 1 = 0x15, columns 2..31 = 0
    codes = torch.zeros(1, 32, dtype = torch.int32)
    codes[0, 0], codes[0, 1], codes[0, 5] = 0x2A, 0x15, 0x3F
    packed = gi.pack_codes(codes, 6).view(torch.uint8)[0]
    assert packed[0] == 0x5A  # col 1 low nibble (5) high, col 0 low nibble (A) low
    assert packed[2] == 0xF0  # col 5 is the high nibble of byte 2
    assert packed[16] == 0x2 | (0x1 << 2)  # top bits of cols 0..3 at bits 0, 2, 4, 6
    assert packed[17] == 0x3 << 2  # col 5 = byte 17 (5 // 4), bit 2 * (5 % 4)


@pytest.mark.parametrize(
    "bits, group, book", [(6, 16, None), (6, 32, None), (4, 16, BOOK), (4, 16, None)]
)
def test_decode_matches_the_format_reference_bit_for_bit(bits, group, book):
    torch.manual_seed(1)
    rows, k = 7, 512
    codes = torch.randint(0, 1 << bits, (rows, k), dtype = torch.int32)
    raw_steps = torch.randint(
        0, 0x7F, (rows, k // group), dtype = torch.uint8
    )  # every finite e4m3, subnormals too
    raw_steps[0, 0] = 0
    packed = gi.pack_codes(codes, bits)
    got = gi.decode_int8_torch(packed, raw_steps.view(torch.float8_e4m3fn), book, group, bits)
    assert torch.equal(got, _reference_int8(packed, raw_steps, book, group, bits))
    assert torch.equal(got, gi.decode_int8_torch(packed, raw_steps, book, group, bits))


def test_decode_rounds_ties_to_even():
    # level 1 (code 33) times steps 0.5 / 1.5 / 2.5: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2
    steps = torch.tensor([[0.5, 1.5, 2.5, 1.0]]).to(torch.float8_e4m3fn)
    codes = torch.full((1, 64), 33, dtype = torch.int32)
    got = gi.decode_int8_torch(gi.pack_codes(codes, 6), steps, None, 16, 6)
    assert got[0, ::16].tolist() == [0, 2, 2, 1]


@pytest.mark.parametrize(
    "fmt, group, book", [(gi.W6A8, 16, None), (gi.W6A8, 32, None), (gi.ASYM_W4A8, 16, BOOK)]
)
def test_writer_is_round_to_nearest_on_the_decoded_grid(fmt, group, book):
    torch.manual_seed(2)
    weight = torch.randn(24, 512)
    weight[3] *= 40.0  # an outlier row: its own channel scale
    t = gi.quantize_grouped(weight, fmt, group_size = group, codebook = book)
    bits = gi.GROUPED_BITS[fmt]
    assert t[""].dtype == torch.int8 and tuple(t[""].shape) == (24, 512 * bits // 8)
    assert t[".weight_s_rel"].dtype == torch.float8_e4m3fn and tuple(t[".weight_s_rel"].shape) == (
        24,
        512 // group,
    )
    assert t[".weight_s_channel"].dtype == torch.float32 and tuple(
        t[".weight_s_channel"].shape
    ) == (24,)
    q8 = gi.decode_int8_torch(t[""], t[".weight_s_rel"], t.get(".weight_codebook"), group, bits)
    # every code is the nearest decoded level to the rotated weight / channel scale
    h = build_convrot_hadamard(GROUP)
    target = (weight.reshape(24, -1, GROUP) @ h).reshape(24, 512) / t[".weight_s_channel"][:, None]
    steps = t[".weight_s_rel"].float().repeat_interleave(group, dim = 1)
    table = gi.level_table(bits, t.get(".weight_codebook"))
    if bits == 6:
        table = table[1:]  # the writer is symmetric: code 0 (-32) is never written
    levels = (table.view(1, 1, -1) * steps.unsqueeze(-1)).round().clamp(-127, 127)
    best = (levels - target.unsqueeze(-1)).abs().min(dim = -1).values
    assert torch.allclose((q8.float() - target).abs(), best, atol = 1e-4)
    w = gi.dequant_grouped(
        t[""],
        t[".weight_s_rel"],
        t[".weight_s_channel"],
        t.get(".weight_codebook"),
        group,
        bits,
        GROUP,
        torch.float32,
    )
    rel = float((w - weight).norm() / weight.norm())
    assert rel < (0.04 if bits == 6 else 0.12), rel
    if bits == 6:
        codes = gi.unpack_codes(t[""], 512, 6)
        assert int(codes.min()) >= 1 and int(codes.max()) <= 63  # symmetric -31..31, code 0 unused


def test_dequant_equals_the_int8_convrot_dequant_of_the_decoded_grid():
    torch.manual_seed(3)
    weight = torch.randn(8, 512)
    t = gi.quantize_grouped(weight, gi.W6A8)
    q8 = gi.decode_int8_torch(t[""], t[".weight_s_rel"], None, 16, 6)
    a = gi.dequant_grouped(
        t[""], t[".weight_s_rel"], t[".weight_s_channel"], None, 16, 6, GROUP, torch.float32
    )
    b = cq._dequant(q8, t[".weight_s_channel"], GROUP, torch.float32)
    assert torch.equal(a, b)


def _grouped_file(
    tmp_path,
    fmt,
    *,
    group = 16,
    book = None,
    meta_table = False,
    name = "g.safetensors",
    **extra,
):
    torch.manual_seed(4)
    weight = torch.randn(16, 512)
    t = gi.quantize_grouped(weight, fmt, group_size = group, codebook = book)
    conf = gi.grouped_declaration(fmt, group)
    tensors = {f"a{k or '.weight'}": v for k, v in t.items()}
    tensors.update(extra)
    meta = None
    if meta_table:
        meta = {cq.QUANT_METADATA_KEY: json.dumps({"layers": {"a": conf}})}
    else:
        tensors["a.comfy_quant"] = gi.declaration_tensor(conf)
    return _save(tmp_path / name, tensors, meta), weight, t


@pytest.mark.parametrize(
    "fmt, group, book, table",
    [
        (gi.W6A8, 32, None, False),
        (gi.ASYM_W4A8, 16, BOOK, True),
        (gi.ASYM_W4A8, 16, None, False),
    ],
)
def test_scan_accepts_grouped_layers_as_int8_convrot(tmp_path, fmt, group, book, table):
    path, _w, _t = _grouped_file(tmp_path, fmt, group = group, book = book, meta_table = table)
    scan = cq.refuse_comfy_quant(path)
    layer = scan.layers["a"]
    assert (layer.format, layer.convrot, layer.group) == ("int8_tensorwise", True, 256)
    assert (layer.packed_bits, layer.group_size, layer.packed_format) == (
        gi.GROUPED_BITS[fmt],
        group,
        fmt,
    )
    assert scan.counts() == {fmt: 1}
    assert cq.comfy_prequant_scheme(scan) is None


def test_scan_fills_the_format_defaults(tmp_path):
    # A bare format declaration defaults to group 16 and ConvRot group 256.
    path, _w, t = _grouped_file(tmp_path, gi.ASYM_W4A8, book = BOOK)
    raw = safetensors_torch.load_file(path)
    raw["a.comfy_quant"] = _conf(format = gi.ASYM_W4A8)
    path = _save(tmp_path / "bare.safetensors", raw)
    layer = cq.refuse_comfy_quant(path).layers["a"]
    assert (layer.group_size, layer.group, layer.packed_bits) == (16, 256, 4)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda t: t.update({"a.weight_s_rel": t["a.weight_s_rel"][:, :-1].contiguous()}),
            "weight_s_rel of shape",
        ),
        (lambda t: t.pop("a.weight_s_channel"), "weight_s_channel"),
        (
            lambda t: t.update({"a.weight_scale": torch.ones(16)}),
            "weight_scale, which this format does not use",
        ),
        (lambda t: t.update({"a.weight": t["a.weight"][:, :-12].contiguous()}), "in_features 496"),
        (lambda t: t.update({"a.weight_codebook": torch.zeros(16)}), "codebook"),
    ],
)
def test_scan_refuses_a_malformed_grouped_layer(tmp_path, mutate, match):
    path, _w, _t = _grouped_file(tmp_path, gi.W6A8)
    raw = safetensors_torch.load_file(path)
    mutate(raw)
    path = _save(tmp_path / "bad.safetensors", raw)
    with pytest.raises(ValueError, match = match):
        cq.refuse_comfy_quant(path)


@pytest.fixture
def grouped_file(tmp_path, monkeypatch):
    """qkv is fused, as single files store it."""
    monkeypatch.setattr(cq, "_mapping", lambda cls: (_convert, _sfm()))
    torch.manual_seed(5)
    dense = _Tiny()
    tensors = {}
    for b, block in enumerate(dense.blocks):
        qkv = torch.cat([block.to_q.weight, block.to_k.weight, block.to_v.weight]).detach()
        layers = {
            f"blocks.{b}.qkv": (
                qkv,
                torch.cat([block.to_q.bias, block.to_k.bias, block.to_v.bias]),
            ),
            f"blocks.{b}.out": (block.to_out.weight.detach(), block.to_out.bias),
            f"blocks.{b}.adaLN_modulation.0": (
                block.adaLN_modulation[0].weight.detach(),
                block.adaLN_modulation[0].bias,
            ),
        }
        for name, (weight, bias) in layers.items():
            for suffix, value in gi.quantize_grouped(weight, gi.W6A8).items():
                tensors[f"{name}{suffix or '.weight'}"] = value
            tensors[f"{name}.bias"] = bias.detach().clone()
            tensors[f"{name}.comfy_quant"] = gi.declaration_tensor(gi.grouped_declaration(gi.W6A8))
    tensors["norm.weight"] = dense.norm.weight.detach().clone()
    tensors["norm.bias"] = dense.norm.bias.detach().clone()
    return _save(tmp_path / "tiny_w6a8.safetensors", tensors), dense, tensors


def _load(path, **kwargs):
    kwargs.setdefault("int8_backend", None)
    return cq.load_comfy_quant_transformer(
        _Tiny,
        path,
        cq.refuse_comfy_quant(path),
        {"torch_dtype": torch.float32, "config": "base/repo", "subfolder": "transformer"},
        family = "z-image",
        **kwargs,
    )


def _expected_dense(
    tensors,
    name,
    rows = None,
):
    w = gi.dequant_grouped(
        tensors[f"{name}.weight"],
        tensors[f"{name}.weight_s_rel"],
        tensors[f"{name}.weight_s_channel"],
        None,
        16,
        6,
        GROUP,
        torch.float32,
    )
    return w if rows is None else w[rows]


def test_dequant_fallback_loads_the_exact_reference_weights(grouped_file):
    path, dense, tensors = grouped_file
    model = _load(path, grouped_packed = False)
    info = model._unsloth_comfy_quant
    assert info["dequantized"] == 6 and info["packed_formats"] == [gi.W6A8]
    for b, block in enumerate(model.blocks):
        qkv = _expected_dense(tensors, f"blocks.{b}.qkv")
        assert torch.equal(block.to_q.weight, qkv[:DIM])
        assert torch.equal(block.to_k.weight, qkv[DIM : 2 * DIM])
        assert torch.equal(block.to_v.weight, qkv[2 * DIM :])
        assert torch.equal(block.to_out.weight, _expected_dense(tensors, f"blocks.{b}.out"))
        assert torch.equal(block.to_q.bias, dense.blocks[b].to_q.bias)
        rel = (block.to_out.weight - dense.blocks[b].to_out.weight).norm() / dense.blocks[
            b
        ].to_out.weight.norm()
        assert rel < 0.04


def test_packed_keep_holds_the_file_bytes_and_matches_the_dense_layer(grouped_file):
    path, dense, tensors = grouped_file
    model = _load(path, int8_backend = "native", grouped_packed = True)
    info = model._unsloth_comfy_quant
    # The z-image int8 filter leaves adaLN dense.
    assert info["grouped_packed"] == 8 and info["dequantized"] == 2
    block = model.blocks[1]
    assert gi.is_grouped_linear(block.to_k)
    qkv = tensors["blocks.1.qkv.weight"]
    assert torch.equal(block.to_k.weight_packed, qkv[DIM : 2 * DIM])
    assert torch.equal(
        block.to_k.weight_s_rel,
        tensors["blocks.1.qkv.weight_s_rel"][DIM : 2 * DIM].view(torch.uint8),
    )
    assert torch.equal(block.to_k.weight, _expected_dense(tensors, "blocks.1.qkv")[DIM : 2 * DIM])
    x = torch.randn(3, DIM)
    want = torch.nn.functional.linear(
        x, _expected_dense(tensors, "blocks.1.qkv")[DIM : 2 * DIM], block.to_k.bias
    )
    assert torch.allclose(block.to_k(x), want, atol = 1e-4, rtol = 1e-4)  # CPU: the dense widen route
    assert gi.grouped_packed_layers(model) == info["grouped_packed"]


def test_packed_keep_survives_a_module_wide_dtype_cast(grouped_file):
    path, _dense, tensors = grouped_file
    model = _load(path, int8_backend = "native", grouped_packed = True)
    layer = model.blocks[0].to_out
    before = layer.weight_s_channel.clone()
    model.to(torch.bfloat16)
    assert layer.weight_s_channel.dtype == torch.int32 and torch.equal(
        layer.weight_s_channel, before
    )
    assert layer.compute_dtype == torch.bfloat16 and layer.rot_h.dtype == torch.bfloat16
    out = layer(torch.randn(2, DIM, dtype = torch.bfloat16))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


def test_packed_wanted_rule(monkeypatch):
    cuda = type("T", (), {"device": "cuda"})()
    cpu = type("T", (), {"device": "cpu"})()
    monkeypatch.delenv(gi.GROUPED_PACKED_ENV, raising = False)
    assert gi.grouped_packed_wanted(cuda, "torchao") is True  # video is the default caller
    assert gi.grouped_packed_wanted(cuda, None) is False  # no int8 runtime: decode at load
    assert gi.grouped_packed_wanted(cpu, "native") is False
    assert gi.grouped_packed_wanted(cuda, "torchao", lora = True) is False
    monkeypatch.setenv(gi.GROUPED_PACKED_ENV, "0")
    assert gi.grouped_packed_wanted(cuda, "torchao") is False
    monkeypatch.setenv(gi.GROUPED_PACKED_ENV, "1")
    assert gi.grouped_packed_wanted(cpu, None) is True
    assert gi.grouped_packed_wanted(cpu, None, lora = True) is False


def test_resident_estimate_prices_packed_int8_and_dense(tmp_path):
    path, _w, _t = _grouped_file(tmp_path, gi.W6A8, group = 32)
    path = str(path)
    packed = cq.comfy_resident_mib(path, keep_int8 = True, keep_fp8 = False, grouped_packed = True)
    unpacked = cq.comfy_resident_mib(path, keep_int8 = True, keep_fp8 = False)
    dense = cq.comfy_resident_mib(path, keep_int8 = False, keep_fp8 = False, compute_bytes = 4)
    assert packed == unpacked == dense == 1
    scan = cq.scan_comfy_quant(path)
    assert scan.layers["a"].packed_bits == 6


def test_text_encoder_loader_decodes_grouped_layers(tmp_path):
    transformers = pytest.importorskip("transformers")
    import core.inference.diffusion_comfy_components as C

    cfg = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 128,
    )
    torch.manual_seed(6)
    ref = transformers.Qwen3Model(cfg).eval()
    out = {}
    for k, v in ref.state_dict().items():
        key = "model." + k
        if k.endswith("mlp.down_proj.weight"):  # K = 512
            stem = key[: -len(".weight")]
            t = gi.quantize_grouped(v, gi.ASYM_W4A8, codebook = BOOK)
            out.update({f"{stem}{s or '.weight'}": x for s, x in t.items()})
            out[f"{stem}.comfy_quant"] = gi.declaration_tensor(gi.grouped_declaration(gi.ASYM_W4A8))
            expected = gi.dequant_grouped(
                t[""],
                t[".weight_s_rel"],
                t[".weight_s_channel"],
                t[".weight_codebook"],
                16,
                4,
                GROUP,
                torch.float32,
            )
        else:
            out[key] = v
    path = _save(tmp_path / "qwen_3_w4a8.safetensors", out)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.float32
    )
    down = enc.layers[0].mlp.down_proj
    assert getattr(enc, "_unsloth_te_prequant_scheme", None) in ("int8", None)
    x = torch.randn(3, 512)
    want = torch.nn.functional.linear(x, expected)
    got = down(x)
    assert torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim = 0) > 0.9999
    assert C.resident_bytes(path) > 0


def _int4(weight, group = GROUP):
    h = build_convrot_hadamard(group)
    w = (weight.float().reshape(weight.shape[0], -1, group) @ h.T).reshape(weight.shape)
    scale = w.abs().amax(dim = 1, keepdim = True).clamp_min(1e-10) / 7.0
    q = torch.round(w / scale).clamp(-8, 7).to(torch.int8)
    q[0, :16] = torch.arange(-8, 8, dtype = torch.int8)
    packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scale.reshape(-1), q


def _int4_conf(group = GROUP):
    return _conf(format = "convrot_w4a4", convrot_groupsize = group)


@pytest.mark.parametrize("k, group", [(2688, 64), (5376, 64), (512, 64), (48, 16), (72, 8)])
def test_plain_int4_codes_decode_the_same_as_a_packed_layer(k, group):
    codes = torch.randint(-128, 128, (9, k // 2), dtype = torch.int8)
    qdata, steps, book = gi.plain_int4_parts(codes)
    assert qdata is codes and steps.shape == (9, k // group) and gi.plain_int4_group(k) == group
    assert torch.equal(
        gi.decode_int8_torch(qdata, steps, book, group, 4), cq.unpack_int4_rows(codes)
    )


def test_plain_int4_fits_every_tile_of_the_fused_gemm_that_takes_4_bits():
    from core.inference import diffusion_grouped_int8_gemm as fg
    for k in (2688, 5376, 7168, 14336):
        qdata, steps, book = gi.plain_int4_parts(torch.zeros(4, k // 2, dtype = torch.int8))
        xq = torch.zeros(20, k, dtype = torch.int8)
        for _rows, tile, bits in (*fg._FALLBACK_TILES, *fg._ARCH_TILES[(8, 9)]):
            if 4 in bits:
                assert fg.covered(xq, qdata, steps, book, 4, gi.plain_int4_group(k), tile)


@pytest.fixture
def int4_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cq, "_mapping", lambda cls: (_convert, _sfm()))
    torch.manual_seed(11)
    dense, tensors, codes = _Tiny(), {}, {}
    for b, block in enumerate(dense.blocks):
        qkv = torch.cat([block.to_q.weight, block.to_k.weight, block.to_v.weight]).detach()
        for name, weight, bias in (
            (
                f"blocks.{b}.qkv",
                qkv,
                torch.cat([block.to_q.bias, block.to_k.bias, block.to_v.bias]),
            ),
            (f"blocks.{b}.out", block.to_out.weight.detach(), block.to_out.bias),
            (
                f"blocks.{b}.adaLN_modulation.0",
                block.adaLN_modulation[0].weight.detach(),
                block.adaLN_modulation[0].bias,
            ),
        ):
            tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"], codes[name] = _int4(weight)
            tensors[f"{name}.bias"] = bias.detach().clone()
            tensors[f"{name}.comfy_quant"] = _int4_conf()
    tensors["norm.weight"] = dense.norm.weight.detach().clone()
    tensors["norm.bias"] = dense.norm.bias.detach().clone()
    return _save(tmp_path / "tiny_int4.safetensors", tensors), tensors, codes


def test_an_int4_file_has_the_same_weights_packed_and_unpacked(int4_file):
    path, tensors, codes = int4_file
    packed = _load(path, int8_backend = "native", grouped_packed = True)
    plain = _load(path, int8_backend = "native", grouped_packed = False)
    info = packed._unsloth_comfy_quant
    assert info["grouped_packed"] == 8 and info["dequantized"] == 2
    assert plain._unsloth_comfy_quant["int8"] == 8 and gi.grouped_packed_layers(plain) == 0
    qkv, scale = tensors["blocks.1.qkv.weight"], tensors["blocks.1.qkv.weight_scale"]
    for i, name in enumerate(("to_q", "to_k", "to_v")):
        a, b = getattr(packed.blocks[1], name), getattr(plain.blocks[1], name)
        rows = slice(i * DIM, (i + 1) * DIM)
        assert gi.is_grouped_linear(a) and torch.equal(a.weight_packed, qkv[rows])
        assert torch.equal(a.decoded_int8(), codes["blocks.1.qkv"][rows])
        assert torch.equal(a.decoded_int8(), b.weight_q)
        assert torch.equal(a.weight_s_channel.view(torch.float32), scale[rows])
        assert torch.equal(b.weight_scale.view(torch.float32), scale[rows])
        assert torch.equal(a.bias, b.bias)
    for a, b in zip(packed.blocks, plain.blocks):
        assert torch.equal(a.adaLN_modulation[0].weight, b.adaLN_modulation[0].weight)
    assert gi.grouped_form_note(packed).startswith("; W4A4 kept packed (8 layers")
    assert "W4A4 decoded to int8 at load" in gi.grouped_form_note(plain)


def test_an_int4_file_is_priced_as_it_is_kept(tmp_path):
    packed, scale, _ = _int4(torch.randn(2048, 2048))
    path = _save(
        tmp_path / "big.safetensors",
        {"a.weight": packed, "a.weight_scale": scale, "a.comfy_quant": _int4_conf()},
    )
    kw = dict(keep_int8 = True, keep_fp8 = False)
    assert cq.comfy_resident_mib(path, grouped_packed = True, **kw) == 3
    assert cq.comfy_resident_mib(path, **kw) == 5
    assert cq.comfy_resident_mib(path, keep_int8 = False, keep_fp8 = False) == 9


def test_text_encoder_loader_unpacks_int4_layers(tmp_path):
    transformers = pytest.importorskip("transformers")
    import core.inference.diffusion_comfy_components as C

    cfg = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 128,
    )
    out = {f"model.{k}": v for k, v in transformers.Qwen3Model(cfg).state_dict().items()}
    stem = "model.layers.0.mlp.down_proj"
    packed, scale, codes = _int4(out[stem + ".weight"])
    out.update(
        {
            stem + ".weight": packed,
            stem + ".weight_scale": scale,
            stem + ".comfy_quant": _int4_conf(),
        }
    )
    enc = C.build_text_encoder(
        _save(tmp_path / "qwen_3_int4.safetensors", out),
        encoder_cls = transformers.Qwen3Model,
        config = cfg,
        dtype = torch.float32,
    )
    x = torch.randn(3, 512)
    want = nn.functional.linear(x, cq._dequant(codes, scale, GROUP, torch.float32))
    got = enc.layers[0].mlp.down_proj(x)
    assert nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim = 0) > 0.9999


def test_forced_packed_keep_without_an_int8_runtime(grouped_file):
    path, _dense, tensors = grouped_file
    model = _load(path, int8_backend = None, grouped_packed = True)
    assert model._unsloth_comfy_quant["grouped_packed"] == 8
    layer = model.blocks[0].to_out
    assert gi.is_grouped_linear(layer)
    x = torch.randn(2, DIM)
    want = torch.nn.functional.linear(x, _expected_dense(tensors, "blocks.0.out"), layer.bias)
    assert torch.allclose(layer(x), want, atol = 1e-4, rtol = 1e-4)
    assert gi.grouped_call_counts()["dense"] > 0


def test_exporter_keeps_source_metadata_and_writes_a_readable_file(tmp_path):
    src = {
        "blocks.0.q.weight": torch.randn(32, 512),
        "blocks.0.k.weight": torch.randn(32, 512),
        "blocks.0.k.bias": torch.randn(32),
        "head.weight": torch.randn(8, 100),  # K not a multiple of the rotation: stays as stored
    }
    meta = {"config": json.dumps({"transformer": {"pdd_steps": 6}})}
    path = _save(tmp_path / "src.safetensors", src, meta)
    out = str(tmp_path / "out.safetensors")
    res = gi.export_grouped_file(
        path,
        out,
        gi.ASYM_W4A8,
        layers = lambda n: True,
        codebook = BOOK,
        record = {"scheme": "asym_w4a8_int8"},
    )
    assert res["quantized"] == 2 and res["kept"] == ["head.weight"]
    from safetensors import safe_open

    with safe_open(out, framework = "pt") as handle:
        got_meta = handle.metadata()
    assert (
        got_meta["config"] == meta["config"]
        and json.loads(got_meta[cq.CONVERSION_RECORD_KEY])["scheme"]
    )
    scan = cq.refuse_comfy_quant(out)
    assert scan.counts() == {gi.ASYM_W4A8: 2}
    raw = safetensors_torch.load_file(out)
    assert torch.equal(raw["blocks.0.k.bias"], src["blocks.0.k.bias"])
    assert torch.equal(raw["head.weight"], src["head.weight"])


@pytest.mark.parametrize(
    "fmt, group", [(gi.ASYM_W4A8, 12), (gi.ASYM_W4A8, 2), (gi.W6A8, 8), (gi.W6A8, True)]
)
def test_writer_refuses_groups_the_reader_refuses(tmp_path, fmt, group):
    with pytest.raises(ValueError, match = "group_size"):
        gi.quantize_grouped(torch.randn(4, 512), fmt, group_size = group)
    path = _save(tmp_path / "s.safetensors", {"a.weight": torch.randn(4, 512)})
    with pytest.raises(ValueError, match = "group_size"):
        gi.export_grouped_file(
            path, str(tmp_path / "o.safetensors"), fmt, layers = ["a"], group_size = group
        )
    with pytest.raises(ValueError, match = "16 levels"):
        gi.quantize_grouped(torch.randn(4, 512), gi.ASYM_W4A8, codebook = torch.zeros(8))


def test_forced_packed_is_priced_packed_without_an_int8_runtime(tmp_path):
    torch.manual_seed(7)
    t = gi.quantize_grouped(torch.randn(2048, 2048), gi.W6A8)
    tensors = {f"a{k or '.weight'}": v for k, v in t.items()}
    tensors["a.comfy_quant"] = gi.declaration_tensor(gi.grouped_declaration(gi.W6A8))
    path = _save(tmp_path / "big.safetensors", tensors)
    kw = dict(keep_int8 = False, keep_fp8 = False, compute_bytes = 4)
    packed = cq.comfy_resident_mib(path, grouped_packed = True, **kw)
    dense = cq.comfy_resident_mib(path, **kw)
    int8 = cq.comfy_resident_mib(path, keep_int8 = True, keep_fp8 = False)
    assert packed == 4  # MiB: 3 of codes + 0.25 of steps + row scales, rounded up
    assert int8 == 5 and dense == 17


def test_a_dequantized_layer_the_family_keeps_fp32_widens_to_fp32(grouped_file):
    # The int8 filter skips this 96-row head, so it dequantizes; MiniMax-H3 keeps it float32.
    path, _dense, tensors = grouped_file
    model = cq.load_comfy_quant_transformer(
        _Tiny,
        path,
        cq.refuse_comfy_quant(path),
        {"torch_dtype": torch.bfloat16, "config": "base/repo", "subfolder": "transformer"},
        int8_backend = None,
        family = "z-image",
        grouped_packed = False,
        keep_dtype = lambda key: torch.float32 if key.startswith("blocks.0.out.") else None,
    )
    out = model.blocks[0].to_out
    assert out.weight.dtype == torch.float32 and out.bias.dtype == torch.float32
    assert torch.equal(out.weight, _expected_dense(tensors, "blocks.0.out"))
    assert model.blocks[1].to_out.weight.dtype == torch.bfloat16


def test_image_loads_decode_at_load_unless_memory_tight(monkeypatch):
    cuda = type("T", (), {"device": "cuda"})()
    cpu = type("T", (), {"device": "cpu"})()
    monkeypatch.delenv(gi.GROUPED_PACKED_ENV, raising = False)
    choice = gi.grouped_packed_choice
    monkeypatch.setattr(gi, "_tuned_arch", lambda device: True)
    assert choice(cuda, "torchao", image = True) == (False, "image_resident")
    assert choice(cuda, "native", image = True, tight = True) == (True, "memory_tight")
    assert choice(cuda, "torchao") == (True, "video")
    assert choice(cuda, None, image = True, tight = True) == (False, "no_int8_runtime")
    assert choice(cpu, "native", image = True, tight = True) == (False, "not_cuda")
    assert choice(cuda, "native", image = True, tight = True, lora = True) == (False, "lora")
    monkeypatch.setenv(gi.GROUPED_PACKED_ENV, "1")
    assert choice(cuda, "torchao", image = True) == (True, "env_on")
    monkeypatch.setenv(gi.GROUPED_PACKED_ENV, "0")
    assert choice(cuda, "torchao") == (False, "env_off")
    assert choice(cuda, "native", image = True, tight = True) == (False, "env_off")


def test_status_reports_which_form_ran(grouped_file):
    path, _dense, _tensors = grouped_file
    packed = _load(path, int8_backend = "native", grouped_packed = True, grouped_reason = "memory_tight")
    form = gi.grouped_form_status(packed)
    assert form == {"form": "packed", "formats": [gi.W6A8], "layers": 8, "reason": "memory_tight"}
    assert packed._unsloth_comfy_quant["grouped_form"] == "packed"
    assert gi.grouped_form_note(packed) == "; W6A8 kept packed (8 layers, memory_tight)"
    decoded = _load(
        path, int8_backend = "native", grouped_packed = False, grouped_reason = "image_resident"
    )
    form = gi.grouped_form_status(decoded)
    assert form["form"] == "decoded_at_load" and form["reason"] == "image_resident"
    assert gi.grouped_packed_layers(decoded) == 0
    assert "decoded to int8 at load" in gi.grouped_form_note(decoded)
    dense = _load(path, int8_backend = None)
    form = gi.grouped_form_status(dense)
    assert form["form"] == "dequantized" and form["reason"] == "not_cuda"
    assert (
        gi.grouped_form_status(torch.nn.Linear(2, 2)) is None and gi.grouped_form_note(None) == ""
    )


def test_race_keeps_the_incumbent_inside_the_margin():
    win = gi.race_winner
    assert win({"int8": 10.0, "dense": 12.0}) == "int8"
    assert win({"int8": 10.0, "dense": 9.0}) == "dense"
    assert (
        win({"int8": 10.0, "dense": 12.0, "fused": 9.9}) == "int8"
    )  # 1% faster: inside the margin
    assert win({"int8": 10.0, "dense": 12.0, "fused": 9.7}) == "fused"
    assert win({"int8": 10.0, "dense": 12.0, "fused": 9.7, "int8r": 9.0}) == "int8r"
    assert win({"fused": 3.0}) == "fused"


def _cpu_layer(bits = 6):
    torch.manual_seed(0)
    k, n, g = 512, 64, 16
    codes = torch.randint(0, 1 << bits, (n, k), dtype = torch.int32)
    s_rel = torch.full((n, k // g), 0.25).to(torch.float8_e4m3fn)
    return gi.grouped_linear_class()(
        k,
        n,
        qdata = gi.pack_codes(codes, bits),
        s_rel = s_rel,
        s_channel = torch.rand(n) * 0.01,
        bits = bits,
        group_size = g,
        rotation = 256,
    )


def test_forward_dispatches_the_raced_route(monkeypatch):
    layer = _cpu_layer()
    calls = []
    for name in ("_int8", "_int8r", "_fused", "_dense"):
        monkeypatch.setattr(layer, name, lambda x, name = name: calls.append(name) or x[..., :64])
    monkeypatch.setattr(layer, "_int8_ok", lambda x: True)
    monkeypatch.setattr(layer, "_placed", lambda x: None)
    monkeypatch.setattr(layer, "_fused_covers", lambda x: True)
    x = torch.randn(32, 512, dtype = torch.bfloat16)
    layer._tuned, layer._rotq, layer._fused_ok = True, True, True
    for route, want in (
        ("fused", "_fused"),
        ("int8r", "_int8r"),
        ("int8", "_int8"),
        ("dense", "_dense"),
    ):
        calls.clear()
        monkeypatch.setattr(layer, "_race", lambda x, route = route: route)
        layer(x)
        assert calls == [want], route
    monkeypatch.setattr(layer, "_fused_covers", lambda x: False)
    before = gi.grouped_call_counts()
    calls.clear()
    monkeypatch.setattr(layer, "_race", lambda x: "fused")
    layer(x)
    assert calls == ["_int8"]
    after = gi.grouped_call_counts()
    assert after["int8"] - before["int8"] == 1 and after["fused"] == before["fused"]
    monkeypatch.setattr(layer, "_fused_covers", lambda x: True)
    layer._fused_ok = False
    calls.clear()
    monkeypatch.setattr(layer, "_race", lambda x: "fused")
    layer(x)
    assert calls == ["_int8"]
    layer._rotq = False
    calls.clear()
    monkeypatch.setattr(layer, "_race", lambda x: "int8r")
    layer(x)
    assert calls == ["_int8"]


def test_race_candidates_follow_the_card_decisions(monkeypatch):
    layer = _cpu_layer()
    monkeypatch.setattr(layer, "_fused_covers", lambda x: True)
    x = torch.randn(32, 512, dtype = torch.bfloat16)
    names = lambda: [r for r, _ in layer._routes(x)]  # noqa: E731
    layer._tuned, layer._rotq, layer._fused_ok = True, True, True
    assert names() == ["int8", "dense", "fused"]
    layer._tuned = False  # sm_8x on Triton >= 3.8: the rotation kernel feeds torch._int_mm
    assert names() == ["int8", "dense", "fused", "int8r"]
    layer._rotq = False
    assert names() == ["int8", "dense"]
    layer._tuned, layer._rotq, layer._fused_ok = True, True, False
    assert names() == ["int8", "dense"]
    assert [r for r, _ in layer._routes(x.half())] == ["int8", "dense"]


def _race_on(
    monkeypatch,
    layer,
    x,
    capability,
    rocm = False,
    gemm = (128, 128, 64, 8, 4, 4),
    int8 = lambda: None,
):
    from core.inference import diffusion_int8_gemm as g
    from core.inference import rocm_bf16

    ran = []
    gi._RACE.clear()
    gi._NO_DENSE.clear()
    monkeypatch.setattr(g, "_DEVICE_CFG", {x.device.index: gemm})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: capability)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *_a: rocm)

    class Clock:
        def __init__(self, **_kw):
            pass

        record = synchronize = lambda self: None

        def elapsed_time(self, _end):
            return {"int8": 2.0, "dense": 1.0, "fused": 3.0}[ran[-1]]

    monkeypatch.setattr(torch.cuda, "Event", Clock)
    for name in ("dense", "fused"):
        monkeypatch.setattr(layer, f"_{name}", lambda x, name = name: ran.append(name))
    monkeypatch.setattr(layer, "_int8", lambda x: (ran.append("int8"), int8()))
    monkeypatch.setattr(layer, "_fused_covers", lambda x: True)
    pick = layer._race(x)
    gi._RACE.clear()
    gi._NO_DENSE.clear()
    return pick, set(ran)


def test_dense_is_not_raced_where_int8_was_faster_at_every_size(monkeypatch):
    layer = _cpu_layer()
    x = torch.randn(32, 512, dtype = torch.bfloat16)
    layer._tuned, layer._rotq, layer._fused_ok = True, True, False
    for card in ((8, 6), (12, 0)):
        assert _race_on(monkeypatch, layer, x, card) == ("int8", {"int8"})
    both = {"int8", "dense"}
    assert _race_on(monkeypatch, layer, x, (8, 9)) == ("dense", both)
    assert _race_on(monkeypatch, layer, x, (12, 0), rocm = True) == ("dense", both)
    assert _race_on(monkeypatch, layer, x.half(), (12, 0)) == ("dense", both)
    layer._tuned = False
    assert _race_on(monkeypatch, layer, x, (12, 0))[0] == "dense"
    layer._tuned, layer._fused_ok = True, True
    assert _race_on(monkeypatch, layer, x, (12, 0)) == ("int8", {"int8", "fused"})


def test_dense_is_raced_again_when_the_tuned_gemm_does_not_run(monkeypatch):
    from core.inference import diffusion_int8_gemm as g

    layer = _cpu_layer()
    x = torch.randn(32, 512, dtype = torch.bfloat16)
    layer._tuned, layer._rotq, layer._fused_ok = True, True, False
    both = ("dense", {"int8", "dense"})
    for card in ((8, 6), (12, 0)):
        assert _race_on(monkeypatch, layer, x, card, gemm = None) == both
        failed = lambda: g._DEVICE_CFG.update({x.device.index: None})  # noqa: E731
        assert _race_on(monkeypatch, layer, x, card, int8 = failed) == both

        def raises():
            raise RuntimeError("int8")

        assert _race_on(monkeypatch, layer, x, card, int8 = raises) == both
    layer.out_features = 72
    assert _race_on(monkeypatch, layer, x, (8, 6)) == both


def test_card_decisions_are_cached_and_honour_the_kill_switches(monkeypatch):
    import core.inference.diffusion_convrot_quant as cr

    gi._ROTQ.clear()
    probes = []
    monkeypatch.setattr(cr, "rotquant_device_config", lambda i: probes.append(i) or (128, 32, 8, 3))
    monkeypatch.delenv(cr.INT8_ROTQUANT_ENV, raising = False)
    assert gi._rotq_on(0) is True and gi._rotq_on(0) is True and probes == [0]
    monkeypatch.setenv(cr.INT8_ROTQUANT_ENV, "0")
    assert gi._rotq_on(1) is False and probes == [0]
    monkeypatch.setattr(cr, "rotquant_device_config", lambda i: None)
    monkeypatch.delenv(cr.INT8_ROTQUANT_ENV, raising = False)
    assert gi._rotq_on(2) is False
    gi._ROTQ.clear()
    gi._FUSED.clear()
    import sys
    import types

    fake = types.ModuleType("core.inference.diffusion_grouped_int8_gemm")
    fake.fused_config = lambda i: None if i else (64, 128, 128)
    monkeypatch.setitem(sys.modules, "core.inference.diffusion_grouped_int8_gemm", fake)
    assert gi._fused_on(0) is True and gi._fused_on(3) is False
    gi._FUSED.clear()


def test_load_time_card_decision_arms_every_route(monkeypatch):
    # The loader decides all three routes at load, as a compiled forward never probes.
    monkeypatch.setattr(gi, "_tuned_on", lambda i: True)
    monkeypatch.setattr(gi, "_rotq_on", lambda i: True)
    monkeypatch.setattr(gi, "_fused_on", lambda i: False)
    layer = _cpu_layer()
    assert (layer._tuned, layer._rotq, layer._fused_ok) == (None, None, None)
    gi.decide_on_card(layer, 0)
    assert (layer._tuned, layer._rotq, layer._fused_ok) == (True, True, False)
    monkeypatch.setattr(gi, "_rotq_on", lambda i: False)
    gi.decide_on_card(layer, 0)
    assert layer._rotq is True


def test_fused_route_only_where_a_tile_covers_the_rows(monkeypatch):
    layer = _cpu_layer()
    layer._tuned, layer._rotq, layer._fused_ok = True, True, True
    rule = (64, (64, 64, 128, 8, 4, 3, 2, 0), (6,))
    monkeypatch.setitem(gi._FUSED, None, (rule,))  # a CPU tensor's device index
    small = torch.randn(64, 512, dtype = torch.bfloat16)
    big = torch.randn(65, 512, dtype = torch.bfloat16)
    assert layer._fused_covers(small) and "fused" in [r for r, _ in layer._routes(small)]
    assert not layer._fused_covers(big) and "fused" not in [r for r, _ in layer._routes(big)]
    monkeypatch.setitem(gi._FUSED, None, ((64, rule[1], (4,)),))
    assert not layer._fused_covers(small)
    monkeypatch.setitem(gi._FUSED, None, None)
    assert not layer._fused_covers(small)


@pytest.mark.parametrize("bits", [4, 6])
def test_a_short_half_of_a_split_gives_the_same_tokens_as_one_card(monkeypatch, bits):
    from core.inference.diffusion_native_quant import token_halves

    layer = _cpu_layer(bits)
    layer._mode, layer._tuned = "int8", False
    monkeypatch.setattr(layer, "_int8_ok", lambda x: x.numel() // layer.in_features >= 17)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.randn(1, 32, 512)
    layer.rot_h = layer.rot_h.float()
    whole = layer(x)
    plain = torch.cat([layer(half) for half in x.chunk(2, 1)], 1)
    with token_halves():
        split = torch.cat([layer(half) for half in x.chunk(2, 1)], 1)
        layer._mode = "dense"
        assert torch.equal(layer(x[:, :16]), plain[:, :16])
    assert torch.equal(split, whole)
    assert not torch.equal(plain, whole)


def test_compiled_default_route_without_a_race(monkeypatch):
    layer = _cpu_layer()
    calls = []
    for name in ("_int8", "_int8r", "_fused", "_dense"):
        monkeypatch.setattr(layer, name, lambda x, name = name: calls.append(name) or x[..., :64])
    monkeypatch.setattr(layer, "_int8_ok", lambda x: True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.randn(32, 512, dtype = torch.bfloat16)
    layer._route = None
    for tuned, rotq, want in (
        (False, True, "_int8r"),
        (True, True, "_int8"),
        (False, False, "_int8"),
    ):
        layer._tuned, layer._rotq, layer._fused_ok = tuned, rotq, True
        calls.clear()
        layer(x)
        assert calls == [want], (tuned, rotq)
    layer._tuned, layer._rotq, layer._route = False, True, "fused"  # a fused verdict is eager-only
    calls.clear()
    layer(x)
    assert calls == ["_int8"]


def test_int8_epilogue_kernel_declines_what_it_does_not_cover():
    from core.inference.diffusion_grouped_int8_triton import int8_epilogue_triton

    acc = torch.zeros(32, 16, dtype = torch.int32)
    xs, ws = torch.ones(32), torch.ones(16)
    assert int8_epilogue_triton(acc, xs, ws, None) is None
    assert int8_epilogue_triton(acc.float(), xs, ws, None) is None


def test_memory_tight_images_stay_packed_only_on_a_tuned_int8_arch(monkeypatch):
    import core.inference.diffusion_int8_gemm as g

    cuda = type("T", (), {"device": "cuda:0"})()
    monkeypatch.delenv(gi.GROUPED_PACKED_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap[0])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cap = [(8, 9)]
    monkeypatch.setattr(
        g, "_triton38_sm8x", lambda c: c[0] == 8
    )  # L4 on Triton >= 3.8: no tuned tile
    assert gi.grouped_packed_choice(cuda, "native", image = True, tight = True) == (
        False,
        "memory_tight_untuned_arch",
    )
    assert gi.grouped_packed_choice(cuda, "native") == (True, "video")
    cap[0] = (12, 0)  # RTX PRO 6000: tuned tile
    assert gi.grouped_packed_choice(cuda, "native", image = True, tight = True) == (
        True,
        "memory_tight",
    )
    cap[0] = (10, 0)  # B200: stock cuBLAS, no tuned tile
    assert gi.grouped_packed_choice(cuda, "native", image = True, tight = True)[0] is False
    monkeypatch.setenv(gi.GROUPED_PACKED_ENV, "1")
    assert gi.grouped_packed_choice(cuda, "native", image = True, tight = True) == (True, "env_on")


def _decode_spy(monkeypatch):
    rows = []
    real = gi.decode_int8_torch

    def spy(qdata, *args, **kwargs):
        rows.append(int(qdata.shape[0]))
        return real(qdata, *args, **kwargs)

    monkeypatch.setattr(gi, "decode_int8_torch", spy)
    return rows


def test_packed_keep_decodes_only_the_layers_that_do_not_stay_packed(grouped_file, monkeypatch):
    path, _dense, tensors = grouped_file
    rows = _decode_spy(monkeypatch)
    model = _load(path, int8_backend = "native", grouped_packed = True)
    decoded = sum(rows)
    info = model._unsloth_comfy_quant
    assert info["grouped_packed"] == 8 and info["dequantized"] == 2
    assert decoded == 2 * (2 * DIM)
    for b, block in enumerate(model.blocks):
        assert torch.equal(
            block.adaLN_modulation[0].weight,
            _expected_dense(tensors, f"blocks.{b}.adaLN_modulation.0"),
        )
        assert torch.equal(
            block.to_k.weight_packed, tensors[f"blocks.{b}.qkv.weight"][DIM : 2 * DIM]
        )


def test_decode_at_load_still_decodes_every_packed_layer(grouped_file, monkeypatch):
    path, _dense, _tensors = grouped_file
    rows = _decode_spy(monkeypatch)
    model = _load(path, int8_backend = "native", grouped_packed = False)
    assert model._unsloth_comfy_quant.get("grouped_packed", 0) == 0
    assert sum(rows) == 2 * (3 * DIM + DIM + 2 * DIM)


def _swap_key_map(key, shape):
    if ".qkv." in key:
        stem, leaf = key.rsplit(".qkv.", 1)
        return [
            (f"{stem}.{p}.{leaf}", [(i * DIM, DIM)]) for i, p in enumerate(("to_q", "to_k", "to_v"))
        ]
    if ".adaLN_modulation.0." in key:
        return [(key, [(DIM, DIM), (0, DIM)])]
    return [(key.replace(".out.", ".to_out."), None)]


@pytest.mark.parametrize("keep", [True, False])
def test_key_mapped_packed_load_decodes_reordered_rows_exactly(grouped_file, monkeypatch, keep):
    path, _dense, tensors = grouped_file
    rows = _decode_spy(monkeypatch)
    model = _load(path, int8_backend = "native", grouped_packed = keep, key_map = _swap_key_map)
    decoded = sum(rows)
    info = model._unsloth_comfy_quant
    assert info.get("grouped_packed", 0) == (8 if keep else 0)
    assert decoded == 2 * ((2 * DIM) if keep else (3 * DIM + DIM + 2 * DIM))
    for b, block in enumerate(model.blocks):
        ada = _expected_dense(tensors, f"blocks.{b}.adaLN_modulation.0")
        assert torch.equal(block.adaLN_modulation[0].weight, torch.cat([ada[DIM:], ada[:DIM]]))
        qkv = _expected_dense(tensors, f"blocks.{b}.qkv")
        assert torch.equal(block.to_v.weight, qkv[2 * DIM :])


def test_contiguous_guard_never_reads_a_packed_layers_weight(monkeypatch):
    from core.inference.diffusion_transformer_quant import guard_contiguous_activations

    layer = _cpu_layer()
    rows = _decode_spy(monkeypatch)
    assert guard_contiguous_activations(torch.nn.Sequential(layer)) == 0
    assert rows == []


def _split_qkv_convert(
    checkpoint = None,
    config = None,
    **_kwargs,
):
    ckpt = dict(checkpoint)
    for stem in {k.rsplit(".qkv_a.", 1)[0] for k in ckpt if ".qkv_a." in k}:
        for leaf in ("weight", "bias"):
            ckpt[f"{stem}.qkv.{leaf}"] = torch.cat(
                [ckpt.pop(f"{stem}.qkv_a.{leaf}"), ckpt.pop(f"{stem}.qkv_b.{leaf}")]
            )
    return _convert(checkpoint = ckpt, config = config)


def test_weight_mixing_packed_and_int8_rows_decodes_only_its_packed_rows(tmp_path, monkeypatch):
    from .test_diffusion_comfy_quant import _int8

    monkeypatch.setattr(cq, "_mapping", lambda cls: (_split_qkv_convert, _sfm()))
    torch.manual_seed(6)
    dense = _Tiny()
    cut = DIM + DIM // 2
    tensors = {}
    for b, block in enumerate(dense.blocks):
        qkv = torch.cat([block.to_q.weight, block.to_k.weight, block.to_v.weight]).detach()
        bias = torch.cat([block.to_q.bias, block.to_k.bias, block.to_v.bias]).detach()
        for name, weight in (
            (f"blocks.{b}.qkv_a", qkv[:cut]),
            (f"blocks.{b}.out", block.to_out.weight.detach()),
            (f"blocks.{b}.adaLN_modulation.0", block.adaLN_modulation[0].weight.detach()),
        ):
            for suffix, value in gi.quantize_grouped(weight, gi.W6A8).items():
                tensors[f"{name}{suffix or '.weight'}"] = value
            tensors[f"{name}.comfy_quant"] = gi.declaration_tensor(gi.grouped_declaration(gi.W6A8))
        q, s = _int8(qkv[cut:], GROUP)
        tensors[f"blocks.{b}.qkv_b.weight"], tensors[f"blocks.{b}.qkv_b.weight_scale"] = q, s
        tensors[f"blocks.{b}.qkv_b.comfy_quant"] = _conf(
            format = "int8_tensorwise", convrot = True, convrot_groupsize = GROUP
        )
        tensors[f"blocks.{b}.qkv_a.bias"], tensors[f"blocks.{b}.qkv_b.bias"] = (
            bias[:cut],
            bias[cut:],
        )
        tensors[f"blocks.{b}.out.bias"] = block.to_out.bias.detach().clone()
        tensors[f"blocks.{b}.adaLN_modulation.0.bias"] = (
            block.adaLN_modulation[0].bias.detach().clone()
        )
    tensors["norm.weight"] = dense.norm.weight.detach().clone()
    tensors["norm.bias"] = dense.norm.bias.detach().clone()
    path = _save(tmp_path / "mixed.safetensors", tensors)

    reference = _load(path, int8_backend = "native", grouped_packed = False)
    rows = _decode_spy(monkeypatch)
    model = _load(path, int8_backend = "native", grouped_packed = True)
    assert sum(rows) == 2 * (DIM // 2 + 2 * DIM)
    assert model._unsloth_comfy_quant["grouped_packed"] == 4
    for got, want in zip(model.blocks, reference.blocks):
        assert hasattr(got.to_q, "weight_packed") and not hasattr(got.to_k, "weight_packed")
        for leaf in ("to_q", "to_k", "to_v", "to_out"):
            assert torch.equal(getattr(got, leaf).weight, getattr(want, leaf).weight), leaf
        assert torch.equal(got.adaLN_modulation[0].weight, want.adaLN_modulation[0].weight)
