# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Single-file fp8 checkpoints without a scaled_fp8 marker: scaled ones read as the legacy format, plain ones as
unit-scale fp8 layers on the image single-file route, mixed ones refused."""

from __future__ import annotations

import sys
import types

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

import core.inference.diffusion_comfy_quant as cq  # noqa: E402

nn = torch.nn
DIM = 512  # the fp8 runtime's minimum Linear width


# Same stand-in model and converter as test_diffusion_comfy_quant.py.
def _save(
    path,
    tensors,
    metadata = None,
) -> str:
    tensors = {k: v.contiguous().clone() for k, v in tensors.items()}
    safetensors_torch.save_file(tensors, str(path), metadata = metadata)
    return str(path)


class _Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.adaLN_modulation = nn.Sequential(nn.Linear(dim, 2 * dim))


class _Tiny(nn.Module):
    """Stand-in diffusers transformer: diffusers names; the checkpoint has a fused qkv."""

    _keep_in_fp32_modules = None
    _keys_to_ignore_on_load_unexpected = None

    def __init__(
        self,
        dim: int = DIM,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_Block(dim) for _ in range(blocks))
        self.norm = nn.LayerNorm(dim)

    @classmethod
    def load_config(cls, repo, **_kwargs):
        assert repo == "base/repo"
        return {"dim": DIM, "blocks": 2}

    @staticmethod
    def _get_signature_keys(_cls):
        return {"dim", "blocks"}, set()

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def _convert(
    checkpoint = None,
    config = None,
    mix_columns = False,
    **_kwargs,
):
    out = {}
    for key, value in checkpoint.items():
        if key.endswith(".qkv.weight") or key.endswith(".qkv.bias"):
            stem, leaf = key.rsplit(".qkv.", 1)
            chunks = list(value.chunk(3, dim = 0))
            if mix_columns and leaf == "weight":
                # q's left half spliced onto k's right half: rows of two layers in one weight
                half = chunks[0].shape[1] // 2
                chunks[0] = torch.cat([chunks[0][:, :half], chunks[1][:, half:]], dim = 1)
            for part, chunk in zip(("to_q", "to_k", "to_v"), chunks):
                out[f"{stem}.{part}.{leaf}"] = chunk
        else:
            out[key.replace(".out.", ".to_out.")] = value
    return out


def _sfm():
    return types.SimpleNamespace(
        _should_convert_state_dict_to_diffusers = lambda model_sd, ckpt: set(model_sd) != set(ckpt),
        _get_mapping_function_kwargs = lambda fn, **kw: {},
    )


def _dense_tensors(seed: int = 3) -> tuple:
    """``_Tiny`` in its original layout (fused qkv): ``{layer: (weight, bias)}`` plus the norm."""
    torch.manual_seed(seed)
    dense = _Tiny()
    layers = {}
    for b, block in enumerate(dense.blocks):
        layers[f"blocks.{b}.qkv"] = (
            torch.cat([block.to_q.weight, block.to_k.weight, block.to_v.weight]).detach(),
            torch.cat([block.to_q.bias, block.to_k.bias, block.to_v.bias]).detach(),
        )
        layers[f"blocks.{b}.out"] = (block.to_out.weight.detach(), block.to_out.bias.detach())
        layers[f"blocks.{b}.adaLN_modulation.0"] = (
            block.adaLN_modulation[0].weight.detach(),
            block.adaLN_modulation[0].bias.detach(),
        )
    norm = {"norm.weight": dense.norm.weight.detach(), "norm.bias": dense.norm.bias.detach()}
    return dense, layers, norm


def _scaled_file(
    tmp_path,
    name,
    *,
    marker: bool,
    fmt: str = "float8_e4m3fn",
    scalar: bool = True,
    fp8_rest: bool = False,
    prefix: str = "",
    marker_elems: int = 0,
):
    """The legacy scaled layout (``.scale_weight`` / ``.scale_input``), with or without the marker; ``fp8_rest``
    stores biases and norms as unscaled fp8 too, ``prefix`` puts every key (marker included) under a container.
    ``marker_elems`` 2 is the legacy full_precision_matrix_mult marker."""
    _dense, layers, norm = _dense_tensors()
    fp8 = getattr(torch, fmt)
    tensors = {k: v.to(fp8) if fp8_rest else v for k, v in norm.items()}
    for layer, (w, bias) in layers.items():
        scale = w.float().abs().max() / torch.finfo(fp8).max
        tensors[f"{layer}.weight"] = (w.float() / scale).to(fp8)
        tensors[f"{layer}.scale_weight"] = scale.reshape(()) if scalar else scale.reshape(1)
        tensors[f"{layer}.scale_input"] = torch.ones(()) if scalar else torch.ones(1)
        tensors[f"{layer}.bias"] = bias.to(fp8) if fp8_rest else bias.clone()
    if marker:
        tensors["scaled_fp8"] = torch.zeros(marker_elems, dtype = fp8)
    tensors = {prefix + k: v for k, v in tensors.items()}
    return _save(tmp_path / name, tensors), tensors


def _plain_file(
    tmp_path,
    name = "plain_fp8.safetensors",
    fmt = "float8_e4m3fn",
):
    """Every tensor fp8, no scales: the common unit-scale single-file fp8 layout (norms and biases included)."""
    _dense, layers, norm = _dense_tensors()
    fp8 = getattr(torch, fmt)
    tensors = {k: v.to(fp8) for k, v in norm.items()}
    for layer, (w, bias) in layers.items():
        tensors[f"{layer}.weight"] = w.to(fp8)
        tensors[f"{layer}.bias"] = bias.to(fp8)
    return _save(tmp_path / name, tensors), tensors


def _load(path, scan, **kwargs):
    kwargs.setdefault("int8_backend", None)
    kwargs.setdefault("fp8_storage", False)
    return cq.load_comfy_quant_transformer(
        _Tiny,
        path,
        scan,
        {"torch_dtype": torch.bfloat16, "config": "base/repo", "subfolder": "transformer"},
        family = "z-image",
        **kwargs,
    )


@pytest.fixture(autouse = True)
def _converter(monkeypatch):
    monkeypatch.setattr(cq, "_mapping", lambda cls: (_convert, _sfm()))


@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("scalar", [True, False])
def test_unmarked_scaled_fp8_reads_as_the_legacy_format(tmp_path, fmt, scalar):
    path, _tensors = _scaled_file(
        tmp_path, "unmarked.safetensors", marker = False, fmt = fmt, scalar = scalar
    )
    scan = cq.refuse_comfy_quant(path)
    assert scan.unmarked_scaled_fp8 and not scan.legacy_scaled_fp8
    assert scan.counts() == {fmt: 6}
    assert not any(layer.unit_scale for layer in scan.layers.values())


@pytest.mark.parametrize("backend, storage", [(None, False), (None, True), ("native", False)])
def test_unmarked_scaled_fp8_loads_exactly_like_the_marked_file(tmp_path, backend, storage):
    """Same layers, same scales applied: the marker is the only difference between the two files."""
    marked, tensors = _scaled_file(tmp_path, "marked.safetensors", marker = True)
    unmarked, _ = _scaled_file(tmp_path, "unmarked.safetensors", marker = False)
    want = _load(marked, cq.refuse_comfy_quant(marked), fp8_backend = backend, fp8_storage = storage)
    got = _load(unmarked, cq.refuse_comfy_quant(unmarked), fp8_backend = backend, fp8_storage = storage)
    assert got._unsloth_comfy_quant == want._unsloth_comfy_quant
    want_sd, got_sd = want.state_dict(), got.state_dict()
    assert set(got_sd) == set(want_sd)
    for key, value in want_sd.items():
        assert torch.equal(got_sd[key], value), key
    if backend is None and not storage:
        # the scale is applied, not dropped
        w = tensors["blocks.0.out.weight"].float() * tensors["blocks.0.out.scale_weight"]
        assert torch.equal(got.blocks[0].to_out.weight, w.to(torch.bfloat16))


@pytest.mark.parametrize("backend", [None, "native"])
def test_unmarked_scaled_fp8_casts_unscaled_fp8_biases_and_norms_like_the_marked_file(
    tmp_path, backend
):
    """Only weight matrices carry scales in the legacy layout; fp8 biases and norms beside them are cast as they are."""
    marked, _ = _scaled_file(tmp_path, "marked.safetensors", marker = True, fp8_rest = True)
    unmarked, tensors = _scaled_file(tmp_path, "unmarked.safetensors", marker = False, fp8_rest = True)
    scan = cq.refuse_comfy_quant(unmarked)
    assert scan.unmarked_scaled_fp8 and scan.counts() == {"float8_e4m3fn": 6}
    want = _load(marked, cq.refuse_comfy_quant(marked), fp8_backend = backend)
    got = _load(unmarked, scan, fp8_backend = backend)
    want_sd, got_sd = want.state_dict(), got.state_dict()
    assert set(got_sd) == set(want_sd)
    for key, value in want_sd.items():
        assert torch.equal(got_sd[key], value), key
    assert torch.equal(got.norm.weight, tensors["norm.weight"].to(torch.bfloat16))


def test_a_prefixed_marker_is_the_legacy_marker(tmp_path):
    """``model.diffusion_model.scaled_fp8`` marks a file whose keys carry that container prefix."""
    prefix = "model.diffusion_model."
    path, tensors = _scaled_file(
        tmp_path, "prefixed.safetensors", marker = True, fp8_rest = True, prefix = prefix
    )
    scan = cq.refuse_comfy_quant(path)
    assert scan.legacy_scaled_fp8 and not scan.unmarked_scaled_fp8
    assert scan.counts() == {"float8_e4m3fn": 6}
    model = cq.load_comfy_quant_transformer(
        _Tiny,
        path,
        scan,
        {"torch_dtype": torch.bfloat16, "config": "base/repo", "subfolder": "transformer"},
        int8_backend = None,
        fp8_backend = None,
        fp8_storage = False,
        family = "z-image",
        pre_convert = lambda state: {k[len(prefix) :]: v for k, v in state.items()},
    )
    w = (
        tensors[prefix + "blocks.0.out.weight"].float()
        * tensors[prefix + "blocks.0.out.scale_weight"]
    )
    assert torch.equal(model.blocks[0].to_out.weight, w.to(torch.bfloat16))


def _unmarked_variants():
    w = torch.randn(8, 8)
    e4 = w.to(torch.float8_e4m3fn)
    one = torch.ones(())
    return {
        "unscaled fp8 weight": {
            "a.weight": e4,
            "a.scale_weight": one,
            "b.weight": e4,
        },
        "scale on a bf16 weight": {
            "a.weight": e4,
            "a.scale_weight": one,
            "b.weight": w.to(torch.bfloat16),
            "b.scale_weight": one,
        },
        "two fp8 formats": {
            "a.weight": e4,
            "a.scale_weight": one,
            "b.weight": w.to(torch.float8_e5m2),
            "b.scale_weight": one,
        },
        "scale named after the weight": {
            "a.weight": e4,
            "a.weight.scale_weight": one,
        },
        "scaled fp8 that is not a matrix": {
            "a.weight": e4.reshape(-1),
            "a.scale_weight": one,
        },
    }


@pytest.mark.parametrize(
    "case, why",
    [
        ("unscaled fp8 weight", "without a .scale_weight next to scaled ones"),
        ("scale on a bf16 weight", "scales a BF16 weight, not an fp8 one"),
        ("two fp8 formats", "both float8_e4m3fn and float8_e5m2"),
        ("scale named after the weight", "has no a.weight.weight to scale"),
        ("scaled fp8 that is not a matrix", "not a 2-D matrix"),
    ],
)
def test_mixed_or_ambiguous_unmarked_files_are_refused(tmp_path, case, why):
    path = _save(tmp_path / "mixed.safetensors", _unmarked_variants()[case])
    for plain in (False, True):
        with pytest.raises(ValueError, match = why) as err:
            cq.refuse_comfy_quant(path, plain_fp8 = plain)
        assert "without a scaled_fp8 marker" in str(err.value)


def test_plain_fp8_is_unit_scale_layers_only_when_asked(tmp_path):
    path, _tensors = _plain_file(tmp_path)
    assert cq.scan_comfy_quant(path) is None  # every other caller: unchanged
    scan = cq.refuse_comfy_quant(path, plain_fp8 = True)
    assert scan.plain_fp8 and not scan.problems
    assert scan.counts() == {"float8_e4m3fn": 6}
    assert all(layer.unit_scale for layer in scan.layers.values())
    # 1-D fp8 norms / biases are no layer: they are cast like any other tensor
    assert "norm" not in scan.layers


def test_plain_fp8_dequant_is_the_widened_load_bitwise(tmp_path):
    """Without an fp8 runtime the weights are exactly what the generic widening load produced."""
    path, tensors = _plain_file(tmp_path)
    model = _load(path, cq.refuse_comfy_quant(path, plain_fp8 = True), fp8_backend = None)
    assert model._unsloth_comfy_quant["dequantized"] == 6
    widened = _convert({k: v.to(torch.bfloat16) for k, v in tensors.items()})
    sd = model.state_dict()
    assert set(sd) == set(widened)
    for key, value in widened.items():
        assert torch.equal(sd[key], value), key


def test_plain_fp8_storage_keeps_the_codes(tmp_path):
    path, tensors = _plain_file(tmp_path)
    model = _load(
        path, cq.refuse_comfy_quant(path, plain_fp8 = True), fp8_backend = None, fp8_storage = True
    )
    assert cq.fp8_stored_layers(model) == 10
    out = model.blocks[0].to_out
    assert torch.equal(out.weight_q, tensors["blocks.0.out.weight"].view(torch.uint8))
    assert torch.equal(out.weight, tensors["blocks.0.out.weight"].to(torch.bfloat16))


def test_plain_fp8_native_backend_keeps_codes_at_unit_scale(tmp_path):
    path, tensors = _plain_file(tmp_path)
    model = _load(path, cq.refuse_comfy_quant(path, plain_fp8 = True), fp8_backend = "native")
    assert model._unsloth_comfy_quant["fp8_backend"] == "native"
    assert model._unsloth_comfy_quant["fp8"] == 10
    linear = model.blocks[1].to_k
    assert type(linear).__name__ == "NativeWeightOnlyLinear"
    codes = tensors["blocks.1.qkv.weight"][DIM : 2 * DIM]
    assert torch.equal(linear.weight_q, codes.view(torch.uint8))
    x = torch.randn(4, DIM, dtype = torch.bfloat16)
    want = torch.nn.functional.linear(
        x.float(), codes.float(), tensors["blocks.1.qkv.bias"][DIM : 2 * DIM].float()
    )
    cos = torch.nn.functional.cosine_similarity(linear(x).float().flatten(), want.flatten(), dim = 0)
    assert cos.item() > 0.999


def test_plain_fp8_torchao_backend_keeps_codes_at_unit_scale(tmp_path):
    pytest.importorskip("torchao")
    path, tensors = _plain_file(tmp_path)
    model = _load(path, cq.refuse_comfy_quant(path, plain_fp8 = True), fp8_backend = "torchao")
    assert model._unsloth_comfy_quant["fp8"] == 10
    weight = model.blocks[0].to_out.weight
    assert type(weight).__name__ == "Float8Tensor"
    assert torch.equal(
        weight.qdata.view(torch.uint8), tensors["blocks.0.out.weight"].view(torch.uint8)
    )
    assert torch.equal(weight.scale.float(), torch.ones_like(weight.scale.float()))


@pytest.mark.parametrize(
    "tensors",
    [
        # two fp8 formats, FNUZ codes, or no fp8 matrix: the generic widened load keeps it, as before
        {
            "a.weight": torch.zeros(8, 8).to(torch.float8_e4m3fn),
            "b.weight": torch.zeros(8, 8).to(torch.float8_e5m2),
        },
        {"a.weight": torch.zeros(8, 8).to(torch.float8_e4m3fnuz), "b.weight": torch.zeros(8, 8)},
        {"a.weight": torch.zeros(8).to(torch.float8_e4m3fn), "b.weight": torch.zeros(8, 8)},
        {"a.weight": torch.zeros(8, 8, dtype = torch.bfloat16)},
    ],
)
def test_plain_files_the_fp8_path_cannot_take_stay_generic(tmp_path, tensors):
    path = _save(tmp_path / "x.safetensors", tensors)
    assert cq.refuse_comfy_quant(path, plain_fp8 = True) is None


def test_plain_fp8_resident_size_is_priced_at_the_stored_codes(tmp_path):
    path, _tensors = _plain_file(tmp_path)
    scan = cq.scan_comfy_quant(path, plain_fp8 = True)
    kept = cq.comfy_resident_mib(path, scan, keep_int8 = False, keep_fp8 = True)
    widened = cq.comfy_resident_mib(path, scan, keep_int8 = False, keep_fp8 = False)
    assert kept is not None and widened is not None and kept < widened


def _diffusers_importable(monkeypatch):
    """The switch imports diffusers before asking for the family class (stubbed by these tests); CPU shards
    without diffusers would otherwise answer "no class" for every family."""
    try:
        import diffusers  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "diffusers", types.ModuleType("diffusers"))


def test_plain_fp8_switch_keeps_the_generic_load_without_diffusers(monkeypatch):
    from core.inference import diffusion as d

    monkeypatch.setenv(cq.PLAIN_FP8_ENV, "1")
    monkeypatch.setitem(sys.modules, "diffusers", None)
    fam = types.SimpleNamespace(name = "x", transformer_class = "A", single_file_is_pipeline = False)
    assert not d._single_file_plain_fp8_native(fam)


def test_plain_fp8_route_is_only_where_the_generic_load_widens(monkeypatch):
    from core.inference import diffusion as d

    class _WithSingleFile:
        from_single_file = classmethod(lambda cls, *a, **k: None)

    class _Without:
        pass

    class Krea2Transformer2DModel(_WithSingleFile):
        pass

    classes = {
        "A": _WithSingleFile,
        "B": _Without,
        "Krea2Transformer2DModel": Krea2Transformer2DModel,
    }
    _diffusers_importable(monkeypatch)
    monkeypatch.setattr(d, "_family_model_class", lambda _diffusers, name: classes[name])

    def fam(cls = "A", **kw):
        return types.SimpleNamespace(
            name = "x", transformer_class = cls, single_file_is_pipeline = False, **kw
        )

    # off by default: a plain file keeps the generic widened load
    monkeypatch.delenv(cq.PLAIN_FP8_ENV, raising = False)
    assert not d._single_file_plain_fp8_native(fam())
    monkeypatch.setenv(cq.PLAIN_FP8_ENV, "1")
    assert d._single_file_plain_fp8_native(fam())
    assert not d._single_file_plain_fp8_native(fam(), lora = True)
    assert not d._single_file_plain_fp8_native(fam("B"))
    assert not d._single_file_plain_fp8_native(fam("Krea2Transformer2DModel"))
    pipeline = fam()
    pipeline.single_file_is_pipeline = True
    assert not d._single_file_plain_fp8_native(pipeline)
    monkeypatch.setattr(d, "is_anima_family", lambda f: True)
    assert not d._single_file_plain_fp8_native(fam())
    monkeypatch.setattr(d, "is_anima_family", lambda f: False)
    monkeypatch.setenv(cq.PLAIN_FP8_ENV, "0")
    assert not d._single_file_plain_fp8_native(fam())


def test_plain_fp8_pricing_follows_the_switch(tmp_path, monkeypatch):
    """Planning prices a plain file through the same switch as the load: the widened estimate unless opted in."""
    from core.inference import diffusion as d

    class _WithSingleFile:
        from_single_file = classmethod(lambda cls, *a, **k: None)

    _diffusers_importable(monkeypatch)
    monkeypatch.setattr(d, "_family_model_class", lambda _diffusers, name: _WithSingleFile)
    path, _tensors = _plain_file(tmp_path)
    fam = types.SimpleNamespace(name = "x", transformer_class = "A", single_file_is_pipeline = False)
    seen = []
    real_scan = cq.scan_comfy_quant

    def scan(p, *, plain_fp8 = False):
        seen.append(plain_fp8)
        return real_scan(p, plain_fp8 = plain_fp8)

    monkeypatch.setattr(cq, "scan_comfy_quant", scan)
    target = types.SimpleNamespace(device = torch.device("cpu"), dtype = torch.bfloat16)
    monkeypatch.delenv(cq.PLAIN_FP8_ENV, raising = False)
    assert (
        d.DiffusionBackend._comfy_single_file_resident_mib(path, fam, target, "base/repo") is None
    )
    assert seen == [False]
    monkeypatch.setenv(cq.PLAIN_FP8_ENV, "1")
    d.DiffusionBackend._comfy_single_file_resident_mib(path, fam, target, "base/repo")
    assert seen[-1] is True
    d.DiffusionBackend._comfy_single_file_resident_mib(path, fam, target, "base/repo", lora = True)
    assert seen[-1] is False


@pytest.mark.parametrize("backend", ["torchao", "native"])
def test_a_two_element_marker_runs_every_layer_at_full_precision(tmp_path, backend):
    """A 2-element ``scaled_fp8`` marker is the legacy full_precision_matrix_mult flag: every scaled layer stays fp8
    and widens per forward, with outputs bit-identical to the same file widened at load."""
    if backend == "torchao":
        pytest.importorskip("torchao")
    marked, _tensors = _scaled_file(tmp_path, "marked.safetensors", marker = True, marker_elems = 2)
    scan = cq.refuse_comfy_quant(marked)
    assert all(layer.full_precision_mm for layer in scan.layers.values())
    got = _load(marked, scan, fp8_backend = backend)
    want = _load(marked, scan, fp8_backend = None)
    info = got._unsloth_comfy_quant
    assert info["fp8"] == 0 and info["fp8_stored"] == 10 and info["full_precision_mm"] == 10
    x = torch.randn(4, 9, DIM, dtype = torch.bfloat16)
    for name, layer in want.named_modules():
        if isinstance(layer, nn.Linear):
            assert torch.equal(got.get_submodule(name)(x), layer(x)), name
