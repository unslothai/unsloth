# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image LoRAs beside the hosted int8 DiT, without the released 66 GB shards."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _minimax_h3_image_tiny import (  # noqa: E402
    TINY_TRANSFORMER_NATIVE,
    make_text_encoder,
    make_tiny_release,
)
from _torchao_installed import needs_torchao  # noqa: E402

from core.inference import diffusion_comfy_quant as cq  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference.diffusion import DiffusionBackend  # noqa: E402
from core.inference.diffusion_minimax_h3_image_lora import attach, side_loras, split  # noqa: E402
from core.inference.diffusion_convrot import (  # noqa: E402
    build_convrot_hadamard,
    quantize_convrot_int8_weight,
)

CFG = h3i.transformer_config_from_native(TINY_TRANSFORMER_NATIVE)
HIDDEN = int(CFG["hidden_size"])
ATTN = int(CFG["num_attention_heads"]) * int(CFG["attention_head_dim"])
FFN = int(CFG["ffn_dim"])


def _factors(
    module,
    rows,
    cols,
    seed,
    a = "lora_A.weight",
    b = "lora_B.weight",
):
    gen = torch.Generator().manual_seed(seed)
    return {
        f"{module}.{a}": torch.randn(4, cols, generator = gen) * 0.2,
        f"{module}.{b}": torch.randn(rows, 4, generator = gen) * 0.2,
    }


def _file(path, *parts, **meta):
    state = {k: v for part in parts for k, v in part.items()}
    save_file(
        state,
        str(path),
        metadata = {"lora_adapter_metadata": json.dumps({"r": 4, "lora_alpha": 8, **meta})},
    )
    return str(path)


def _studio(path):
    """Written by the save function of Studio's own trainer (random factors)."""
    from core.training.diffusion_h3_image_trainer import DEFAULT_LORA_FILENAME, _save_lora

    block = "transformer_blocks.0."
    layers = {
        **_factors(block + "attn.to_q", ATTN, HIDDEN, 1),
        **_factors(block + "attn.to_out.0", HIDDEN, ATTN, 2),
        **_factors(block + "ff.net.0.proj", 2 * FFN, HIDDEN, 3),
        **_factors(block + "ff.net.2", HIDDEN, FFN, 4),
    }
    _save_lora(str(path.parent), layers, {"r": 4, "lora_alpha": 8})
    return str((path.parent / DEFAULT_LORA_FILENAME).rename(path))


def _ai_toolkit(path):
    """ai-toolkit: native names, one fused qkv, the text refiner too."""
    return _file(
        path,
        _factors("diffusion_model.blocks.0.attn.qkv_proj", 3 * ATTN, HIDDEN, 5),
        _factors("diffusion_model.token_refiner.blocks.0.attn.out_proj", HIDDEN, ATTN, 6),
    )


def _kohya(path):
    names = {"a": "lora_down.weight", "b": "lora_up.weight"}
    return _file(path, _factors("lora_unet_blocks_0_mlp_fc1", 2 * FFN, HIDDEN, 7, **names))


def _modulation(path):
    return _file(path, _factors("transformer.transformer_blocks.0.adaln_proj.linear", 8, 8, 8))


def _output_layer(path):
    return _file(path, _factors("diffusion_model.final_layer.video_out", 8, 8, 9))


def _bias(path):
    module = "transformer.transformer_blocks.0.attn.to_q"
    return _file(
        path, _factors(module, ATTN, HIDDEN, 1), {f"{module}.lora_B.bias": torch.ones(ATTN)}
    )


def _dora(path):
    module = "transformer.transformer_blocks.0.attn.to_q"
    return _file(
        path,
        _factors(module, ATTN, HIDDEN, 1),
        {f"{module}.lora_magnitude_vector": torch.ones(ATTN)},
        use_dora = True,
    )


def _lokr(path):
    return _file(path, {"diffusion_model.blocks.0.attn.out_proj.lokr_w1": torch.ones(2, 2)})


@pytest.mark.parametrize(
    "make, hosted",
    [
        (_studio, True),
        (_ai_toolkit, True),
        (_kohya, True),
        (_modulation, False),
        (_output_layer, False),
        (_bias, False),
        (_lokr, False),
        (_dora, False),
    ],
)
def test_which_files_the_hosted_dit_takes(tmp_path, monkeypatch, make, hosted):
    path = make(tmp_path / "x.safetensors")
    assert h3i.hosted_dit_takes_loras([path]) is hosted
    other = _studio(tmp_path / "ok.safetensors")
    assert h3i.hosted_dit_takes_loras([other, path]) is hosted
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOSTED_INT8_LORA", "0")
    assert h3i.hosted_dit_takes_loras([path]) is False


def _hosted_dit():
    """The hosted file's layout: curve modulation, ConvRot int8 Linears in the blocks and the text path."""
    from test_diffusion_lora_quant_merge import _install_rotation

    torch.manual_seed(11)
    model = h3i.transformer_class()(**CFG).eval()
    h3i.h3_image_prepare_prequant_model()(
        model, {"adaln_form": "curve", "curve_dim": "8", "curve_grid": "17"}
    )
    dense = {}
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.05)
        model.time_embedder.table.normal_(0, 0.05)  # a buffer the hosted file fills
        for name, module in model.named_modules():
            if (
                not isinstance(module, torch.nn.Linear)
                or not name.startswith(("token_refiner.", "transformer_blocks."))
                or "adaln_proj" in name
            ):
                continue
            dense[name] = module.weight.detach().clone()
            codes, scale = quantize_convrot_int8_weight(dense[name], 4)
            module.weight = torch.nn.Parameter(
                cq._int8_tensor(name + ".weight", codes, scale, torch.bfloat16), requires_grad = False
            )
            _install_rotation(module, 4)
    return model, dense


def _unrotated(module):
    weight = module.weight
    w = weight.dequantize().float() if hasattr(weight, "dequantize") else weight.float()
    h = build_convrot_hadamard(4, device = "cpu", dtype = torch.float32)
    return (w.reshape(w.shape[0], -1, 4) @ h).reshape(w.shape)


@pytest.fixture(scope = "module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("h3i_hosted_lora")
    ref = make_tiny_release(root)
    return root, make_text_encoder(ref["tokenizer"])


@needs_torchao
@pytest.mark.parametrize("make", [_studio, _ai_toolkit, _modulation])
def test_a_load_puts_the_lora_beside_the_hosted_int8_weights(release, monkeypatch, tmp_path, make):
    root, te = release
    model, dense = _hosted_dit()
    fetched = []
    real = h3i._hub_files
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    monkeypatch.setenv(h3i.H3_IMAGE_PRELOCK_STAGE_ENV, "0")
    monkeypatch.setattr(h3i, "resolve_dit_scheme", lambda *_a, **_k: ("int8", "auto: int8"))
    monkeypatch.setattr(h3i, "load_hosted_prequant_transformer", lambda *_a, **_k: model)
    monkeypatch.setattr(
        h3i,
        "_hub_files",
        lambda _repo, patterns, **kw: fetched.append(tuple(patterns))
        or real(str(root), patterns, **kw),
    )

    def released(*_a, **_k):
        raise RuntimeError("released DiT")

    monkeypatch.setattr(h3i, "load_h3_image_transformer", released)
    path = make(tmp_path / "x.safetensors")

    def load():
        return h3i.load_minimax_h3_image_pipeline(
            h3i.H3_IMAGE_BASE_REPO,
            device = "cpu",
            dtype = torch.bfloat16,
            text_encoder = te.to(torch.bfloat16),
            loras = [(path, 0.5)],
        )

    if make is _modulation:
        with pytest.raises(RuntimeError, match = "released DiT"):
            load()
        assert tuple(h3i.H3_IMAGE_DENSE_DIT_PATTERNS) in fetched
        return
    pipe = load()
    assert tuple(h3i.H3_IMAGE_DENSE_DIT_PATTERNS) not in fetched
    assert pipe._unsloth_h3_report.layout == "hosted_prequant"
    deltas = h3i.native_lora_deltas(
        h3i.read_lora_deltas([(path, 1.0)]),
        int(CFG["num_attention_heads"]),
        int(CFG["attention_head_dim"]),
    )
    side = side_loras(pipe.transformer)
    assert pipe._unsloth_h3_lora_layers == len(deltas) == len(side.seats) == 4 and not side.columns
    for name, weight in dense.items():
        # the int8 weights are the file's: a merge would round them again
        layer = pipe.transformer.get_submodule(name)
        base = getattr(split(layer)[0], "inner", split(layer)[0])
        assert (_unrotated(base) - weight).norm() / weight.norm() < 0.01, name
        if name not in deltas:
            assert layer is split(layer)[0]
            continue
        x = torch.randn(2, 3, base.in_features, dtype = torch.bfloat16)
        delta = sum(s * b @ a for a, b, s in deltas[name])
        for strength in (0.5, 0.0, -1.0):
            side.set_weights([strength])
            y = torch.zeros(2, 3, base.out_features, dtype = torch.bfloat16)
            want = x.float() @ (delta * strength).T
            got = layer.add(x, y).float()
            assert (got - want).norm() <= 0.02 * want.norm(), (name, strength)
            assert strength or split(layer)[1] is None  # 0: the plain layer, bit for bit


def _dit_with(loras, weights):
    dit, _dense = _hosted_dit()
    heads, dim = int(CFG["num_attention_heads"]), int(CFG["attention_head_dim"])
    deltas = [h3i.native_lora_deltas(h3i.read_lora_deltas([(p, 1.0)]), heads, dim) for p in loras]
    attach(dit, deltas, weights, "cpu")
    return dit, side_loras(dit)


@needs_torchao
def test_two_loras_add_up_and_a_bad_file_leaves_the_model_alone(tmp_path):
    one, two = _studio(tmp_path / "one.safetensors"), _ai_toolkit(tmp_path / "two.safetensors")
    dit, side = _dit_with([one, two], [0.5, 0.25])
    layer = dit.get_submodule("transformer_blocks.0.attn.to_q")
    x = torch.randn(4, HIDDEN, dtype = torch.bfloat16)
    out = lambda: layer.add(x, torch.zeros(4, ATTN, dtype = torch.bfloat16)).float()  # noqa: E731
    both = out()
    side.set_weights([0.5, 0.0])
    first = out()
    side.set_weights([0.0, 0.25])
    assert (first + out() - both).norm() <= 0.02 * both.norm()
    plain, _dense = _hosted_dit()
    before = [type(m) for m in plain.modules()]
    terms = [(torch.zeros(4, 7), torch.zeros(ATTN, 4), 1.0)]
    good = {
        "transformer_blocks.0.attn.to_out.0": [(torch.zeros(4, ATTN), torch.zeros(HIDDEN, 4), 1.0)]
    }
    for name in ("to_q", "nothing"):
        wrong = {f"transformer_blocks.0.attn.{name}": terms}
        with pytest.raises(ValueError):
            attach(plain, [good, wrong], [1.0, 1.0], "cpu")
        assert [type(m) for m in plain.modules()] == before and side_loras(plain) is None


@needs_torchao
def test_a_fused_qkv_layer_takes_the_three_parts(tmp_path):
    path = _ai_toolkit(tmp_path / "x.safetensors")  # one A for q, k and v
    parts, _side = _dit_with([path], [1.0])
    dit, _dense = _hosted_dit()
    attn = dit.transformer_blocks[0].attn
    attn.to_qkv = torch.nn.Linear(HIDDEN, 3 * ATTN, bias = False)
    attn.fused_projections = True
    heads, dim = int(CFG["num_attention_heads"]), int(CFG["attention_head_dim"])
    attach(
        dit, [h3i.native_lora_deltas(h3i.read_lora_deltas([(path, 1.0)]), heads, dim)], [1.0], "cpu"
    )
    x = torch.randn(4, HIDDEN, dtype = torch.bfloat16)
    zero = lambda n: torch.zeros(4, n, dtype = torch.bfloat16)  # noqa: E731
    want = torch.cat(
        [
            split(parts.get_submodule(f"transformer_blocks.0.attn.{n}"))[0] is not None
            and parts.get_submodule(f"transformer_blocks.0.attn.{n}").add(x, zero(ATTN))
            if n in ("to_q", "to_k", "to_v")
            and hasattr(parts.get_submodule(f"transformer_blocks.0.attn.{n}"), "add")
            else zero(ATTN)
            for n in ("to_q", "to_k", "to_v")
        ],
        dim = -1,
    )
    assert want.any() and torch.equal(attn.to_qkv.add(x, zero(3 * ATTN)), want)
    assert attn.to_qkv._terms[0].shape[1] == 4  # the shared A is kept once


def _wide_layer(
    monkeypatch,
    rows = 192,
    cols = 512,
    group = 256,
):
    """An int8 layer as the fused rotated multiply runs it, on the CPU."""
    from core.inference import diffusion_int8_gemm as gemm
    from core.inference.diffusion_convrot import quantize_convrot_int8_weight as quantize

    gen = torch.Generator().manual_seed(3)
    codes, scale = quantize(torch.randn(rows, cols, generator = gen) * 0.02, group)
    linear = torch.nn.Linear(cols, rows, bias = False)
    weight = cq._int8_tensor("x.weight", codes, scale, torch.bfloat16)
    linear.weight = torch.nn.Parameter(weight, requires_grad = False)
    rec = ("v2", group, True, linear.weight, True)
    monkeypatch.setattr(gemm, "_swapped_rec", lambda m: rec if m is linear else None)
    return gemm, linear, codes.clone()


@needs_torchao
@pytest.mark.parametrize("size", [1.0, 40.0])
def test_the_lora_as_columns_of_the_int8_multiply(monkeypatch, size):
    from core.inference import diffusion_int8_lora_columns as columns

    gemm, linear, codes = _wide_layer(monkeypatch)
    rows, cols = codes.shape
    gen = torch.Generator().manual_seed(4)
    a = torch.randn(cols, 16, generator = gen) * 0.01
    b = torch.randn(16, rows, generator = gen) * 0.01 * size
    x = torch.randn(300, cols, generator = gen)
    h = build_convrot_hadamard(256, device = "cpu", dtype = torch.float32)
    turned = (x.reshape(300, -1, 256) @ h).reshape(300, cols)
    xs = turned.abs().amax(1, keepdim = True) / 127
    xq = (turned / xs).round().to(torch.int8)
    ws = linear.weight.scale.reshape(-1).float()

    def product(p):
        wide = columns.widened(xq, p)
        assert torch.equal(wide[:, :cols], xq)
        return (wide.int() @ p.wide.int().T).float() * xs * ws

    plain = (xq.int() @ codes.int().T).float() * xs * ws
    rounding = (plain - x @ (codes.float() * ws[:, None] @ torch.block_diag(h, h).T).T).norm()
    for strength in (1.0, 0.3, -0.7):
        assert columns.install(linear, a, b * strength)
        p = columns.installed(linear)
        want = xs * xq.float() @ torch.block_diag(h, h).T @ a @ b * strength
        got = product(p) - plain
        assert (got - want).norm() <= 0.02 * want.norm() + 0.05 * rounding, strength
        # the weight is still the file's, in the same memory, for every path that does not know the columns
        assert p.holds(linear.weight.qdata) and torch.equal(linear.weight.qdata, codes)
        entry = {4096: 2}
        monkeypatch.setattr(
            gemm, "_CUT_PLAN", {0: {gemm._cut_key(rows, cols, "a", "b", False): entry}}
        )
        gemm._columns_tiles(0, rows, cols, cols + p.columns)
        assert gemm._CUT_PLAN[0][gemm._cut_key(rows, cols + p.columns, "a", "b", False)] is entry
    linear.weight.qdata = codes.clone()  # moved: the wide copy is not this weight any more
    assert not p.holds(linear.weight.qdata)
    assert not columns.install(linear, None, None) and columns.installed(linear) is None
    monkeypatch.setenv(columns.COLUMNS_ENV, "0")
    assert not columns.install(linear, a, b)


@needs_torchao
def test_a_layer_whose_multiply_takes_no_columns_adds_the_lora_itself(monkeypatch):
    from core.inference import diffusion_int8_lora_columns as columns
    from core.inference.diffusion_minimax_h3_image_lora import _side_lora_class

    gemm, linear, codes = _wide_layer(monkeypatch)
    rows, cols = codes.shape
    layer = _side_lora_class()(linear, torch.bfloat16)
    a, b = torch.randn(cols, 4), torch.randn(4, rows) * 0.01
    layer.set_terms((a, b))
    x = torch.randn(2, 5, cols, dtype = torch.bfloat16)
    monkeypatch.setattr(
        linear, "forward", lambda x: torch.zeros(*x.shape[:-1], rows, dtype = x.dtype)
    )
    want = layer(x)
    assert want.any() and columns.install(linear, a, b)
    assert torch.equal(
        layer(x), want
    )  # on the CPU the fused multiply refuses, and the product is added
    layer.set_terms(None)
    assert layer.columns is None and not layer(x).any()


@pytest.mark.parametrize("beside", [True, False])
def test_another_strength_needs_no_reload_only_when_the_lora_is_beside_the_weights(
    monkeypatch, beside
):
    from core.inference.diffusion import _lora_weights_fixed
    from core.inference.diffusion_lora import LoraReloadRequiredError

    calls = []
    side = types.SimpleNamespace(set_weights = calls.append) if beside else None
    dit = types.SimpleNamespace(_unsloth_h3_side_loras = side)
    now = (("a", "/a", 0.8), ("b", "/b", 0.5))
    pipe = types.SimpleNamespace(transformer = dit, _unsloth_loras = now, _unsloth_loras_baked = True)
    state = types.SimpleNamespace(
        pipe = pipe, family = types.SimpleNamespace(name = "minimax-h3-image"), hf_token = None
    )
    backend = DiffusionBackend.__new__(DiffusionBackend)
    monkeypatch.setattr(
        backend,
        "_resolve_lora_set",
        lambda specs, **_k: tuple((i, f"/{i}", w) for i, w in specs),
        raising = False,
    )
    check = lambda specs: backend._check_h3_image_loras(state, specs, pipe._unsloth_loras, None)  # noqa: E731
    assert _lora_weights_fixed(state) is not beside
    check([("a", 0.8), ("b", 0.5)])
    assert not calls
    if not beside:
        with pytest.raises(LoraReloadRequiredError):
            check([("a", 0.4), ("b", 0.5)])
        return
    check([("b", 0.2)])
    check([])
    assert calls == [[0.0, 0.2], [0.0, 0.0]]
    assert pipe._unsloth_loras == (("a", "/a", 0.0), ("b", "/b", 0.0))
    with pytest.raises(LoraReloadRequiredError):
        check([("c", 1.0)])


@pytest.mark.parametrize("downloaded", [True, False])
@pytest.mark.parametrize("make, planned", [(_studio, "int8"), (_modulation, None)])
def test_the_download_plan_prices_what_the_load_fetches(
    tmp_path, monkeypatch, make, planned, downloaded
):
    """A LoRA that is not on disk yet is judged by its header on the Hub."""
    import huggingface_hub
    from safetensors import safe_open

    from core.inference import diffusion_lora

    path = make(tmp_path / "x.safetensors")

    def resolve(specs, *, local_files_only, **_k):
        assert local_files_only
        if not downloaded:
            raise FileNotFoundError("not downloaded")
        return [types.SimpleNamespace(path = path, weight = w) for _i, w in specs]

    def header(_self, repo, name, *, token):
        assert (repo, name, token, downloaded) == ("me/style", "x.safetensors", "tok", False)
        with safe_open(path, framework = "pt") as f:
            return types.SimpleNamespace(tensors = dict.fromkeys(f.keys()))

    monkeypatch.setattr(diffusion_lora, "resolve_specs", resolve)
    monkeypatch.setattr(
        diffusion_lora, "lora_plan_files", lambda *_a, **_k: {"me/style": ["x.safetensors"]}
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", header)
    plan = DiffusionBackend.__new__(DiffusionBackend)._h3_image_plan_with_loras
    fam = types.SimpleNamespace(name = "minimax-h3-image")
    assert plan(fam, "int8", [("me/style", 0.8)], "tok") == planned
    assert plan(fam, "int8", [("me/style", 0.0)], "tok") == "int8"

    def offline(*_a, **_k):
        raise OSError("offline")

    if not downloaded:
        monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", offline)
        assert plan(fam, "int8", [("me/style", 0.8)], "tok") is None


@needs_torchao
def test_a_lora_renders_the_same_with_the_text_encoder_on_a_second_card(
    tmp_path, tmp_path_factory, monkeypatch
):
    """The LoRA stays on the DiT's card, so the encoder's card does not matter to it."""
    import test_h3_image_encoder_card as cards

    rel, te = cards.release.__wrapped__(tmp_path_factory)
    path = _studio(tmp_path / "x.safetensors")

    def hosted(*_a, **_k):
        dit, _dense = _hosted_dit()  # seeded: the same weights for every load
        with torch.no_grad():
            for (
                param
            ) in dit.parameters():  # as the hosted loader leaves the layers it does not quantize
                if type(param.data) is torch.Tensor:
                    param.data = param.data.to(torch.bfloat16)
        return dit

    real_load, real_files = h3i.load_minimax_h3_image_pipeline, h3i._hub_files
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    monkeypatch.setenv(h3i.H3_IMAGE_PRELOCK_STAGE_ENV, "0")
    monkeypatch.setattr(h3i, "resolve_dit_scheme", lambda *_a, **_k: ("int8", "auto: int8"))
    monkeypatch.setattr(h3i, "_hub_files", lambda _r, p, **kw: real_files(str(rel), p, **kw))
    monkeypatch.setattr(h3i, "load_hosted_prequant_transformer", hosted)

    def latents(card, loras):
        with monkeypatch.context() as m:
            m.setattr(
                h3i,
                "load_minimax_h3_image_pipeline",
                lambda _rel, **kw: real_load(
                    h3i.H3_IMAGE_BASE_REPO, dtype = torch.bfloat16, loras = loras, **kw
                ),
            )
            pipe, built = cards._load((rel, te.to(torch.bfloat16)), m, card = card)
            assert pipe._unsloth_h3_plan.te_card == (1 if card else None)
            assert pipe._unsloth_h3_lora_layers == (4 if loras else 0)
            out = [cards._latents(pipe, p) for p in ("a red bicycle", "two cats")]
            assert len(built) == (1 if card else 2)
            pipe.release()
        return out

    one, two = latents(False, [(path, 0.5)]), latents(True, [(path, 0.5)])
    assert all(torch.isfinite(a).all() and torch.equal(a, b) for a, b in zip(one, two))
    assert not torch.equal(two[0], latents(True, [])[0])
