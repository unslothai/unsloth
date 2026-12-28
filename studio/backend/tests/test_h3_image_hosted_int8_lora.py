# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
from core.inference.diffusion_lora import LoraSelectionError  # noqa: E402
from core.inference.diffusion_convrot import (  # noqa: E402
    build_convrot_hadamard,
    quantize_convrot_int8_weight,
)

from models.inference import LoraSpec  # noqa: E402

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
    pytest.importorskip("diffusers")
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
    pytest.importorskip("diffusers")
    root = tmp_path_factory.mktemp("h3i_hosted_lora")
    ref = make_tiny_release(root)
    return root, make_text_encoder(ref["tokenizer"])


@needs_torchao
@pytest.mark.parametrize("make", [_studio, _ai_toolkit, _modulation])
def test_a_load_merges_the_lora_into_the_hosted_dit(release, monkeypatch, tmp_path, make):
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
        h3i.read_lora_deltas([(path, 0.5)]),
        int(CFG["num_attention_heads"]),
        int(CFG["attention_head_dim"]),
    )
    assert pipe._unsloth_h3_lora_layers == len(deltas) == 4
    for name, weight in dense.items():
        module = pipe.transformer.get_submodule(name)
        module = getattr(module, "inner", module)
        want = weight + sum(s * b @ a for a, b, s in deltas.get(name, []))
        assert (_unrotated(module) - want).norm() / want.norm() < 0.02, name


FAM = types.SimpleNamespace(name = "minimax-h3-image")


def _hub(
    monkeypatch,
    path,
    cached = None,
):
    """``me/style`` on the Hub is ``path`` (None: no answer); its cached copy is ``cached``."""
    import huggingface_hub
    from safetensors import safe_open

    from core.inference import diffusion_lora
    from utils import hf_xet_fallback

    def header(_self, repo, name, *, token):
        assert (repo, name, token) == ("me/style", "x.safetensors", "tok")
        if path is None:
            raise OSError("offline")
        with safe_open(path, framework = "pt") as f:
            info = {k: types.SimpleNamespace(shape = f.get_slice(k).get_shape()) for k in f.keys()}
            return types.SimpleNamespace(tensors = info)

    def from_cache(repo, name, _token, *, local_files_only, **_k):
        assert local_files_only
        if cached is None:
            raise FileNotFoundError(name)
        return cached

    monkeypatch.setattr(
        diffusion_lora, "lora_plan_files", lambda *_a, **_k: {"me/style": ["x.safetensors"]}
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", header)
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", from_cache)


@pytest.mark.parametrize("make, planned", [(_studio, "int8"), (_modulation, None)])
def test_the_download_plan_reads_the_file_the_load_fetches(tmp_path, monkeypatch, make, planned):
    path = make(tmp_path / "x.safetensors")
    older = (_modulation if make is _studio else _studio)(tmp_path / "older.safetensors")
    plan = DiffusionBackend.__new__(DiffusionBackend)._h3_image_plan_with_loras
    loras = [("me/style", 0.8)]
    spec = [LoraSpec(id = "me/style", weight = 0.8), LoraSpec(id = "me/other", weight = 0)]
    _hub(monkeypatch, path, cached = older)
    assert plan(FAM, "int8", loras, "tok") == planned
    assert plan(FAM, "int8", spec, "tok") == planned
    _hub(monkeypatch, None, cached = path)
    assert plan(FAM, "int8", loras, "tok") == planned
    _hub(monkeypatch, None)
    assert plan(FAM, "int8", loras, "tok") is None
    assert plan(FAM, "int8", [("me/style", 0.0)], "tok") == "int8"
    assert plan(FAM, None, loras, "tok") is None


def _loha(path):
    return _file(path, {"diffusion_model.blocks.0.attn.out_proj.hada_w1_a": torch.ones(2, 2)})


def _kohya_dora(path):
    names = {"a": "lora_down.weight", "b": "lora_up.weight"}
    module = "lora_unet_blocks_0_attn_out_proj"
    return _file(
        path,
        _factors(module, HIDDEN, ATTN, 7, **names),
        {f"{module}.dora_scale": torch.ones(HIDDEN, 1)},
    )


OTHER_KINDS = [(_dora, "DoRA"), (_kohya_dora, "DoRA"), (_lokr, "LoKr"), (_loha, "LoHa")]


@pytest.mark.parametrize("make, kind", OTHER_KINDS)
def test_an_adapter_of_another_kind_is_refused_before_the_model_is_fetched(
    tmp_path, monkeypatch, make, kind
):
    path = make(tmp_path / "x.safetensors")
    said = f"x.safetensors is a {kind} file. Studio cannot apply {kind} to MiniMax-H3-Image."
    with pytest.raises(LoraSelectionError, match = said):
        h3i.read_lora_deltas([(path, 0.5)])
    assert h3i.read_lora_deltas([(path, 0.0)]) == {}

    def fetched(*_a, **_k):
        raise AssertionError("the model was fetched")

    monkeypatch.setattr(h3i, "stage_minimax_h3_image_downloads", fetched)
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "_resolve_lora_set", lambda *_a, **_k: (("x", path, 0.5),))
    with pytest.raises(LoraSelectionError, match = said):
        backend._stage_h3_image_outside_lock(
            fetch_base = h3i.H3_IMAGE_BASE_REPO,
            fam = FAM,
            target = types.SimpleNamespace(dtype = torch.bfloat16, device = "cpu"),
            hf_token = None,
            local_files_only = False,
            transformer_quant = None,
            text_encoder_quant_requested = None,
            te_bf16_auto = False,
            load_token = backend._load_token,
            cancel_event = None,
            loras = [("me/style", 0.5)],
        )


@pytest.mark.parametrize("make, kind", [*OTHER_KINDS, (_studio, None), (_kohya, None)])
def test_the_plan_says_so_from_the_header(tmp_path, monkeypatch, make, kind):
    _hub(monkeypatch, make(tmp_path / "x.safetensors"))
    got = h3i.other_adapter_kind_refusal([("me/style", 0.8)], FAM.name, "tok")
    assert got is None if kind is None else f"is a {kind} file" in got
    _hub(monkeypatch, None)
    assert h3i.other_adapter_kind_refusal([("me/style", 0.8)], FAM.name, "tok") is None
    assert h3i.other_adapter_kind_refusal([], FAM.name, "tok") is None


def test_a_lora_on_fp8_keeps_the_released_dit(tmp_path, monkeypatch):
    _hub(monkeypatch, _studio(tmp_path / "x.safetensors"))
    plan = DiffusionBackend.__new__(DiffusionBackend)._h3_image_plan_with_loras
    assert plan(FAM, "fp8", [("me/style", 0.8)], "tok") is None
    assert plan(FAM, "fp8", [], "tok") == "fp8"


@pytest.mark.parametrize("make, planned", [(_studio, "int8"), (_modulation, None)])
def test_the_progress_bar_starts_at_the_planned_size(tmp_path, monkeypatch, make, planned):
    _hub(monkeypatch, make(tmp_path / "x.safetensors"))
    backend = DiffusionBackend.__new__(DiffusionBackend)
    asked = []

    def files(_fam, _base, scheme, *_a):
        asked.append(scheme)
        raise RuntimeError("stop")

    monkeypatch.setattr(backend, "_h3_image_planned_dit_scheme", lambda *_a: "int8", raising = False)
    monkeypatch.setattr(backend, "_h3_image_progress_files", files, raising = False)
    kwargs = {"loras": [("me/style", 0.8)], "hf_token": "tok"}
    backend._claim_h3_image_progress(kwargs, h3i.H3_IMAGE_BASE_REPO, FAM, 1)
    assert asked == [planned]


@needs_torchao
@pytest.mark.parametrize("bad", ["rank", "dims", "rows", "unknown"])
def test_a_malformed_lora_changes_no_weight(bad):
    from core.inference.diffusion_lora_quant_merge import merge_deltas_

    model, dense = _hosted_dit()
    names = [n for n in dense if n.startswith("transformer_blocks.0.attn.to_")]
    before = {n: model.get_submodule(n).weight.qdata.clone() for n in names}
    a, b = torch.ones(4, HIDDEN), torch.ones(ATTN, 4)
    name, wrong = {
        "rank": (names[1], (a, torch.ones(ATTN, 3))),
        "dims": (names[1], (a, torch.ones(ATTN))),
        "rows": (names[1], (a, torch.ones(ATTN + 1, 4))),
        "unknown": ("transformer_blocks.99.attn.to_q", (a, b)),
    }[bad]
    with pytest.raises(ValueError, match = name):
        merge_deltas_(model, {names[0]: [(a, b, 1.0)], name: [(*wrong, 1.0)]}, "cpu")
    assert all(torch.equal(before[n], model.get_submodule(n).weight.qdata) for n in names)


@needs_torchao
def test_the_merge_leaves_the_tensors_it_was_given(tmp_path):
    """They may map the hosted file, which the next load reads again."""
    from core.inference.diffusion_lora_quant_merge import merge_deltas_

    model, dense = _hosted_dit()
    name = next(n for n in dense if n.endswith("0.attn.to_q"))
    weight = model.get_submodule(name).weight
    codes, scale = weight.qdata, weight.scale
    kept = codes.clone(), scale.clone()
    merge_deltas_(model, {name: [(torch.randn(4, HIDDEN), torch.randn(ATTN, 4), 1.0)]}, "cpu")
    assert torch.equal(codes, kept[0]) and torch.equal(scale, kept[1])
    assert not torch.equal(model.get_submodule(name).weight.qdata, kept[0])


@needs_torchao
def test_a_lora_renders_the_same_with_the_text_encoder_on_a_second_card(
    tmp_path, tmp_path_factory, monkeypatch
):
    """The LoRA is merged before placement, so the encoder's card does not matter to it."""
    import test_h3_image_encoder_card as cards

    rel, te = cards.release.__wrapped__(tmp_path_factory)
    path = _studio(tmp_path / "x.safetensors")

    def hosted(*_a, **_k):
        dit, _dense = _hosted_dit()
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
