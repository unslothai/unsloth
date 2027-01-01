# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""4-bit GGUFs of Qwen-Image, Qwen-Image 2512 and Qwen-Image-Edit 2511 multiply in INT8 on an NVIDIA card."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("peft")
gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "QwenImageTransformer2DModel"):
    pytest.skip("this diffusers has no Qwen-Image", allow_module_level = True)

import core.inference.diffusion as d
import core.inference.diffusion_gguf_int8 as gi8
import core.inference.diffusion_transformer_quant as tq
from core.inference import diffusion_gguf_compile as gc
from core.inference import diffusion_gguf_w8a8 as w8
from core.inference.diffusion_families import _FAMILIES, detect_family

from .test_diffusion_gguf_int8_real_load import (
    _drop_the_layer_patches_of_a_real_load,  # noqa: F401
    _stand_in_for_the_card,
    _stand_in_for_the_kernels,
)
from .test_diffusion_te_vision import HIDDEN, _qwen25_encoder, _tiny_qwen_tokenizer

Q4 = gguf.GGMLQuantizationType.Q4_0
CARD = types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16)
DIM = 512
# Image side of a block; text side and timestep layers stay 16-bit, as in the family's INT8 build.
IN_INT8 = {
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
}


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(gi8.GGUF_INT8_ENV, raising = False)
    monkeypatch.delenv(tq.INT8_CONVROT_ENV, raising = False)


def _transformer(**kwargs):
    torch.manual_seed(0)
    model = diffusers.QwenImageTransformer2DModel(
        num_layers = 2,
        num_attention_heads = 16,
        attention_head_dim = DIM // 16,
        joint_attention_dim = HIDDEN,
        axes_dims_rope = (8, 12, 12),
        **kwargs,
    )
    for name, param in model.named_parameters():
        if "norm" not in name:
            torch.nn.init.normal_(param, std = 0.02)
    return model.eval()


def _packs(name, value):
    return value.ndim == 2 and value.shape[1] % 256 == 0 and "transformer_blocks" in name


def _write_gguf(path, model):
    writer = gguf.GGUFWriter(str(path), "qwen_image")
    for name, value in model.state_dict().items():
        value = value.detach().float().numpy()
        if _packs(name, value):
            writer.add_tensor(name, gguf.quants.quantize(value, Q4), raw_dtype = Q4)
        else:
            writer.add_tensor(name, value.astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _packed(model):
    from diffusers.quantizers.gguf.utils import GGUFParameter, _replace_with_gguf_linear

    state = {name: value.to(torch.bfloat16) for name, value in model.state_dict().items()}
    files = {}
    for name, value in state.items():
        if _packs(name, value):
            data = gguf.quants.quantize(value.float().numpy(), Q4)
            files[name] = GGUFParameter(torch.from_numpy(np.array(data)), quant_type = Q4)
    _replace_with_gguf_linear(model, torch.bfloat16, files)
    for name, value in state.items():
        owner, _, leaf = name.rpartition(".")
        value = files.get(name, torch.nn.Parameter(value, requires_grad = False))
        model.get_submodule(owner)._parameters[leaf] = value
    return model


@pytest.mark.parametrize(
    "repo, family",
    [
        ("unsloth/Qwen-Image-GGUF", "qwen-image"),
        ("unsloth/Qwen-Image-2512-GGUF", "qwen-image"),
        ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit"),
    ],
)
def test_a_4_bit_gguf_takes_the_int8_route(monkeypatch, repo, family):
    fam = detect_family(repo)
    assert fam.name == family
    stem = repo.split("/")[1].removesuffix("-GGUF").lower()
    base = repo.removesuffix("-GGUF").replace("unsloth/", "Qwen/")
    takes = lambda quant, card = CARD: gi8.takes(fam, card, f"{stem}-{quant}.gguf", base)  # noqa: E731
    assert takes("Q4_K_M") and takes("Q2_K")
    assert not takes("Q5_K_M") and not takes("Q8_0")
    assert not takes("Q4_K_M", types.SimpleNamespace(**{**vars(CARD), "dtype": torch.float16}))
    assert not takes("Q4_K_M", types.SimpleNamespace(**{**vars(CARD), "backend": "rocm"}))
    for switch in (gi8.GGUF_INT8_ENV, tq.INT8_CONVROT_ENV):
        with monkeypatch.context() as m:
            m.setenv(switch, "0")
            assert not takes("Q4_K_M")


@pytest.mark.parametrize(
    "family, name, base, taken",
    [
        ("qwen-image", "qwen-image-Q4_K_M.gguf", "Qwen/Qwen-Image", True),
        ("qwen-image", "qwen-image-Q4_K_M.gguf", "Qwen/Qwen-Image-2512", True),
        ("qwen-image", "Qwen-Image-Flash-Q4_K_M.gguf", "nvidia/Qwen-Image-Flash", False),
        ("qwen-image", "Qwen-Image-Flash-Q4_K_M.gguf", "Qwen/Qwen-Image", False),
        ("qwen-image", "Qwen_Image_2512-Q4_K_M.gguf", "Qwen/Qwen-Image", True),
        ("qwen-image", "mine-Q4_K_M.gguf", "Qwen/Qwen-Image-2512", True),
        ("qwen-image", "mine-Q4_K_M.gguf", "Qwen/Qwen-Image", True),
        ("qwen-image", "qwen-image-2512-Q4_K_M.gguf", None, True),
        ("qwen-image-edit", "Qwen-Image-Edit-2509-Q4_K_M.gguf", "Qwen/Qwen-Image-Edit-2509", False),
        ("qwen-image-edit", "Qwen-Image-Edit-2509-Q4_K_M.gguf", "Qwen/Qwen-Image-Edit-2511", False),
        ("qwen-image-edit", "Qwen_Image_Edit-Q4_K_M.gguf", "Qwen/Qwen-Image-Edit", False),
        ("qwen-image-edit", "mine-Q4_K_M.gguf", "Qwen/Qwen-Image-Edit-2511", True),
        ("qwen-image-edit", "mine-Q4_K_M.gguf", None, False),
    ],
)
def test_only_a_compared_release_leaves_the_stored_path(family, name, base, taken):
    assert gi8.takes(detect_family("", override = family), CARD, name, base) is taken


@pytest.mark.parametrize(
    "folder, taken",
    [
        ("Qwen-Image-Edit-2509-GGUF", False),
        ("Qwen-Image-Edit-2511-GGUF", True),
        ("Qwen-Image-Edit-Rapid-AIO-GGUF", True),
        ("my-files", True),
    ],
)
def test_a_folder_names_the_release_of_a_neutral_file(folder, taken):
    fam = detect_family("", override = "qwen-image-edit")
    base = "Qwen/Qwen-Image-Edit-2511"
    assert gi8.takes(fam, CARD, "model-Q4_K_M.gguf", base, f"/models/{folder}") is taken


def test_the_route_rotates_every_family_it_takes():
    """Unrotated INT8 costs accuracy: a family is in the rotation table, or `mark` rotates all it takes (group 0)."""
    taken = {**gi8.COMPARED_RELEASE, "flux.1": "black-forest-labs/FLUX.1-dev"}
    for fam in _FAMILIES:
        if gi8.takes(fam, CARD, "m-Q4_K_M.gguf", taken.get(fam.name, fam.base_repo)):
            group = tq.convrot_spec_for_scheme(tq.TQ_INT8, fam.name)[0]
            assert group == (0 if fam.name in gi8.ROTATED_BY_THE_ROUTE else 256)


@pytest.mark.parametrize(
    "family, pictures, control",
    [
        ("qwen-image", 0, False),
        ("qwen-image", 0, True),
        ("qwen-image-edit", 1, False),
        ("qwen-image-edit", 3, False),
    ],
)
def test_the_image_side_is_int8_and_the_text_side_stays_16_bit(
    monkeypatch, family, pictures, control
):
    # Edit 2511 puts input pictures beside the output, with a second timestep row for their tokens.
    model = _packed(_transformer(zero_cond_t = pictures > 0))
    frames = [(1, 16, 16)] * (1 + pictures)
    g = torch.Generator().manual_seed(3)
    inputs = dict(
        hidden_states = torch.randn(1, 256 * len(frames), 64, generator = g).to(torch.bfloat16),
        encoder_hidden_states = torch.randn(1, 300, HIDDEN, generator = g).to(torch.bfloat16),
        timestep = torch.tensor([0.5]),
        img_shapes = [frames],
        return_dict = False,
    )
    if control:  # a ControlNet's 16-bit outputs, added between the blocks
        rows = [torch.randn(1, 256, DIM, generator = g).to(torch.bfloat16) for _ in range(2)]
        inputs["controlnet_block_samples"] = rows
    monkeypatch.setattr(gc, "_guard", lambda compiled, eager, logger: eager)
    monkeypatch.setattr(w8, "_card_ready", lambda *a: True)
    gc.uninstall_all()
    assert gc.install_compiled_dequant()
    try:
        with torch.no_grad():
            stored = model(**inputs)[0].float()
            assert w8.mark(model, family) == 2 * len(IN_INT8)
            for i, block in enumerate(model.transformer_blocks):
                assert {
                    n for n, m in block.named_modules() if getattr(m, w8._MARK, 0)
                } == IN_INT8, i
            before = w8.call_count()
            int8 = model(**inputs)[0].float()
        assert w8.call_count() - before == 2 * len(IN_INT8)
        assert 0 < (int8 - stored).norm() / stored.norm() < 0.03
    finally:
        gc.uninstall_all()


def _write_base(root, model, scratch):
    diffusers.QwenImagePipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = diffusers.AutoencoderKLQwenImage(
            base_dim = 16,
            z_dim = 16,
            dim_mult = [1, 1, 1, 1],
            num_res_blocks = 1,
            temperal_downsample = [False, True, True],
        ),
        text_encoder = _qwen25_encoder(),
        tokenizer = _tiny_qwen_tokenizer(scratch),
        transformer = model,
    ).save_pretrained(str(root), safe_serialization = True)


def test_a_tiny_qwen_image_gguf_renders_in_int8_and_takes_a_lora(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model, tmp_path / "tok")
    _write_gguf(picks / "qwen-image-2512-Q4_0.gguf", model)
    g = torch.Generator().manual_seed(1)
    save_file(
        {
            f"transformer.transformer_blocks.0.attn.to_{x}.lora_{ab}.weight": torch.randn(
                *((4, DIM) if ab == "A" else (DIM, 4)), generator = g
            )
            * 0.2
            for x in "qkv"
            for ab in "AB"
        },
        str(tmp_path / "style.safetensors"),
    )
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    backend = d.DiffusionBackend()
    load = dict(
        gguf_filename = "qwen-image-2512-Q4_0.gguf",
        base_repo = str(base),
        family_override = "qwen-image",
    )
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0, guidance = 4.0)

    def picture(**k):
        before = w8.call_count()
        out = np.asarray(backend.generate(**render, **k)["images"][0]).astype(int)
        return out, w8.call_count() - before

    try:
        backend.load_pipeline(str(picks), transformer_quant = "off", **load)
        stored, calls = picture()
        assert calls == 0
        stored_lora, _ = picture(loras = [("style", 1.0)])
        backend.load_pipeline(str(picks), **load)
        status = backend.status()
        assert status["transformer_quant"] is None
        assert "turned into INT8 as it is used" in status["resolved"]["transformer_quant"]["reason"]
        assert w8.SPEED_OPTIM in status["speed_optims"]
        plain, calls = picture()
        # two steps, with and without the prompt (guidance), two blocks
        assert calls == 2 * 2 * 2 * len(IN_INT8)
        assert 0 < np.abs(plain - stored).mean() < 8
        with_lora, lora_calls = picture(loras = [("style", 1.0)])
        assert lora_calls == calls and not np.array_equal(with_lora, plain)
        assert np.abs(with_lora - stored_lora).mean() < 8
        assert np.array_equal(picture()[0], plain)
        monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
        backend.load_pipeline(str(picks), **load)
        off, calls = picture()
        assert calls == 0 and np.array_equal(off, stored)
    finally:
        gc.uninstall_all()
