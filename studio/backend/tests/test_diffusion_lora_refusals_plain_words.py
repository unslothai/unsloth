# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
if not hasattr(diffusers, "Flux2KleinPipeline"):
    pytest.skip("this diffusers has no FLUX.2 klein", allow_module_level = True)

from safetensors.torch import save_file

from core.inference import diffusion  # noqa: F401 - patches the torchao dispatcher of peft
from core.inference import diffusion_lora_files as lora_files
from core.inference.diffusion_lora import LoraSelectionError

DIM = 32
QKV = "double_blocks.0.img_attn.qkv"
TO_Q = "transformer.transformer_blocks.0.attn.to_q"


@pytest.fixture
def pipe():
    torch.manual_seed(0)
    model = diffusers.Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = 16,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 48,
        axes_dims_rope = (4, 4, 4, 4),
        guidance_embeds = False,
    )
    return diffusers.Flux2KleinPipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = None,
        text_encoder = None,
        tokenizer = None,
        transformer = model.eval(),
    )


def _low_rank(
    stem,
    rows,
    a = "lora_A",
    b = "lora_B",
):
    return {f"{stem}.{a}.weight": torch.randn(4, DIM), f"{stem}.{b}.weight": torch.randn(rows, 4)}


def _loha(stem):
    pairs = {"a": (DIM, 4), "b": (4, DIM)}
    return {f"{stem}.hada_w{i}_{x}": torch.randn(*pairs[x]) for i in (1, 2) for x in "ab"}


def _lokr(stem):
    return {f"{stem}.lokr_w1": torch.randn(4, 4), f"{stem}.lokr_w2": torch.randn(24, 8)}


def _dotted(stem, rows):
    return {**_low_rank(stem, rows, "lora_down", "lora_up"), f"{stem}.alpha": torch.tensor(4.0)}


REFUSED = {
    "loha": (_loha("diffusion_model.double_blocks.0.img_attn.proj"), "is a LoHa file"),
    "loha kohya": (_loha("lora_unet_double_blocks_0_img_attn_proj"), "is a LoHa file"),
    "lokr kohya": (_lokr("lora_unet_double_blocks_0_img_attn_qkv"), "is a LoKr file"),
    "lokr diffusers": (
        {**_lokr(TO_Q), f"{TO_Q}.alpha": torch.tensor(1.0)},
        "is a LoKr file",
    ),
    "dotted lora_down of another model": (
        _dotted("diffusion_model.layers.0.attention.out", DIM),
        "lora_down after dotted layer names",
    ),
}


@pytest.mark.parametrize("kind", REFUSED)
def test_a_file_that_cannot_be_applied_says_so_in_plain_words(pipe, tmp_path, kind):
    state, words = REFUSED[kind]
    path = str(tmp_path / "file.safetensors")
    save_file(state, path)
    with pytest.raises(LoraSelectionError, match = f"^my_style .*{words}"):
        lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")
    assert not pipe.get_list_adapters()


@pytest.mark.parametrize(
    "state",
    [REFUSED["lokr kohya"][0], _dotted(f"diffusion_model.{QKV}", 3 * DIM)],
    ids = ["lokr kohya", "dotted lora_down"],
)
def test_a_bad_alpha_keeps_its_own_error(pipe, tmp_path, state):
    stem = next(iter(state)).split(".lo")[0]
    path = str(tmp_path / "file.safetensors")
    save_file({**state, f"{stem}.alpha": torch.tensor(-1.0)}, path)
    with pytest.raises(ValueError, match = "a LoRA alpha must be a positive number"):
        lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")


@pytest.mark.parametrize(
    "error, words",
    [
        (
            NotImplementedError("Int8Tensor dispatch: attempting to run unimplemented operator"),
            "quantized model",
        ),
        (NotImplementedError("Cannot copy out of meta tensor; no data!"), "meta tensor"),
        (AttributeError("'NoneType' object has no attribute 'dtype'"), "NoneType"),
        (RuntimeError("Cancelled"), "^Cancelled$"),
    ],
)
def test_only_a_fault_of_the_file_is_reworded(monkeypatch, pipe, tmp_path, error, words):
    path = str(tmp_path / "file.safetensors")
    save_file(_lokr(f"diffusion_model.{QKV}"), path)

    def fail(*_a, **_k):
        raise error

    monkeypatch.setattr(pipe, "load_lora_weights", fail)
    expected = LoraSelectionError if words == "quantized model" else type(error)
    with pytest.raises(expected, match = words):
        lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")


def test_a_dotted_lora_down_file_of_this_model_loads(pipe, tmp_path):
    path = str(tmp_path / "file.safetensors")
    save_file(_dotted(f"diffusion_model.{QKV}", 3 * DIM), path)
    lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")
    assert pipe.get_list_adapters() == {"transformer": ["my_style"]}


@pytest.mark.parametrize("magnitude", [False, True])
def test_what_works_still_works(pipe, tmp_path, magnitude):
    state = _low_rank(TO_Q, DIM)
    if magnitude:
        state[f"{TO_Q}.lora_magnitude_vector"] = torch.ones(DIM)
    path = str(tmp_path / "file.safetensors")
    save_file(state, path)
    lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")
    assert pipe.get_list_adapters() == {"transformer": ["my_style"]}


def test_a_lack_of_memory_keeps_its_own_error(monkeypatch, pipe, tmp_path):
    path = str(tmp_path / "file.safetensors")
    save_file(_loha("diffusion_model.double_blocks.0.img_attn.proj"), path)

    def full(*_a, **_k):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(pipe, "load_lora_weights", full)
    with pytest.raises(torch.OutOfMemoryError):
        lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")


def test_a_dora_scale_file_still_runs_and_the_log_says_how(monkeypatch, pipe, tmp_path):
    said = []
    monkeypatch.setattr(lora_files.logger, "warning", lambda text, *args: said.append(text % args))
    path = str(tmp_path / "file.safetensors")
    save_file({**_low_rank(TO_Q, DIM), f"{TO_Q}.dora_scale": torch.ones(DIM, 1)}, path)
    lora_files.load_adapter(pipe, path, "my_style", "flux.2-klein")
    assert pipe.get_list_adapters() == {"transformer": ["my_style"]}
    assert len(said) == 1 and "my_style is a DoRA file" in said[0] and "plain LoRA" in said[0]
