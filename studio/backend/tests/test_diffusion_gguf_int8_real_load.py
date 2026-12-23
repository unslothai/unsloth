# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tiny real Z-Image GGUF through the real load and render on the CPU: as INT8, then as stored once a LoRA comes; and
with its packed weights turned into INT8 at every multiply, where a LoRA needs no reload."""

import contextlib
import dataclasses
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("peft")
gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
if not hasattr(diffusers, "ZImagePipeline"):
    pytest.skip("this diffusers has no Z-Image", allow_module_level = True)

import core.inference.diffusion as d
from core.inference import diffusion_autoopt as autoopt
from core.inference import diffusion_gguf_compile as gc
from core.inference import diffusion_gguf_rotq_triton as rotq
from core.inference import diffusion_gguf_w8a8 as w8
import core.inference.diffusion_gguf_int8 as gi8
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_convrot import is_rotated_linear

DIM = 512
_RENAME = (
    ("all_final_layer.2-1.", "final_layer."),
    ("all_x_embedder.2-1.", "x_embedder."),
    (".attention.to_out.0.", ".attention.out."),
    (".attention.norm_k.", ".attention.k_norm."),
    (".attention.norm_q.", ".attention.q_norm."),
)


def _transformer():
    torch.manual_seed(0)
    model = diffusers.ZImageTransformer2DModel(
        dim = DIM,
        n_layers = 1,
        n_refiner_layers = 1,
        n_heads = 4,
        n_kv_heads = 4,
        cap_feat_dim = 32,
        axes_dims = [32, 48, 48],
        axes_lens = [256, 32, 32],
    )
    for param in model.parameters():
        torch.nn.init.normal_(param, std = 0.02)
    return model.eval()


def _write_gguf(path, model):
    q4 = gguf.GGMLQuantizationType.Q4_0
    writer = gguf.GGUFWriter(str(path), "lumina2")
    state = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    for name in [k for k in state if k.endswith(".attention.to_q.weight")]:
        stem = name.removesuffix("to_q.weight")
        parts = [state.pop(f"{stem}to_{x}.weight") for x in "qkv"]
        state[f"{stem}qkv.weight"] = np.concatenate(parts)
    for name, value in state.items():
        for ours, theirs in _RENAME:
            name = name.replace(ours, theirs)
        if value.ndim == 2 and value.shape[1] % 32 == 0 and min(value.shape) >= 256:
            writer.add_tensor(name, gguf.quants.quantize(value, q4), raw_dtype = q4)
        else:
            writer.add_tensor(name, value.astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_base(root, model):
    tok = root / "tokenizer"
    tok.mkdir(parents = True)
    words = ["<|endoftext|>", *(chr(c) for c in range(33, 127)), "\u0120"]
    (tok / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(words)}))
    (tok / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(str(tok))
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    tokenizer.save_pretrained(str(tok))
    text = transformers.Qwen3Config(
        vocab_size = 256,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    transformers.Qwen3Model(text).save_pretrained(str(root / "text_encoder"))
    blocks = 4
    diffusers.AutoencoderKL(
        block_out_channels = (16,) * blocks,
        down_block_types = ("DownEncoderBlock2D",) * blocks,
        up_block_types = ("UpDecoderBlock2D",) * blocks,
        latent_channels = 16,
        norm_num_groups = 8,
        sample_size = 32,
        shift_factor = 0.1159,
        scaling_factor = 0.3611,
    ).save_pretrained(str(root / "vae"))
    diffusers.FlowMatchEulerDiscreteScheduler(shift = 3.0).save_pretrained(str(root / "scheduler"))
    model.save_config(str(root / "transformer"))
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ZImagePipeline",
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "Qwen3Model"],
                "tokenizer": ["transformers", "Qwen2Tokenizer"],
                "transformer": ["diffusers", "ZImageTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKL"],
            }
        )
    )


def _write_lora(path):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    save_file(
        {
            f"transformer.layers.0.attention.to_{x}.lora_{ab}.weight": torch.randn(
                *((4, DIM) if ab == "A" else (DIM, 4)), generator = g
            )
            * 0.2
            for x in "qkv"
            for ab in "AB"
        },
        str(path),
    )


def _packed(backend):
    from diffusers.quantizers.gguf.utils import GGUFLinear
    modules = list(backend._state.pipe.transformer.modules())
    return (
        sum(isinstance(m, GGUFLinear) for m in modules),
        sum(is_rotated_linear(m) for m in modules),
    )


def _stand_in_for_the_card(monkeypatch, tmp_path):
    # The CPU stands in for the card: only the "is this an NVIDIA bf16 card" answers are replaced.
    real_takes = gi8.takes
    monkeypatch.delenv(gi8.GGUF_INT8_ENV, raising = False)
    monkeypatch.setattr(d, "_uncached_prequant_repo", lambda *a, **k: "hosted/int8")
    monkeypatch.setattr(d, "_planned_quant_scheme", lambda *a, **k: "int8")
    monkeypatch.setattr(d, "auto_bf16_when_resident_cap_reason", lambda *a, **k: None)
    monkeypatch.setattr(tq, "native_quant_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "fp16_card_native_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "select_transformer_quant_scheme", lambda *a, **k: "int8")

    class _Card:
        device = backend = "cuda"
        dtype = torch.bfloat16

    monkeypatch.setattr(gi8, "_CHECKED", {0})  # not the first load of an install
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(gi8, "takes", lambda fam, s, target, name: real_takes(fam, s, _Card, name))
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_resolve_lora_set",
        lambda self, specs, **k: tuple(
            ("style", str(tmp_path / "style.safetensors"), w) for _i, w in specs
        ),
    )


def test_a_tiny_gguf_renders_as_int8_and_takes_a_lora_from_the_same_file(tmp_path, monkeypatch):
    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "tiny-Q4_0.gguf", model)
    _write_lora(tmp_path / "style.safetensors")

    _stand_in_for_the_card(monkeypatch, tmp_path)
    backend = d.DiffusionBackend()
    load = dict(gguf_filename = "tiny-Q4_0.gguf", base_repo = str(base), family_override = "z-image")
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
    picture = lambda **k: np.asarray(backend.generate(**render, **k)["images"][0])  # noqa: E731

    backend.load_pipeline(str(picks), transformer_quant = "off", **load)
    packed, rotated = _packed(backend)
    assert packed and not rotated and backend.status()["gguf_int8"] is False
    stored = picture()
    stored_lora = picture(loras = [("style", 1.0)])
    assert not np.array_equal(stored, stored_lora)

    backend.load_pipeline(str(picks), **load)
    status = backend.status()
    assert status["transformer_quant"] == "int8" and status["gguf_int8"] is True
    assert "GGUF file (Q4_0) runs as INT8" in status["resolved"]["transformer_quant"]["reason"]
    packed, rotated = _packed(backend)
    assert rotated and not packed
    as_int8 = picture()
    assert np.abs(as_int8.astype(int) - stored.astype(int)).mean() < 8

    with_lora = picture(loras = [("style", 1.0)])
    status = backend.status()
    assert status["transformer_quant"] is None and status["gguf_int8"] is False
    assert status["resolved"]["transformer_quant"]["reason"] == gi8.STORED_FOR_LORA_REASON
    assert np.array_equal(with_lora, stored_lora)
    assert np.array_equal(picture(), stored)


def _stand_in_for_the_kernels(monkeypatch):
    # The maths is the kernels' reference; only the card questions are answered for the CPU.
    monkeypatch.setattr(gc, "_guard", lambda compiled, eager, logger: eager)
    gc.uninstall_all()
    speed = lambda *a, **k: {"compiled_dequant": k["is_gguf"] and gc.install_compiled_dequant()}  # noqa: E731
    monkeypatch.setattr(autoopt, "run_speed_layer", speed)
    monkeypatch.setattr(w8, "_refusal", lambda *a: None)
    monkeypatch.setattr(w8, "_card_ready", lambda *a: True)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda *a: None)
    monkeypatch.setattr(rotq, "start_builds", lambda *a, **k: None)
    monkeypatch.setattr(rotq, "prepare", lambda *a, **k: ())
    real_target = d.resolve_diffusion_device_target
    monkeypatch.setattr(
        d,
        "resolve_diffusion_device_target",
        lambda *a, **k: dataclasses.replace(real_target(*a, **k), dtype = torch.bfloat16),
    )


def test_a_tiny_gguf_multiplies_in_int8_and_takes_a_lora_without_a_reload(tmp_path, monkeypatch):
    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "tiny-Q4_0.gguf", model)
    _write_lora(tmp_path / "style.safetensors")

    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    backend = d.DiffusionBackend()
    load = dict(gguf_filename = "tiny-Q4_0.gguf", base_repo = str(base), family_override = "z-image")
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)

    def picture(**k):
        before = w8.call_count()
        out = np.asarray(backend.generate(**render, **k)["images"][0])
        return out, w8.call_count() - before

    try:
        backend.load_pipeline(str(picks), transformer_quant = "off", **load)
        stored, calls = picture()
        assert calls == 0
        stored_lora, _ = picture(loras = [("style", 1.0)])
        # a card where the larger INT8 weights do not stay beside the text encoder
        with monkeypatch.context() as small:
            small.setattr(d.DiffusionBackend, "_gguf_int8_plan", staticmethod(lambda *a, **k: None))
            backend.load_pipeline(str(picks), **load)
        status = backend.status()
        assert status["transformer_quant"] is None and status["gguf_int8"] is False
        assert "turned into INT8 as it is used" in status["resolved"]["transformer_quant"]["reason"]
        assert w8.SPEED_OPTIM in status["speed_optims"]
        pipe = backend._state.pipe
        plain, calls = picture()
        assert calls > 0
        assert 0 < np.abs(plain.astype(int) - stored.astype(int)).mean() < 8
        with_lora, lora_calls = picture(loras = [("style", 1.0)])
        assert backend._state.pipe is pipe and lora_calls == calls
        assert not np.array_equal(with_lora, plain)
        assert np.abs(with_lora.astype(int) - stored_lora.astype(int)).mean() < 8
        assert np.array_equal(picture()[0], plain)

        # a card where they do: converted once, nothing per multiply, until a LoRA brings the stored file back
        backend.load_pipeline(str(picks), **load)
        assert _packed(backend)[0] == 0 and picture()[1] == 0
        assert w8.SPEED_OPTIM not in backend.status()["speed_optims"]
        reloaded, lora_calls = picture(loras = [("style", 1.0)])
        assert _packed(backend)[1] == 0 and lora_calls == calls
        assert np.array_equal(reloaded, with_lora)

        # picked before the load: the stored file from the start, no bake on the full model
        backend.load_pipeline(str(picks), loras = [("style", 1.0)], **load)
        assert _packed(backend)[1] == 0 and backend.status()["transformer_quant"] is None
        assert np.array_equal(picture(loras = [("style", 1.0)])[0], with_lora)

        monkeypatch.setenv(gi8.GGUF_INT8_ENV, "step")
        backend.load_pipeline(str(picks), **load)
        assert np.array_equal(picture()[0], plain)
        monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
        backend.load_pipeline(str(picks), **load)
        off, calls = picture()
        assert calls == 0 and np.array_equal(off, stored)
    finally:
        gc.uninstall_all()


def test_a_lora_picked_before_the_load_stages_no_full_transformer(monkeypatch):
    class _Card:
        device = backend = "cuda"
        dtype = torch.bfloat16

    from core.inference.diffusion_families import detect_family

    fam = detect_family("unsloth/Z-Image-Turbo-GGUF")
    monkeypatch.setattr(d.DiffusionBackend, "_target_for_ordinal", lambda *a, **k: _Card)
    asked = []
    monkeypatch.setattr(d, "resolve_dense_quant_candidate", lambda **k: asked.append(k))
    decide = lambda name, auto: d.DiffusionBackend()._dense_quant_prefetch_decision(  # noqa: E731
        fam,
        dict(gguf_filename = name, loras = [("style", 1.0)], base_repo = "Tongyi-MAI/Z-Image-Turbo"),
        auto = auto,
        mode = "auto" if auto else "int8",
    )
    assert decide("z-image-turbo-Q4_K_M.gguf", True) is False and not asked
    decide("z-image-turbo-Q4_K_M.gguf", False)
    decide("z-image-turbo-Q8_0.gguf", True)
    assert len(asked) == 2


def _wait_for_the_check():
    import threading
    for thread in threading.enumerate():
        if thread.name == "unsloth-gguf-int8-check":
            thread.join(30)
            assert not thread.is_alive()


@pytest.mark.parametrize("lora", [False, True])
def test_the_first_load_of_an_install_starts_as_stored_and_checks_after_a_picture(
    tmp_path, monkeypatch, lora
):
    from core.inference import diffusion_cuda_graph

    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "tiny-Q4_0.gguf", model)
    _write_lora(tmp_path / "style.safetensors")
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    checks, resets = [], []
    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.5)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda index: checks.append(index))
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    monkeypatch.setattr(diffusion_cuda_graph, "reset_all", lambda graphs: resets.append(graphs))
    backend = d.DiffusionBackend()
    load = dict(gguf_filename = "tiny-Q4_0.gguf", base_repo = str(base), family_override = "z-image")
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
    if lora:
        render["loras"] = [("style", 1.0)]

    def picture():
        before = w8.call_count()
        return np.asarray(backend.generate(**render)["images"][0]), w8.call_count() - before

    try:
        backend.load_pipeline(str(picks), transformer_quant = "off", **load)
        stored = picture()[0]
        backend.load_pipeline(str(picks), **load)
        assert _packed(backend)[1] == 0 and w8.SPEED_OPTIM not in backend.status()["speed_optims"]
        reason = lambda: backend.status()["resolved"]["transformer_quant"]["reason"]  # noqa: E731
        assert reason() == gi8.FIRST_START_REASON
        first, calls = picture()
        assert calls == 0 and np.array_equal(first, stored) and not checks
        resets.clear()
        _wait_for_the_check()
        assert checks == [0] and len(resets) == 1
        assert w8.SPEED_OPTIM in backend.status()["speed_optims"]
        assert "turned into INT8 as it is used" in reason()
        second, calls = picture()
        assert calls > 0 and 0 < np.abs(second.astype(int) - stored.astype(int)).mean() < 8
        if not lora:
            backend.load_pipeline(str(picks), **load)
            assert _packed(backend)[0] == 0 and checks == [0]
    finally:
        gc.uninstall_all()


def test_the_check_waits_for_a_picture_and_for_idle_time(monkeypatch):
    import threading

    from core.inference import diffusion_cuda_graph, diffusion_vae_fold_race

    ran, busy, renders = [], [False], [0]
    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.3)
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda index: ran.append(lock.locked()))
    monkeypatch.setattr(diffusion_vae_fold_race, "studio_busy", lambda: busy[0])
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    lock, pipe = threading.Lock(), torch.nn.Identity()
    start = lambda: gi8.check_on_idle(  # noqa: E731
        pipe, None, lock, renders = lambda: renders[0], engaged = lambda: None
    )
    waiting = start()
    waiting.join(1)
    assert waiting.is_alive() and not ran  # no picture yet
    busy[0], renders[0] = True, 1
    waiting.join(1)
    assert waiting.is_alive() and not ran  # another one is queued
    busy[0] = False
    waiting.join(10)
    assert ran == [True] and not lock.locked() and gi8.checked(None)

    busy[0], renders[0] = True, gi8.RENDERS_WITHOUT_IDLE  # one after the other, no idle time
    start().join(10)
    assert ran == [True, True]
    renders[0] = 0
    waiting = start()
    del pipe
    waiting.join(10)
    assert not waiting.is_alive() and len(ran) == 2
