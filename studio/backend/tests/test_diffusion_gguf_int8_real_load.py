# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tiny real Z-Image GGUF loaded and rendered on the CPU, its packed weights multiplied as INT8."""

import contextlib
import dataclasses
import gc as gc_module
import json
import shutil
import sys
import threading
import types
import time
import weakref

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
from core.inference import diffusion_eager_patches
from core.inference import diffusion_gguf_compile as gc
from core.inference import diffusion_gguf_rotq_triton as rotq
from core.inference import diffusion_gguf_w8a8 as w8
import core.inference.diffusion_gguf_int8 as gi8
import core.inference.diffusion_transformer_quant as tq
import core.inference.video  # noqa: F401 - copies names from tq, so before a test patches them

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
    monkeypatch.setattr(gi8, "takes", lambda fam, target, *a: real_takes(fam, _Card, *a))
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_resolve_lora_set",
        lambda self, specs, **k: tuple(
            ("style", str(tmp_path / "style.safetensors"), w) for _i, w in specs
        ),
    )


def _stand_in_for_the_kernels(monkeypatch):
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
        backend.load_pipeline(str(picks), **load)
        status = backend.status()
        assert status["transformer_quant"] is None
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

        # picked before the load: the stored file, no bake on the full model
        backend.load_pipeline(str(picks), loras = [("style", 1.0)], **load)
        assert backend.status()["transformer_quant"] is None
        # an API request without ``loras`` renders with the load's
        assert backend.status()["load_lora_specs"] == [{"id": "style", "weight": 1.0}]
        assert np.array_equal(picture(loras = [("style", 1.0)])[0], with_lora)

        monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
        backend.load_pipeline(str(picks), **load)
        off, calls = picture()
        assert calls == 0 and np.array_equal(off, stored)
    finally:
        gc.uninstall_all()


def test_a_lora_picked_before_the_load_works_without_an_int8_build(tmp_path, monkeypatch):
    """No stand-in for the card: this CPU builds no INT8 model, like a Radeon card, a T4 / RTX 20 and a Mac."""
    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "tiny-Q4_0.gguf", model)
    _write_lora(tmp_path / "style.safetensors")
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_resolve_lora_set",
        lambda self, specs, **k: tuple(
            ("style", str(tmp_path / "style.safetensors"), w) for _i, w in specs
        ),
    )
    backend = d.DiffusionBackend()
    load = dict(gguf_filename = "tiny-Q4_0.gguf", base_repo = str(base), family_override = "z-image")
    picture = lambda **k: np.asarray(  # noqa: E731
        backend.generate(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0, **k)["images"][0]
    )
    style = [("style", 1.0)]
    backend.load_pipeline(str(picks), **load)
    plain, switched_on_later = picture(), picture(loras = style)
    assert not np.array_equal(plain, switched_on_later)
    backend.load_pipeline(str(picks), loras = style, **load)
    status = backend.status()
    assert status["loaded"] is True and status["supports_lora"] is True
    assert status["load_lora_specs"] == [{"id": "style", "weight": 1.0}]
    assert np.array_equal(picture(loras = style), switched_on_later)
    assert np.array_equal(picture(), plain)
    # a LoRA of another model is named, and the model stays loaded
    from core.inference.diffusion_lora import LoraSelectionError
    from safetensors.torch import save_file

    other = {"A": torch.zeros(2, 8), "B": torch.zeros(8, 2)}
    save_file(
        {f"transformer.other.0.to_other.lora_{ab}.weight": t for ab, t in other.items()},
        str(tmp_path / "style.safetensors"),
    )
    backend.load_pipeline(str(picks), loras = style, **load)
    with pytest.raises(
        LoraSelectionError, match = "The LoRA style was made for another model than z-image"
    ):
        picture(loras = style)
    assert backend.status()["loaded"] is True and np.array_equal(picture(), plain)


def test_base_z_image_on_a_new_install_downloads_no_16_bit_weights_and_runs_in_int8(
    tmp_path, monkeypatch
):
    hub, cache, repo = tmp_path / "hub", tmp_path / "cache", "unsloth/Z-Image-GGUF"
    entry = cache / "models--unsloth--Z-Image-GGUF"
    staged = entry / "snapshots" / ("a" * 40)
    (entry / "refs").mkdir(parents = True)
    (entry / "refs" / "main").write_text("a" * 40)
    monkeypatch.setattr(d, "hub_cache_dir", lambda: str(cache))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    name = "z-image-Q4_0.gguf"
    model = _transformer()
    _write_base(hub, model)
    _write_gguf(hub / name, model)
    model.save_pretrained(str(hub / "transformer"))
    weights = "transformer/diffusion_pytorch_model.safetensors"
    files = {f.relative_to(hub).as_posix(): f for f in hub.rglob("*") if f.is_file()}
    assert weights in files

    class _Hub:
        def model_info(self, repo_id, **k):
            siblings = [
                types.SimpleNamespace(rfilename = n, size = f.stat().st_size) for n, f in files.items()
            ]
            return types.SimpleNamespace(siblings = siblings, sha = "abc", gated = False)

    monkeypatch.setattr("huggingface_hub.HfApi", _Hub)
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    # Auto wants INT8 here, and nobody hosts an INT8 file of base Z-Image
    monkeypatch.setattr(d, "_uncached_prequant_repo", lambda *a, **k: None)
    monkeypatch.setattr(d, "dense_transformer_supported", lambda target: True)
    monkeypatch.setattr(d, "usable_prequant_source", lambda *a, **k: None)
    monkeypatch.setattr(d, "resolve_prequant_source", lambda *a, **k: None)
    monkeypatch.setattr(d, "_resolve_base_repo", lambda *a, **k: "Tongyi-MAI/Z-Image")
    monkeypatch.setattr(d, "prefer_ungated_mirror", lambda *a, **k: repo)
    monkeypatch.setattr(d, "cache_holds_files", lambda *a: False)
    monkeypatch.setattr(d, "_assert_base_repo_accessible", lambda *a, **k: None)
    monkeypatch.setattr(d, "assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(
        d.DiffusionBackend, "_te_prequant_plan_files", staticmethod(lambda *a, **k: {})
    )
    monkeypatch.setattr(
        d.DiffusionBackend, "_resolve_gguf_path", lambda self, *a, **k: str(staged / name)
    )
    downloads, asked = [], []

    def prefetch(self, repo_id, gguf_filename, base, base_files, *a, **k):
        downloads.extend([gguf_filename, *base_files])
        for n in downloads:
            (staged / n).parent.mkdir(parents = True, exist_ok = True)
            shutil.copy(files[n], staged / n)
        return str(staged)

    def full_model(cls, *a, **k):
        asked.append(a)
        raise RuntimeError("the 16-bit weights were asked for")

    monkeypatch.setattr(d.DiffusionBackend, "_prefetch_files", prefetch)
    monkeypatch.setattr(
        diffusers.ZImageTransformer2DModel, "from_pretrained", classmethod(full_model)
    )
    backend = d.DiffusionBackend()
    backend._loading = d._LoadingState(repo_id = repo, base_repo = None)
    backend._load_token = 7
    try:
        backend._run_load(_load_token = 7, repo_id = repo, gguf_filename = name, model_kind = "gguf")
        assert backend.load_progress()["phase"] != "error", backend.load_progress()
        assert sorted(downloads) == sorted(set(files) - {weights})
        assert asked == []
        assert "turned into INT8" in backend.status()["resolved"]["transformer_quant"]["reason"]
        before = w8.call_count()
        backend.generate(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
        assert w8.call_count() > before
    finally:
        gc.uninstall_all()


@pytest.mark.parametrize(
    "repo, base, stem, stored",
    [
        ("unsloth/Z-Image-Turbo-GGUF", "Tongyi-MAI/Z-Image-Turbo", "z-image-turbo", True),
        (
            "unsloth/FLUX.2-klein-4B-GGUF",
            "black-forest-labs/FLUX.2-klein-4B",
            "flux-2-klein-4b",
            True,
        ),
        (
            "unsloth/FLUX.2-klein-9B-GGUF",
            "black-forest-labs/FLUX.2-klein-9B",
            "flux-2-klein-9b",
            True,
        ),
        (
            "unsloth/FLUX.2-klein-base-9B-GGUF",
            "black-forest-labs/FLUX.2-klein-base-9B",
            "flux-2-klein-base-9b",
            True,
        ),
        # the plan names the stock 9B as base of a KV repo, and the file need not say KV
        ("x/FLUX.2-klein-9B-KV-GGUF", "black-forest-labs/FLUX.2-klein-9B", "m", False),
        (
            "unsloth/flux-3-image-klein-base-GGUF",
            "black-forest-labs/flux-3-image-klein-base",
            "flux-3-image-klein-base",
            True,
        ),
        ("unsloth/Z-Image-GGUF", "Tongyi-MAI/Z-Image", "z-image", True),
        ("unsloth/Qwen-Image-2.1-GGUF", "Qwen/Qwen-Image-2.1", "qwen-image-2.1", True),
        (
            "unsloth/Qwen-Image-2.1-Turbo-GGUF",
            "Qwen/Qwen-Image-2.1-Turbo",
            "qwen-image-2.1-turbo",
            True,
        ),
    ],
)
def test_a_lora_picked_before_the_load_stages_no_full_transformer(
    monkeypatch, repo, base, stem, stored
):
    class _Card:
        device = backend = "cuda"
        dtype = torch.bfloat16

    from core.inference.diffusion_families import detect_family

    fam = detect_family(repo)
    monkeypatch.setattr(d.DiffusionBackend, "_target_for_ordinal", lambda *a, **k: _Card)
    asked, on_disk = [], [False]
    monkeypatch.setattr(d, "resolve_dense_quant_candidate", lambda **k: asked.append(k))
    monkeypatch.setattr(d, "_dense_transformer_cached", lambda *a, **k: on_disk[0])
    decide = lambda name, auto: d.DiffusionBackend()._dense_quant_prefetch_decision(  # noqa: E731
        fam,
        dict(repo_id = repo, gguf_filename = name, loras = [("style", 1.0)], base_repo = base),
        auto = auto,
        mode = "auto" if auto else "int8",
    )
    assert decide(f"{stem}-Q4_K_M.gguf", True) is False
    assert decide(f"{stem}-Q8_0.gguf", True) is False
    assert asked == []
    decide(f"{stem}-Q4_K_M.gguf", False)  # a named precision
    assert len(asked) == 1
    on_disk[0] = True
    decide(f"{stem}-Q4_K_M.gguf", True)
    decide(f"{stem}-Q8_0.gguf", True)
    assert len(asked) == (2 if stored else 3)


_OLDER: set = set()  # threads of earlier tests, whose fake models still wait for a picture


@pytest.fixture(autouse = True)
def _drop_the_layer_patches_of_a_real_load():
    yield
    diffusion_eager_patches.uninstall_patches()


@pytest.fixture(autouse = True)
def _note_older_threads():
    _OLDER.clear()
    _OLDER.update(threading.enumerate())


def _wait_for_the_check():
    for thread in set(threading.enumerate()) - _OLDER:
        if thread.name == "unsloth-gguf-int8-check":
            thread.join(30)
            assert not thread.is_alive()


@pytest.mark.parametrize("lora", [False, True])
def test_the_first_load_of_an_install_starts_as_stored_and_checks_after_a_picture(
    tmp_path, monkeypatch, lora
):
    from core.inference import diffusion_cuda_graph
    from core.inference.diffusion_triton_build import stop_point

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

    def refusal(index):
        stop_point()  # asks the real "is Studio busy"
        checks.append(index)

    monkeypatch.setattr(w8, "_multiply_refusal", refusal)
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
        assert w8.SPEED_OPTIM not in backend.status()["speed_optims"]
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
            assert w8.SPEED_OPTIM in backend.status()["speed_optims"]
    finally:
        gc.uninstall_all()


def test_the_check_waits_for_idle_time_gives_way_and_goes_on(monkeypatch):
    from core.inference import diffusion_cuda_graph, diffusion_vae_fold_race
    from core.inference import diffusion_native_w8a8_cuda as native
    from core.inference.diffusion_triton_build import stop_point

    built, passed, busy, renders, engaged, warmed = [], [], [False], [0], [], []
    slow = threading.Event()

    def kernels(index):
        for kernel in "abc":
            if kernel in passed:
                continue
            stop_point()
            assert lock.locked()
            passed.append(kernel)
            if kernel == "a":
                slow.set()
                while not busy[0]:
                    time.sleep(0.01)

    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.3)
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(w8, "_multiply_refusal", kernels)
    monkeypatch.setattr(native, "_prebuild", lambda i, *a: built.append(lock.locked()))
    monkeypatch.setattr(native, "eager_route_ready", lambda i: True)
    monkeypatch.setattr(native, "first_checks", lambda *a: warmed.append(lock.locked()) or True)
    monkeypatch.setattr(rotq, "start_builds", lambda *a: None)
    monkeypatch.setattr(rotq, "prepare", lambda *a: ())
    monkeypatch.setattr(diffusion_vae_fold_race, "studio_busy", lambda: busy[0])
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    lock, held = threading.Lock(), [torch.nn.Identity()]
    held[0].__dict__[gi8._HELD_ATTR] = [(torch.nn.Linear(4, 4), 1)]
    start = lambda: gi8.check_on_idle(  # noqa: E731
        held[0], None, lock, renders = lambda: renders[0], engaged = lambda: engaged.append(1)
    )
    waiting = start()
    waiting.join(1)
    assert waiting.is_alive() and not built  # no picture yet
    renders[0] = 1
    assert slow.wait(10) and lock.locked()
    busy[0] = True
    assert lock.acquire(timeout = 2)
    assert passed == ["a"] and not gi8.checked(None)
    lock.release()
    waiting.join(1)
    assert waiting.is_alive() and passed == ["a"]
    busy[0] = False
    waiting.join(10)
    assert passed == ["a", "b", "c"] and not lock.locked() and gi8.checked(None)
    assert built == [False, False] and warmed == [False, False]

    renders[0] = 0
    waiting = start()
    held.clear()
    waiting.join(10)
    assert not waiting.is_alive() and len(built) == 2


def _stand_in_for_the_checks(monkeypatch):
    from core.inference import diffusion_cuda_graph
    from core.inference import diffusion_native_w8a8_cuda as native

    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.3)
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda index: None)
    monkeypatch.setattr(native, "_prebuild", lambda *a: None)
    monkeypatch.setattr(native, "eager_route_ready", lambda i: True)
    monkeypatch.setattr(native, "first_checks", lambda *a: True)
    monkeypatch.setattr(rotq, "start_builds", lambda *a: None)
    monkeypatch.setattr(rotq, "prepare", lambda *a: ())
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )


def _waiting_pipe():
    pipe, linear = torch.nn.Identity(), torch.nn.Linear(4, 4)
    pipe.__dict__[gi8._HELD_ATTR] = [(linear, 1)]
    return pipe, linear


def test_a_model_unloaded_while_the_kernels_compile_frees_its_weights_at_once(monkeypatch):
    from core.inference import diffusion_native_w8a8_cuda as native

    _stand_in_for_the_checks(monkeypatch)
    compiling, go_on = threading.Event(), threading.Event()
    monkeypatch.setattr(native, "_prebuild", lambda *a: compiling.set() or go_on.wait(10))
    pipe, linear = _waiting_pipe()
    weights = weakref.ref(linear)
    thread = gi8.check_on_idle(
        pipe, None, threading.Lock(), renders = lambda: 1, engaged = lambda: None
    )
    try:
        assert compiling.wait(10)
        del pipe, linear
        gc_module.collect()
        assert weights() is None
    finally:
        go_on.set()
    thread.join(10)
    assert not thread.is_alive()


@pytest.mark.parametrize("work", ["chat", "training"])
def test_a_chat_or_training_that_outlives_its_request_holds_the_check_back(monkeypatch, work):
    from core.rag import conversation_archive as archive

    _stand_in_for_the_checks(monkeypatch)
    running = [True]
    if work == "chat":
        monkeypatch.setattr(archive, "inference_holders", lambda: int(running[0]))
    else:
        service = types.SimpleNamespace(is_training_active = lambda: running[0])
        module = types.SimpleNamespace(_training_backend = service)
        monkeypatch.setitem(sys.modules, "core.training.training", module)
    pipe, linear = _waiting_pipe()
    thread = gi8.check_on_idle(
        pipe, None, threading.Lock(), renders = lambda: 1, engaged = lambda: None
    )
    thread.join(1.5)
    assert thread.is_alive() and not getattr(linear, w8._MARK, 0)
    running[0] = False
    thread.join(10)
    assert not thread.is_alive() and getattr(linear, w8._MARK) == 1


def test_a_speed_layer_that_starts_later_gets_its_check_too(tmp_path, monkeypatch):
    """Speed on Auto compiles the dequant after the load, so the layers wait only from then on."""
    from core.inference import diffusion_cuda_graph

    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "tiny-Q4_0.gguf", model)
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    later = autoopt.run_speed_layer
    monkeypatch.setattr(autoopt, "run_speed_layer", lambda *a, **k: {})
    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.5)
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    backend = d.DiffusionBackend()
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 1, seed = 0)
    try:
        backend.load_pipeline(
            str(picks),
            gguf_filename = "tiny-Q4_0.gguf",
            base_repo = str(base),
            family_override = "z-image",
        )
        assert not gi8.waits_for_check(backend._state.pipe)
        backend.generate(**render)
        monkeypatch.setattr(autoopt, "run_speed_layer", later)
        backend._engage_deferred_profile(backend._state)
        assert gi8.waits_for_check(backend._state.pipe)
        _wait_for_the_check()
        before = w8.call_count()
        backend.generate(**render)
        assert w8.call_count() > before
    finally:
        gc.uninstall_all()


def test_int8_never_switches_on_under_a_request_of_several_images(monkeypatch):
    """The request is in flight from its first byte to its last picture, so also between two of them."""

    from core.inference import diffusion_cuda_graph
    from core.inference import diffusion_gc_settle as settle
    from core.inference import diffusion_native_w8a8_cuda as native

    began, engaged = threading.Event(), []

    def convert(linears, index):
        if not began.is_set():
            settle._work_begin()
            began.set()

    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.3)
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda index: None)
    monkeypatch.setattr(native, "_prebuild", lambda *a: None)
    monkeypatch.setattr(native, "eager_route_ready", lambda i: True)
    monkeypatch.setattr(native, "first_checks", lambda *a: True)
    monkeypatch.setattr(rotq, "start_builds", lambda *a: None)
    monkeypatch.setattr(rotq, "prepare", convert)
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    lock, pipe, linear = threading.Lock(), torch.nn.Identity(), torch.nn.Linear(4, 4)
    pipe.__dict__[gi8._HELD_ATTR] = [(linear, 1)]
    thread = gi8.check_on_idle(
        pipe, None, lock, renders = lambda: 1, engaged = lambda: engaged.append(1)
    )
    try:
        assert began.wait(10)
        for _picture in range(3):
            time.sleep(0.4)
            assert lock.acquire(timeout = 1)
            assert not getattr(linear, w8._MARK, 0) and not engaged
            lock.release()
    finally:
        settle._work_end()
    thread.join(10)
    assert not thread.is_alive() and getattr(linear, w8._MARK) == 1 and engaged == [1]


def test_a_stopped_check_leaves_the_card_undecided(monkeypatch):
    from core.inference import diffusion_native_w8a8_cuda as native
    from core.inference.diffusion_triton_build import CheckStopped, stop_point

    stop = [True]

    def check():
        native._STATE["devices"][91] = None
        native._STATE["gemm"][91] = True
        stop_point()
        return "done"

    with pytest.raises(CheckStopped):
        native.eager_check(91, lambda: stop[0], check)
    assert 91 not in native._STATE["devices"] and 91 not in native._STATE["gemm"]
    stop[0] = False
    try:
        assert native.eager_check(91, lambda: stop[0], check)[0] == "done"
        stop[0] = True
        with pytest.raises(CheckStopped):
            native.eager_check(91, lambda: stop[0], check)
        assert native._STATE["gemm"][91] is True
    finally:
        for state in native._STATE.values():
            if isinstance(state, dict):
                state.pop(91, None)
    stop_point()


def test_kernels_a_check_needs_next_compile_without_the_render_lock(monkeypatch):
    """An unlisted card's tile is known only after its race, inside the check."""
    from core.inference import diffusion_convrot_quant, diffusion_cuda_graph
    from core.inference import diffusion_native_w8a8_cuda as native

    lock, built, ran = threading.Lock(), [], []

    def kernels(index):
        ran.append("race")
        native._build(index, {("native", n): (n,) for n in range(3)})
        ran.append("check")

    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.3)
    monkeypatch.setattr(native, "_BUILT", {})
    monkeypatch.setattr(diffusion_convrot_quant, "probe_prewarm_enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda i: contextlib.nullcontext())
    monkeypatch.setattr(native, "_build_gemm", lambda i, n: built.append((n, lock.locked())))
    monkeypatch.setattr(w8, "_card_index", lambda *a: 92)
    monkeypatch.setattr(w8, "_multiply_refusal", kernels)
    monkeypatch.setattr(native, "_prebuild", lambda *a: None)
    monkeypatch.setattr(native, "eager_route_ready", lambda i: True)
    monkeypatch.setattr(native, "first_checks", lambda *a: True)
    monkeypatch.setattr(rotq, "start_builds", lambda *a: None)
    monkeypatch.setattr(rotq, "prepare", lambda *a: ())
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    pipe, engaged = torch.nn.Identity(), []
    pipe.__dict__[gi8._HELD_ATTR] = [(torch.nn.Linear(4, 4), 1)]
    gi8.check_on_idle(pipe, None, lock, renders = lambda: 1, engaged = lambda: engaged.append(1)).join(
        10
    )
    assert sorted(built) == [(0, False), (1, False), (2, False)]
    assert ran == ["race", "race", "check"] and engaged == [1] and not lock.locked()


def test_a_check_makes_its_large_operands_in_short_steps(monkeypatch):
    from core.inference import diffusion_triton_build
    from core.inference.diffusion_int8_gemm import random_int8

    stops, seeded = [], lambda: torch.Generator().manual_seed(5)
    monkeypatch.setattr(diffusion_triton_build, "stop_point", lambda: stops.append(1))
    g, whole = seeded(), seeded()
    for rows, cols in ((2048, 12288), (257, 512)):
        want = torch.randint(-127, 128, (rows, cols), generator = whole, dtype = torch.int8)
        assert torch.equal(random_int8(rows, cols, g), want)
    assert len(stops) == 5


@pytest.mark.parametrize("outcome", ["exact", "refused"])
def test_the_first_checks_run_once_without_the_lock_and_give_way(monkeypatch, outcome):
    from core.inference import diffusion_cuda_graph
    from core.inference import diffusion_int8_gemm as g8
    from core.inference import diffusion_native_w8a8_cuda as native
    from core.inference.diffusion_triton_build import CheckStopped, stop_point

    safe, busy, ran, lines = [False], [False], [], []
    note = lambda level: lambda text, *args: lines.append((level, text % args))  # noqa: E731
    log = types.SimpleNamespace(info = note("info"), warning = note("warning"))

    def rotation(index, cfg, rules):
        ran.append("rotation")
        return cfg, rules

    def product(index, tile):
        for _ in range(2):
            stop_point()
            ran.append("product")
            busy[0] = ran.count("product") == 1
        return outcome == "exact"

    before = {k: dict(v) for k, v in native._STATE.items() if isinstance(v, dict)}
    monkeypatch.setattr(native, "_log", lambda: log)
    monkeypatch.setattr(native, "_WARM", set())
    monkeypatch.setattr(native, "_probe", rotation)
    monkeypatch.setattr(g8, "_probe", product)
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(safe[0])
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    monkeypatch.setattr(torch.cuda, "device", lambda i: contextlib.nullcontext())
    own = lambda *a: pytest.fail("a stream of its own leaves the check's stream cold")  # noqa: E731
    monkeypatch.setattr(torch.cuda, "stream", own)
    monkeypatch.setattr(torch.cuda, "Stream", own)
    first = lambda: native.first_checks(0, lambda: busy[0])  # noqa: E731
    assert not first() and not ran  # a graph is recorded: the check comes back later
    safe[0] = True
    with pytest.raises(CheckStopped):
        first()
    assert ran == ["rotation", "product"] and not lines
    busy[0] = False
    assert first() and first()
    assert ran == ["rotation", "product"] + ["rotation", "product", "product"]
    assert [level for level, _ in lines] == ["info" if outcome == "exact" else "warning"]
    assert {k: dict(v) for k, v in native._STATE.items() if isinstance(v, dict)} == before


def test_a_training_run_that_starts_during_the_check_stops_it(monkeypatch):
    from core.inference import diffusion_native_w8a8_cuda as native

    _stand_in_for_the_checks(monkeypatch)
    running, builds, engaged = [False], [], []
    service = types.SimpleNamespace(is_training_active = lambda: running[0])
    monkeypatch.setitem(
        sys.modules, "core.training.training", types.SimpleNamespace(_training_backend = service)
    )

    def build(*_args):
        builds.append(1)
        running[0] = len(builds) == 1

    monkeypatch.setattr(native, "_prebuild", build)
    pipe, linear = _waiting_pipe()
    thread = gi8.check_on_idle(
        pipe,
        None,
        threading.Lock(),
        renders = lambda: 1,
        engaged = lambda: engaged.append(1),
    )
    thread.join(1.5)
    assert thread.is_alive() and builds == [1] and not engaged
    running[0] = False
    thread.join(10)
    assert not thread.is_alive() and engaged == [1] and getattr(linear, w8._MARK) == 1


def test_a_card_without_the_kernels_stops_promising_them(monkeypatch):
    _stand_in_for_the_checks(monkeypatch)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda index: "no INT8 kernels on this card")
    pipe, linear = _waiting_pipe()
    backend = d.DiffusionBackend()
    entry = {"reason": gi8.FIRST_START_REASON}
    backend._state = types.SimpleNamespace(
        pipe = pipe, generation_count = 1, resolved = {"transformer_quant": entry}
    )
    backend._check_gguf_int8_on_idle(backend._state, None)
    _wait_for_the_check()
    assert entry["reason"] != gi8.FIRST_START_REASON
    assert entry["reason"] == gi8.REFUSED_REASON and not getattr(linear, w8._MARK, 0)
