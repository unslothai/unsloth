# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tiny real Z-Image GGUF through the real load and render on the CPU: as INT8, then as stored once a LoRA comes; and
with its packed weights turned into INT8 at every multiply, where a LoRA needs no reload."""

import contextlib
import dataclasses
import json
import threading
import time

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
import core.inference.diffusion_gguf_int8_prepare as prepare
import core.inference.diffusion_transformer_quant as tq
import core.inference.video  # noqa: F401 - copies names from tq, so before a test patches them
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
    monkeypatch.setattr(gi8, "LOAD_FAMILIES", {"z-image"})
    monkeypatch.setattr(prepare, "ready", lambda *a: True)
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
    refiner = (
        backend._state.pipe.transformer.context_refiner
    )  # sees only the prompt: bf16 both ways
    assert not any(is_rotated_linear(m) for m in refiner.modules())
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


def test_no_load_waits_for_the_compile_of_the_converted_model(tmp_path, monkeypatch):
    """Until a child compiled it on idle time a load multiplies in INT8 as it goes; a request ends the child."""
    from core.inference import diffusion_cuda_graph
    from core.inference import diffusion_vae_prebuild as children

    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _transformer()
    _write_base(base, model)
    _write_gguf(picks / "tiny-Q4_0.gguf", model)
    _stand_in_for_the_card(monkeypatch, tmp_path)
    _stand_in_for_the_kernels(monkeypatch)
    stored, jobs, killed = [False], [], []
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.5)
    monkeypatch.setattr(prepare, "ready", lambda *a: stored[0])
    monkeypatch.setattr(prepare, "_room", lambda index: True)
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )

    def spawn(job, logger, target, timeout, on_exit):
        json.dumps(job)  # it goes to another process
        jobs.append((job, on_exit))
        if len(jobs) == 2:
            stored[0] = True
            on_exit(0)
        return True

    def kill(owner):
        killed.append(owner)
        jobs[-1][1](-9)

    monkeypatch.setattr(children, "_spawn", spawn)
    monkeypatch.setattr(
        children, "cancel_all", lambda owner = None: owner == "gguf_int8" and kill(owner)
    )
    backend = d.DiffusionBackend()
    load = dict(
        gguf_filename = "tiny-Q4_0.gguf",
        base_repo = str(base),
        family_override = "z-image",
        hf_token = "hf_secret",
    )
    render = dict(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
    try:
        backend.load_pipeline(str(picks), **load)
        assert _packed(backend)[1] == 0 and w8.SPEED_OPTIM in backend.status()["speed_optims"]
        before = w8.call_count()
        backend.generate(**render)
        assert w8.call_count() > before and not jobs  # INT8 from the first picture on
        for _ in range(100):
            if jobs:
                break
            time.sleep(0.1)
        assert jobs[0][0]["args"] == (str(picks),) and "hf_token" not in jobs[0][0]["kwargs"]
        backend.generate(**render)  # clicked while the child compiles
        assert killed == ["gguf_int8"] and not stored[0]
        _wait_for_the_check()
        assert len(jobs) == 2 and killed == ["gguf_int8"]
        backend.load_pipeline(str(picks), **load)
        assert _packed(backend)[0] == 0 and backend.status()["gguf_int8"] is True
    finally:
        gc.uninstall_all()


def test_the_stored_compile_counts_only_on_the_same_install(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.inference import diffusion_compile_cache as compile_cache

    env, table = {"torch": "2.14"}, {}
    fam, ctx = SimpleNamespace(name = "flux.3-klein"), SimpleNamespace(key = "abc", env_fp = dict(env))
    store = SimpleNamespace(
        get = lambda card, key: table.get((card, key)),
        put = lambda card, key, value: table.__setitem__((card, key), value),
    )
    monkeypatch.setattr(prepare, "_store", lambda: store)
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(compile_cache, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(compile_cache, "environment_fingerprint", lambda: dict(env))
    assert not prepare.ready(fam, None)
    prepare.note("flux.3-klein", 0, ctx)
    assert not prepare.ready(fam, None)  # the bundle is not there
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "manifest.json").write_text("{}")
    assert prepare.ready(fam, None)
    env["torch"] = "2.15"
    assert not prepare.ready(fam, None)


def test_the_child_keeps_two_blocks_of_each_kind():
    model = diffusers.ZImageTransformer2DModel(
        dim = 64,
        n_layers = 5,
        n_refiner_layers = 2,
        n_heads = 2,
        n_kv_heads = 2,
        cap_feat_dim = 8,
        axes_dims = [8, 12, 12],
        axes_lens = [8, 8, 8],
    )
    assert prepare.shorten(model) == 3
    assert [len(m) for m in (model.layers, model.context_refiner, model.noise_refiner)] == [2, 2, 2]


def test_only_a_measured_family_is_converted_at_load(monkeypatch):
    from core.inference.diffusion_families import detect_family

    klein = detect_family("black-forest-labs/flux-3-image-klein")
    others = [detect_family(r) for r in ("Tongyi-MAI/Z-Image-Turbo", "Qwen/Qwen-Image-2.1")]
    monkeypatch.delenv(gi8.GGUF_INT8_ENV, raising = False)
    assert not gi8.steps_only(klein) and all(gi8.steps_only(f) for f in others)
    monkeypatch.setenv(gi8.GGUF_INT8_ENV, "step")
    assert gi8.steps_only(klein)
    monkeypatch.setenv(gi8.GGUF_INT8_ENV, "load")
    assert not any(gi8.steps_only(f) for f in (klein, *others)) and gi8.enabled()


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


_OLDER: set = set()  # threads of earlier tests, whose fake models still wait for a picture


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


def test_the_check_waits_for_idle_time_gives_way_and_goes_on(monkeypatch):
    from core.inference import diffusion_cuda_graph, diffusion_vae_fold_race
    from core.inference import diffusion_native_w8a8_cuda as native
    from core.inference.diffusion_triton_build import stop_point

    built, passed, busy, renders, engaged = [], [], [False], [0], []
    slow = threading.Event()

    def kernels(index):
        for kernel in "abc":
            if kernel in passed:
                continue  # stored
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
    monkeypatch.setattr(native, "_prebuild", lambda i, stopped: built.append(lock.locked()))
    monkeypatch.setattr(native, "eager_route_ready", lambda i: True)
    monkeypatch.setattr(diffusion_vae_fold_race, "studio_busy", lambda: busy[0])
    monkeypatch.setattr(
        diffusion_cuda_graph, "hold_device_off_capture", lambda i: contextlib.nullcontext(True)
    )
    lock, held = threading.Lock(), [torch.nn.Identity()]
    start = lambda: gi8.check_on_idle(  # noqa: E731
        held[0], None, lock, renders = lambda: renders[0], engaged = lambda: engaged.append(1)
    )
    waiting = start()
    waiting.join(1)
    assert waiting.is_alive() and not built  # no picture yet
    renders[0] = 1
    assert slow.wait(10) and lock.locked()
    busy[0] = True  # Generate is clicked inside the first kernel's check
    assert lock.acquire(timeout = 2)
    assert passed == ["a"] and not gi8.checked(None)
    lock.release()
    waiting.join(1)
    assert waiting.is_alive() and passed == ["a"]
    busy[0] = False
    waiting.join(10)
    assert passed == ["a", "b", "c"] and not lock.locked() and gi8.checked(None)
    assert built == [False, False]  # compiled without the render lock

    renders[0] = 0
    waiting = start()
    held.clear()
    waiting.join(10)
    assert not waiting.is_alive() and len(built) == 2


def test_int8_never_switches_on_under_a_request_of_several_images(monkeypatch):
    """The request is in flight from its first byte to its last picture, so also between two of them."""

    from core.inference import diffusion_cuda_graph
    from core.inference import diffusion_gc_settle as settle
    from core.inference import diffusion_native_w8a8_cuda as native

    began, engaged = threading.Event(), []

    def convert(linears, index):
        if not began.is_set():  # it arrives after the last kernel, right before the switch
            settle._work_begin()
            began.set()

    monkeypatch.setattr(gi8, "_CHECKED", set())
    monkeypatch.setattr(gi8, "IDLE_CHECK_S", 0.3)
    monkeypatch.setattr(w8, "_card_index", lambda *a: 0)
    monkeypatch.setattr(w8, "_multiply_refusal", lambda index: None)
    monkeypatch.setattr(native, "_prebuild", lambda *a: None)
    monkeypatch.setattr(native, "eager_route_ready", lambda i: True)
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
        for _picture in range(3):  # the lock is free between two pictures of the request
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
        with pytest.raises(CheckStopped):  # armed before: stays armed
            native.eager_check(91, lambda: stop[0], check)
        assert native._STATE["gemm"][91] is True
    finally:
        for state in native._STATE.values():
            if isinstance(state, dict):
                state.pop(91, None)
    stop_point()  # outside a check: nothing
