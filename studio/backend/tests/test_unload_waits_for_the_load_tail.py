# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An unload right behind a load: the device cache is emptied only after the load let go of the model."""

import gc
import threading
import weakref

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from core.inference import diffusion, load_tail, video  # noqa: E402

try:
    from .test_diffusion_cache_root_change_offline import _tiny_qwen21, _tiny_wan, _write_model
except ImportError:
    from test_diffusion_cache_root_change_offline import _tiny_qwen21, _tiny_wan, _write_model


def _image(tmp_path, monkeypatch):
    if not hasattr(diffusers, "QwenImage21Pipeline"):
        pytest.skip("this diffusers has no Qwen-Image-2.1")
    root = tmp_path / "Qwen-Image-2.1-Turbo"
    _tiny_qwen21().save_pretrained(str(root))
    backend = diffusion.DiffusionBackend()
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda *a, **k: ("cpu", torch.float32))
    return diffusion, backend, "trim_host_heap_after_load", (str(root),), {"model_kind": "pipeline"}


def _video(tmp_path, monkeypatch):
    from core.inference import diffusion_content
    from core.inference.diffusion_device import DiffusionDeviceTarget

    cpu = DiffusionDeviceTarget("cpu", torch.float32, "cpu", None, False, False, False)
    monkeypatch.setattr(video, "resolve_diffusion_device_target", lambda *a, **k: cpu)
    monkeypatch.setattr(video, "refuse_video_cpu_host_ram", lambda *a, **k: None)
    monkeypatch.setattr(diffusion_content, "assert_local_pick_is_dit", lambda *a, **k: None)
    root = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    _tiny_wan().save_pretrained(str(root))
    options = {"speed_mode": "off", "transformer_quant": "off", "text_encoder_quant": "off"}
    return (
        video,
        video.VideoBackend(),
        "trim_host_heap_after_video_load",
        (str(root),),
        {**options, "model_kind": "pipeline"},
    )


def _video_file(tmp_path, monkeypatch):
    module, backend, step, (root,), options = _video(tmp_path, monkeypatch)
    folder = tmp_path / "files"
    folder.mkdir()
    _write_model(_tiny_wan().transformer, folder / "wan.safetensors")
    options |= {
        "model_kind": "single_file",
        "gguf_filename": "wan.safetensors",
        "base_repo": root,
        "family_override": "wan2.2-ti2v-5b",
    }
    return module, backend, step, (str(folder),), options


class _CacheWrite:
    model = None

    def start(self):
        pass

    def discard(self):
        self.model = None


def _video_cache_write(tmp_path, monkeypatch):
    """The end of a load arms cache writes that hold the weights; the unload must see and drop them."""
    module, backend, step, args, options = _video(tmp_path, monkeypatch)
    write = _CacheWrite()

    def published(*_args, **_kwargs):
        write.model = backend._state.pipe.transformer

    monkeypatch.setattr(video.page_read_ahead, "loaded", published)
    monkeypatch.setattr(video, "_take_resident_quant_write", lambda *a: write)
    return module, backend, step, args, options


@pytest.mark.parametrize(
    "make",
    [_image, _video, _video_file, _video_cache_write],
    ids = ["image", "video", "video-file", "video-cache-write"],
)
def test_the_cache_is_emptied_after_the_load_let_go(tmp_path, monkeypatch, make):
    module, backend, tail_step, args, options = make(tmp_path, monkeypatch)
    in_tail, emptied, alive, errors = threading.Event(), threading.Event(), [], []
    refs = {}

    def hold_the_tail(*_args, **_kwargs):
        parts = backend._state.pipe.components
        refs.update((k, weakref.ref(v)) for k, v in parts.items() if isinstance(v, torch.nn.Module))
        in_tail.set()
        emptied.wait(1.0)  # long enough for an unload that does not wait

    def empty_cache():
        gc.collect()
        alive.append([name for name, part in refs.items() if part() is not None])
        emptied.set()

    def load():
        try:
            backend.load_pipeline(*args, local_files_only = True, **options)
        except Exception as exc:  # noqa: BLE001 - shown below
            errors.append(exc)
            in_tail.set()

    monkeypatch.setattr(module, tail_step, hold_the_tail)
    monkeypatch.setattr(module, "clear_gpu_cache", empty_cache)
    loading = threading.Thread(target = load)
    loading.start()
    assert in_tail.wait(120) and not errors, errors
    emptied.clear()
    alive.clear()
    backend.unload()
    loading.join(30)
    assert not errors, errors
    assert {"transformer", "vae"} <= refs.keys()
    assert alive and alive[0] == []


class _Backend:
    @load_tail.ends_with_the_load
    def load(self, then = None):
        load_tail.published(self)
        if then is not None:
            then()


def test_an_unload_inside_the_load_itself_does_not_wait(monkeypatch):
    monkeypatch.setattr(load_tail, "WAIT_S", 60.0)
    backend = _Backend()
    backend.load(lambda: load_tail.wait_until_over(backend))
    load_tail.wait_until_over(backend)


def test_a_load_that_raises_ends_its_tail():
    backend = _Backend()
    with pytest.raises(RuntimeError):
        backend.load(lambda: (_ for _ in ()).throw(RuntimeError("late")))
    assert backend._load_tail.is_set()


def test_the_wait_ends_and_is_reported_when_a_load_hangs(monkeypatch):
    monkeypatch.setattr(load_tail, "WAIT_S", 0.05)
    backend, go, inside, said = _Backend(), threading.Event(), threading.Event(), []
    thread = threading.Thread(target = backend.load, args = (lambda: (inside.set(), go.wait(30)),))
    thread.start()
    assert inside.wait(30)
    logger = type("Log", (), {"warning": lambda self, *args: said.append(args)})()
    load_tail.wait_until_over(backend, logger)
    go.set()
    thread.join(30)
    assert len(said) == 1


def test_a_backend_that_loaded_nothing_is_not_waited_for():
    load_tail.wait_until_over(object())
