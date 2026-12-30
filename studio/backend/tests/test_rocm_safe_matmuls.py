# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm < 7.14 on RX 9070/R9700: set unsloth_zoo's safe matmul tables before the first product."""

from __future__ import annotations

import os
import sys
import types

import pytest

import core.inference.diffusion_device as dd
from core.inference.rocm_bf16 import rocm_bf16_supported
from utils import rocm_blas_env

LIBPATH = "HIPBLASLT_TENSILE_LIBPATH"
TABLES = """
import os
def protect(torch_module, archs, environ = None, root = None, say = print):
    torch_module.events.append(("protect", tuple(sorted(archs))))
    {body}
    os.environ["HIPBLASLT_TENSILE_LIBPATH"] = "/safe/tables"
    say("some matmul kernels can return wrong numbers")
    return "tables"
"""


def fake_torch(*archs, hip = "7.13.99004"):
    events: list = []
    props = [types.SimpleNamespace(gcnArchName = a, major = 12, minor = 0) for a in archs]

    def is_bf16_supported(*_a, **_k):
        events.append(("card used", os.environ.get(LIBPATH)))
        return True

    return types.SimpleNamespace(
        events = events,
        bfloat16 = "bf16",
        float16 = "fp16",
        __version__ = "2.11.0",
        version = types.SimpleNamespace(hip = hip),
        cuda = types.SimpleNamespace(
            is_available = lambda: True,
            device_count = lambda: len(props),
            current_device = lambda: 0,
            get_device_properties = lambda i = 0: props[i],
            get_device_capability = lambda i = 0: (12, 0),
            is_bf16_supported = is_bf16_supported,
            is_initialized = lambda: False,
            max_memory_allocated = lambda _i: 0,
        ),
    )


@pytest.fixture
def zoo(tmp_path, monkeypatch):
    """An unsloth_zoo that must not be imported: only its table file may be read."""
    package = tmp_path / "unsloth_zoo"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('the package was imported')")
    (package / "rocm_gemm_tables.py").write_text(TABLES.format(body = "pass"))
    for name in [n for n in sys.modules if n.partition(".")[0] == "unsloth_zoo"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(LIBPATH, "")
    monkeypatch.delenv(LIBPATH)
    monkeypatch.setattr(rocm_blas_env, "_PROTECTED", [], raising = False)
    monkeypatch.setattr(rocm_blas_env, "_SETTING", {}, raising = False)
    yield package
    for name in [n for n in sys.modules if n.partition(".")[0] == "unsloth_zoo"]:
        del sys.modules[name]


def test_the_safe_tables_are_set_before_the_card_is_used(zoo):
    torch = fake_torch("gfx1201")
    assert rocm_bf16_supported(torch) is True
    assert torch.events == [("protect", ("gfx1201",)), ("card used", "/safe/tables")]


def test_an_image_or_video_load_sets_them_while_it_picks_its_device(zoo, monkeypatch):
    monkeypatch.setattr(dd, "_rocm_compile_allowed", lambda: True)
    torch = fake_torch("gfx1036", "gfx1201:xnack-")
    target = dd._cuda_or_rocm_target(torch, is_rocm = True, ordinal = None)
    assert (target.backend, torch.events[0]) == ("rocm", ("protect", ("gfx1036", "gfx1201")))


def test_asked_once_per_process(zoo):
    torch = fake_torch("gfx1201")
    for _ in range(3):
        rocm_bf16_supported(torch)
    assert [e[0] for e in torch.events] == ["protect"] + ["card used"] * 3


@pytest.mark.parametrize("arch, hip", [("gfx1151", "7.13.99004"), ("gfx1100", "7.2.1"), ("", None)])
def test_other_cards_open_no_file(zoo, monkeypatch, arch, hip):
    monkeypatch.setattr(
        rocm_blas_env,
        "_gemm_tables_module",
        lambda: pytest.fail("opened the tables"),
        raising = False,
    )
    torch = fake_torch(arch, hip = hip)
    assert rocm_blas_env.protect_torch_matmuls(torch) is None
    assert torch.events == [] and LIBPATH not in os.environ


def test_an_older_unsloth_zoo_changes_nothing(zoo):
    (zoo / "rocm_gemm_tables.py").unlink()
    torch = fake_torch("gfx1201")
    assert rocm_bf16_supported(torch) is True
    assert rocm_blas_env.protect_torch_matmuls(torch) is None
    assert torch.events == [("card used", None)]


ZOO = """
import torch
from . import rocm_gemm_tables as tables
tables.protect(torch, ["gfx1201"])
tables.check_late(torch)
"""
CHECK = """
def check_late(torch_module, environ = None, say = print):
    torch_module.events.append(("matmul",))
"""


@pytest.mark.parametrize("used_before", [False, True])
def test_the_first_import_of_unsloth_zoo_runs_no_matmul(zoo, monkeypatch, used_before):
    """The compile warm-up imports it beside a picture: on a full card that matmul ended the server."""
    import threading

    from core.inference import diffusion_bg_compile as bg

    (zoo / "rocm_gemm_tables.py").write_text(TABLES.format(body = "pass") + CHECK)
    (zoo / "__init__.py").write_text(ZOO)
    (zoo / "temporary_patches").mkdir()
    (zoo / "temporary_patches" / "__init__.py").write_text("")
    (zoo / "temporary_patches" / "utils.py").write_text("")
    torch = fake_torch("gfx1201")
    torch.cuda.is_initialized = lambda: True
    torch.cuda.max_memory_allocated = lambda _i: 512 if used_before else 0
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert rocm_blas_env.protect_torch_matmuls(torch) == "tables"
    torch.cuda.max_memory_allocated = lambda _i: 512  # the weights; no matmul yet
    warm = threading.Thread(target = bg.warm_engage_imports)
    warm.start()
    warm.join(60)
    assert "unsloth_zoo.temporary_patches.utils" in sys.modules
    # After an earlier use of the card its own check still has to run.
    late = ["protect", "matmul"] if used_before else []
    assert [e[0] for e in torch.events] == ["protect", *late]
    assert os.environ[LIBPATH] == "/safe/tables"
    from unsloth_zoo import rocm_gemm_tables

    assert rocm_gemm_tables is sys.modules["unsloth_zoo.rocm_gemm_tables"]


def test_a_failing_table_file_does_not_stop_the_load(zoo):
    (zoo / "rocm_gemm_tables.py").write_text(TABLES.format(body = "raise ValueError('unreadable')"))
    torch = fake_torch("gfx1201")
    assert rocm_bf16_supported(torch) is True
    assert torch.events == [("protect", ("gfx1201",)), ("card used", None)]


def test_document_search_sets_them_too(zoo, monkeypatch):
    import utils.torch_device_probe as probe
    from core.rag import embeddings

    torch = fake_torch("gfx1201")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(embeddings, "_device", lambda: "cuda")
    monkeypatch.setattr(probe, "device_can_allocate", lambda device: True)
    assert embeddings._load_device() == "cuda"
    assert torch.events == [("protect", ("gfx1201",))]


def test_speech_to_text_sets_them_before_the_model_loads(zoo, monkeypatch):
    from core.inference import stt_transformers_worker as worker

    class Stop(Exception):
        pass

    def from_pretrained(*_a, **_k):
        raise Stop

    torch = fake_torch("gfx1201")
    monkeypatch.setitem(sys.modules, "torch", torch)
    loader = types.SimpleNamespace(from_pretrained = from_pretrained)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(WhisperForConditionalGeneration = loader, WhisperProcessor = loader),
    )
    for name in ("utils.transformers_backports", "utils.torch_native_fallback"):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(install = lambda: None))
    with pytest.raises(Stop):
        worker.load_whisper("x", "cuda", "float16")
    assert torch.events == [("protect", ("gfx1201",))]


@pytest.mark.parametrize("fp16_checkpoint", [True, False])
def test_decision_models_set_them_for_either_precision(zoo, monkeypatch, fp16_checkpoint):
    from core.systemone import laya_runtime

    torch = fake_torch("gfx1201")
    monkeypatch.setitem(sys.modules, "torch", torch)
    laya_runtime._precision(types.SimpleNamespace(type = "cuda", index = 0), fp16_checkpoint)
    assert torch.events[0] == ("protect", ("gfx1201",))


@pytest.mark.parametrize("precision", ["bf16", "fp16", "no"])
def test_sdxl_training_sets_them_for_every_precision(tmp_path, monkeypatch, precision):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from core.training import diffusion_lora_trainer as trainer

    class Stop(Exception):
        pass

    def stop(*_a):
        raise Stop

    asked = []
    monkeypatch.setattr(rocm_blas_env, "protect_torch_matmuls", asked.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer, "native_bf16_supported", lambda: True)
    monkeypatch.setattr(trainer, "_apply_perf_flags", stop)
    config = trainer.DiffusionLoraConfig(
        base_model = "x",
        data_dir = str(tmp_path),
        output_dir = str(tmp_path / "out"),
        mixed_precision = precision,
    )
    with pytest.raises(Stop):
        trainer.run_diffusion_lora_training(config)
    assert asked == [torch]


def test_the_segmenter_sets_them(zoo, monkeypatch):
    from contextlib import nullcontext

    from core.inference import diffusion_segment as segment

    torch = fake_torch("gfx1201")
    torch.cuda.device = lambda _i: nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(segment, "_resident_cuda_ordinal", lambda: 0)
    monkeypatch.setattr(segment, "_other_owner_on", lambda _i: None)
    monkeypatch.setattr(segment, "_cuda_free_mib", lambda _i: (None, None))
    assert segment.choose_device() == ("cuda:0", "bf16")
    assert [e[0] for e in torch.events] == ["protect", "card used"]


def test_the_ltx_text_encoder_worker_sets_them(zoo, monkeypatch):
    from core.inference import video_ltx25_te_worker as worker

    torch = fake_torch("gfx1201")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__ = "4.0.0"))
    for name in ("utils.lean_media_imports", "utils.torch_native_fallback"):
        stub = types.SimpleNamespace(install = lambda: None, install_lean_media_imports = lambda: None)
        monkeypatch.setitem(sys.modules, name, stub)
    with pytest.raises(RuntimeError, match = "sidecar provides"):
        worker._load({"device": "cuda:0"})
    assert torch.events == [("protect", ("gfx1201",))]


def test_the_attention_checks_get_them_after_unsloth_zoo_took_the_variable_out(zoo, monkeypatch):
    import subprocess

    from core.inference import diffusion_attention as attention

    rocm_blas_env.protect_torch_matmuls(fake_torch("gfx1201"))
    monkeypatch.delenv(LIBPATH)
    seen = []

    def run(argv, **kwargs):
        seen.append(kwargs["env"].get(LIBPATH))
        raise OSError("not started here")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(attention, "_rocm_children_experimental", lambda _device: True)
    attention._run_rocm_sdpa_children("cuda:0", "torch.bfloat16")
    assert seen and set(seen) == {"/safe/tables"}


def _fingerprint(monkeypatch, torch):
    from core.inference import diffusion_probe_cache as cache

    torch.version.cuda = None
    torch.cuda.get_device_properties(0).uuid = "u"
    torch.cuda.get_device_properties(0).name = "card"
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name in ("_driver_identity", "_rocm_distributions", "_triton_version", "_version"):
        monkeypatch.setattr(cache, name, lambda *_a: "1")
    return cache.fingerprint("cuda:0")


def test_checks_stored_with_the_old_kernels_are_made_again(zoo, monkeypatch):
    new = _fingerprint(monkeypatch, fake_torch("gfx1201"))
    assert new["matmuls"] == "tables"
    assert _fingerprint(monkeypatch, fake_torch("gfx1201")) == new


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1100"])
def test_other_cards_keep_their_stored_checks(zoo, monkeypatch, arch):
    assert "matmuls" not in _fingerprint(monkeypatch, fake_torch(arch))
