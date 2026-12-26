# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RX 9070 / R9700 with ROCm below 7.14: unsloth_zoo's safe matmul tables must be set before the first product of the
process. A check that multiplied before unsloth_zoo was imported left the kernels that can return wrong numbers in use,
so the first start after an install drew other pictures than every later one."""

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
        ),
    )


@pytest.fixture
def zoo(tmp_path, monkeypatch):
    """An unsloth_zoo that must not be imported: only its table file may be read."""
    package = tmp_path / "unsloth_zoo"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('the package was imported')")
    (package / "rocm_gemm_tables.py").write_text(TABLES.format(body = "pass"))
    monkeypatch.delitem(sys.modules, "unsloth_zoo", raising = False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(LIBPATH, "")
    monkeypatch.delenv(LIBPATH)
    monkeypatch.setattr(rocm_blas_env, "_PROTECTED", [], raising = False)
    return package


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
