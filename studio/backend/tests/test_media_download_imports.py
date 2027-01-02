# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load that downloads its model imports diffusers during the download, not after the last byte."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as dmod
from core.inference.diffusion import DiffusionBackend
from utils import hf_xet_fallback, host_memory, torch_warmup

GIB = 1 << 30
SWITCH = "UNSLOTH_STUDIO_DOWNLOAD_IMPORTS"
REPO = "Tongyi-MAI/Z-Image-Turbo"
FILE = "transformer/diffusion_pytorch_model.safetensors"


@pytest.fixture
def warm(monkeypatch):
    for name in (
        SWITCH,
        torch_warmup.DISABLE_ENV_VAR,
        torch_warmup.DIFFUSERS_PREWARM_DISABLE_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch_warmup, "_dynamo_done", True)
    monkeypatch.setattr(torch_warmup, "_diffusers_prewarmed", False)
    monkeypatch.setattr(torch_warmup, "_media_import_claimed", False)
    monkeypatch.setattr(torch_warmup, "_media_page_warm_thread", None, raising = False)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: True)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32 << 10)
    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", lambda *a, **k: True)
    monkeypatch.setattr(hf_xet_fallback, "_load_shared", lambda: True)
    seen = SimpleNamespace(imports = [], started = threading.Event(), go_on = threading.Event())

    def prewarm(**kwargs):
        seen.imports.append((threading.current_thread().name, kwargs))
        seen.started.set()
        seen.go_on.wait(30)
        seen.imports.append("done")
        return True

    monkeypatch.setattr(torch_warmup, "prewarm_diffusers_if_image_models_exist", prewarm)
    yield seen
    seen.go_on.set()


def _load(
    monkeypatch,
    fetch,
    *,
    on_disk = 0,
    size = 8 * GIB,
    **kwargs,
):
    """The real ``_run_load`` and ``_prefetch_files`` with the network and the pipeline replaced."""
    monkeypatch.setattr(
        DiffusionBackend,
        "_estimate_download_bytes",
        staticmethod(lambda *a, **k: (size, ["model_index.json", FILE])),
    )
    monkeypatch.setattr(
        DiffusionBackend, "_te_prequant_plan_files", staticmethod(lambda *a, **k: {})
    )
    monkeypatch.setattr(DiffusionBackend, "_cache_bytes", staticmethod(lambda *a, **k: on_disk))
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fetch)
    loads = []
    monkeypatch.setattr(DiffusionBackend, "load_pipeline", lambda self, **kw: loads.append(kw))
    backend = DiffusionBackend()
    backend._load_token = 7
    backend._loading = dmod._LoadingState(repo_id = REPO, base_repo = REPO)
    backend._run_load(repo_id = REPO, model_kind = "pipeline", _load_token = 7, **kwargs)
    return backend, loads


def test_the_import_runs_while_the_files_come(warm, monkeypatch, tmp_path):
    order = []

    def fetch(repo, name, *a, **k):
        order.append(("during the download", warm.started.wait(10)))
        warm.go_on.set()
        return str(tmp_path / name)

    backend, loads = _load(monkeypatch, fetch)
    assert backend._loading is None and len(loads) == 1
    assert ("during the download", True) in order
    name, kwargs = warm.imports[0]
    assert name == "media-download-imports"
    assert kwargs == {"warm_quantization": False, "load_waits": True}


def test_the_load_waits_for_the_import(warm, monkeypatch, tmp_path):
    threading.Timer(1.0, warm.go_on.set).start()
    _backend, loads = _load(monkeypatch, lambda repo, name, *a, **k: str(tmp_path / name))
    assert len(loads) == 1 and warm.imports[-1] == "done"


@pytest.mark.parametrize("case", ["on disk", "offline", "switch", "imported", "little RAM"])
def test_nothing_starts_without_a_reason(warm, monkeypatch, tmp_path, case):
    if case == "switch":
        monkeypatch.setenv(SWITCH, "0")
    if case == "little RAM":
        monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 3 << 10)
    if case == "imported":
        monkeypatch.setattr(torch_warmup, "_diffusers_prewarmed", True)
    _load(
        monkeypatch,
        lambda repo, name, *a, **k: str(tmp_path / name),
        on_disk = 8 * GIB if case == "on disk" else 0,
        **({"local_files_only": True} if case == "offline" else {}),
    )
    assert warm.imports == []


def test_a_stopped_download_does_not_wait(warm, monkeypatch):
    def fetch(*a, **k):
        warm.started.wait(10)
        raise RuntimeError("Cancelled")

    backend, loads = _load(monkeypatch, fetch)  # returns although the import still runs
    assert loads == [] and backend._loading.error
    assert len(warm.imports) == 1
    threading.Timer(1.0, warm.go_on.set).start()
    monkeypatch.setattr(
        torch_warmup, "gate_torch_stack_import", lambda *a, **k: warm.imports.append("plan")
    )
    _load(monkeypatch, lambda *a, **k: "file", on_disk = 8 * GIB)
    assert warm.imports[1:] == ["done", "plan"]


def _load_video(monkeypatch, fetch):
    from core.inference import video as vmod

    repo = "Lightricks/LTX-2.5-Diffusers"
    backend = vmod.VideoBackend()
    backend._load_token = 7
    backend._loading = vmod._VideoLoadingState(repo_id = repo, base_repo = repo)
    for name, answer in {
        "_estimate_download_bytes": 40 * GIB,
        "_cache_bytes": 0,
        "_h3_te_base_index_source": repo,
        "_fetch_te_prequant": (),
        "_fetch_h3_te_quant": (),
        "_fetch_denoiser_prequant": None,
    }.items():
        monkeypatch.setattr(backend, name, lambda *a, _answer = answer, **k: _answer)
    monkeypatch.setattr(backend, "_predownload_base", fetch)
    # No Hub here to ask for the INT8 files.
    monkeypatch.setattr(vmod.hub_reachability, "stop_if_silent", lambda: None)
    loads = []
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: loads.append(kw))
    backend._run_load(repo_id = repo, model_kind = "pipeline", _load_token = 7)
    return backend, loads


def test_a_video_download_too(warm, monkeypatch):
    from core.inference import video as vmod

    repo = "MiniMaxAI/MiniMax-H3"
    monkeypatch.setenv("UNSLOTH_H3_HOSTED_VAE", "0")
    backend = vmod.VideoBackend()
    backend._load_token = 7
    backend._loading = vmod._VideoLoadingState(repo_id = repo, base_repo = repo)
    monkeypatch.setattr(backend, "_estimate_download_bytes", lambda *a, **k: 40 * GIB)
    monkeypatch.setattr(backend, "_cache_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(backend, "_h3_te_base_index_source", lambda *a, **k: repo)
    monkeypatch.setattr(backend, "_fetch_te_prequant", lambda *a, **k: ())
    monkeypatch.setattr(backend, "_fetch_h3_te_quant", lambda *a, **k: ())
    monkeypatch.setattr(backend, "_fetch_denoiser_prequant", lambda *a, **k: None)
    seen = {}

    def predownload_base(*_a, **_kw):
        seen["during"] = warm.started.wait(10)
        warm.go_on.set()

    monkeypatch.setattr(backend, "_predownload_base", predownload_base)
    monkeypatch.setattr(
        backend, "load_pipeline", lambda **kw: seen.update(at_load = list(warm.imports))
    )
    backend._run_load(repo_id = repo, model_kind = "pipeline", _load_token = 7)
    assert seen["during"] is True
    assert seen["at_load"][-1] == "done"


def _new_process(code: str, **env) -> str:
    pytest.importorskip("diffusers")
    head = """
        import os, sys, threading
        os.environ.pop("UNSLOTH_STUDIO_DISABLE_TORCH_WARM", None)
        from utils import host_memory, torch_warmup as warm
        host_memory.usable_host_ram_mib = lambda: 32 << 10
        warm._a_local_model_would_load_through_diffusers = lambda: False
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(head) + textwrap.dedent(code)],
        cwd = Path(__file__).resolve().parent.parent,
        capture_output = True,
        text = True,
        timeout = 600,
        env = {**os.environ, **env},
    )
    assert "FINISHED" in done.stdout, done.stdout + done.stderr
    return done.stdout


def test_a_new_process_has_diffusers_when_the_download_ends():
    _new_process("""
        assert warm.gate_torch_stack_import("test")
        assert "diffusers" not in sys.modules
        warm.import_beside_download(lambda: {"bytes_total": 8 << 30})
        assert "media-download-imports" in [t.name for t in threading.enumerate()]
        warm.wait_for_media_imports("test")
        assert warm.close_dynamo_import_window(warm.logger)
        assert "diffusers.models.transformers" in sys.modules and warm._diffusers_prewarmed
        print("FINISHED")
    """)


def test_a_broken_diffusers_reports_the_same_error(tmp_path):
    broken = tmp_path / "diffusers"
    broken.mkdir()
    (broken / "__init__.py").write_text("import transformers\nraise ImportError('broken here')\n")
    code = f"""
        sys.path.insert(0, {str(tmp_path)!r})
        assert warm.gate_torch_stack_import("test")
        warm.import_beside_download(lambda: {{"bytes_total": 8 << 30}})
        warm.wait_for_media_imports("test")
        try:
            import diffusers
        except ImportError as exc:
            print("ERROR", exc, "diffusers" in sys.modules, warm._diffusers_prewarmed)
        print("FINISHED")
    """
    outputs = [
        [line for line in _new_process(code, **{SWITCH: on}).splitlines() if "ERROR" in line]
        for on in ("1", "0")
    ]
    assert outputs[0] == outputs[1] == ["ERROR broken here False False"]


@pytest.mark.parametrize("page", ["images", "video"])
@pytest.mark.parametrize("case", ["broken", "missing", "once"])
def test_a_diffusers_that_cannot_be_imported_ends_the_download(warm, monkeypatch, page, case):
    def prewarm(**kwargs):
        monkeypatch.setattr(torch_warmup, "_diffusers_import_failed", True)
        return False

    monkeypatch.setattr(torch_warmup, "prewarm_diffusers_if_image_models_exist", prewarm)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: case != "missing")
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace() if case == "once" else None)
    stopped = []

    def fetch(
        *args,
        cancel_event = None,
        **kwargs,
    ):
        torch_warmup.wait_for_media_imports("test")
        stopped.append(cancel_event.is_set())
        if cancel_event.is_set():
            raise RuntimeError("Cancelled")
        return "file"

    backend, loads = (_load if page == "images" else _load_video)(monkeypatch, fetch)
    if case == "once":
        assert not any(stopped) and len(loads) == 1 and backend._loading is None
    else:
        assert False not in stopped and loads == []
        assert "diffusers" in backend._loading.error and "Cancelled" not in backend._loading.error


def test_the_plan_reads_the_model_source_and_imports_nothing():
    _new_process("""
        from core.inference import diffusion_fp16_guard as guard, diffusion_speed as speed
        from core.inference.diffusion_families import detect_family

        repos = (
            "black-forest-labs/flux-3-image-klein",
            "Tongyi-MAI/Z-Image-Turbo",
            "black-forest-labs/FLUX.2-klein-4B",
            "Qwen/Qwen-Image-2.1",
        )
        families = [detect_family(repo) for repo in repos]
        assert all(families)

        def answers():
            guard._SUPPORTED.clear()
            return [
                (speed.family_compiles_regionally(f), guard.fp16_promotes_to_fp32(f)) for f in families
            ]

        before = answers()
        assert "diffusers" not in sys.modules
        import diffusers
        assert before == answers()
        print("FINISHED")
    """)


def test_a_source_that_cannot_be_read_asks_the_class(monkeypatch):
    pytest.importorskip("diffusers")
    from core.inference import diffusion_families, diffusion_speed

    monkeypatch.setattr(diffusion_families, "diffusers_model_source", lambda name: None)
    family = diffusion_families.detect_family("Tongyi-MAI/Z-Image-Turbo")
    assert diffusion_speed.family_compiles_regionally(family) is True


@pytest.mark.parametrize(
    "exported, models, want",
    [
        ('_import_structure = {"models": ["Other"]}', "", ""),
        (
            '_import_structure = {"models": ["Net"]}',
            '_import_structure["net"] = ["Net"]',
            "class Net(",
        ),
        ('_import_structure = {"models": ["Net"]}', "from .net import *  # another layout", None),
        ("from ._names import *  # another layout", "", None),
    ],
)
def test_only_a_known_layout_is_answered_from_the_source(
    monkeypatch, tmp_path, exported, models, want
):
    from core.inference import diffusion_families as families

    (tmp_path / "models").mkdir()
    (tmp_path / "__init__.py").write_text(exported)
    (tmp_path / "models" / "__init__.py").write_text(models)
    (tmp_path / "models" / "net.py").write_text("class Net(")
    monkeypatch.delitem(sys.modules, "diffusers", raising = False)
    spec = SimpleNamespace(submodule_search_locations = [str(tmp_path)])
    monkeypatch.setattr(families.importlib.util, "find_spec", lambda name: spec)
    assert families.diffusers_model_source("Net") == want


@pytest.mark.parametrize("path", ["load", "page"])
def test_what_the_load_does_next_runs_after_the_import(warm, monkeypatch, path):
    warm.go_on.set()
    ran = []

    def then():
        ran.append((threading.current_thread().name, list(warm.imports)))

    if path == "load":
        torch_warmup.import_beside_download(lambda: {"bytes_total": 8 * GIB}, then)
    else:
        from core.inference import diffusion_rocm_miopen_db, page_checks_ahead

        monkeypatch.setattr(torch_warmup, "_media_load_started", False)
        monkeypatch.setattr(torch_warmup, "_media_page_opened", True)
        monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
        monkeypatch.setattr(page_checks_ahead, "start_checks", lambda *a: None)
        monkeypatch.setattr(diffusion_rocm_miopen_db, "warm_ahead", lambda **k: False)
        assert torch_warmup.warm_media_imports_on_page_open(to_download = 8 * GIB, then = then)
    torch_warmup.wait_for_media_imports("test")
    assert len(ran) == 1 and ran[0][1][-1] == "done"
    assert ran[0][0] == ("media-download-imports" if path == "load" else "media-page-warm")


def test_nothing_follows_an_import_that_failed(warm, monkeypatch):
    monkeypatch.setattr(
        torch_warmup, "prewarm_diffusers_if_image_models_exist", lambda **kwargs: False
    )
    ran = []
    torch_warmup.import_beside_download(lambda: {"bytes_total": 8 * GIB}, lambda: ran.append(1))
    torch_warmup._media_page_warm_thread.join(10)
    assert ran == []


@pytest.fixture
def beside(monkeypatch):
    """A backend whose imports and kernels beside the download are only written down."""
    from core.inference import (
        diffusion_bg_compile,
        diffusion_patch_backend,
        diffusion_speed,
        page_read_ahead,
        rocm_bf16,
    )

    done = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)
    monkeypatch.setattr(diffusion_patch_backend, "_helpers", lambda: done.append("zoo"))
    monkeypatch.setattr(
        diffusion_bg_compile, "warm_engage_imports", lambda log = None: done.append("fused")
    )
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(page_read_ahead, "_busy", lambda: "")
    monkeypatch.setattr(dmod, "_kick_early_probe_prewarm", lambda fam, target: done.append("int8"))
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda fam, ordinal: SimpleNamespace())
    return SimpleNamespace(backend = backend, done = done)


@pytest.mark.parametrize(
    "case, want",
    [
        ("idle", ["zoo", "fused", "int8"]),
        ("16 bits", ["zoo", "fused"]),
        ("speed off", ["int8"]),
        ("a model is loaded", ["zoo", "fused"]),
        ("a model loads", ["zoo", "fused"]),
        ("chat answers", ["zoo", "fused"]),
        ("radeon", ["zoo", "fused"]),
        ("no GPU", []),
    ],
)
def test_what_runs_beside_the_download(beside, monkeypatch, case, want):
    from core.inference import page_read_ahead, rocm_bf16

    if case == "a model is loaded":
        beside.backend._state = object()
    elif case == "a model loads":
        beside.backend._loading = dmod._LoadingState(repo_id = REPO, base_repo = REPO)
    elif case == "chat answers":

        def busy():
            # The training and chat locks must not be taken under the one that Stop needs.
            assert not beside.backend._load_cancel_lock.locked()
            return "chat needs the PC"

        monkeypatch.setattr(page_read_ahead, "_busy", busy)
    elif case == "radeon":
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: True)
    elif case == "no GPU":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    beside.backend.prepare_beside_download(
        None,
        int8 = case not in ("16 bits", "no GPU"),
        speed_mode = "off" if case == "speed off" else None,
    )
    beside.backend._state = beside.backend._loading = None
    assert beside.done == want
