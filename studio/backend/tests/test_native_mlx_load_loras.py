# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load-time ``loras`` (``load_lora_specs`` + ``expected_load_loras``) on Apple Silicon MLX and native sd.cpp."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Optional

import pytest
from PIL import Image

import core.inference.diffusion_engine_router as router_module
import core.inference.image_gallery as gallery_module
from core.inference import diffusion_families as families
from core.inference import diffusion_lora
from core.inference import mlx_diffusion_backend as mb
from core.inference import mlx_diffusion_routing as routing
from core.inference import sd_cpp_backend as sb
from models.inference import DiffusionGenerateRequest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_openai_images_generations_route import _make_client  # noqa: E402

REPO = "unsloth/Z-Image-Turbo-GGUF"
GGUF = "z-image-turbo-Q4_0.gguf"
BASE = "Tongyi-MAI/Z-Image-Turbo"


class _FakeMlxRuntime:
    def __init__(self) -> None:
        self.builds: list[dict[str, Any]] = []
        self.generates: list[dict[str, Any]] = []
        self.lora_calls: list[list[tuple[str, float]]] = []
        self.freed = 0

    def build(self, model_path: str, *, model_config: str, precision: str, te_bits: Optional[int]):
        self.builds.append(
            dict(
                model_path = model_path,
                model_config = model_config,
                precision = precision,
                te_bits = te_bits,
            )
        )
        return {"model": model_config}

    def cache_text_encodings(self, model: dict[str, Any]) -> None:
        model["cached"] = True

    def supports_guidance(self, model: dict[str, Any]) -> bool:
        return model["model"] == "z-image"

    def apply_loras(self, model: dict[str, Any], loras: list[tuple[str, float]]) -> None:
        self.lora_calls.append(list(loras))
        model["loras"] = list(loras)

    def generate(
        self,
        model: dict[str, Any],
        *,
        prompt: str,
        negative_prompt: Optional[str],
        seed: int,
        steps: int,
        width: int,
        height: int,
        guidance: Optional[float],
        on_step: Any,
    ):
        self.generates.append(
            dict(
                prompt = prompt,
                seed = seed,
                steps = steps,
                width = width,
                height = height,
                loras = list(model.get("loras", [])),
            )
        )
        for step in range(steps):
            on_step(step + 1)
        return Image.new("RGB", (width, height), (seed % 255, 10, 20))

    def free(self) -> None:
        self.freed += 1


class _FallbackDiffusers:
    """Minimal diffusers fallback engine implementing ``load_lora_specs`` + ``expected_load_loras``."""

    def __init__(self, log: list[tuple[str, str]]) -> None:
        self.log = log
        self._state: Any = None
        self.load_kwargs: Optional[dict[str, Any]] = None
        self.seen_loras: list[Any] = []
        self._load_token = 0

    def begin_load(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        self._load_token += 1
        self.log.append(("diffusers", "load"))
        self.load_kwargs = {"repo_id": repo_id, **kwargs}
        specs = tuple(
            (str(lora_id), float(weight))
            for (lora_id, weight) in (kwargs.get("loras") or ())
            if lora_id and float(weight)
        )
        self._state = types.SimpleNamespace(
            repo_id = repo_id,
            base_repo = BASE,
            family = families.detect_family("z-image"),
            load_lora_specs = specs,
        )
        return self.status()

    def load_progress(self) -> dict[str, Any]:
        return {"phase": "ready" if self._state is not None else None}

    def unload(self, **_kwargs: Any) -> dict[str, Any]:
        self.log.append(("diffusers", "unload"))
        self._load_token += 1
        self._state = None
        return self.status()

    def status(self) -> dict[str, Any]:
        if self._state is None:
            return {"loaded": False, "engine": "diffusers", "workflows": []}
        return {
            "loaded": True,
            "engine": "diffusers",
            "repo_id": self._state.repo_id,
            "base_repo": self._state.base_repo,
            "family": "z-image",
            "supports_lora": True,
            "baked_lora_specs": [],
            "load_lora_specs": [
                {"id": lora_id, "weight": weight}
                for (lora_id, weight) in self._state.load_lora_specs
            ],
            "workflows": ["txt2img", "img2img"],
        }

    def generate(
        self,
        *,
        prompt: str,
        width: Optional[int] = 256,
        height: Optional[int] = 256,
        steps: int = 1,
        guidance: float = 0.0,
        seed: Optional[int] = 7,
        batch_size: int = 1,
        init_image: Optional[str] = None,
        workflow: Optional[str] = None,
        strength: Optional[float] = None,
        loras: Optional[list[tuple[str, float]]] = None,
        expected_load: Any = None,
        expected_load_loras: Optional[tuple] = None,
        **_ignored: Any,
    ) -> dict[str, Any]:
        if self._state is None:
            raise RuntimeError(families.DIFFUSION_NOT_LOADED_MSG)
        loaded_id = families.load_identity(self._state.repo_id, self._state.base_repo, "z-image")
        if expected_load is not None and expected_load != loaded_id:
            raise families.DiffusionModelReplacedError(expected_load, loaded_id)
        if expected_load_loras is not None and tuple(
            expected_load_loras
        ) != families.load_lora_signature(self.status()["load_lora_specs"]):
            raise families.DiffusionModelReplacedError(expected_load or loaded_id, loaded_id)
        self.log.append(("diffusers", "generate"))
        self.seen_loras.append(loras)
        w = int(width or 256)
        h = int(height or 256)
        n = max(1, int(batch_size or 1))
        return {
            "images": [Image.new("RGB", (w, h), (1, 2, 3)) for _ in range(n)],
            "seed": int(seed or 7),
            "seeds": [int(seed or 7) + i for i in range(n)],
            "repo_id": self._state.repo_id,
            "workflow": workflow or "txt2img",
        }


class _FakeSdCppCli:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def is_available(self) -> bool:
        return True

    def version(self, **_: Any) -> str:
        return "fake sd-cli"

    def generate(self, files: Any, params: Any, *, output_path: Any, **kw: Any) -> Path:
        self.calls.append((files, params, kw))
        Image.new("RGB", (64, 64), (10, 20, 30)).save(output_path)
        return Path(output_path)


def _stub_lora_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Any]:
    lora_root = tmp_path / "loras"
    lora_root.mkdir(exist_ok = True)
    seen: list[Any] = []

    def _resolve(
        specs: list[tuple[str, float]],
        *,
        family: Optional[str] = None,
        hf_token: Optional[str] = None,
        cancel_event: Any = None,
    ) -> list[diffusion_lora.ResolvedLora]:
        del hf_token, cancel_event
        seen.append((list(specs), family))
        out = []
        for lora_id, weight in specs:
            alias = diffusion_lora.sanitize_alias(lora_id)
            path = lora_root / f"{alias}.safetensors"
            if not path.exists():
                path.write_bytes(b"safetensors")
            out.append(
                diffusion_lora.ResolvedLora(lora_id, alias, str(path), "safetensors", weight)
            )
        return out

    monkeypatch.setattr(diffusion_lora, "resolve_specs", _resolve)
    return seen


def _wait_mlx_ready(backend: mb.MlxDiffusionBackend, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        progress = backend.load_progress()
        if progress["phase"] == "ready":
            return
        if progress["phase"] == "error":
            raise AssertionError(f"MLX load failed: {progress}")
        time.sleep(0.01)
    raise AssertionError(f"MLX load timed out: {backend.load_progress()}")


def _wait_sd_cpp_ready(backend: sb.SdCppDiffusionBackend, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        progress = backend.load_progress()
        if progress["phase"] == "ready" and backend._state is not None:
            return
        if progress["phase"] == "error":
            raise AssertionError(f"sd.cpp load failed: {progress}")
        time.sleep(0.01)
    raise AssertionError(f"sd.cpp load timed out: {backend.load_progress()}")


def _build_mlx_rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    gguf_path = tmp_path / "hub" / "snapshots" / "abc123" / GGUF
    gguf_path.parent.mkdir(parents = True, exist_ok = True)
    gguf_path.write_bytes(b"GGUF" + b"\0" * 64)
    base_dir = tmp_path / "base"
    for sub in ("text_encoder", "tokenizer", "vae"):
        (base_dir / sub).mkdir(parents = True, exist_ok = True)

    monkeypatch.setattr(mb, "fetch_gguf", lambda *a, **k: str(gguf_path))
    monkeypatch.setattr(mb, "fetch_base_snapshot", lambda *a, **k: str(base_dir))
    monkeypatch.setattr(
        mb, "resolve_variant_base", lambda *a, fallback, **k: fallback, raising = False
    )

    def _convert(
        gguf: str,
        out_dir: Path,
        *,
        dense_bits: int,
        progress: Any = None,
        **_: Any,
    ):
        del dense_bits
        out = Path(out_dir) / "transformer"
        out.mkdir(parents = True, exist_ok = True)
        (out / "0.safetensors").write_bytes(b"x" * 8)
        (out / "unsloth_mlx_convert.json").write_text(
            json.dumps({"source": {"size": Path(gguf).stat().st_size}, "bytes": 8})
        )
        if progress:
            progress(1, 1)
        return {"n_out_tensors": 1}

    monkeypatch.setattr(mb.convert, "convert_gguf_to_mflux", _convert)
    monkeypatch.setattr(
        mb.convert,
        "conversion_complete",
        lambda d, **_k: (Path(d) / "transformer" / "0.safetensors").exists(),
    )
    monkeypatch.setattr(
        mb.convert,
        "cache_dir_for",
        lambda _repo, rev, fn, *, dense_bits, **_: tmp_path / "cache" / f"{rev}-{fn}-d{dense_bits}",
    )
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_PRECISION", "fp16")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_TE_BITS", "4")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", "4")
    monkeypatch.delenv(routing.COEXIST_ENV, raising = False)
    monkeypatch.setattr(families, "family_pipeline_available", lambda _f: True)

    runtime = _FakeMlxRuntime()
    mlx = mb.MlxDiffusionBackend(runtime_factory = lambda: runtime)
    log: list[tuple[str, str]] = []
    diffusers = _FallbackDiffusers(log)
    fit = {"coexist": False}
    routed = routing.RoutedMlxEngine(
        mlx_factory = lambda: mlx,
        diffusers_factory = lambda: diffusers,
        budget_fn = lambda: 32 * 1024**3,
        capabilities_fn = lambda _fam: {"workflows": ["txt2img", "img2img"]},
        poll_s = 0.01,
    )
    monkeypatch.setattr(routed, "_engines_fit_together", lambda: fit["coexist"])
    return types.SimpleNamespace(
        routed = routed,
        mlx = mlx,
        runtime = runtime,
        diffusers = diffusers,
        log = log,
        fit = fit,
    )


def _build_sd_cpp_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cli = _FakeSdCppCli()
    backend = sb.SdCppDiffusionBackend(engine = cli)
    gguf_file = tmp_path / "z.gguf"
    vae_file = tmp_path / "vae.safetensors"
    llm_file = tmp_path / "llm.safetensors"
    for p in (gguf_file, vae_file, llm_file):
        p.write_bytes(b"weights")
    monkeypatch.setattr(backend, "_resolve_engine", lambda: cli)
    monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
    monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
    monkeypatch.setattr(
        backend,
        "_fetch_assets",
        lambda *a, **k: {
            "diffusion_model": str(gguf_file),
            "vae": str(vae_file),
            "llm": str(llm_file),
        },
    )
    monkeypatch.setattr(
        sb, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cpu")
    )
    return backend, cli


def _png_data_url() -> str:
    import base64
    import io

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (100, 110, 120)).save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _stub_gallery(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    saved: dict[str, dict[str, Any]] = {}

    def _save(image: Any, meta: dict[str, Any]) -> dict[str, Any]:
        del image
        image_id = f"img-{len(saved)}"
        entry = {
            **meta,
            "id": image_id,
            "url": f"/api/inference/images/gallery/{image_id}/file",
            "created_at": meta.get("created_at") or "2026-12-17T00:00:00Z",
        }
        saved[image_id] = entry
        return entry

    def _save_many(items: list[tuple[Any, dict[str, Any]]]) -> list[dict[str, Any]]:
        return [_save(img, meta) for img, meta in items]

    monkeypatch.setattr(gallery_module, "save", _save)
    monkeypatch.setattr(gallery_module, "save_many", _save_many)
    monkeypatch.setattr(gallery_module, "image_b64", lambda i: "QUJD" if i in saved else None)
    return saved


def test_routed_mlx_load_with_loras_keeps_adapters_and_stays_on_mlx(monkeypatch, tmp_path):
    from routes.inference import _generate_diffusion_image_core

    _stub_lora_resolution(monkeypatch, tmp_path)
    saved = _stub_gallery(monkeypatch)
    rig = _build_mlx_rig(monkeypatch, tmp_path)
    monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: rig.routed)

    rig.routed.begin_load(
        REPO,
        gguf_filename = GGUF,
        model_kind = "gguf",
        local_files_only = True,
        loras = [("tarot-lora", 0.8), ("off-lora", 0.0)],
    )
    _wait_mlx_ready(rig.mlx)

    status = rig.routed.status()
    assert status["load_lora_specs"] == [{"id": "tarot-lora", "weight": 0.8}]

    resp = asyncio.run(
        _generate_diffusion_image_core(
            DiffusionGenerateRequest(
                prompt = "trtcrd a sloth",
                seed = 7,
                steps = 1,
                width = 256,
                height = 256,
            )
        )
    )
    assert rig.log == [], "omitted loras with expected_load_loras must not fall back to diffusers"
    assert rig.routed.status()["engine_routing"]["last_served_by"] == "mlx"
    assert len(rig.runtime.lora_calls) == 1
    assert rig.runtime.lora_calls[0][0][1] == pytest.approx(0.8)
    assert rig.runtime.lora_calls[0][0][0].endswith("tarot-lora.safetensors")
    assert resp.images[0].loras == ["tarot-lora:0.8"]
    assert len(saved) == 1

    # Explicit [] clears the load's adapters for that request while staying on MLX.
    resp_clear = asyncio.run(
        _generate_diffusion_image_core(
            DiffusionGenerateRequest(
                prompt = "a plain sloth",
                seed = 8,
                steps = 1,
                width = 256,
                height = 256,
                loras = [],
            )
        )
    )
    assert rig.log == []
    assert rig.runtime.lora_calls[-1] == []
    assert resp_clear.images[0].loras == []


def test_routed_mlx_coexist_returns_to_mlx_after_diffusers_fallback_on_lora_load(
    monkeypatch, tmp_path
):
    from routes.inference import _generate_diffusion_image_core

    _stub_lora_resolution(monkeypatch, tmp_path)
    _stub_gallery(monkeypatch)
    rig = _build_mlx_rig(monkeypatch, tmp_path)
    rig.fit["coexist"] = True
    monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: rig.routed)

    rig.routed.begin_load(
        REPO,
        gguf_filename = GGUF,
        model_kind = "gguf",
        local_files_only = True,
        loras = [("tarot-lora", 0.8)],
    )
    _wait_mlx_ready(rig.mlx)

    # One img2img request loads diffusers alongside MLX; status() now reads diffusers.status().
    asyncio.run(
        _generate_diffusion_image_core(
            DiffusionGenerateRequest(
                prompt = "edit sloth",
                seed = 1,
                steps = 1,
                width = 256,
                height = 256,
                init_image = _png_data_url(),
                strength = 0.5,
            )
        )
    )
    assert rig.routed.status()["engine_routing"]["resident"] == ["mlx", "diffusers"]
    assert rig.diffusers.seen_loras == [[("tarot-lora", 0.8)]]
    rig.log.clear()

    # Subsequent plain txt2img with omitted loras carries expected_load_loras=(('tarot-lora', 0.8),)
    # and must return to MLX rather than being blocked as "the expected_load_loras option".
    asyncio.run(
        _generate_diffusion_image_core(
            DiffusionGenerateRequest(
                prompt = "trtcrd back on mlx",
                seed = 2,
                steps = 1,
                width = 256,
                height = 256,
            )
        )
    )
    assert rig.log == []
    assert rig.routed.status()["engine_routing"]["last_served_by"] == "mlx"
    assert len(rig.runtime.generates) == 1
    assert rig.runtime.generates[0]["loras"][0][1] == pytest.approx(0.8)


def test_openai_v1_images_and_chat_tool_keep_deployed_loras_on_mlx_and_sd_cpp(
    monkeypatch, tmp_path
):
    from core.inference.generate_image_tool import _build_request, chat_loras
    from routes.inference import _generate_diffusion_image_core

    _stub_lora_resolution(monkeypatch, tmp_path)
    _stub_gallery(monkeypatch)

    # 1. RoutedMlxEngine + MlxDiffusionBackend
    rig = _build_mlx_rig(monkeypatch, tmp_path)
    monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: rig.routed)
    rig.routed.begin_load(
        REPO,
        gguf_filename = GGUF,
        model_kind = "gguf",
        local_files_only = True,
        loras = [("tarot-lora", 0.75)],
    )
    _wait_mlx_ready(rig.mlx)

    mlx_offers = chat_loras(rig.routed.status())
    assert any(o.id == "tarot-lora" for o in mlx_offers)
    tool_req = _build_request({}, "trtcrd a sloth", rig.routed.status())
    assert tool_req.loras is None
    asyncio.run(_generate_diffusion_image_core(tool_req))
    assert rig.runtime.generates[-1]["loras"][0][1] == pytest.approx(0.75)

    cli_mlx, _, _ = _make_client(rig.routed)
    v1_mlx = cli_mlx.post(
        "/v1/images/generations",
        json = {"prompt": "trtcrd via openai sdk", "size": "256x256", "response_format": "b64_json"},
    )
    assert v1_mlx.status_code == 200, v1_mlx.text
    assert rig.log == []
    assert len(rig.runtime.generates) == 2
    assert rig.runtime.generates[-1]["loras"][0][1] == pytest.approx(0.75)

    # 2. SdCppDiffusionBackend (CPU / Metal / Vulkan)
    sd_backend, sd_cli = _build_sd_cpp_backend(monkeypatch, tmp_path)
    monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: sd_backend)
    sd_backend.begin_load(
        REPO,
        gguf_filename = GGUF,
        model_kind = "gguf",
        local_files_only = True,
        loras = [("tarot-lora", 0.65), ("zero", 0.0)],
    )
    _wait_sd_cpp_ready(sd_backend)
    assert sd_backend.status()["load_lora_specs"] == [{"id": "tarot-lora", "weight": 0.65}]

    sd_offers = chat_loras(sd_backend.status())
    assert any(o.id == "tarot-lora" for o in sd_offers)
    sd_tool_req = _build_request({}, "trtcrd on cpu", sd_backend.status())
    asyncio.run(_generate_diffusion_image_core(sd_tool_req))
    assert "<lora:tarot-lora:0.65>" in sd_cli.calls[-1][1].prompt

    cli_sd, _, _ = _make_client(sd_backend)
    v1_sd = cli_sd.post(
        "/v1/images/generations",
        json = {"prompt": "trtcrd native v1", "size": "256x256", "response_format": "b64_json"},
    )
    assert v1_sd.status_code == 200, v1_sd.text
    assert "<lora:tarot-lora:0.65>" in sd_cli.calls[-1][1].prompt

    v1_sd_clear = cli_sd.post(
        "/v1/images/generations",
        json = {
            "prompt": "plain native v1",
            "size": "256x256",
            "loras": [],
            "response_format": "b64_json",
        },
    )
    assert v1_sd_clear.status_code == 200, v1_sd_clear.text
    assert "<lora:" not in sd_cli.calls[-1][1].prompt


def test_same_model_reload_with_other_loras_retries_on_mlx_and_sd_cpp(monkeypatch, tmp_path):
    from routes.inference import _generate_diffusion_image_core

    _stub_lora_resolution(monkeypatch, tmp_path)
    _stub_gallery(monkeypatch)

    # 1. RoutedMlxEngine / MlxDiffusionBackend same-model LoRA swap between status() and slot
    rig = _build_mlx_rig(monkeypatch, tmp_path)
    monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: rig.routed)
    rig.routed.begin_load(
        REPO,
        gguf_filename = GGUF,
        model_kind = "gguf",
        local_files_only = True,
        loras = None,
    )
    _wait_mlx_ready(rig.mlx)

    import functools

    real_mlx_generate = rig.mlx.generate
    swapped_mlx = {"done": False}

    @functools.wraps(real_mlx_generate)
    def _swap_before_mlx_slot(**kwargs: Any) -> dict[str, Any]:
        if not swapped_mlx["done"]:
            swapped_mlx["done"] = True
            rig.mlx._state.load_lora_specs = (("tarot-lora", 0.8),)
        return real_mlx_generate(**kwargs)

    monkeypatch.setattr(rig.mlx, "generate", _swap_before_mlx_slot)
    resp_mlx = asyncio.run(
        _generate_diffusion_image_core(
            DiffusionGenerateRequest(
                prompt = "trtcrd after reload",
                seed = 11,
                steps = 1,
                width = 256,
                height = 256,
            )
        )
    )
    assert resp_mlx.images[0].loras == ["tarot-lora:0.8"]
    assert len(rig.runtime.generates) == 1
    assert rig.runtime.generates[0]["loras"][0][1] == pytest.approx(0.8)

    # 2. SdCppDiffusionBackend same-model LoRA swap between status() and slot
    sd_backend, sd_cli = _build_sd_cpp_backend(monkeypatch, tmp_path)
    monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: sd_backend)
    sd_backend.begin_load(
        REPO,
        gguf_filename = GGUF,
        model_kind = "gguf",
        local_files_only = True,
        loras = None,
    )
    _wait_sd_cpp_ready(sd_backend)

    real_sd_generate_impl = sd_backend._generate_impl
    swapped_sd = {"done": False}

    @functools.wraps(real_sd_generate_impl)
    def _swap_before_sd_slot(**kwargs: Any) -> dict[str, Any]:
        if not swapped_sd["done"]:
            swapped_sd["done"] = True
            sd_backend._state = sb.replace(
                sd_backend._state, load_lora_specs = (("tarot-lora", 0.9),)
            )
        return real_sd_generate_impl(**kwargs)

    monkeypatch.setattr(sd_backend, "_generate_impl", _swap_before_sd_slot)
    resp_sd = asyncio.run(
        _generate_diffusion_image_core(
            DiffusionGenerateRequest(
                prompt = "trtcrd sd reload",
                seed = 12,
                steps = 1,
                width = 256,
                height = 256,
            )
        )
    )
    assert resp_sd.images[0].loras == ["tarot-lora:0.9"]
    assert len(sd_cli.calls) == 1
    assert "<lora:tarot-lora:0.9>" in sd_cli.calls[0][1].prompt
