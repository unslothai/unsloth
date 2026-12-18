# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image-to-3D routes and engine helpers: spec shape, error mapping, GLB assembly.

Everything here runs without torch extras, without the SF3D weights and without a GPU:
the heavy imports live inside engine functions, so only the pure helpers and the route
wiring are exercised. The fake engine covers the ThreeDError to HTTP-status mapping.
"""

from __future__ import annotations

import hashlib
import io
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.inference.three_d as three_d
import routes.three_d as three_d_routes
from auth.authentication import get_current_subject
from hub.dependencies import get_request_hf_token
from routes import three_d_router
from utils.third_party_source import SF3D_SOURCE

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _png_bytes() -> bytes:
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format = "PNG")
    return buf.getvalue()


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(three_d_routes.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-subject"
    # The generate route resolves the caller's HF token through the request-scoped dependency;
    # tests pin it to a fixed string instead of exercising the ambient-token probe.
    app.dependency_overrides[get_request_hf_token] = lambda: "test-hf-token"
    return TestClient(app)


class _FakeEngine:
    """Stands in for the real engine; raises whatever the test told it to raise."""

    def __init__(
        self,
        result: bytes = b"",
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error
        self.calls: list = []

    def generate_glb(
        self,
        image,
        hf_token = None,
    ) -> bytes:
        self.calls.append((image, hf_token))
        if self._error is not None:
            raise self._error
        return self._result


def test_sf3d_source_spec_shape() -> None:
    assert SF3D_SOURCE.package == "sf3d"
    assert re.fullmatch(r"[0-9a-f]{40}", SF3D_SOURCE.revision)
    assert SF3D_SOURCE.archive_url is not None
    assert SF3D_SOURCE.revision in SF3D_SOURCE.archive_url
    assert SF3D_SOURCE.required_files, "required_files must not be empty"
    for relative in SF3D_SOURCE.required_files:
        assert relative.startswith("sf3d/"), relative
    assert _SHA256_RE.fullmatch(SF3D_SOURCE.source_tree_digest or "")
    assert _SHA256_RE.fullmatch(SF3D_SOURCE.runtime_tree_digest or "")
    assert SF3D_SOURCE.generated_files == (("sf3d/__init__.py", ""),)


def test_dependency_remedy_names_every_missing_package() -> None:
    missing = [("trimesh", "trimesh", "mesh"), ("rembg", "rembg", "background removal")]
    remedy = three_d.three_d_dependency_remedy(missing)
    assert remedy == "pip install trimesh rembg"


def test_missing_dependencies_entries_are_triples() -> None:
    missing = three_d.missing_three_d_dependencies()
    assert isinstance(missing, list)
    for entry in missing:
        assert len(entry) == 3
        assert all(isinstance(part, str) and part for part in entry)


def test_tets_gate_rejects_unshipped_resolutions(tmp_path) -> None:
    runtime = tmp_path / "runtime-v1"
    runtime.mkdir()
    with pytest.raises(three_d.ThreeDSetupError) as caught:
        three_d._tets_override_path(runtime, 128)
    assert str(three_d.SF3D_TETS_RESOLUTION) in str(caught.value)


def test_tets_cache_hit_skips_download(tmp_path, monkeypatch) -> None:
    runtime = tmp_path / "runtime-v1"
    runtime.mkdir()
    tets_dir = tmp_path / "tets"
    tets_dir.mkdir()
    payload = b"fake tets grid"
    (tets_dir / f"{three_d.SF3D_TETS_RESOLUTION}_tets.npz").write_bytes(payload)
    monkeypatch.setattr(three_d, "SF3D_TETS_SHA256", hashlib.sha256(payload).hexdigest())

    def _fail_download(*args, **kwargs):
        raise AssertionError("the verified cache hit must not download")

    monkeypatch.setattr("urllib.request.urlretrieve", _fail_download)
    path = three_d._tets_override_path(runtime, three_d.SF3D_TETS_RESOLUTION)
    assert path == tets_dir / f"{three_d.SF3D_TETS_RESOLUTION}_tets.npz"


def test_router_is_exported_with_expected_paths() -> None:
    paths = {route.path for route in three_d_router.routes}
    assert paths == {"/three-d/status", "/three-d/generate"}


def test_status_route_reports_engine_state() -> None:
    response = _client().get("/three-d/status")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == three_d.SF3D_REPOSITORY
    assert body["loaded"] is False
    assert isinstance(body["missing_dependencies"], list)


def test_generate_rejects_empty_upload() -> None:
    response = _client().post("/three-d/generate", files = {"file": ("a.png", b"", "image/png")})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_generate_rejects_non_image() -> None:
    response = _client().post(
        "/three-d/generate",
        files = {"file": ("a.png", b"this is not an image", "image/png")},
    )
    assert response.status_code == 400
    assert "image" in response.json()["detail"].lower()


def test_generate_rejects_oversized_upload(monkeypatch) -> None:
    monkeypatch.setattr(three_d_routes, "THREE_D_INPUT_IMAGE_MAX_BYTES", 8)
    response = _client().post(
        "/three-d/generate",
        files = {"file": ("a.png", b"x" * 32, "image/png")},
    )
    assert response.status_code == 400
    assert "too large" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (three_d.ThreeDSetupError("setup"), 503),
        (three_d.ThreeDModelAccessError("gated"), 403),
        (three_d.ThreeDGenerationError("empty mesh"), 422),
    ],
)
def test_generate_maps_engine_errors(monkeypatch, error, status) -> None:
    fake = _FakeEngine(error = error)
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)
    response = _client().post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == status
    assert response.json()["detail"] == error.detail


def test_generate_returns_glb_bytes(monkeypatch) -> None:
    payload = b"glTF" + b"\x00" * 20
    fake = _FakeEngine(result = payload)
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)
    response = _client().post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "model/gltf-binary"
    assert response.headers["content-disposition"] == 'attachment; filename="mesh.glb"'
    assert response.content == payload


def test_build_colored_glb_roundtrip() -> None:
    trimesh = pytest.importorskip("trimesh")
    import numpy as np

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    # Inward-facing tetrahedron matching MarchingTetrahedraHelper output (negative signed volume).
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]], dtype = np.uint8)

    data = three_d.build_colored_glb(vertices, faces, colors)
    assert data[:4] == b"glTF"

    reloaded = trimesh.load(io.BytesIO(data), file_type = "glb", force = "mesh")
    assert reloaded.vertices.shape[0] == 4
    assert reloaded.faces.shape[0] == 4
    assert reloaded.visual.vertex_colors is not None
    # Outward-facing winding after mesh.invert() gives positive signed volume.
    assert reloaded.volume > 0
    # SF3D +Z up (0, 0, 1) rotates to glTF +Y up (0, 1, 0).
    assert np.any(np.all(np.isclose(reloaded.vertices, [0.0, 1.0, 0.0], atol = 1e-5), axis = 1))


def _fake_transformers(monkeypatch, *, with_pruning: bool, with_head_mask: bool):
    """Installs a minimal transformers stand-in so the shims run without the real package."""
    import sys
    import types

    pytorch_utils = types.ModuleType("transformers.pytorch_utils")
    if with_pruning:
        pytorch_utils.find_pruneable_heads_and_indices = lambda *a, **k: "original"

    class PreTrainedModel:
        pass

    if with_head_mask:
        PreTrainedModel.get_head_mask = lambda self, *a, **k: "original"

    package = types.ModuleType("transformers")
    package.pytorch_utils = pytorch_utils
    package.PreTrainedModel = PreTrainedModel
    monkeypatch.setitem(sys.modules, "transformers", package)
    monkeypatch.setitem(sys.modules, "transformers.pytorch_utils", pytorch_utils)
    return pytorch_utils, PreTrainedModel


def test_pruning_shim_adds_missing_helper(monkeypatch) -> None:
    pytorch_utils, _ = _fake_transformers(monkeypatch, with_pruning = False, with_head_mask = True)
    three_d._shim_transformers_pruning_helper()
    helper = pytorch_utils.find_pruneable_heads_and_indices
    with pytest.raises(three_d.ThreeDSetupError):
        helper({0}, 4, 8, set())


def test_pruning_shim_keeps_existing_helper(monkeypatch) -> None:
    pytorch_utils, _ = _fake_transformers(monkeypatch, with_pruning = True, with_head_mask = True)
    three_d._shim_transformers_pruning_helper()
    assert pytorch_utils.find_pruneable_heads_and_indices() == "original"


def test_head_mask_shim_returns_one_none_per_layer(monkeypatch) -> None:
    _, model_class = _fake_transformers(monkeypatch, with_pruning = True, with_head_mask = False)
    three_d._shim_transformers_head_mask()
    assert model_class().get_head_mask(None, 3) == [None, None, None]
    with pytest.raises(three_d.ThreeDSetupError):
        model_class().get_head_mask(object(), 3)


def test_head_mask_shim_keeps_existing_method(monkeypatch) -> None:
    _, model_class = _fake_transformers(monkeypatch, with_pruning = True, with_head_mask = True)
    three_d._shim_transformers_head_mask()
    assert model_class().get_head_mask(None, 3) == "original"


def test_rembg_session_is_a_method_not_shadowed_by_an_attribute() -> None:
    # A same-named instance attribute once hid the method and made every opaque image fail.
    engine = three_d.StableFast3DEngine()
    assert callable(engine._rembg_session)


def test_generate_glb_wraps_unexpected_errors(monkeypatch) -> None:
    engine = three_d.StableFast3DEngine()

    def boom(image, hf_token = None):
        raise AttributeError("no attribute 'x'")

    monkeypatch.setattr(engine, "_generate_glb", boom)
    with pytest.raises(three_d.ThreeDGenerationError) as caught:
        engine.generate_glb(object())
    assert "AttributeError" in caught.value.detail
    assert "no attribute 'x'" in caught.value.detail


def test_generate_glb_passes_three_d_errors_through(monkeypatch) -> None:
    engine = three_d.StableFast3DEngine()
    original = three_d.ThreeDSetupError("setup failed")

    def fail(image, hf_token = None):
        raise original

    monkeypatch.setattr(engine, "_generate_glb", fail)
    with pytest.raises(three_d.ThreeDSetupError) as caught:
        engine.generate_glb(object())
    assert caught.value is original


def test_status_includes_repo_id() -> None:
    # account_access.resident_components reads status["repo_id"]; keep it alongside "model".
    status = three_d.StableFast3DEngine().status()
    assert status["repo_id"] == three_d.SF3D_REPOSITORY
    assert status["model"] == three_d.SF3D_REPOSITORY


def test_generate_passes_request_hf_token(monkeypatch) -> None:
    # The route resolves the caller's token through get_request_hf_token and must forward
    # exactly what the dependency returned, sentinel and all.
    payload = b"glTF-fake"
    fake = _FakeEngine(result = payload)
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)
    client = _client()
    response = client.post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 200
    assert fake.calls[-1][1] == "test-hf-token"


def test_generate_authorizes_managed_accounts(monkeypatch) -> None:
    # On multi-account installs every managed caller is checked against the weights repo
    # with their request-scoped HF token, even when the model is already resident.
    from fastapi import HTTPException
    from hub.services.models import account_access

    payload = b"glTF-fake"
    fake = _FakeEngine(result = payload)
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)

    calls: list = []
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(
        account_access,
        "require_model_access",
        lambda reference, hf_token = None: calls.append((reference, hf_token)),
    )
    client = _client()
    response = client.post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 200
    assert calls == [(three_d.SF3D_REPOSITORY, "test-hf-token")]

    def deny(reference, hf_token = None) -> None:
        raise HTTPException(status_code = 403, detail = "not visible to this account")

    monkeypatch.setattr(account_access, "require_model_access", deny)
    response = client.post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 403

    # Owner installs skip the check entirely.
    monkeypatch.setattr(account_access, "managed_account", lambda: False)
    monkeypatch.setattr(
        account_access,
        "require_model_access",
        lambda reference, hf_token = None: calls.append((reference, hf_token)),
    )
    response = client.post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 200
    assert len(calls) == 1


def test_generate_preserves_409_arbiter_refusals(monkeypatch) -> None:
    from fastapi import HTTPException
    from core.inference.gpu_arbiter import (
        GpuBusyForAnotherAccountError,
        MultiModelAlwaysRefusal,
    )

    busy_http = HTTPException(
        status_code = 409,
        detail = {"error": "gpu_busy", "message": "busy", "retry_after": 15},
        headers = {"Retry-After": "15"},
    )
    fake = _FakeEngine(error = busy_http)
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)
    response = _client().post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 409
    assert response.headers.get("retry-after") == "15"

    fake = _FakeEngine(error = MultiModelAlwaysRefusal("always", kind = "chat"))
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)
    response = _client().post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 409
    assert response.headers.get("x-unsloth-refusal") == "multi-model-always"

    fake = _FakeEngine(error = GpuBusyForAnotherAccountError("chat", 1))
    monkeypatch.setattr(three_d, "get_engine", lambda: fake)
    response = _client().post(
        "/three-d/generate", files = {"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert response.status_code == 409


def test_decode_image_rejects_non_image() -> None:
    with pytest.raises(three_d_routes._ThreeDDecodeError) as caught:
        three_d_routes._decode_image(b"not an image")
    assert "not a readable image" in str(caught.value)


def test_decode_image_rejects_truncated_data() -> None:
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), "white").save(buf, format = "PNG")
    data = buf.getvalue()
    with pytest.raises(three_d_routes._ThreeDDecodeError) as caught:
        three_d_routes._decode_image(data[: len(data) // 2])
    assert "could not be decoded" in str(caught.value)


def test_generate_serializes_concurrent_calls(monkeypatch) -> None:
    # Two callers must queue on the shared engine instead of overlapping their GPU work.
    import threading

    engine = three_d.StableFast3DEngine()
    state = {"active": 0, "max_active": 0}
    lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    def slow_generate(image, hf_token = None):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            is_first = not first_entered.is_set()
        if is_first:
            first_entered.set()
            release_first.wait(timeout = 2.0)
        with lock:
            state["active"] -= 1
        return b"glTF-fake"

    monkeypatch.setattr(engine, "_generate_glb", slow_generate)
    results: list = []
    first = threading.Thread(target = lambda: results.append(engine.generate_glb(object())))
    second = threading.Thread(target = lambda: results.append(engine.generate_glb(object())))
    first.start()
    assert first_entered.wait(timeout = 2.0)
    second.start()
    # Give thread 2 a moment to block on _generate_lock before releasing thread 1.
    second.join(timeout = 0.05)
    assert second.is_alive()
    release_first.set()
    first.join(timeout = 2.0)
    second.join(timeout = 2.0)

    assert state["max_active"] == 1
    assert len(results) == 2


def test_unload_is_safe_when_never_loaded() -> None:
    engine = three_d.StableFast3DEngine()
    engine.unload()
    assert engine.is_loaded is False
    assert engine.device is None


def test_unload_drops_a_loaded_model() -> None:
    engine = three_d.StableFast3DEngine()
    engine._model = object()
    engine._device = "cpu"
    engine.unload()
    assert engine.is_loaded is False
    assert engine.device is None


def test_download_weights_preserves_anonymous_false_sentinel(monkeypatch) -> None:
    import huggingface_hub

    captured: list = []

    def fake_snapshot_download(repo_id, **kwargs):
        captured.append((repo_id, kwargs))
        return "/tmp/fake-weights"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert three_d._download_weights(False) == "/tmp/fake-weights"
    assert captured == [
        (
            three_d.SF3D_REPOSITORY,
            {
                "allow_patterns": [three_d.SF3D_CONFIG_NAME, three_d.SF3D_WEIGHT_NAME],
                "token": False,
            },
        )
    ]


def test_load_claims_gpu_on_non_cpu_and_releases_on_to_failure(monkeypatch, tmp_path) -> None:
    import sys
    import types
    from core.inference import gpu_arbiter
    from utils import third_party_source

    class _FakeModel:
        def __init__(self, fail_to: bool = False) -> None:
            self._fail_to = fail_to
            self.moved_to = None
            self.eval_called = False

        def to(self, device: str):
            if self._fail_to:
                raise RuntimeError("CUDA out of memory")
            self.moved_to = device
            return self

        def eval(self):
            self.eval_called = True
            return self

    monkeypatch.setattr(three_d, "missing_three_d_dependencies", lambda: [])
    monkeypatch.setattr(third_party_source, "ensure_stable_fast_3d_source", lambda: tmp_path)
    monkeypatch.setattr(three_d, "_stub_missing_compiled_extensions", lambda: None)
    monkeypatch.setattr(three_d, "_shim_transformers_pruning_helper", lambda: None)
    monkeypatch.setattr(three_d, "_shim_transformers_head_mask", lambda: None)
    monkeypatch.setattr(three_d, "_patch_marching_tets", lambda system, runtime: None)
    monkeypatch.setattr(three_d, "_download_weights", lambda token: str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    events: list = []
    monkeypatch.setattr(
        gpu_arbiter, "acquire_for_request", lambda owner: events.append(("acquire", owner))
    )
    monkeypatch.setattr(gpu_arbiter, "release", lambda owner: events.append(("release", owner)))

    def _install_system(model):
        fake_system = types.SimpleNamespace(
            SF3D = types.SimpleNamespace(from_pretrained = lambda *a, **k: model)
        )
        monkeypatch.setattr(
            third_party_source, "import_sf3d_module", lambda name, runtime: fake_system
        )

    # MPS claims THREE_D just like CUDA.
    _install_system(_FakeModel(fail_to = False))
    monkeypatch.setattr(three_d, "pick_device", lambda: "mps")
    engine = three_d.StableFast3DEngine()
    loaded = engine._load(None)
    assert loaded.moved_to == "mps"
    assert loaded.eval_called is True
    assert events == [("acquire", gpu_arbiter.THREE_D)]

    # Failure in model.to(device) releases THREE_D and maps to ThreeDSetupError (503).
    events.clear()
    _install_system(_FakeModel(fail_to = True))
    monkeypatch.setattr(three_d, "pick_device", lambda: "cuda")
    engine = three_d.StableFast3DEngine()
    with pytest.raises(three_d.ThreeDSetupError) as caught:
        engine._load(None)
    assert "CUDA out of memory" in caught.value.detail
    assert events == [("acquire", gpu_arbiter.THREE_D), ("release", gpu_arbiter.THREE_D)]

    # CPU skips the arbiter claim.
    events.clear()
    _install_system(_FakeModel(fail_to = False))
    monkeypatch.setattr(three_d, "pick_device", lambda: "cpu")
    engine = three_d.StableFast3DEngine()
    engine._load(None)
    assert events == []


def test_gpu_arbiter_registers_three_d_evictor() -> None:
    # The engine's unload() and the arbiter's THREE_D owner keep 3D generation out of
    # training's way; THREE_D stays evictable under Always until full residency wiring lands.
    from core.inference import gpu_arbiter
    assert gpu_arbiter.THREE_D in gpu_arbiter._EVICTORS
    assert gpu_arbiter.THREE_D not in gpu_arbiter._KEPT_UNDER_ALWAYS


def test_srgb_to_linear_darkens_midtones() -> None:
    np = pytest.importorskip("numpy")

    linear = three_d._srgb_to_linear(np.array([0.0, 0.5, 1.0], dtype = np.float32))
    assert np.isclose(linear[0], 0.0, atol = 1e-6)
    assert np.isclose(linear[1], 0.214041, atol = 1e-4)
    assert np.isclose(linear[2], 1.0, atol = 1e-6)


def test_subdivide_mesh_midpoint_quadruples_faces() -> None:
    pytest.importorskip("trimesh")
    np = pytest.importorskip("numpy")

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    sub_verts, sub_faces = three_d._subdivide_mesh_midpoint(vertices, faces)
    assert sub_faces.shape == (16, 3)
    assert sub_verts.shape[0] > vertices.shape[0]


def test_rasterize_uv_triangles_and_dilate_seams() -> None:
    np = pytest.importorskip("numpy")

    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype = np.float32)
    faces = np.array([[0, 1, 2]], dtype = np.int64)
    tri_idx, bary = three_d._rasterize_uv_triangles(uvs, faces, resolution = 32)
    mask = tri_idx >= 0
    assert mask.any()
    assert not mask.all()
    assert np.allclose(bary[mask].sum(axis = -1), 1.0, atol = 1e-4)

    img = np.zeros((32, 32, 3), dtype = np.float32)
    img[mask] = np.array([1.0, 0.5, 0.25], dtype = np.float32)
    padded = three_d._dilate_uv_seams(img, mask, iterations = 2)
    assert (padded.sum(axis = -1) > 0).sum() > mask.sum()


def test_build_colored_glb_with_normals_and_pbr() -> None:
    trimesh = pytest.importorskip("trimesh")
    np = pytest.importorskip("numpy")

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    colors = np.array([[200, 40, 20], [20, 200, 40], [20, 40, 200], [200, 200, 40]], dtype = np.uint8)
    normals = three_d._compute_vertex_normals(vertices, faces)

    data = three_d.build_colored_glb(
        vertices,
        faces,
        colors,
        vertex_normals = normals,
        metallic = 0.2,
        roughness = 0.4,
    )
    assert data[:4] == b"glTF"
    reloaded = trimesh.load(io.BytesIO(data), file_type = "glb", force = "mesh")
    assert reloaded.volume > 0
    assert reloaded.vertex_normals.shape == (4, 3)


def test_build_textured_glb_roundtrip() -> None:
    trimesh = pytest.importorskip("trimesh")
    np = pytest.importorskip("numpy")

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]], dtype = np.float32)
    albedo = np.full((16, 16, 3), 180, dtype = np.uint8)
    normal = np.zeros((16, 16, 3), dtype = np.uint8)
    normal[..., 0] = 128
    normal[..., 1] = 128
    normal[..., 2] = 255

    normals = three_d._compute_vertex_normals(vertices, faces)

    data = three_d.build_textured_glb(
        vertices,
        faces,
        uvs,
        albedo,
        vertex_normals = normals,
        normal_image = normal,
        metallic = 0.1,
        roughness = 0.35,
    )
    assert data[:4] == b"glTF"
    reloaded = trimesh.load(io.BytesIO(data), file_type = "glb", force = "mesh")
    assert reloaded.vertices.shape[0] == 4
    assert reloaded.faces.shape[0] == 4
    assert reloaded.volume > 0
    assert reloaded.vertex_normals.shape == (4, 3)
    assert reloaded.visual.material.baseColorTexture is not None
    assert reloaded.visual.material.normalTexture is not None
