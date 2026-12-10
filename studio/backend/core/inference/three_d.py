# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image-to-3D mesh generation on top of Stability AI's Stable Fast 3D (SF3D).

SF3D is a feed-forward single-image reconstructor: one forward pass turns a photo into a
mesh in seconds at roughly 6 GB VRAM, which makes it the smallest possible image-to-3D
backend for Studio. The model code is consumed as a pinned source (SF3D_SOURCE in
utils/third_party_source.py) so the import cannot run whatever main holds, and the weights
come from the gated Hub repo stabilityai/stable-fast-3d, which the user accepts once.

Deliberate MVP scope: the output is a vertex-coloured GLB. The triplane is queried at each
mesh vertex and the decoder's albedo head supplies the colour, the same head upstream's
texture baker consumes. Upstream's full path runs two compiled C++ extensions
(texture_baker, uv_unwrapper for UV unwrapping and rasterised texture baking; this module
never calls them, so the pipeline stays pure Python on top of torch and works on CUDA,
ROCm, MPS and CPU alike. Both are stubbed when the extensions are absent, because the sf3d
modules import them at load time even though the vertex-colour path does not use them.
Textured-mesh export can layer on later without changing the route shape.

Two more adaptations the pinned runtime needs:

- The tetrahedral grid for marching tetrahedra lives at load/tets/160_tets.npz, outside the
  sf3d package the pinned runtime materialises. SF3D.configure() builds a
  MarchingTetrahedraHelper from a path relative to the package parent, which does not exist
  in the runtime. The engine patches that class to load the grid from a digest-verified
  copy it keeps next to the runtime, downloaded from the same pinned revision.
- sf3d.utils imports rembg at module load, so background removal is a hard dependency here
  even though the model itself only needs it for input cleaning.

Everything heavy is imported inside functions: this module imports on a machine with
neither torch nor the SF3D extras, so routes and tests can load it everywhere, and the
dependency check below names the exact pip command when something is missing.
"""

from __future__ import annotations

import hashlib
import importlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

if TYPE_CHECKING:
    from PIL import Image
    from hub.utils.hf_tokens import HfTokenArg

logger = get_logger(__name__)

SF3D_REPOSITORY = "stabilityai/stable-fast-3d"
SF3D_REVISION = "ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2"
SF3D_CONFIG_NAME = "config.yaml"
SF3D_WEIGHT_NAME = "model.safetensors"

# Foreground fraction of the frame after background removal, matching upstream's run.py default.
SF3D_FOREGROUND_RATIO = 0.85

# The pinned revision ships exactly one marching-tetrahedra grid. config.yaml must ask for
# this resolution or model construction fails with a clear error from below.
SF3D_TETS_RESOLUTION = 160
SF3D_TETS_SHA256 = "1f4be37efc604d28d55a1a78c2aabefeeab7e63149f541aa45f9dd858ee35bb9"
SF3D_TETS_URL = (
    "https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/"
    f"{SF3D_REVISION}/load/tets/{SF3D_TETS_RESOLUTION}_tets.npz"
)

# (import name, pip name, why Studio needs it). torch, torchvision, transformers, einops,
# omegaconf, safetensors, numpy and Pillow are already Studio requirements and are not
# re-checked here. rembg is a hard dependency because sf3d.utils imports it at module load.
SF3D_DEPENDENCIES = (
    ("trimesh", "trimesh", "mesh container and GLB export"),
    ("jaxtyping", "jaxtyping", "type annotations evaluated at import inside sf3d"),
    ("open_clip", "open_clip_torch", "the SF3D image estimator built at model load"),
    ("gpytoolbox", "gpytoolbox", "mesh utilities imported by sf3d.models.mesh"),
    ("pynanoinstantmeshes", "pynanoinstantmeshes", "remesh backend imported by sf3d.models.mesh"),
    ("rembg", "rembg[cpu]", "background removal before the foreground crop"),
)


class ThreeDError(Exception):
    """Base class for the 3D family; routes map subclasses to HTTP statuses."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class ThreeDSetupError(ThreeDError):
    """A dependency, the pinned source or the weights are not usable yet."""


class ThreeDModelAccessError(ThreeDError):
    """The gated weights repo rejected the token: the licence was not accepted."""


class ThreeDGenerationError(ThreeDError):
    """The model ran but produced nothing usable for this image."""


def missing_three_d_dependencies() -> list[tuple[str, str, str]]:
    """Returns (import name, pip name, why) for each SF3D dependency that cannot be imported."""
    import importlib.util

    missing = []
    for import_name, pip_name, why in SF3D_DEPENDENCIES:
        try:
            if importlib.util.find_spec(import_name) is None:
                missing.append((import_name, pip_name, why))
        except (ImportError, ValueError):
            missing.append((import_name, pip_name, why))
    return missing


def three_d_dependency_remedy(missing: list[tuple[str, str, str]]) -> str:
    names = " ".join(pip_name for _import_name, pip_name, _why in missing)
    return f"pip install {names}"


def pick_device() -> str:
    """CUDA first, then Apple MPS, then CPU. Mirrors upstream run.py's fallback order."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_colored_glb(vertices: Any, faces: Any, vertex_colors: Any) -> bytes:
    """Assembles a binary glTF from raw SF3D mesh arrays. Pure, so tests run it without torch or a GPU."""
    import numpy as np
    import trimesh

    mesh = trimesh.Trimesh(
        vertices = np.asarray(vertices, dtype = np.float64),
        faces = np.asarray(faces, dtype = np.int64),
        vertex_colors = np.asarray(vertex_colors, dtype = np.uint8),
        process = False,
    )
    # Match upstream sf3d/system.py: convert from SF3D's Z-up frame to glTF Y-up
    # and flip MarchingTetrahedraHelper's inward-facing triangle winding outward.
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0])
    )
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0])
    )
    mesh.invert()
    data = mesh.export(file_type = "glb")
    if not isinstance(data, (bytes, bytearray)):
        raise ThreeDGenerationError("trimesh returned a non-binary GLB export")
    return bytes(data)


def _vertex_colors_from_albedo(albedo: Any, vertex_count: int) -> Any:
    """Clamps decoded albedo to sRGB bytes. The decoder head output range is not contractual,
    so anything outside [0, 1] is clamped rather than wrapped."""
    import torch

    rgb = albedo[..., :3]
    if rgb.shape[0] == 1 and vertex_count > 1:
        rgb = rgb.expand(vertex_count, -1)
    elif rgb.shape[0] != vertex_count:
        raise ThreeDGenerationError(
            f"The Stable Fast 3D decoder returned {rgb.shape[0]} albedo rows for "
            f"{vertex_count} mesh vertices; the pinned weights and code do not match. "
            "Report this as a Studio bug."
        )
    rgb = rgb.detach().float().clamp(0.0, 1.0)
    return (rgb * 255.0).round().to(torch.uint8).cpu().numpy()


def _tets_override_path(runtime: Path, resolution: int) -> Path:
    """Location of the digest-verified tetrahedra grid for this runtime.

    The pinned runtime contains only the sf3d package, but SF3D.configure() resolves its
    grid relative to the package parent. The grid is kept next to the runtime directory,
    which nothing validates, and downloaded from the same pinned revision as the source.
    """
    resolution = int(resolution)
    if resolution != SF3D_TETS_RESOLUTION:
        raise ThreeDSetupError(
            f"The pinned Stable Fast 3D source ships its marching-tetrahedra grid at "
            f"{SF3D_TETS_RESOLUTION} resolution, but the model config asks for {resolution}. "
            "Report this as a Studio bug."
        )
    path = Path(runtime).parent / "tets" / f"{SF3D_TETS_RESOLUTION}_tets.npz"
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == SF3D_TETS_SHA256:
            return path
        path.unlink(missing_ok = True)

    from utils.utils import hf_env_offline

    if hf_env_offline():
        raise ThreeDSetupError(
            f"The Stable Fast 3D tetrahedra grid is not cached and Unsloth is offline: {path}"
        )

    import urllib.request

    path.parent.mkdir(parents = True, exist_ok = True)
    temporary = path.with_suffix(".download")
    try:
        urllib.request.urlretrieve(SF3D_TETS_URL, temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if digest != SF3D_TETS_SHA256:
            raise ThreeDSetupError(
                "The downloaded Stable Fast 3D tetrahedra grid failed its checksum. "
                "Delete the cached copy and try again."
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok = True)
    return path


def _patch_marching_tets(system_module: Any, runtime: Path) -> None:
    """Redirects SF3D's grid load to the digest-verified copy kept outside the runtime."""
    original = system_module.MarchingTetrahedraHelper

    class _CachedTetsHelper(original):
        def __init__(self, resolution: int, tets_path: str) -> None:
            super().__init__(resolution, str(_tets_override_path(runtime, resolution)))

    system_module.MarchingTetrahedraHelper = _CachedTetsHelper


def _shim_transformers_pruning_helper() -> None:
    """Restores a helper that transformers 5.x dropped but sf3d still imports at load time.

    Only attention-head pruning calls it; the inference path never does.
    """
    import transformers.pytorch_utils as pytorch_utils

    if hasattr(pytorch_utils, "find_pruneable_heads_and_indices"):
        return

    def find_pruneable_heads_and_indices(*args: Any, **kwargs: Any) -> Any:
        raise ThreeDSetupError(
            "Attention-head pruning is not supported by this transformers version."
        )

    pytorch_utils.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices


def _shim_transformers_head_mask() -> None:
    """Restores PreTrainedModel.get_head_mask, which transformers 5.x dropped.

    sf3d's vendored DINOv2 tokenizer calls it with head_mask=None, which upstream turns into
    one None per layer. A real mask is never passed on the inference path.
    """
    from transformers import PreTrainedModel

    if hasattr(PreTrainedModel, "get_head_mask"):
        return

    def get_head_mask(
        self: Any,
        head_mask: Any,
        num_hidden_layers: int,
        is_attention_chunked: bool = False,
    ) -> Any:
        if head_mask is not None:
            raise ThreeDSetupError(
                "Attention head masks are not supported by this transformers version."
            )
        return [None] * num_hidden_layers

    PreTrainedModel.get_head_mask = get_head_mask


def _stub_missing_compiled_extensions() -> None:
    """Stands in for the compiled texture_baker and uv_unwrapper extensions when absent.

    sf3d.system imports texture_baker and sf3d.models.mesh imports uv_unwrapper at module
    load, and both raise when the extension is missing. The vertex-colour path never
    rasterises and never unwraps; model and mesh construction only instantiate the classes.
    When the real extensions are present they are used untouched.
    """
    import sys
    import types

    unavailable = (
        ("texture_baker", "TextureBaker", "texture baking"),
        ("uv_unwrapper", "Unwrapper", "UV unwrapping"),
    )
    for module_name, class_name, purpose in unavailable:
        try:
            importlib.import_module(module_name)
            continue
        except ImportError:
            pass

        class _Unavailable:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __getattr__(self, name: str) -> Any:
                raise ThreeDSetupError(
                    f"{purpose.capitalize()} needs the compiled {module_name} extension, "
                    "which this Studio install does not have. The vertex-coloured GLB "
                    "export does not use it."
                )

        stub = types.ModuleType(module_name)
        setattr(stub, class_name, _Unavailable)
        sys.modules[module_name] = stub


def _download_weights(hf_token: HfTokenArg) -> str:
    """Fetches the gated config and weights with the caller's token; maps licence denial."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    from hub.utils.hf_tokens import normalize_token

    try:
        # normalize_token keeps the False anonymous sentinel out of the ambient-token fallback.
        return snapshot_download(
            SF3D_REPOSITORY,
            allow_patterns = [SF3D_CONFIG_NAME, SF3D_WEIGHT_NAME],
            token = normalize_token(hf_token),
        )
    except GatedRepoError as error:
        raise ThreeDModelAccessError(
            f"The Stable Fast 3D weights at {SF3D_REPOSITORY} are gated: accept the "
            "Stability AI licence on the model page with the same Hugging Face account "
            "Studio is signed in with, then try again."
        ) from error
    except HfHubHTTPError as error:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if status in (401, 403):
            raise ThreeDModelAccessError(
                f"The Stable Fast 3D weights at {SF3D_REPOSITORY} are gated: accept the "
                "Stability AI licence on the model page with the same Hugging Face account "
                "Studio is signed in with, then try again."
            ) from error
        raise ThreeDSetupError(f"Could not download the Stable Fast 3D weights: {error}") from error


class StableFast3DEngine:
    """Holds one SF3D model in memory and turns images into GLB bytes.

    Load is lazy and one-shot: the first generate pays for the pinned-source install, the
    weight download and the module load; later calls reuse the resident model. Generation
    itself takes seconds, so the route stays synchronous instead of using the video-style
    job queue.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._model: Any = None
        self._runtime: Optional[Path] = None
        self._rembg_model: Any = None
        self._device: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> Optional[str]:
        return self._device

    def status(self) -> dict[str, Any]:
        missing = missing_three_d_dependencies()
        return {
            "model": SF3D_REPOSITORY,
            "repo_id": SF3D_REPOSITORY,
            "loaded": self.is_loaded,
            "device": self._device,
            "missing_dependencies": [
                {"import": import_name, "pip": pip_name, "why": why}
                for import_name, pip_name, why in missing
            ],
        }

    def unload(self) -> None:
        """Drops the resident model and frees its VRAM. Safe when never loaded.

        The arbiter owner is released separately: gpu_arbiter._EVICTORS calls this on
        eviction, and routes/training.py calls it plus release() before training starts.
        """
        if self._model is None and self._device is None:
            return
        with self._generate_lock, self._lock:
            prev_device = self._device
            self._model = None
            self._device = None
        if prev_device in ("cuda", "mps"):
            try:
                import torch
                if prev_device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif (
                    prev_device == "mps"
                    and hasattr(torch, "mps")
                    and hasattr(torch.mps, "empty_cache")
                ):
                    torch.mps.empty_cache()
            except Exception as exc:  # noqa: BLE001 - unload must never raise
                logger.warning("Stable Fast 3D: could not free cached GPU memory: %s", exc)

    def _load(self, hf_token: HfTokenArg) -> Any:
        """Installs the pinned source, imports sf3d.system and loads the weights. Caller holds the lock."""
        missing = missing_three_d_dependencies()
        if missing:
            raise ThreeDSetupError(
                "Stable Fast 3D needs packages this Studio install does not have: "
                + ", ".join(f"{pip_name} ({why})" for _import_name, pip_name, why in missing)
                + f". Run: {three_d_dependency_remedy(missing)}"
            )

        try:
            import torch
            from utils.third_party_source import (
                ensure_stable_fast_3d_source,
                import_sf3d_module,
            )

            runtime = ensure_stable_fast_3d_source()
            _stub_missing_compiled_extensions()
            _shim_transformers_pruning_helper()
            _shim_transformers_head_mask()
            system = import_sf3d_module("sf3d.system", runtime)
            _patch_marching_tets(system, runtime)
            self._runtime = runtime

            weights_dir = _download_weights(hf_token)
            model = system.SF3D.from_pretrained(
                weights_dir,
                config_name = SF3D_CONFIG_NAME,
                weight_name = SF3D_WEIGHT_NAME,
            )
        except ThreeDError:
            raise
        except Exception as error:  # noqa: BLE001 - load failures are setup failures, not crashes
            raise ThreeDSetupError(
                f"Stable Fast 3D could not be loaded: {type(error).__name__}: {error}"
            ) from error

        device = pick_device()
        # Claim the GPU before the weights move onto it, so the arbiter evicts other residents
        # and refuses while another account is generating. Non-CPU covers both CUDA and MPS.
        # Training release and eviction are handled by routes/training.py and
        # gpu_arbiter._EVICTORS, which call unload() and release() for this owner.
        reserved = False
        if device != "cpu":
            from fastapi import HTTPException
            from core.inference.gpu_arbiter import (
                GpuBusyForAnotherAccountError,
                MultiModelAlwaysRefusal,
                THREE_D,
                acquire_for_request,
            )
            try:
                acquire_for_request(THREE_D)
                reserved = True
            except (HTTPException, GpuBusyForAnotherAccountError, MultiModelAlwaysRefusal):
                raise
            except Exception as error:  # noqa: BLE001 - unexpected arbiter failure is a setup error
                raise ThreeDSetupError(
                    f"The GPU could not be reserved for Stable Fast 3D: {error}"
                ) from error
        try:
            model.to(device)
            model.eval()
        except Exception as error:  # noqa: BLE001 - device placement or OOM is a setup failure
            if reserved:
                from core.inference.gpu_arbiter import release
                release(THREE_D)
            raise ThreeDSetupError(
                f"Stable Fast 3D could not move weights to {device}: {type(error).__name__}: {error}"
            ) from error
        self._device = device
        return model

    def _ensure_loaded(self, hf_token: HfTokenArg) -> Any:
        with self._lock:
            if self._model is None:
                self._model = self._load(hf_token)
            return self._model

    def _rembg_session(self) -> Any:
        if self._rembg_model is None:
            import rembg
            try:
                self._rembg_model = rembg.new_session()
            except Exception as error:  # noqa: BLE001 - session download can fail offline
                raise ThreeDSetupError(
                    f"Could not start the background-removal model: {type(error).__name__}: {error}"
                ) from error
        return self._rembg_model

    def _prepare_image(self, image: Image.Image, hf_token: HfTokenArg) -> Any:
        """Upstream's prep: strip the background, then crop the foreground to 85% of the frame.

        Images that already carry transparency skip the removal model entirely, matching
        sf3d.utils.remove_background's own rule.
        """
        from utils.third_party_source import import_sf3d_module

        self._ensure_loaded(hf_token)
        utils_module = import_sf3d_module("sf3d.utils", self._runtime)

        rgba = image.convert("RGBA")
        has_alpha = rgba.getextrema()[3][0] < 255
        session = None if has_alpha else self._rembg_session()
        foreground = utils_module.remove_background(rgba, session)
        return utils_module.resize_foreground(foreground, SF3D_FOREGROUND_RATIO)

    def generate_glb(
        self,
        image: Image.Image,
        hf_token: HfTokenArg = None,
    ) -> bytes:
        """One image in, one GLB out. Raises ThreeDError subclasses with user-facing detail.

        Anything the pinned sf3d code raises that is not already a ThreeDError becomes a
        ThreeDGenerationError, so the route answers 422 with the real message and not a bare 500.

        The generate lock serializes requests: a second caller queues instead of overlapping
        its GPU allocations with the first.
        """
        with self._generate_lock:
            try:
                return self._generate_glb(image, hf_token)
            except ThreeDError:
                raise
            except Exception as error:  # noqa: BLE001 - upstream model code can raise anything
                from fastapi import HTTPException
                from core.inference.gpu_arbiter import (
                    GpuBusyForAnotherAccountError,
                    MultiModelAlwaysRefusal,
                )

                if isinstance(
                    error, (HTTPException, GpuBusyForAnotherAccountError, MultiModelAlwaysRefusal)
                ):
                    raise
                logger.exception("Stable Fast 3D generation failed")
                raise ThreeDGenerationError(
                    f"Stable Fast 3D failed while generating the mesh: {type(error).__name__}: {error}"
                ) from error

    def _generate_glb(
        self,
        image: Image.Image,
        hf_token: HfTokenArg = None,
    ) -> bytes:
        import torch
        from contextlib import nullcontext

        from utils.third_party_source import import_sf3d_module

        model = self._ensure_loaded(hf_token)
        prepared = self._prepare_image(image, hf_token)
        utils_module = import_sf3d_module("sf3d.utils", self._runtime)

        c2w = utils_module.default_cond_c2w(model.cfg.default_distance).to(model.device)
        intrinsic, intrinsic_normed = utils_module.create_intrinsic_from_fov_deg(
            model.cfg.default_fovy_deg,
            model.cfg.cond_image_size,
            model.cfg.cond_image_size,
        )
        mask_cond, rgb_cond = model.prepare_image(prepared)
        # generate_mesh resizes the conditioning tensors before tokenising; replicate it
        # exactly so the scene codes see the same inputs the upstream path would.
        batch = {
            "rgb_cond": model.image_processor(rgb_cond, model.cfg.cond_image_size),
            "mask_cond": model.image_processor(mask_cond, model.cfg.cond_image_size),
            "c2w_cond": c2w.view(1, 1, 4, 4),
            "intrinsic_cond": intrinsic.to(model.device).view(1, 1, 3, 3),
            "intrinsic_normed_cond": intrinsic_normed.to(model.device).view(1, 1, 3, 3),
        }

        with torch.no_grad():
            context = (
                torch.autocast(device_type = "cuda", enabled = False)
                if "cuda" in str(model.device)
                else nullcontext()
            )
            with context:
                scene_codes, _non_postprocessed = model.get_scene_codes(batch)
                meshes = model.triplane_to_meshes(scene_codes)

        if not meshes:
            raise ThreeDGenerationError(
                "Stable Fast 3D returned no mesh for this image. Try an image where the "
                "subject fills more of the frame."
            )
        mesh = meshes[0]
        if mesh.v_pos.shape[0] == 0:
            raise ThreeDGenerationError(
                "Stable Fast 3D produced an empty mesh for this image. Try an image with a "
                "clear single subject on an uncluttered background."
            )

        vertex_count = int(mesh.v_pos.shape[0])
        tri_query = model.query_triplane(mesh.v_pos, scene_codes[0])[0]
        decoded = model.decoder(tri_query, exclude = ["density", "vertex_offset"])
        if "features" not in decoded:
            raise ThreeDGenerationError(
                "The Stable Fast 3D decoder returned no albedo head; the pinned weights and "
                "code do not match. Report this as a Studio bug."
            )
        colors = _vertex_colors_from_albedo(decoded["features"], vertex_count)
        return build_colored_glb(
            mesh.v_pos.detach().cpu().numpy(),
            mesh.t_pos_idx.detach().cpu().numpy(),
            colors,
        )


_ENGINE: Optional[StableFast3DEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> StableFast3DEngine:
    """Process-wide engine singleton; the model is resident once the first generate loads it."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = StableFast3DEngine()
        return _ENGINE
