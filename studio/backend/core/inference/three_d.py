# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image-to-3D mesh generation on top of Stability AI's Stable Fast 3D (SF3D).

SF3D is a feed-forward single-image reconstructor: one forward pass turns a photo into a
mesh in seconds at roughly 6 GB VRAM, which makes it the smallest possible image-to-3D
backend for Studio. The model code is consumed as a pinned source (SF3D_SOURCE in
utils/third_party_source.py) so the import cannot run whatever main holds, and the weights
come from the gated Hub repo stabilityai/stable-fast-3d, which the user accepts once.

Export path: upstream SF3D uses two compiled C++ extensions (texture_baker, uv_unwrapper)
for UV unwrapping and rasterised texture baking; this module stubs them at load time so
the pipeline works on CUDA, ROCm, MPS and CPU without a C++ build toolchain. When xatlas
is installed, Studio unwraps UVs with xatlas and bakes a 1024x1024 PBR albedo and normal
map in pure NumPy/PyTorch. When xatlas is absent, it falls back cleanly to a midpoint-
subdivided vertex-coloured GLB with sRGB-to-linear colour conversion, neural vertex
normals and estimated PBR roughness/metallic.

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
SF3D_TEXTURE_RESOLUTION = 1024
SF3D_DECODE_CHUNK_SIZE = 65536
SF3D_SUBDIVIDE_VERTEX_LIMIT = 40000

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
    ("xatlas", "xatlas", "UV unwrapping for PBR albedo and normal map baking"),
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


def _sf3d_to_gltf_matrix() -> Any:
    """Returns the 4x4 transform converting SF3D's Z-up frame to glTF's Y-up front-facing frame."""
    import numpy as np
    import trimesh

    rot_x = trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0])
    rot_y = trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0])
    return rot_y @ rot_x


def _normalize_vectors(vectors: Any) -> Any:
    """Unit-normalizes (..., 3) float32 vectors safely without dividing by zero."""
    import numpy as np

    arr = np.asarray(vectors, dtype = np.float32)
    norm = np.linalg.norm(arr, axis = -1, keepdims = True)
    safe = np.where(norm > 1e-8, norm, 1.0)
    return np.where(norm > 1e-8, arr / safe, 0.0)


def _srgb_to_linear(rgb: Any) -> Any:
    """Converts [0, 1] sRGB values to linear RGB for glTF COLOR_0 vertex colours."""
    import numpy as np

    arr = np.clip(np.asarray(rgb, dtype = np.float32), 0.0, 1.0)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power((arr + 0.055) / 1.055, 2.4),
    )


def _compute_vertex_normals(vertices: Any, faces: Any) -> Any:
    """Computes smooth area-weighted vertex normals in pure NumPy."""
    import numpy as np

    verts = np.asarray(vertices, dtype = np.float32)
    tris = np.asarray(faces, dtype = np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    face_nrm = np.cross(v1 - v0, v2 - v0)
    v_nrm = np.zeros_like(verts, dtype = np.float32)
    for k in range(3):
        np.add.at(v_nrm, tris[:, k], face_nrm)
    return _normalize_vectors(v_nrm)


def _compute_vertex_tangents(vertices: Any, faces: Any, uvs: Any, normals: Any) -> Any:
    """Computes Gram-Schmidt orthogonalized per-vertex tangents for tangent-space normal maps."""
    import numpy as np

    verts = np.asarray(vertices, dtype = np.float32)
    tris = np.asarray(faces, dtype = np.int64)
    uv = np.asarray(uvs, dtype = np.float32)
    nrm = _normalize_vectors(normals)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    uv0 = uv[tris[:, 0]]
    uv1 = uv[tris[:, 1]]
    uv2 = uv[tris[:, 2]]
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    det = du1 * dv2 - du2 * dv1
    valid_det = np.abs(det) > 1e-10
    inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)
    tri_tng = (dv2[:, None] * e1 - dv1[:, None] * e2) * inv_det[:, None]

    v_tng = np.zeros_like(verts, dtype = np.float32)
    for k in range(3):
        np.add.at(v_tng, tris[:, k], tri_tng)

    # Gram-Schmidt orthogonalize against vertex normal and fall back for degenerate UVs.
    v_tng = v_tng - np.sum(v_tng * nrm, axis = -1, keepdims = True) * nrm
    tng_len = np.linalg.norm(v_tng, axis = -1, keepdims = True)
    fallback_axis = np.where(
        np.abs(nrm[:, 0:1]) < 0.9,
        np.array([1.0, 0.0, 0.0], dtype = np.float32),
        np.array([0.0, 1.0, 0.0], dtype = np.float32),
    )
    fallback = _normalize_vectors(np.cross(nrm, fallback_axis))
    return np.where(tng_len > 1e-8, v_tng / np.where(tng_len > 1e-8, tng_len, 1.0), fallback)


def _rasterize_uv_triangles(uvs: Any, faces: Any, resolution: int) -> tuple[Any, Any]:
    """Rasterizes UV triangles onto a (resolution, resolution) grid in pure NumPy.

    Uses OpenGL/trimesh UV origin: u=0 left, u=1 right, v=0 bottom row, v=1 top row.
    Returns (tri_idx, bary) where tri_idx is -1 for uncovered texels.
    """
    import numpy as np

    res = int(resolution)
    uv = np.asarray(uvs, dtype = np.float32)
    tris = np.asarray(faces, dtype = np.int64)

    px = uv[:, 0] * res
    py = (1.0 - uv[:, 1]) * res

    x0 = px[tris[:, 0]]
    y0 = py[tris[:, 0]]
    x1 = px[tris[:, 1]]
    y1 = py[tris[:, 1]]
    x2 = px[tris[:, 2]]
    y2 = py[tris[:, 2]]

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    col0 = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, res - 1)
    col1 = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, res - 1)
    row0 = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, res - 1)
    row1 = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, res - 1)

    tri_idx = np.full((res, res), -1, dtype = np.int32)
    bary = np.zeros((res, res, 3), dtype = np.float32)
    centers = np.arange(res, dtype = np.float32) + 0.5

    for idx in range(tris.shape[0]):
        d = float(denom[idx])
        if abs(d) < 1e-10:
            continue
        r0 = int(row0[idx])
        r1 = int(row1[idx]) + 1
        c0 = int(col0[idx])
        c1 = int(col1[idx]) + 1
        if r0 >= r1 or c0 >= c1:
            continue

        inv_d = 1.0 / d
        xs = centers[c0:c1][None, :]
        ys = centers[r0:r1][:, None]
        w0 = ((y1[idx] - y2[idx]) * (xs - x2[idx]) + (x2[idx] - x1[idx]) * (ys - y2[idx])) * inv_d
        w1 = ((y2[idx] - y0[idx]) * (xs - x2[idx]) + (x0[idx] - x2[idx]) * (ys - y2[idx])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue

        tri_slice = tri_idx[r0:r1, c0:c1]
        bary_slice = bary[r0:r1, c0:c1]
        tri_slice[inside] = idx
        bary_slice[inside, 0] = w0[inside]
        bary_slice[inside, 1] = w1[inside]
        bary_slice[inside, 2] = w2[inside]

    return tri_idx, bary


def _dilate_uv_seams(image: Any, mask: Any, iterations: int) -> Any:
    """Extends valid UV island texels into neighbouring background pixels to avoid dark seams."""
    import numpy as np

    out = np.asarray(image, dtype = np.float32).copy()
    valid = np.asarray(mask, dtype = bool).copy()
    for _ in range(max(0, int(iterations))):
        if valid.all():
            break
        acc = np.zeros_like(out, dtype = np.float32)
        count = np.zeros(valid.shape, dtype = np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y = slice(max(0, -dy), out.shape[0] - max(0, dy))
            src_x = slice(max(0, -dx), out.shape[1] - max(0, dx))
            dst_y = slice(max(0, dy), out.shape[0] - max(0, -dy))
            dst_x = slice(max(0, dx), out.shape[1] - max(0, -dx))
            nbr_valid = valid[src_y, src_x]
            acc[dst_y, dst_x] += out[src_y, src_x] * nbr_valid[..., None]
            count[dst_y, dst_x] += nbr_valid
        fill = (~valid) & (count > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / count[fill, None]
        valid[fill] = True
    return out


def _subdivide_mesh_midpoint(vertices: Any, faces: Any) -> tuple[Any, Any]:
    """Applies one midpoint triangle subdivision pass to increase vertex colour and normal density."""
    import numpy as np
    import trimesh

    sub_verts, sub_faces = trimesh.remesh.subdivide(
        np.asarray(vertices, dtype = np.float64),
        np.asarray(faces, dtype = np.int64),
    )
    return np.asarray(sub_verts, dtype = np.float32), np.asarray(sub_faces, dtype = np.int64)


def build_colored_glb(
    vertices: Any,
    faces: Any,
    vertex_colors: Any,
    *,
    vertex_normals: Any = None,
    metallic: Optional[float] = None,
    roughness: Optional[float] = None,
) -> bytes:
    """Assembles a binary glTF from raw SF3D mesh arrays. Pure, so tests run it without torch or a GPU."""
    import numpy as np
    import trimesh

    transform = _sf3d_to_gltf_matrix()
    rot3 = transform[:3, :3]
    verts = np.asarray(vertices, dtype = np.float64) @ rot3.T
    # Flip MarchingTetrahedraHelper's inward-facing triangle winding outward.
    outward_faces = np.asarray(faces, dtype = np.int64)[:, ::-1].copy()
    colors = np.asarray(vertex_colors, dtype = np.uint8)

    normals_arg = None
    if vertex_normals is not None:
        geom_nrm = _compute_vertex_normals(verts, outward_faces)
        rot_nrm = _normalize_vectors(np.asarray(vertex_normals, dtype = np.float32) @ rot3.T)
        if float(np.mean(np.sum(rot_nrm * geom_nrm, axis = -1))) < 0.0:
            rot_nrm = -rot_nrm
        normals_arg = rot_nrm.astype(np.float64)

    mesh = trimesh.Trimesh(
        vertices = verts,
        faces = outward_faces,
        vertex_normals = normals_arg,
        vertex_colors = colors,
        process = False,
    )
    if metallic is not None or roughness is not None:
        mesh.visual.material = trimesh.visual.material.PBRMaterial(
            metallicFactor = float(metallic) if metallic is not None else 0.0,
            roughnessFactor = float(roughness) if roughness is not None else 0.5,
        )
    data = mesh.export(file_type = "glb")
    if not isinstance(data, (bytes, bytearray)):
        raise ThreeDGenerationError("trimesh returned a non-binary GLB export")
    return bytes(data)


def build_textured_glb(
    vertices: Any,
    faces: Any,
    uvs: Any,
    albedo_image: Any,
    *,
    vertex_normals: Any = None,
    normal_image: Any = None,
    metallic: float = 0.0,
    roughness: float = 0.5,
) -> bytes:
    """Assembles a UV-textured PBR binary glTF from SF3D arrays and baked textures."""
    import numpy as np
    import trimesh
    from PIL import Image

    basecolor_tex = Image.fromarray(np.asarray(albedo_image, dtype = np.uint8)).convert("RGB")
    basecolor_tex.format = "PNG"
    normal_tex = None
    if normal_image is not None:
        normal_tex = Image.fromarray(np.asarray(normal_image, dtype = np.uint8)).convert("RGB")
        normal_tex.format = "PNG"

    # Match upstream sf3d/system.py: convert from SF3D's Z-up frame to glTF Y-up
    # and flip MarchingTetrahedraHelper's inward-facing triangle winding outward.
    rot3 = _sf3d_to_gltf_matrix()[:3, :3]
    verts = np.asarray(vertices, dtype = np.float64) @ rot3.T
    outward_faces = np.asarray(faces, dtype = np.int64)[:, ::-1].copy()

    # Preserve smooth pre-seam-split vertex normals so xatlas UV chart boundaries stay smooth.
    normals_arg = None
    if vertex_normals is not None:
        geom_nrm = _compute_vertex_normals(verts, outward_faces)
        rot_nrm = _normalize_vectors(np.asarray(vertex_normals, dtype = np.float32) @ rot3.T)
        if float(np.mean(np.sum(rot_nrm * geom_nrm, axis = -1))) < 0.0:
            rot_nrm = -rot_nrm
        normals_arg = rot_nrm.astype(np.float64)

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture = basecolor_tex,
        roughnessFactor = float(roughness),
        metallicFactor = float(metallic),
        normalTexture = normal_tex,
    )
    mesh = trimesh.Trimesh(
        vertices = verts,
        faces = outward_faces,
        vertex_normals = normals_arg,
        visual = trimesh.visual.texture.TextureVisuals(
            uv = np.asarray(uvs, dtype = np.float32),
            material = material,
        ),
        process = False,
    )
    data = mesh.export(file_type = "glb")
    if not isinstance(data, (bytes, bytearray)):
        raise ThreeDGenerationError("trimesh returned a non-binary GLB export")
    return bytes(data)


def _vertex_colors_from_albedo(albedo: Any, vertex_count: int) -> Any:
    """Converts decoded sRGB albedo to linear uint8 bytes for glTF COLOR_0."""
    import numpy as np

    rgb = albedo[..., :3]
    if rgb.shape[0] == 1 and vertex_count > 1:
        rgb = rgb.expand(vertex_count, -1)
    elif rgb.shape[0] != vertex_count:
        raise ThreeDGenerationError(
            f"The Stable Fast 3D decoder returned {rgb.shape[0]} albedo rows for "
            f"{vertex_count} mesh vertices; the pinned weights and code do not match. "
            "Report this as a Studio bug."
        )
    srgb = rgb.detach().float().clamp(0.0, 1.0).cpu().numpy()
    linear = _srgb_to_linear(srgb)
    return np.clip(np.rint(linear * 255.0), 0.0, 255.0).astype(np.uint8)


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

    @staticmethod
    def _decode_points_chunked(
        model: Any,
        scene_code: Any,
        points_np: Any,
        chunk_size: int = SF3D_DECODE_CHUNK_SIZE,
    ) -> tuple[Any, Optional[Any]]:
        """Queries the triplane and decoder in fixed-size chunks to bound VRAM usage."""
        import numpy as np
        import torch
        from contextlib import nullcontext

        total = int(points_np.shape[0])
        albedo_chunks: list[Any] = []
        normal_chunks: list[Any] = []
        has_normals = True

        with torch.no_grad():
            context = (
                torch.autocast(device_type = "cuda", enabled = False)
                if "cuda" in str(model.device)
                else nullcontext()
            )
            with context:
                for start in range(0, total, chunk_size):
                    end = min(start + chunk_size, total)
                    pts = torch.from_numpy(
                        np.ascontiguousarray(points_np[start:end], dtype = np.float32)
                    ).to(model.device)
                    tri_query = model.query_triplane(pts, scene_code)[0]
                    decoded = model.decoder(tri_query, exclude = ["density", "vertex_offset"])
                    if "features" not in decoded:
                        raise ThreeDGenerationError(
                            "The Stable Fast 3D decoder returned no albedo head; the pinned "
                            "weights and code do not match. Report this as a Studio bug."
                        )
                    feat = decoded["features"][..., :3]
                    if feat.shape[0] == 1 and (end - start) > 1:
                        feat = feat.expand(end - start, -1)
                    albedo_chunks.append(feat.detach().float().clamp(0.0, 1.0).cpu().numpy())
                    if has_normals and "perturb_normal" in decoded:
                        p_nrm = decoded["perturb_normal"][..., :3]
                        if p_nrm.shape[0] == 1 and (end - start) > 1:
                            p_nrm = p_nrm.expand(end - start, -1)
                        normal_chunks.append(p_nrm.detach().float().cpu().numpy())
                    else:
                        has_normals = False

        albedo = np.concatenate(albedo_chunks, axis = 0)
        normals = np.concatenate(normal_chunks, axis = 0) if has_normals and normal_chunks else None
        return albedo, normals

    @staticmethod
    def _estimate_pbr_factors(model: Any, batch: dict[str, Any]) -> tuple[float, float]:
        """Runs SF3D's image estimator to predict scalar metallic and roughness factors."""
        import torch
        from contextlib import nullcontext

        metallic = 0.0
        roughness = 0.5
        estimator = getattr(model, "image_estimator", None)
        if estimator is None:
            return metallic, roughness
        with torch.no_grad():
            context = (
                torch.autocast(device_type = "cuda", enabled = False)
                if "cuda" in str(model.device)
                else nullcontext()
            )
            with context:
                estimated = estimator(batch["rgb_cond"] * batch["mask_cond"])
        if isinstance(estimated, dict):
            if "decoder_metallic" in estimated:
                metallic = float(
                    estimated["decoder_metallic"][0]
                    .detach()
                    .float()
                    .mean()
                    .clamp(0.0, 1.0)
                    .cpu()
                    .item()
                )
            if "decoder_roughness" in estimated:
                roughness = float(
                    estimated["decoder_roughness"][0]
                    .detach()
                    .float()
                    .mean()
                    .clamp(0.0, 1.0)
                    .cpu()
                    .item()
                )
        return metallic, roughness

    def _generate_textured_glb(
        self,
        model: Any,
        scene_code: Any,
        mesh: Any,
        metallic: float,
        roughness: float,
        resolution: int = SF3D_TEXTURE_RESOLUTION,
    ) -> bytes:
        """Unwraps UVs with xatlas and bakes albedo and tangent-space normal maps in pure NumPy."""
        import numpy as np
        import xatlas

        v_pos = np.asarray(mesh.v_pos.detach().cpu().numpy(), dtype = np.float32)
        t_pos_idx = np.asarray(mesh.t_pos_idx.detach().cpu().numpy(), dtype = np.int64)
        if getattr(mesh, "v_nrm", None) is not None:
            v_nrm = np.asarray(mesh.v_nrm.detach().cpu().numpy(), dtype = np.float32)
        else:
            v_nrm = _compute_vertex_normals(v_pos, t_pos_idx)

        vmapping, uv_faces, uvs = xatlas.parametrize(v_pos, t_pos_idx)
        vmapping = np.asarray(vmapping, dtype = np.int64)
        uv_faces = np.asarray(uv_faces, dtype = np.int64)
        uvs = np.asarray(uvs, dtype = np.float32)

        v_pos_uv = v_pos[vmapping]
        v_nrm_uv = _normalize_vectors(v_nrm[vmapping])
        v_tng_uv = _compute_vertex_tangents(v_pos_uv, uv_faces, uvs, v_nrm_uv)

        tri_idx, bary = _rasterize_uv_triangles(uvs, uv_faces, resolution)
        mask = tri_idx >= 0
        if not mask.any():
            raise ThreeDGenerationError("UV rasterization produced no covered texels")

        hit_tris = uv_faces[tri_idx[mask]]
        w = bary[mask]
        gb_pos = (
            w[:, 0:1] * v_pos_uv[hit_tris[:, 0]]
            + w[:, 1:2] * v_pos_uv[hit_tris[:, 1]]
            + w[:, 2:3] * v_pos_uv[hit_tris[:, 2]]
        )
        gb_nrm = _normalize_vectors(
            w[:, 0:1] * v_nrm_uv[hit_tris[:, 0]]
            + w[:, 1:2] * v_nrm_uv[hit_tris[:, 1]]
            + w[:, 2:3] * v_nrm_uv[hit_tris[:, 2]]
        )
        gb_tng = _normalize_vectors(
            w[:, 0:1] * v_tng_uv[hit_tris[:, 0]]
            + w[:, 1:2] * v_tng_uv[hit_tris[:, 1]]
            + w[:, 2:3] * v_tng_uv[hit_tris[:, 2]]
        )

        albedo_pts, perturb_pts = self._decode_points_chunked(model, scene_code, gb_pos)
        pad_iters = max(1, resolution // 150)

        albedo_tex = np.zeros((resolution, resolution, 3), dtype = np.float32)
        albedo_tex[mask] = albedo_pts
        albedo_tex = _dilate_uv_seams(albedo_tex, mask, pad_iters)
        albedo_u8 = np.clip(np.rint(albedo_tex * 255.0), 0.0, 255.0).astype(np.uint8)

        normal_u8 = None
        if perturb_pts is not None:
            pred_nrm = _normalize_vectors(perturb_pts)
            if float(np.mean(np.sum(pred_nrm * gb_nrm, axis = -1))) < 0.0:
                gb_nrm = -gb_nrm
            gb_btng = _normalize_vectors(np.cross(gb_nrm, gb_tng))
            # Tangent-space coordinates: (dot(tng, n), dot(btng, n), dot(nrm, n)).
            n_tan = np.stack(
                (
                    np.sum(gb_tng * pred_nrm, axis = -1),
                    np.sum(gb_btng * pred_nrm, axis = -1),
                    np.sum(gb_nrm * pred_nrm, axis = -1),
                ),
                axis = -1,
            )
            n_tan = np.clip(n_tan * 0.5 + 0.5, 0.0, 1.0)
            bump_tex = np.zeros((resolution, resolution, 3), dtype = np.float32)
            bump_tex[..., 0] = 0.5
            bump_tex[..., 1] = 0.5
            bump_tex[..., 2] = 1.0
            bump_tex[mask] = n_tan
            bump_tex = _dilate_uv_seams(bump_tex, mask, pad_iters)
            normal_u8 = np.clip(np.rint(bump_tex * 255.0), 0.0, 255.0).astype(np.uint8)

        return build_textured_glb(
            v_pos_uv,
            uv_faces,
            uvs,
            albedo_u8,
            vertex_normals = v_nrm_uv,
            normal_image = normal_u8,
            metallic = metallic,
            roughness = roughness,
        )

    def _generate_glb(
        self,
        image: Image.Image,
        hf_token: HfTokenArg = None,
    ) -> bytes:
        import importlib.util
        import numpy as np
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

        metallic, roughness = self._estimate_pbr_factors(model, batch)

        if importlib.util.find_spec("xatlas") is not None:
            return self._generate_textured_glb(model, scene_codes[0], mesh, metallic, roughness)

        logger.info(
            "Stable Fast 3D: xatlas is not installed; exporting subdivided vertex-coloured GLB "
            "(install xatlas for UV-baked textures and normal maps)."
        )
        verts_np = np.asarray(mesh.v_pos.detach().cpu().numpy(), dtype = np.float32)
        faces_np = np.asarray(mesh.t_pos_idx.detach().cpu().numpy(), dtype = np.int64)
        if verts_np.shape[0] <= SF3D_SUBDIVIDE_VERTEX_LIMIT:
            verts_np, faces_np = _subdivide_mesh_midpoint(verts_np, faces_np)

        albedo_np, normals_np = self._decode_points_chunked(model, scene_codes[0], verts_np)
        linear_colors = np.clip(np.rint(_srgb_to_linear(albedo_np) * 255.0), 0.0, 255.0).astype(
            np.uint8
        )
        return build_colored_glb(
            verts_np,
            faces_np,
            linear_colors,
            vertex_normals = normals_np,
            metallic = metallic,
            roughness = roughness,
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
