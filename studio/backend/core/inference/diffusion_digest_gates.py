# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Each fast path runs only while the diffusers source it was written against still hashes to an accepted digest."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional

_PKG = __package__ or "core.inference"


@dataclass(frozen = True)
class Gate:
    path: str
    studio: str
    accepted: str
    owner: str
    target: str
    kind: str
    since: str = "0.41.0"  # absent below this release is not drift


_TQ21 = "diffusers.models.transformers.transformer_qwenimage21"
_TQ = "diffusers.models.transformers.transformer_qwenimage"
_TF3 = "diffusers.models.transformers.transformer_flux3"
_TF2 = "diffusers.models.transformers.transformer_flux2"
_TZ = "diffusers.models.transformers.transformer_z_image"
_TWAN = "diffusers.models.transformers.transformer_wan"
_TLTX2 = "diffusers.models.transformers.transformer_ltx2"
_TH3 = "diffusers.models.transformers.transformer_minimax_h3"
_VH3 = "diffusers.models.autoencoders.autoencoder_kl_minimax_h3"
_VWAN = "diffusers.models.autoencoders.autoencoder_kl_wan"
_VQ21 = "diffusers.models.autoencoders.autoencoder_kl_qwenimage21"

GATES: tuple = (
    Gate(
        "qwenimage21.fast_step",
        "diffusion_qwenimage21",
        "_FINGERPRINTS[forward]",
        _TQ21,
        "QwenImage21Transformer2DModel.forward",
        "source",
    ),
    Gate(
        "qwenimage21.fast_step",
        "diffusion_qwenimage21",
        "_FINGERPRINTS[build_token_metadata]",
        _TQ21,
        "QwenImage21Transformer2DModel.build_token_metadata",
        "source",
    ),
    Gate(
        "qwenimage21.fast_step",
        "diffusion_qwenimage21",
        "_FINGERPRINTS[rope_forward]",
        _TQ21,
        "QwenImage21Rope.forward",
        "source",
    ),
    Gate(
        "qwenimage21.fast_step",
        "diffusion_qwenimage21",
        "_FINGERPRINTS[prefix_segments]",
        _TQ21,
        "_qwenimage21_prefix_segments",
        "source",
    ),
    Gate(
        "qwenimage21.eager_step",
        "diffusion_qwenimage21_eager",
        "_FINGERPRINTS[_qwenimage21_prepare_qkv]",
        _TQ21,
        "_qwenimage21_prepare_qkv",
        "source",
    ),
    Gate(
        "qwenimage21.eager_step",
        "diffusion_qwenimage21_eager",
        "_FINGERPRINTS[RMSNorm.forward]",
        _TQ21,
        "RMSNorm.forward",
        "source",
    ),
    Gate(
        "qwenimage21.eager_step",
        "diffusion_qwenimage21_eager",
        "_FINGERPRINTS[_select_modulation_rows]",
        _TQ21,
        "_select_modulation_rows",
        "source",
    ),
    Gate(
        "qwenimage21.eager_step",
        "diffusion_qwenimage21_eager",
        "_FINGERPRINTS[QwenImage21TransformerBlock.forward]",
        _TQ21,
        "QwenImage21TransformerBlock.forward",
        "source",
    ),
    Gate(
        "qwenimage21.eager_step",
        "diffusion_qwenimage21_eager",
        "_FINGERPRINTS[QwenImage21TransformerBlock._modulate]",
        _TQ21,
        "QwenImage21TransformerBlock._modulate",
        "source",
    ),
    Gate(
        "qwenimage21.eager_step",
        "diffusion_qwenimage21_eager",
        "_FINGERPRINTS[QwenImage21AttnProcessor.__call__]",
        _TQ21,
        "QwenImage21AttnProcessor.__call__",
        "source",
    ),
    Gate(
        "qwenimage21.real_rope",
        "diffusion_qwenimage21_rope",
        "_FINGERPRINTS[apply_rotary_emb_qwen]",
        _TQ21,
        "apply_rotary_emb_qwen",
        "source",
    ),
    Gate(
        "qwenimage21.real_rope",
        "diffusion_qwenimage21_rope",
        "_FINGERPRINTS[_qwenimage21_prepare_qkv]",
        _TQ21,
        "_qwenimage21_prepare_qkv",
        "source",
    ),
    Gate(
        "qwenimage.real_rope",
        "diffusion_qwenimage_rope",
        "_FINGERPRINT",
        _TQ,
        "apply_rotary_emb_qwen",
        "source",
        since = "0.36.0",
    ),
    Gate(
        "qwenimage.real_rope",
        "diffusion_qwenimage_rope",
        "_PROCESSOR_FINGERPRINT",
        _TQ,
        "QwenDoubleStreamAttnProcessor2_0.__call__",
        "source",
        since = "0.36.0",
    ),
    Gate(
        "mps_glue.flux2",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux2.apply_rotary_emb]",
        _TF2,
        "apply_rotary_emb",
        "source",
    ),
    Gate(
        "mps_glue.flux2",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux2.Flux2TransformerBlock.forward]",
        _TF2,
        "Flux2TransformerBlock.forward",
        "source",
    ),
    Gate(
        "mps_glue.flux2",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux2.Flux2SingleTransformerBlock.forward]",
        _TF2,
        "Flux2SingleTransformerBlock.forward",
        "source",
    ),
    Gate(
        "mps_glue.qwenimage21",
        "diffusion_mps_glue",
        "_FINGERPRINTS[q21._qwenimage21_prepare_qkv]",
        _TQ21,
        "_qwenimage21_prepare_qkv",
        "source",
    ),
    Gate(
        "mps_glue.qwenimage21",
        "diffusion_mps_glue",
        "_FINGERPRINTS[q21.QwenImage21TransformerBlock.forward]",
        _TQ21,
        "QwenImage21TransformerBlock.forward",
        "source",
    ),
    Gate(
        "mps_glue.qwenimage21",
        "diffusion_mps_glue",
        "_FINGERPRINTS[q21.QwenImage21TransformerBlock._modulate]",
        _TQ21,
        "QwenImage21TransformerBlock._modulate",
        "source",
    ),
    Gate(
        "mps_glue.qwenimage21",
        "diffusion_mps_glue",
        "_FINGERPRINTS[q21.apply_rotary_emb_qwen]",
        _TQ21,
        "apply_rotary_emb_qwen",
        "source",
    ),
    Gate(
        "mps_glue.qwenimage21",
        "diffusion_mps_glue",
        "_FINGERPRINTS[q21.RMSNorm.forward]",
        _TQ21,
        "RMSNorm.forward",
        "source",
    ),
    Gate(
        "mps_glue.flux3",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux3.apply_rotary_emb]",
        _TF3,
        "apply_rotary_emb",
        "source",
        since = "0.42.0",
    ),
    Gate(
        "mps_glue.zimage",
        "diffusion_mps_glue",
        "_FINGERPRINTS[zimage.ZSingleStreamAttnProcessor.__call__]",
        _TZ,
        "ZSingleStreamAttnProcessor.__call__",
        "source",
    ),
    Gate(
        "mps_glue.flux3",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux3.Flux3AttnProcessor.__call__]",
        _TF3,
        "Flux3AttnProcessor.__call__",
        "source",
        since = "0.42.0",
    ),
    Gate(
        "mps_glue.flux3",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux3.Flux3ModeTransformerBlock.forward]",
        _TF3,
        "Flux3ModeTransformerBlock.forward",
        "source",
        since = "0.42.0",
    ),
    Gate(
        "mps_glue.flux3",
        "diffusion_mps_glue",
        "_FINGERPRINTS[flux3.Flux3SingleTransformerBlock.forward]",
        _TF3,
        "Flux3SingleTransformerBlock.forward",
        "source",
        since = "0.42.0",
    ),
    Gate(
        "flux3.cond_blocks",
        "diffusion_cond_blocks",
        "_FLUX3_FORWARD_SHA",
        _TF3,
        "Flux3Transformer2DModel.forward",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "flux3.cond_blocks",
        "diffusion_cond_blocks",
        "_FLUX3_SINGLE_SHA",
        _TF3,
        "Flux3SingleTransformerBlock.forward",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "flux3.strided_attn",
        "diffusion_flux3_attn",
        "_PROCESSOR_DIGESTS",
        _TF3,
        "Flux3AttnProcessor.__call__",
        "source",
        since = "0.42.0",
    ),
    Gate(
        "zimage.sequence_parallel",
        "diffusion_sequence_parallel",
        "_ZIMAGE_SHA[forward]",
        _TZ,
        "ZImageTransformer2DModel.forward",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "zimage.sequence_parallel",
        "diffusion_sequence_parallel",
        "_ZIMAGE_SHA[_prepare_sequence]",
        _TZ,
        "ZImageTransformer2DModel._prepare_sequence",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "zimage.sequence_parallel",
        "diffusion_sequence_parallel",
        "_ZIMAGE_SHA[_build_unified_sequence]",
        _TZ,
        "ZImageTransformer2DModel._build_unified_sequence",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "zimage.sequence_parallel",
        "diffusion_sequence_parallel",
        "_ZIMAGE_SHA[block]",
        _TZ,
        "ZImageTransformerBlock.forward",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "zimage.fused_attn",
        "diffusion_zimage_fused",
        "_FINGERPRINTS[ZSingleStreamAttnProcessor.__call__]",
        _TZ,
        "ZSingleStreamAttnProcessor.__call__",
        "source",
        since = "0.36.0",
    ),
    Gate(
        "zimage.shared_ff",
        "diffusion_zimage_fused",
        "_FF_FINGERPRINTS",
        _TZ,
        "FeedForward.forward",
        "source",
        since = "0.36.0",
    ),
    Gate(
        "zimage.swiglu",
        "diffusion_zimage_fused",
        "_GATING_FINGERPRINTS",
        _TZ,
        "FeedForward._forward_silu_gating",
        "source",
        since = "0.36.0",
    ),
    Gate(
        "wan.fused_block",
        "video_wan_fused",
        "_FINGERPRINTS",
        _TWAN,
        "WanTransformerBlock.forward",
        "source",
        since = "0.36.0",
    ),
    Gate(
        "wan.fused_attn",
        "video_wan_fused",
        "_ATTN_FINGERPRINTS",
        _TWAN,
        "WanAttnProcessor.__call__",
        "source",
        since = "0.37.0",
    ),
    Gate(
        "wan.vae_multigpu",
        "video_vae_multigpu",
        "_KNOWN_BODIES",
        _VWAN,
        "AutoencoderKLWan.tiled_decode",
        "body",
        since = "0.36.0",
    ),
    Gate(
        "vae.noclone",
        "diffusion_vae_noclone",
        "_KNOWN_DOWN",
        _VWAN,
        "WanResidualDownBlock.forward",
        "sha16",
        since = "0.36.0",
    ),
    Gate(
        "vae.noclone",
        "diffusion_vae_noclone",
        "_KNOWN_UP",
        _VWAN,
        "WanResidualUpBlock.forward",
        "sha16",
        since = "0.36.0",
    ),
    Gate(
        "vae.noclone",
        "diffusion_vae_noclone",
        "_KNOWN_DOWN",
        _VQ21,
        "QwenImage21ResidualDownBlock.forward",
        "sha16",
    ),
    Gate(
        "vae.noclone",
        "diffusion_vae_noclone",
        "_KNOWN_UP",
        _VQ21,
        "QwenImage21ResidualUpBlock.forward",
        "sha16",
    ),
    Gate(
        "ltx2.lean_connectors",
        "video_ltx2",
        "_LTX2_CONNECTORS_FORWARD_SHA256",
        "diffusers.pipelines.ltx2.connectors",
        "LTX2TextConnectors.forward",
        "sha64",
    ),
    Gate(
        "ltx25.qk_rope",
        "video_ltx25_qk_rope",
        "KNOWN_CALL_FINGERPRINTS[LTX2AudioVideoAttnProcessor]",
        _TLTX2,
        "LTX2AudioVideoAttnProcessor.__call__",
        "sha16",
    ),
    Gate(
        "ltx25.qk_rope",
        "video_ltx25_qk_rope",
        "KNOWN_CALL_FINGERPRINTS[LTX2PerturbedAttnProcessor]",
        _TLTX2,
        "LTX2PerturbedAttnProcessor.__call__",
        "sha16",
    ),
    Gate(
        "ltx25.stg_gates",
        "video_ltx25_stg_gates",
        "KNOWN_STOCK_FINGERPRINTS",
        _TLTX2,
        "LTX2PerturbedAttnProcessor.__call__",
        "sha16",
    ),
    Gate(
        "h3.forward",
        "video_minimax_h3_forward",
        "_KNOWN_FORWARD_SHA",
        _TH3,
        "MiniMaxH3Transformer3DModel.forward",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.vae_canvas",
        "diffusion_vae_canvas",
        "_BLEND_SHA",
        _VH3,
        "AutoencoderKLMiniMaxH3._blend",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.vae_canvas",
        "diffusion_vae_canvas",
        "_STITCH_SHA",
        _VH3,
        "AutoencoderKLMiniMaxH3._stitch_tiles",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.vae_tile_batch",
        "video_minimax_h3_vae",
        "_STITCH_TILES_SHA",
        _VH3,
        "AutoencoderKLMiniMaxH3._stitch_tiles",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.vae_sink_decode",
        "video_minimax_h3_vae",
        "_DECODE_LOOP_SHA",
        _VH3,
        "AutoencoderKLMiniMaxH3._decode",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.ref_encode",
        "video_minimax_h3_ref_encode",
        "_KNOWN_SOURCES[encode_vae_condition]",
        "diffusers.modular_pipelines.minimax_h3.encoders",
        "encode_vae_condition",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.ref_encode",
        "video_minimax_h3_ref_encode",
        "_KNOWN_SOURCES[encode]",
        _VH3,
        "AutoencoderKLMiniMaxH3.encode",
        "sha16",
        since = "0.42.0",
    ),
    Gate(
        "h3.ref_encode",
        "video_minimax_h3_ref_encode",
        "_KNOWN_SOURCES[_encode]",
        _VH3,
        "AutoencoderKLMiniMaxH3._encode",
        "sha16",
        since = "0.42.0",
    ),
)


def _raw_sha(fn: Any, n: Optional[int]) -> Optional[str]:
    try:
        digest = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    except Exception:  # noqa: BLE001
        return None
    return digest[:n] if n else digest


def _digest_fn(kind: str) -> Callable[[Any], Optional[str]]:
    if kind == "source":
        from .diffusion_autoopt.patches import source_digest
        return source_digest
    if kind == "sha16":
        return lambda fn: _raw_sha(fn, 16)
    if kind == "sha64":
        return lambda fn: _raw_sha(fn, None)
    if kind == "body":
        from .video_vae_multigpu import body_fingerprint
        return body_fingerprint
    raise ValueError(f"unknown digest kind {kind!r}")


def accepted(gate: Gate) -> frozenset:
    mod = importlib.import_module(f"{_PKG}.{gate.studio}")
    name, _, key = gate.accepted.partition("[")
    value = getattr(mod, name)
    if key:
        value = value[key.rstrip("]")]
    return frozenset(value)


def _resolve(owner: Any, target: str) -> Any:
    obj = owner
    for part in target.split("."):
        holder = obj
        obj = (
            inspect.getattr_static(holder, part, None)
            if isinstance(holder, type)
            else getattr(holder, part, None)
        )
        if isinstance(obj, (staticmethod, classmethod)):
            obj = obj.__func__
        if obj is None:
            return None
    return obj


def _patched(obj: Any) -> bool:
    """A Studio replacement sits in the slot (installed fast path), so its digest says nothing about diffusers."""
    mod = getattr(obj, "__module__", None) or ""
    if not mod.startswith("diffusers"):
        return True
    return any(n.startswith(("__unsloth", "_unsloth")) for n in getattr(obj, "__dict__", {}))


def check(gate: Gate, owner: Any = None) -> dict:
    want = accepted(gate)
    row = {
        "path": gate.path,
        "object": f"{gate.owner.rsplit('.', 1)[-1]}.{gate.target}",
        "expected": sorted(want),
    }
    if owner is None:
        try:
            owner = importlib.import_module(gate.owner)
        except ModuleNotFoundError as exc:
            # A missing optional dependency (transformers for the modular pipelines) says nothing about diffusers.
            if not (exc.name or "").startswith("diffusers"):
                return {**row, "status": "unavailable", "got": f"needs {exc.name}"}
            return {**row, "status": "absent", "got": None}
        except Exception:  # noqa: BLE001
            return {**row, "status": "absent", "got": None}
    obj = _resolve(owner, gate.target)
    if obj is None:
        return {**row, "status": "absent", "got": None}
    if _patched(obj):
        stock = getattr(obj, "__wrapped__", None)
        if stock is None or _patched(stock):
            return {**row, "status": "patched", "got": None}
        obj = stock
    got = _digest_fn(gate.kind)(obj)
    return {**row, "status": "ok" if got in want else "drift", "got": got}


def audit(gates: Optional[tuple] = None) -> list:
    """Every gate (imports each diffusers module); for tests and diagnostics, not the load path."""
    return [check(g) for g in (GATES if gates is None else gates)]


_LOCK = threading.Lock()
_SEEN: dict = {}
_DRIFT: dict = {}


def _log() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        return logging.getLogger(__name__)


def audit_loaded(logger: Any = None) -> list:
    """Check gates whose diffusers module is already imported (never imports one); never raises."""
    found = []
    try:
        for gate in GATES:
            owner = sys.modules.get(gate.owner)
            if owner is None:
                continue
            key = (gate.path, gate.target, id(owner))
            with _LOCK:
                if key in _SEEN:
                    continue
            try:
                row = check(gate, owner)
            except Exception as exc:  # noqa: BLE001
                row = {
                    "path": gate.path,
                    "object": gate.target,
                    "status": "error",
                    "got": repr(exc),
                }
            with _LOCK:
                if key in _SEEN:
                    continue
                _SEEN[key] = row
                if row["status"] != "drift":
                    continue
                _DRIFT[(row["path"], row["object"])] = row
            found.append(row)
            (logger or _log()).warning(
                "diffusion.digest_gate: %s falls back to the stock diffusers code: %s source changed "
                "(expected %s, got %s); a diffusers version this Studio build was not checked against",
                row["path"],
                row["object"],
                "/".join(row["expected"]),
                row["got"],
            )
    except Exception:  # noqa: BLE001
        pass
    return found


def status() -> Optional[dict]:
    with _LOCK:
        if not _SEEN:
            return None
        drifted = [dict(r) for r in _DRIFT.values()]
        checked = len(_SEEN)
    return {
        "drifted": drifted,
        "fast_paths_off": sorted({r["path"] for r in drifted}),
        "checked": checked,
    }


def _reset_for_tests() -> None:
    with _LOCK:
        _SEEN.clear()
        _DRIFT.clear()
