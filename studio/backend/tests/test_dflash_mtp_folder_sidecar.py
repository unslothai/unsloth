# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DFlash sidecar shipped under MTP/ (unsloth/Qwen4-35B-A3B-GGUF: MTP/dflash-Qwen4-35B-A3B-{Q8_0,Q4_K_M}.gguf beside MTP/mtp-*.gguf and MTP/DFLASH_LICENSE, MTP/DFLASH_NOTICE)."""

from __future__ import annotations

import importlib.util
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
WEIGHT = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"
MTP_Q8 = "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
MTP_Q4 = "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
LISTING = [
    WEIGHT,
    "Qwen4-35B-A3B-Q8_0.gguf",
    "mmproj-F16.gguf",
    "MTP/mtp-Qwen4-35B-A3B-BF16.gguf",
    "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    MTP_Q4,
    MTP_Q8,
    # Shipped beside the sidecars; not GGUF, never picked.
    "MTP/DFLASH_LICENSE",
    "MTP/DFLASH_NOTICE",
]


def _write_gguf(
    path: Path,
    arch: str,
    kv: dict | None = None,
    size: int = 0,
) -> Path:
    """A GGUF header: string and uint32 values, zero padded to size."""
    entries = [("general.architecture", arch), *(kv or {}).items()]
    out = [struct.pack("<IIQQ", 0x46554747, 3, 0, len(entries))]
    for key, val in entries:
        out.append(struct.pack("<Q", len(key)) + key.encode())
        if isinstance(val, int):
            out.append(struct.pack("<II", 4, val))
        else:
            out.append(struct.pack("<IQ", 8, len(val)) + val.encode())
    blob = b"".join(out)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(blob + b"\0" * max(0, size - len(blob)))
    return path


def _snapshot(
    tmp_path: Path,
    files: dict[str, str],
    repo: str = REPO,
) -> Path:
    snap = tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc"
    for name, arch in files.items():
        _write_gguf(snap / name, arch)
    return snap


@pytest.mark.parametrize(
    "path, expected",
    [
        ("dflash-Qwen4-35B-A3B-Q8_0.gguf", True),
        (MTP_Q8, True),
        ("mtp/dflash-Qwen4-35B-A3B-Q8_0.gguf", True),
        ("MTP\\dflash-Qwen4-35B-A3B-Q8_0.gguf", True),
        ("quants/dflash-Qwen4-35B-A3B-Q8_0.gguf", False),
        ("dflash/dflash-Qwen4-35B-A3B-Q8_0.gguf", False),
        ("a/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", False),
        ("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", False),
        ("MTP/Qwen4-35B-A3B-DFlash-Q8_0.gguf", False),
    ],
)
def test_dflash_sidecar_path(path, expected):
    from core.inference.llama_cpp import _is_dflash_sidecar_path, _is_root_dflash_drafter_path

    assert _is_dflash_sidecar_path(path, qwen4 = True) is expected
    # MTP/ is Qwen4-only: off by default, root-only as released Studio.
    assert _is_dflash_sidecar_path(path) is (expected and "/" not in path.replace("\\", "/"))
    # Released Studio's root-only predicate is unchanged.
    assert _is_root_dflash_drafter_path(path) is (expected and "/" not in path.replace("\\", "/"))


def _download_pick(
    monkeypatch,
    listing,
    *,
    near_path = None,
    sizes = None,
    repo = REPO,
):
    from core.inference.llama_cpp import LlamaCppBackend
    import core.inference.llama_cpp as llama_cpp_module

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_dflash": True}),
    )
    monkeypatch.setattr(
        llama_cpp_module, "_companion_snapshot_sibling", lambda near_path, pick: None
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_remote_root_gguf_sizes", staticmethod(lambda r, t = None: sizes or {})
    )
    picked = {}

    def _fake_companion(*, pick, **_kw):
        picked["name"] = pick(listing)
        return None

    b = LlamaCppBackend()
    b._download_companion_gguf = _fake_companion
    b._download_dflash(hf_repo = repo, near_path = near_path, binary = "/fake/llama-server")
    return picked.get("name")


def test_download_picks_the_mtp_folder_q8_sidecar(monkeypatch):
    assert _download_pick(monkeypatch, LISTING) == MTP_Q8


def test_download_prefers_a_root_sidecar_over_the_mtp_folder(monkeypatch):
    root = "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    assert _download_pick(monkeypatch, [*LISTING, root]) == root


def test_download_ignores_a_dflash_weight_outside_mtp(monkeypatch):
    listing = [WEIGHT, "quants/dflash-Qwen4-35B-A3B-Q8_0.gguf", "dflash/dflash-x-Q8_0.gguf"]
    assert _download_pick(monkeypatch, listing) is None


def test_download_size_bound_covers_mtp_folder_entries(monkeypatch, tmp_path):
    weight = tmp_path / WEIGHT
    weight.write_bytes(b"x" * 4_000)
    sizes = {WEIGHT: 4_000, MTP_Q8: 40_000, MTP_Q4: 500}
    assert _download_pick(monkeypatch, LISTING, near_path = str(weight), sizes = sizes) == MTP_Q4


def test_size_bound_holds_for_a_qwen4_weight_in_a_neutral_repo(monkeypatch, tmp_path):
    import huggingface_hub
    from core.inference.llama_cpp import LlamaCppBackend
    import core.inference.llama_cpp as llama_cpp_module

    repo = "org/custom-GGUF"
    weight = tmp_path / WEIGHT
    weight.write_bytes(b"x" * 4_000)
    siblings = [
        SimpleNamespace(rfilename = WEIGHT, size = 4_000),
        SimpleNamespace(rfilename = MTP_Q8, size = 40_000),
        SimpleNamespace(rfilename = MTP_Q4, size = 500),
    ]
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_dflash": True}),
    )
    monkeypatch.setattr(
        llama_cpp_module, "_companion_snapshot_sibling", lambda near_path, pick: None
    )
    monkeypatch.setattr(
        huggingface_hub, "model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
    )
    picked = {}

    def _fake_companion(*, pick, **_kw):
        picked["name"] = pick(LISTING)
        return None

    b = LlamaCppBackend()
    b._download_companion_gguf = _fake_companion
    b._download_dflash(hf_repo = repo, near_path = str(weight), binary = "/fake/llama-server")
    # The oversized Q8_0 sidecar is bounded out, as in a Qwen4-named repo.
    assert picked.get("name") == MTP_Q4


def test_remote_sizes_include_mtp_folder_sidecars(monkeypatch):
    import huggingface_hub
    from core.inference.llama_cpp import LlamaCppBackend

    siblings = [
        SimpleNamespace(rfilename = WEIGHT, size = 10),
        SimpleNamespace(rfilename = MTP_Q8, size = 20),
        SimpleNamespace(rfilename = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", size = 30),
        SimpleNamespace(rfilename = "quants/dflash-x-Q8_0.gguf", size = 40),
    ]
    monkeypatch.setattr(
        huggingface_hub, "model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
    )
    assert LlamaCppBackend._remote_root_gguf_sizes(REPO) == {WEIGHT: 10, MTP_Q8: 20}


def test_download_fetches_only_the_chosen_mtp_folder_file(monkeypatch, tmp_path):
    import huggingface_hub
    from core.inference.llama_cpp import LlamaCppBackend
    import core.inference.llama_cpp as llama_cpp_module

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_dflash": True}),
    )
    monkeypatch.setattr(
        llama_cpp_module, "_companion_snapshot_sibling", lambda near_path, pick: None
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_remote_root_gguf_sizes", staticmethod(lambda r, t = None: {})
    )
    monkeypatch.setattr(llama_cpp_module, "_hub_download_in_flight", lambda repo: False)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo, token = None: LISTING)
    downloads: list = []

    def _fake_download(repo, filename, token, **_kw):
        downloads.append((repo, filename))
        return str(_write_gguf(tmp_path / "dl" / filename, "dflash"))

    monkeypatch.setattr(llama_cpp_module, "hf_hub_download_with_xet_fallback", _fake_download)
    got = LlamaCppBackend()._download_dflash(hf_repo = REPO, binary = "/fake/llama-server")
    assert downloads == [(REPO, MTP_Q8)]
    assert got == str(tmp_path / "dl" / MTP_Q8)


def test_snapshot_reuse_finds_the_mtp_folder_sidecar(monkeypatch, tmp_path):
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_dflash": True}),
    )
    snap = _snapshot(
        tmp_path,
        {WEIGHT: "qwen4exp", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf": "qwen4exp", MTP_Q8: "dflash"},
    )
    b = LlamaCppBackend()
    b._download_companion_gguf = lambda **_kw: pytest.fail("cached sidecar must not refetch")
    got = b._download_dflash(hf_repo = REPO, near_path = str(snap / WEIGHT), binary = "/x")
    assert got == str(snap / MTP_Q8)


def test_snapshot_reuse_skips_an_mtp_folder_impostor(monkeypatch, tmp_path):
    """Header verified before use: a dflash- name with a weight header is not a sidecar."""
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_dflash": True}),
    )
    snap = _snapshot(tmp_path, {WEIGHT: "qwen4exp", MTP_Q8: "qwen4exp", MTP_Q4: "dflash"})
    b = LlamaCppBackend()
    b._download_companion_gguf = lambda **_kw: None
    got = b._download_dflash(hf_repo = REPO, near_path = str(snap / WEIGHT), binary = "/x")
    assert got == str(snap / MTP_Q4)


def test_offline_cached_scan_finds_the_mtp_folder_sidecar(tmp_path):
    from core.inference.llama_cpp import LlamaCppBackend

    snap = _snapshot(
        tmp_path,
        {
            WEIGHT: "qwen4exp",
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf": "qwen4exp",
            MTP_Q4: "dflash",
            MTP_Q8: "dflash",
            "quants/dflash-other-Q8_0.gguf": "dflash",
        },
    )
    b = LlamaCppBackend()
    hub = str(tmp_path / "hub")
    assert b._cached_repo_dflash_drafter(REPO, cache_dir = hub) == str(snap / MTP_Q8)
    assert b._cached_repo_dflash_drafter(REPO, cache_dir = hub, near_path = str(snap / WEIGHT)) == str(
        snap / MTP_Q8
    )


def test_offline_cached_scan_prefers_root(tmp_path):
    from core.inference.llama_cpp import LlamaCppBackend

    snap = _snapshot(
        tmp_path,
        {WEIGHT: "qwen4exp", MTP_Q8: "dflash", "dflash-Qwen4-35B-A3B-Q4_K_M.gguf": "dflash"},
    )
    got = LlamaCppBackend()._cached_repo_dflash_drafter(REPO, cache_dir = str(tmp_path / "hub"))
    assert got == str(snap / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf")


def test_local_detection_finds_mtp_folder_and_prefers_root(tmp_path):
    from utils.models.drafters import detect_dflash_file

    weight = _write_gguf(tmp_path / WEIGHT, "qwen4exp")
    _write_gguf(tmp_path / "mtp" / "mtp-Qwen4-35B-A3B-Q8_0.gguf", "qwen4exp")
    nested = _write_gguf(tmp_path / "mtp" / "dflash-Qwen4-35B-A3B-Q8_0.gguf", "dflash")
    _write_gguf(tmp_path / "quants" / "dflash-Qwen4-35B-A3B-BF16.gguf", "dflash")
    assert detect_dflash_file(str(weight)) == str(nested)
    root = _write_gguf(tmp_path / "dflash-kquant.gguf", "dflash")
    assert detect_dflash_file(str(weight)) == str(root)


def test_plan_uses_the_repo_id_for_a_generically_named_qwen4_weight():
    from hub.utils.gguf_plan import build_gguf_variant_plans, resolve_variant_plan

    siblings = [
        SimpleNamespace(rfilename = n, size = s, lfs = {"sha256": n})
        for n, s in (("model-Q4_K_M.gguf", 20_000), (MTP_Q8, 900))
    ]
    # Same family decision as _download_dflash (repo id + weight name): the repo makes it Qwen4.
    assert MTP_Q8 in build_gguf_variant_plans(siblings, REPO)["q4_k_m"].target_filenames
    assert MTP_Q8 in resolve_variant_plan(siblings, "Q4_K_M", REPO).target_filenames
    assert MTP_Q8 not in build_gguf_variant_plans(siblings)["q4_k_m"].target_filenames


def test_mtp_folder_sidecar_is_never_a_main_quant(tmp_path):
    from hub.utils.gguf_plan import build_gguf_variant_plans
    from core.inference.llama_cpp import _is_companion_gguf_path
    from utils.models.model_config import list_local_gguf_variants

    sizes = {WEIGHT: 20_000, "Qwen4-35B-A3B-Q8_0.gguf": 36_000, MTP_Q8: 900, MTP_Q4: 500}
    siblings = [
        SimpleNamespace(rfilename = n, size = sizes.get(n, 100), lfs = {"sha256": n}) for n in LISTING
    ]
    plans = build_gguf_variant_plans(siblings)
    assert set(plans) == {"ud-q4_k_xl", "q8_0"}
    for plan in plans.values():
        assert not any("dflash" in f.lower() for f in plan.main_filenames)
    # The planned sidecar is the one the loader fetches (Q8_0 first), and it is counted in the size.
    assert MTP_Q8 in plans["ud-q4_k_xl"].target_filenames
    assert MTP_Q4 not in plans["ud-q4_k_xl"].target_filenames
    assert _is_companion_gguf_path(MTP_Q8)

    for name in (WEIGHT, MTP_Q8, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"):
        _write_gguf(tmp_path / name, "dflash" if "dflash" in name else "qwen4exp", size = 64)
    variants, _ = list_local_gguf_variants(str(tmp_path))
    assert all("dflash" not in str(getattr(v, "filename", v)).lower() for v in variants)


def test_plan_prefers_root_sidecar():
    from hub.utils.gguf_plan import preferred_dflash_sibling

    siblings = [
        SimpleNamespace(rfilename = n)
        for n in (WEIGHT, MTP_Q8, "dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "quants/dflash-x.gguf")
    ]
    assert (
        preferred_dflash_sibling(siblings, WEIGHT).rfilename == "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    )
    assert preferred_dflash_sibling(siblings[:2], WEIGHT).rfilename == MTP_Q8


def test_remote_estimator_counts_the_mtp_folder_sidecar(monkeypatch):
    import huggingface_hub
    import routes.inference as inference_routes

    siblings = [
        SimpleNamespace(rfilename = WEIGHT, size = 20_000),
        SimpleNamespace(rfilename = MTP_Q8, size = 900),
        SimpleNamespace(rfilename = "quants/dflash-x-Q8_0.gguf", size = 5_000),
    ]
    monkeypatch.setattr(
        huggingface_hub, "model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
    )
    kw = dict(hf_token = None, include_mmproj = False, include_mtp = False, weight_bytes = 20_000)
    assert inference_routes._remote_gguf_companion_bytes(REPO, include_dflash = True, **kw) == 900
    assert inference_routes._remote_gguf_companion_bytes(REPO, include_dflash = False, **kw) == 0


def test_remote_estimator_counts_mtp_sidecar_for_a_qwen4_weight_in_a_neutral_repo(monkeypatch):
    import huggingface_hub
    import routes.inference as inference_routes

    siblings = [
        SimpleNamespace(rfilename = WEIGHT, size = 20_000),
        SimpleNamespace(rfilename = MTP_Q8, size = 900),
    ]
    monkeypatch.setattr(
        huggingface_hub, "model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
    )
    kw = dict(hf_token = None, include_mmproj = False, include_mtp = False, weight_bytes = 20_000)
    repo = "org/custom-GGUF"
    # Same family decision as _download_dflash: the weight name makes it Qwen4.
    assert (
        inference_routes._remote_gguf_companion_bytes(
            repo, include_dflash = True, weight_name = WEIGHT, **kw
        )
        == 900
    )
    assert inference_routes._remote_gguf_companion_bytes(repo, include_dflash = True, **kw) == 0


def test_local_estimate_detects_the_mtp_folder_sidecar(tmp_path):
    import routes.inference as inference_routes

    weight = _write_gguf(tmp_path / WEIGHT, "qwen4exp")
    sidecar = _write_gguf(tmp_path / MTP_Q8, "dflash")
    cfg = inference_routes.ModelConfig(
        identifier = REPO,
        display_name = REPO,
        path = str(tmp_path),
        is_local = False,
        is_cached = True,
        is_vision = False,
        is_lora = False,
        is_gguf = True,
        gguf_file = None,
    )
    local = inference_routes._localized_estimate_config(cfg, str(weight))
    assert local.gguf_dflash_file == str(sidecar)


def _load_route():
    spec = importlib.util.spec_from_file_location(
        "inference_route_dflash_mtp_test", _BACKEND_DIR / "routes" / "inference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qwen4_auto_gate_applies_to_the_mtp_folder_sidecar(tmp_path):
    """#22357: Auto uses the MTP/ sidecar only on a build with the LLAMA_DFLASH2_HC_MEAN fix."""
    import core.inference.llama_cpp as llama_cpp_module
    from core.inference.llama_cpp import LlamaCppBackend

    route = _load_route()
    target = _write_gguf(
        tmp_path / "Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4exp", {"general.name": "Qwen4-35B-A3B"}, 2000
    )
    dflash = _write_gguf(tmp_path / MTP_Q8, "dflash", size = 3000)

    def _estimate(
        fixed,
        spec,
        opt_in = "1",
    ):
        cfg = SimpleNamespace(
            gguf_file = str(target),
            gguf_mmproj_file = None,
            gguf_mtp_file = None,
            gguf_dspark_file = None,
            gguf_dflash_file = str(dflash),
            gguf_hf_repo = None,
            gguf_variant = None,
        )
        with (
            patch.object(route, "_estimate_gguf_kv_gb", return_value = 0.0),
            patch.object(route, "_remote_gguf_compute_reserve_gb", return_value = 0.0),
            patch.object(
                LlamaCppBackend,
                "probe_server_capabilities",
                classmethod(lambda cls, binary = None: {"supports_dflash": True}),
            ),
            patch.object(LlamaCppBackend, "_find_llama_server_binary", lambda **_k: "/x/server"),
            patch.object(llama_cpp_module, "_llama_build_has_dflash2_tap_fix", lambda _b: fixed),
            patch.dict(os.environ, {}, clear = False),
        ):
            os.environ.pop("LLAMA_DFLASH2_HC_MEAN", None)
            # Auto prices DFlash only under the UNSLOTH_AUTO_DFLASH opt-in (12-10); otherwise it keeps MTP.
            if opt_in is None:
                os.environ.pop("UNSLOTH_AUTO_DFLASH", None)
            else:
                os.environ["UNSLOTH_AUTO_DFLASH"] = opt_in
            return route._estimate_gguf_required_gb(cfg, speculative_type = spec)

    # (build has the tap fix, speculative type, UNSLOTH_AUTO_DFLASH) -> bytes charged: target 2000, + sidecar 3000.
    # Unset (#22765): Qwen4 Auto may pick DFlash2 at load by free VRAM, so the estimate charges the drafter; "0"
    # keeps Auto on MTP. Without the tap fix Auto never loads DFlash; choosing DFlash always charges it.
    expected = {
        (True, "auto", "1"): 5000,
        (True, "auto", None): 5000,
        (True, "auto", "0"): 2000,
        (False, "auto", "1"): 2000,
        (False, "auto", None): 2000,
        (False, "auto", "0"): 2000,
        **{(fixed, "dflash", opt): 5000 for fixed in (True, False) for opt in ("1", None, "0")},
    }
    got = {key: round(_estimate(*key[:2], opt_in = key[2]) * 1024**3) for key in expected}
    assert got == expected
    with patch.object(llama_cpp_module, "_llama_build_has_dflash2_tap_fix", lambda _b: True):
        assert not llama_cpp_module._qwen4_dflash2_lacks_tap_fix("/x/server", str(target))
    with patch.object(llama_cpp_module, "_llama_build_has_dflash2_tap_fix", lambda _b: False):
        assert llama_cpp_module._qwen4_dflash2_lacks_tap_fix("/x/server", str(target))


def test_depth_defaults_read_the_mtp_folder_sidecar(tmp_path):
    """#22235: draft depth is capped by the sidecar's dflash.block_size wherever it sits."""
    from core.inference.llama_cpp import _dflash_block_size, _dflash_default_draft_n_max

    sidecar = _write_gguf(tmp_path / MTP_Q8, "dflash", {"dflash.block_size": 3})
    assert _dflash_block_size(str(sidecar)) == 3
    assert _dflash_default_draft_n_max(str(sidecar), backend = "cuda", spilled = False) <= 2


def test_estimate_probe_pick_matches_the_launch_pick(tmp_path):
    """/kv-cache-estimate's Auto probe uses the launch ranking: root or MTP/ only, Q8_0 first, not lexical."""
    from core.inference.llama_cpp import _companion_snapshot_sibling, _pick_dflash_sidecar

    assert _pick_dflash_sidecar(LISTING, WEIGHT) == MTP_Q8
    root = "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    assert _pick_dflash_sidecar([*LISTING, root], WEIGHT) == root
    # The dflash- basename prefix is the only marker, under MTP/ too.
    assert (
        _pick_dflash_sidecar(
            [WEIGHT, "MTP/Qwen4-35B-A3B-DFlash2-Q8_0.gguf", "quants/dflash-x-Q8_0.gguf"], WEIGHT
        )
        is None
    )
    snap = _snapshot(tmp_path, {WEIGHT: "qwen4exp", MTP_Q4: "dflash", MTP_Q8: "dflash"})
    picked = _companion_snapshot_sibling(
        str(snap / WEIGHT), lambda names: _pick_dflash_sidecar(names, WEIGHT)
    )
    assert picked == str(snap / MTP_Q8)


def test_a_non_prefixed_dflash_name_under_mtp_is_not_a_drafter_launch():
    from core.inference.llama_cpp import _is_dflash_sidecar_path, _pick_mtp

    name = "MTP/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
    assert not _is_dflash_sidecar_path(name)
    assert _pick_mtp([WEIGHT, name, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"]) != name


# Non-Qwen4 repos (Qwen3.8-Flash-Next shares arch qwen4exp; Gemma): MTP/dflash-*.gguf is NOT a sidecar
# anywhere, exactly as on origin/main; only a root dflash-*.gguf counts.
NON_QWEN4 = [
    ("unsloth/Qwen3.8-Flash-Next-GGUF", "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf", "Qwen3.8-Flash-Next"),
    ("unsloth/gemma-4-31B-it-GGUF", "gemma-4-31B-it-UD-Q4_K_XL.gguf", "gemma-4-31B-it"),
]


def _non_qwen4_listing(weight: str, stem: str) -> list[str]:
    return [
        weight,
        f"{stem}-Q8_0.gguf",
        f"MTP/mtp-{stem}-Q8_0.gguf",
        f"MTP/dflash-{stem}-Q8_0.gguf",
        f"MTP/dflash-{stem}-Q4_K_M.gguf",
    ]


@pytest.mark.parametrize("repo, weight, stem", NON_QWEN4)
def test_non_qwen4_launch_pick_ignores_mtp_folder(monkeypatch, repo, weight, stem):
    listing = _non_qwen4_listing(weight, stem)
    assert _download_pick(monkeypatch, listing, repo = repo) is None
    root = f"dflash-{stem}-Q8_0.gguf"
    assert _download_pick(monkeypatch, [*listing, root], repo = repo) == root


@pytest.mark.parametrize("repo, weight, stem", NON_QWEN4)
def test_non_qwen4_remote_sizes_list_mtp_folder_but_launch_ignores_it(
    monkeypatch, repo, weight, stem
):
    import huggingface_hub
    from core.inference.llama_cpp import LlamaCppBackend

    siblings = [
        SimpleNamespace(rfilename = weight, size = 10),
        SimpleNamespace(rfilename = f"MTP/dflash-{stem}-Q8_0.gguf", size = 20),
    ]
    monkeypatch.setattr(
        huggingface_hub, "model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
    )
    # Sizes are a lookup; the non-Qwen4 launch pick still ignores MTP/ (test_non_qwen4_launch_pick_ignores_mtp_folder).
    assert LlamaCppBackend._remote_root_gguf_sizes(repo) == {
        weight: 10,
        f"MTP/dflash-{stem}-Q8_0.gguf": 20,
    }


@pytest.mark.parametrize("repo, weight, stem", NON_QWEN4)
def test_non_qwen4_download_plan_ignores_mtp_folder(repo, weight, stem):
    from hub.utils.gguf_plan import (
        build_gguf_variant_plans,
        dflash_plan_files,
        preferred_dflash_sibling,
    )

    listing = _non_qwen4_listing(weight, stem)
    siblings = [SimpleNamespace(rfilename = n, size = 100, lfs = {"sha256": n}) for n in listing]
    plans = build_gguf_variant_plans(siblings)
    assert plans
    for plan in plans.values():
        assert not any(f.lower().startswith("mtp/dflash-") for f in plan.target_filenames)
    assert preferred_dflash_sibling(siblings, weight, model_names = [repo]) is None
    assert dflash_plan_files(siblings, weight, max_bytes = 10_000, model_names = [repo]) == ()
    root = SimpleNamespace(rfilename = f"dflash-{stem}-Q8_0.gguf", size = 50, lfs = {"sha256": "r"})
    assert preferred_dflash_sibling([*siblings, root], weight).rfilename == root.rfilename


@pytest.mark.parametrize("repo, weight, stem", NON_QWEN4)
def test_non_qwen4_estimate_probe_ignores_mtp_folder(tmp_path, repo, weight, stem):
    from core.inference.llama_cpp import _companion_snapshot_sibling, _pick_dflash_sidecar

    listing = _non_qwen4_listing(weight, stem)
    assert _pick_dflash_sidecar(listing, weight, [repo]) is None
    root = f"dflash-{stem}-Q8_0.gguf"
    assert _pick_dflash_sidecar([*listing, root], weight, [repo]) == root
    snap = _snapshot(
        tmp_path,
        {weight: "qwen4exp", f"MTP/dflash-{stem}-Q8_0.gguf": "dflash"},
        repo = repo,
    )
    assert (
        _companion_snapshot_sibling(
            str(snap / weight), lambda names: _pick_dflash_sidecar(names, weight, [repo])
        )
        is None
    )


@pytest.mark.parametrize("repo, weight, stem", NON_QWEN4)
def test_non_qwen4_sizing_ignores_mtp_folder(monkeypatch, repo, weight, stem):
    import huggingface_hub
    import routes.inference as inference_routes

    siblings = [
        SimpleNamespace(rfilename = weight, size = 20_000),
        SimpleNamespace(rfilename = f"MTP/dflash-{stem}-Q8_0.gguf", size = 900),
    ]
    monkeypatch.setattr(
        huggingface_hub, "model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
    )
    kw = dict(hf_token = None, include_mmproj = False, include_mtp = False, weight_bytes = 20_000)
    assert inference_routes._remote_gguf_companion_bytes(repo, include_dflash = True, **kw) == 0


@pytest.mark.parametrize("repo, weight, stem", NON_QWEN4)
def test_non_qwen4_offline_and_local_scan_ignore_mtp_folder(tmp_path, repo, weight, stem):
    from core.inference.llama_cpp import LlamaCppBackend
    from utils.models.drafters import detect_dflash_file

    snap = _snapshot(
        tmp_path,
        {weight: "qwen4exp", f"MTP/dflash-{stem}-Q8_0.gguf": "dflash"},
        repo = repo,
    )
    hub = str(tmp_path / "hub")
    b = LlamaCppBackend()
    assert b._cached_repo_dflash_drafter(repo, cache_dir = hub) is None
    assert b._cached_repo_dflash_drafter(repo, cache_dir = hub, near_path = str(snap / weight)) is None
    assert detect_dflash_file(str(snap / weight)) is None
    # A root sidecar still counts, as on origin/main.
    root = _write_gguf(snap / f"dflash-{stem}-Q8_0.gguf", "dflash")
    assert b._cached_repo_dflash_drafter(repo, cache_dir = hub) == str(root)
    assert detect_dflash_file(str(snap / weight)) == str(root)
