# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from types import SimpleNamespace

import pytest

import core.inference.video_gguf_default as gd

H3_FILES = [
    *(
        f"minimax_h3_fl2va_pruned-{q}.gguf"
        for q in ("Q2_K", "Q3_K", "Q4_K", "Q5_0", "Q6_K", "Q8_0", "UD-Q2_K_XL", "UD-Q3_K_XL")
    ),
    *(
        f"minimax_h3_ref2va_pruned-{q}.gguf"
        for q in ("Q2_K", "Q3_K", "Q4_K", "Q5_0", "Q6_K", "Q8_0")
    ),
    "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
    "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
]
LTX25_FILES = [
    *(f"ltx-2.5-22b-dev-{q}.gguf" for q in ("BF16", "Q2_K", "Q4_K_M", "UD-Q4_K_XL", "Q8_0")),
    *(
        f"distilled/ltx-2.5-22b-distilled-{q}.gguf"
        for q in ("BF16", "Q2_K", "Q4_K_M", "UD-Q4_K_XL", "Q8_0")
    ),
]
LTX23_FILES = [
    f"{folder}ltx-2.3-22b-{build}-{q}.gguf"
    for folder, build in (
        ("", "dev"),
        ("distilled/", "distilled"),
        ("distilled-1.1/", "distilled-1.1"),
    )
    for q in ("BF16", "Q2_K", "Q4_K_M", "UD-Q4_K_M", "Q8_0")
]
LTX23 = "unsloth/LTX-2.3-GGUF"
LTX23_PICK = "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf"


def _hub_and_disk(
    monkeypatch,
    tmp_path,
    listed,
    on_disk = (),
):
    """The Hub lists ``listed`` for LTX-2.3; ``on_disk`` is in the only cache."""
    import huggingface_hub
    import hub.utils.hf_cache_state as cs

    snap = tmp_path / "models--unsloth--LTX-2.3-GGUF" / "snapshots" / "abc"
    for name in on_disk:
        (snap / name).parent.mkdir(parents = True, exist_ok = True)
        (snap / name).write_bytes(b"GGUF")
    monkeypatch.setattr(cs, "hf_cache_roots", lambda scan_errors = None: [tmp_path])
    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **k: list(listed)
    )


def test_h3_default_is_a_keyframes_denoiser_never_the_encoder():
    pick = gd.pick_default_denoiser("unsloth/MiniMax-H3-GGUF", H3_FILES)
    assert pick == "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"
    assert gd.pick_default_denoiser(
        "unsloth/MiniMax-H3-GGUF", H3_FILES, h3_task = "ref2va"
    ).startswith("minimax_h3_ref2va_pruned-")
    assert (
        gd.pick_default_denoiser("unsloth/MiniMax-H3-GGUF", [f for f in H3_FILES if "qwen3vl" in f])
        is None
    )


def test_ltx25_default_is_the_distilled_build():
    assert (
        gd.pick_default_denoiser("unsloth/LTX-2.5-GGUF", LTX25_FILES)
        == "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"
    )


def test_ltx23_default_is_the_distilled_build_with_its_recipe():
    from core.inference.video_families import default_video_generation_params
    from core.inference.video_ltx2 import ltx2_distilled_ids

    pick = gd.pick_default_denoiser(LTX23, LTX23_FILES)
    assert pick == LTX23_PICK
    # 8 single passes; the dev files run 40 steps with guidance, STG and modality passes.
    assert default_video_generation_params(pick, LTX23, family = "ltx-2") == (8, 1.0)
    assert ltx2_distilled_ids(pick, LTX23)


def test_ltx2_default_is_not_the_file_with_2_bit_layers():
    from hub.services.models.gguf_variants import _default_variant_key

    repo, stem = "unsloth/LTX-2-GGUF", "ltx-2-19b-dev-"
    files = [f"{stem}{q}.gguf" for q in ("BF16", "Q2_K", "Q4_K_M", "Q8_0")]
    files += [f"{stem}UD-{q}.gguf" for q in ("Q2_K_L", "Q2_K_XL", "Q3_K_M", "Q4_K_S")]

    def listed(names):
        return _default_variant_key(
            [SimpleNamespace(filename = n, quant = n[len(stem) : -5]) for n in names], repo
        )

    assert gd.pick_default_denoiser(repo, files) == f"{stem}Q4_K_M.gguf"
    assert listed(files) == "Q4_K_M"
    # Alone on the disk it is still the one that loads.
    assert listed([f"{stem}UD-Q2_K_XL.gguf"]) == "UD-Q2_K_XL"
    other = ["wan-UD-Q2_K_XL.gguf", "wan-Q4_K_M.gguf"]
    assert gd.pick_default_denoiser("someone/Wan-GGUF", other) == "wan-UD-Q2_K_XL.gguf"


LTX2_FILES = {q: f"ltx-2-19b-dev-{q}.gguf" for q in ("Q4_K_M", "UD-Q2_K_XL", "Q8_0")}
ltx2_on_disk = pytest.mark.parametrize(
    "on_disk, want",
    [
        ((), "Q4_K_M"),
        (("UD-Q2_K_XL",), "UD-Q2_K_XL"),
        (("UD-Q2_K_XL", "Q4_K_M"), "Q4_K_M"),
        (("Q8_0",), "Q4_K_M"),
    ],
)


@ltx2_on_disk
def test_a_load_of_ltx2_by_name_keeps_the_ud_file_on_the_disk(monkeypatch, on_disk, want):
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **k: list(LTX2_FILES.values())
    )
    monkeypatch.setattr(gd, "_cached_names", lambda repo: [LTX2_FILES[q] for q in on_disk])
    assert gd.resolve_default_video_gguf("unsloth/LTX-2-GGUF") == LTX2_FILES[want]


@ltx2_on_disk
def test_the_mcp_server_names_the_ltx2_file_that_a_load_takes(on_disk, want):
    pytest.importorskip("fastmcp")
    from studio_mcp.placement import pick_variant

    rows = [{"quant": q, "filename": n, "downloaded": q in on_disk} for q, n in LTX2_FILES.items()]
    listing = {"repo_id": "unsloth/LTX-2-GGUF", "default_variant": "Q4_K_M", "variants": rows}
    assert pick_variant(listing, None)["quant"] == want


@pytest.mark.parametrize(
    "on_disk, want",
    [
        ((), LTX23_PICK),
        (("ltx-2.3-22b-dev-Q8_0.gguf",), "ltx-2.3-22b-dev-Q8_0.gguf"),
        (("ltx-2.3-22b-dev-Q8_0.gguf", LTX23_PICK), LTX23_PICK),
        (("vae/ltx-2.3-22b-dev_video_vae.safetensors",), LTX23_PICK),
    ],
)
def test_a_pc_with_only_dev_files_downloads_nothing_new(monkeypatch, tmp_path, on_disk, want):
    _hub_and_disk(monkeypatch, tmp_path, LTX23_FILES, on_disk)
    assert gd.resolve_default_video_gguf(LTX23) == want


def test_a_dev_link_without_its_blob_is_not_on_disk(monkeypatch, tmp_path):
    dev = "ltx-2.3-22b-dev-Q8_0.gguf"
    _hub_and_disk(monkeypatch, tmp_path, LTX23_FILES, (dev,))
    link = next(tmp_path.rglob(dev))
    link.unlink()
    try:
        link.symlink_to(tmp_path / "deleted-blob")
    except OSError:
        pytest.skip("this account cannot create symlinks")
    assert gd.resolve_default_video_gguf(LTX23) == LTX23_PICK


def test_companion_files_are_never_a_default():
    files = [
        "text_encoders/gemma-Q4_K_M.gguf",
        "vae/wan-Q8_0.gguf",
        "umt5-xxl-Q8_0.gguf",
        "wan2.2-Q4_K_M.gguf",
    ]
    assert gd.pick_default_denoiser("someone/Wan-GGUF", files) == "wan2.2-Q4_K_M.gguf"


def test_only_the_first_split_shard_is_a_pick():
    files = ["big-Q4_K_M-00001-of-00002.gguf", "big-Q4_K_M-00002-of-00002.gguf"]
    assert gd.pick_default_denoiser("someone/Big-GGUF", files) == "big-Q4_K_M-00001-of-00002.gguf"


def test_fill_only_touches_a_bare_gguf_repo(monkeypatch):
    monkeypatch.setattr(
        gd, "resolve_default_video_gguf", lambda repo, **k: "minimax_h3_fl2va_pruned-Q4_K.gguf"
    )
    repo = "unsloth/MiniMax-H3-GGUF"
    assert gd.fill_default_video_gguf(repo, None, None) == (
        "minimax_h3_fl2va_pruned-Q4_K.gguf",
        "gguf",
    )
    assert gd.fill_default_video_gguf(repo, "x.gguf", None) == ("x.gguf", None)
    assert gd.fill_default_video_gguf(repo, None, "pipeline") == (None, "pipeline")
    assert gd.fill_default_video_gguf("Lightricks/LTX-2.5-Diffusers", None, None) == (None, None)


def test_offline_lists_the_cache(monkeypatch, tmp_path):
    from huggingface_hub import constants

    snap = tmp_path / "models--unsloth--MiniMax-H3-GGUF" / "snapshots" / "abc"
    snap.mkdir(parents = True)
    for name in ("minimax_h3_fl2va_pruned-Q2_K.gguf", "qwen3vl_32b_minimax_h3-Q2_K_M.gguf"):
        (snap / name).write_bytes(b"GGUF")
    # A Studio-configured cache root, not the import-time HF_HUB_CACHE.
    import hub.utils.hf_cache_state as cs

    monkeypatch.setattr(cs, "hf_cache_roots", lambda scan_errors = None: [tmp_path])
    stale = tmp_path / "stale"
    stale.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(stale))

    def _no_listing(*a, **k):
        raise AssertionError("an offline load must not list the Hub")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", _no_listing)
    assert (
        gd.resolve_default_video_gguf("unsloth/MiniMax-H3-GGUF", local_files_only = True)
        == "minimax_h3_fl2va_pruned-Q2_K.gguf"
    )


def test_unlistable_repo_keeps_the_request(monkeypatch, tmp_path):
    from huggingface_hub import constants

    import hub.utils.hf_cache_state as cs

    monkeypatch.setattr(cs, "hf_cache_roots", lambda scan_errors = None: [tmp_path])
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))

    def _fail(*a, **k):
        raise OSError("offline")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", _fail)
    assert gd.fill_default_video_gguf("unsloth/MiniMax-H3-GGUF", None, None) == (None, None)


def test_route_fills_the_default_before_validation(monkeypatch):
    import routes.video as rv

    monkeypatch.setattr(
        gd, "resolve_default_video_gguf", lambda repo, **k: "minimax_h3_fl2va_pruned-Q4_K.gguf"
    )
    req = SimpleNamespace(
        model_path = "unsloth/MiniMax-H3-GGUF",
        gguf_filename = None,
        model_kind = None,
        hf_token = None,
        h3_task = None,
    )
    kind = asyncio.run(rv._fill_default_gguf(req, "pipeline", local_files_only = False))
    assert kind == "gguf" and req.gguf_filename == "minimax_h3_fl2va_pruned-Q4_K.gguf"
    pinned = SimpleNamespace(
        model_path = "unsloth/MiniMax-H3-GGUF",
        gguf_filename = None,
        model_kind = "pipeline",
        hf_token = None,
        h3_task = None,
    )
    assert (
        asyncio.run(rv._fill_default_gguf(pinned, "pipeline", local_files_only = False)) == "pipeline"
    )
    as_gguf = SimpleNamespace(
        model_path = "unsloth/MiniMax-H3-GGUF",
        gguf_filename = None,
        model_kind = "gguf",
        hf_token = None,
        h3_task = None,
    )
    assert asyncio.run(rv._fill_default_gguf(as_gguf, "gguf", local_files_only = False)) == "gguf"
    assert as_gguf.gguf_filename == "minimax_h3_fl2va_pruned-Q4_K.gguf"


def test_begin_load_validates_the_filled_pick(monkeypatch):
    """API callers skip the route, so begin_load must fill the pick before validating."""
    import core.inference.video as v

    monkeypatch.setattr(
        gd, "resolve_default_video_gguf", lambda repo, **k: "minimax_h3_fl2va_pruned-Q4_K.gguf"
    )
    seen = {}

    class _Stop(Exception):
        pass

    def _validate(self, repo_id, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(v.VideoBackend, "validate_load_request", _validate)
    monkeypatch.setattr(
        "core.inference.diffusion_nvfp4_route.plan_nvfp4_route", lambda **k: None, raising = False
    )
    backend = v.VideoBackend.__new__(v.VideoBackend)
    with pytest.raises(_Stop):
        v.VideoBackend.begin_load(backend, "unsloth/MiniMax-H3-GGUF", gpu_ids = [0])
    assert seen["gguf_filename"] == "minimax_h3_fl2va_pruned-Q4_K.gguf"
    assert seen["model_kind"] == "gguf"


def test_begin_load_of_the_bare_ltx23_repo_takes_the_distilled_file(monkeypatch, tmp_path):
    import core.inference.video as v

    _hub_and_disk(monkeypatch, tmp_path, LTX23_FILES)
    seen = {}

    class _Stop(Exception):
        pass

    def _validate(self, repo_id, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(v.VideoBackend, "validate_load_request", _validate)
    monkeypatch.setattr(
        "core.inference.diffusion_nvfp4_route.plan_nvfp4_route", lambda **k: None, raising = False
    )
    with pytest.raises(_Stop):
        v.VideoBackend().begin_load(LTX23, gpu_ids = [0])
    assert (seen["gguf_filename"], seen["model_kind"]) == (LTX23_PICK, "gguf")
