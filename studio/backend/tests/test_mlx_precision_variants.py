# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub.constants
import pytest

from hub.services.models import gguf_variants
from hub.utils.hf_cache_state import hf_cache_roots as _REAL_HF_CACHE_ROOTS
from hub.utils.snapshot_filters import (
    resolve_snapshot_ignore_patterns_for_files,
    snapshot_download_size,
)

GB = 1_000_000_000


@pytest.fixture(autouse = True)
def _no_real_hub_caches(monkeypatch):
    monkeypatch.setattr("hub.utils.hf_cache_state.hf_cache_roots", lambda scan_errors = None: [])


_REPO = "orcarouter/Qwen3.8-27B-Uncensored-MLX"


def _folder(folder: str, shards: list[int]) -> dict[str, int]:
    prefix = f"{folder}/" if folder else ""
    files = {
        f"{prefix}config.json": 4_000,
        f"{prefix}tokenizer_config.json": 9_000,
        f"{prefix}model.safetensors.index.json": 90_000,
    }
    for index, size in enumerate(shards, 1):
        files[f"{prefix}model-{index:05d}-of-{len(shards):05d}.safetensors"] = size
    return files


_SIZES = {
    **_folder("", [5 * GB, 5 * GB, 6 * GB]),
    **_folder("2-bit", [5 * GB, 4 * GB]),
    **_folder("4-bit", [5 * GB, 5 * GB, 6 * GB]),
    **_folder("6-bit", [5 * GB, 5 * GB, 5 * GB, 5 * GB, 3 * GB]),
    **_folder("8-bit", [5 * GB] * 6),
    "mtp/config.json": 2_000,
    "mtp/model.safetensors": GB,
    "README.md": 10_000,
}


def _siblings(sizes = _SIZES, content = None):
    """Siblings' LFS hash stands for their bytes; by default root and 4-bit/ copies match."""
    content = content or (lambda name: name.replace("4-bit/", "", 1))
    return [
        SimpleNamespace(rfilename = name, size = size, lfs = {"sha256": f"sha-{content(name)}"})
        for name, size in sizes.items()
    ]


def test_precision_folders_are_whole_checkpoints_with_a_precision_name():
    from hub.utils.snapshot_filters import precision_variant_subfolders

    folders = precision_variant_subfolders(_SIZES)
    assert sorted(folders) == ["2-bit", "4-bit", "6-bit", "8-bit"]
    for name in ("4bit", "8bit", "mlx-4bit", "2bit-lite", "bf16", "MLX-8BIT", "mxfp4"):
        assert precision_variant_subfolders(
            {f"{name}/config.json": 1, f"{name}/model.safetensors": 1}
        )
    for name in ("mtp", "vae", "text_encoder", "transformer", "dflash", "layers-0-24", "merged-hf"):
        assert not precision_variant_subfolders(
            {f"{name}/config.json": 1, f"{name}/model.safetensors": 1}
        )
    assert not precision_variant_subfolders({"4-bit/model.safetensors": 1})
    assert not precision_variant_subfolders({"4-bit/config.json": 1, "4-bit/model.Q4_K_M.gguf": 1})
    assert not precision_variant_subfolders(
        {"4-bit/x/config.json": 1, "4-bit/x/model.safetensors": 1}
    )


def test_root_download_skips_the_other_precisions():
    ignore = resolve_snapshot_ignore_patterns_for_files(_SIZES)
    assert {"2-bit/*", "4-bit/*", "6-bit/*", "8-bit/*"} <= set(ignore)
    assert "mtp/*" not in ignore
    assert snapshot_download_size(_siblings()) < 18 * GB
    no_root = {k: v for k, v in _SIZES.items() if "/" in k}
    assert not any(p.endswith("bit/*") for p in resolve_snapshot_ignore_patterns_for_files(no_root))
    stray = {**no_root, "model.safetensors": GB}
    assert not any(p.endswith("bit/*") for p in resolve_snapshot_ignore_patterns_for_files(stray))


def test_frontend_size_estimate_mirrors_the_precision_folder_rule():
    from hub.utils.snapshot_filters import PRECISION_FOLDER_SOURCE
    source = (
        Path(__file__).resolve().parents[2]
        / "frontend"
        / "src"
        / "features"
        / "hub"
        / "lib"
        / "dataset-size.ts"
    ).read_text(encoding = "utf-8")
    assert f'"{PRECISION_FOLDER_SOURCE}"' in source


def _fake_hub(
    monkeypatch,
    *,
    tags = ("mlx", "safetensors"),
    library = "mlx",
    sizes = _SIZES,
    content = None,
):
    calls = []

    class _Api:
        def __init__(self, token = None):
            pass

        def model_info(
            self,
            repo_id,
            files_metadata = False,
            timeout = None,
        ):
            calls.append(repo_id)
            return SimpleNamespace(
                tags = list(tags),
                library_name = library,
                pipeline_tag = "image-text-to-text",
                siblings = _siblings(sizes, content),
            )

    monkeypatch.setattr("huggingface_hub.HfApi", _Api)
    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: None)
    return calls


def _no_gguf_rows(monkeypatch, cache_authorized = True):
    empty = gguf_variants.VariantsAnswer(
        gguf_variants.GgufVariantsResponse(repo_id = _REPO), None, cache_authorized
    )

    async def _scan(
        key,
        compute,
        offline = False,
    ):
        return empty

    monkeypatch.setattr(gguf_variants, "_shared_variants_scan", _scan)
    return empty


def test_mlx_repo_lists_its_precision_folders_as_variants(monkeypatch):
    _no_gguf_rows(monkeypatch)
    _fake_hub(monkeypatch)
    answer = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO))
    response = answer.response
    assert [(v.quant, v.filename) for v in response.variants] == [
        ("2-bit", "2-bit/"),
        ("4-bit", "4-bit/"),
        ("6-bit", "6-bit/"),
        ("8-bit", "8-bit/"),
    ]
    sizes = {v.quant: v.size_bytes for v in response.variants}
    assert sizes["6-bit"] == 23 * GB + 103_000
    assert sizes["8-bit"] == 30 * GB + 103_000
    assert response.default_variant == "4-bit"
    assert response.has_vision is True
    assert not any(v.downloaded for v in response.variants)
    assert response.variant_format == "mlx"
    assert answer.cache_authorized is False


@pytest.mark.parametrize(
    "repo, tags, library",
    [
        (_REPO, ("safetensors",), None),
        ("mlx-community/Qwen3.8-27B-4bit", ("safetensors",), None),
        ("org/Qwen3.8-27B-4bit", ("safetensors", "mlx"), "transformers"),
        ("org/Qwen3.8-27B-4bit", ("safetensors",), "mlx"),
    ],
)
def test_a_repo_named_or_tagged_mlx_lists_its_precision_folders(monkeypatch, repo, tags, library):
    _no_gguf_rows(monkeypatch)
    _fake_hub(monkeypatch, tags = tags, library = library)
    answer = asyncio.run(gguf_variants.get_gguf_variants_answer(repo))
    assert answer.response.variant_format == "mlx"


def test_non_mlx_repo_and_repo_without_folders_get_no_mlx_listing(monkeypatch):
    empty = _no_gguf_rows(monkeypatch)
    _fake_hub(monkeypatch, tags = ("safetensors",), library = "transformers")
    plain = "orcarouter/Qwen3.8-27B-Uncensored"
    assert asyncio.run(gguf_variants.get_gguf_variants_answer(plain)) is empty
    _fake_hub(monkeypatch, sizes = _folder("", [GB]))
    assert asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO)) is empty


def test_gguf_listing_is_answered_without_asking_for_mlx_folders(monkeypatch):
    row = gguf_variants.GgufVariantDetail(filename = "m-Q4_K_M.gguf", quant = "Q4_K_M", size_bytes = 1)
    gguf = gguf_variants.VariantsAnswer(
        gguf_variants.GgufVariantsResponse(repo_id = "a/b-GGUF", variants = [row]), None
    )

    async def _scan(
        key,
        compute,
        offline = False,
    ):
        return gguf

    class _NoHub:
        def __init__(self, token = None):
            raise AssertionError("a GGUF repo must not be listed as MLX")

    monkeypatch.setattr(gguf_variants, "_shared_variants_scan", _scan)
    monkeypatch.setattr("huggingface_hub.HfApi", _NoHub)
    assert asyncio.run(gguf_variants.get_gguf_variants_answer("a/b-GGUF")) is gguf


def test_download_fetches_only_the_picked_folder(monkeypatch, tmp_path):
    from hub.utils import mlx_variants
    from hub.utils.download_manifest import ExpectedFile, write_manifest

    snapshot = tmp_path / "snapshots" / "abc"
    calls = []

    def _snapshot_download(
        repo_id,
        allow_patterns = None,
        token = None,
        cache_dir = None,
    ):
        calls.append((repo_id, allow_patterns))
        (snapshot / "6-bit").mkdir(parents = True, exist_ok = True)
        (snapshot / "6-bit" / "config.json").write_text("{}")
        for shard in ("model-00001-of-00002", "model-00002-of-00002"):
            (snapshot / "6-bit" / f"{shard}.safetensors").write_bytes(b"x")
        return str(snapshot)

    monkeypatch.setattr(mlx_variants, "cached_precision_folder", lambda repo, folder: None)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot_download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # offline, a fetch still loads an index-less copy
    path = mlx_variants.download_precision_folder(_REPO, "6-bit", None)
    assert path == str(snapshot / "6-bit")
    assert calls == [(_REPO, ["6-bit/*"])]
    for shard in (snapshot / "6-bit").glob("*.safetensors"):
        shard.unlink()
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(snapshot))
    with pytest.raises(FileNotFoundError):
        mlx_variants.download_precision_folder(_REPO, "6-bit", None)
    meta = dict(hub_cache = tmp_path.parent, commit_hash = "abc", metadata_derived = True)
    write_manifest("model", _REPO, "6-bit", [ExpectedFile("6-bit/tokenizer.json", 9)], **meta)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot_download)
    with pytest.raises(FileNotFoundError):
        mlx_variants.download_precision_folder(_REPO, "6-bit", None)

    monkeypatch.setattr(
        mlx_variants, "cached_precision_folder", lambda repo, folder: snapshot / folder
    )
    assert mlx_variants.download_precision_folder(_REPO, "6-bit", None) == str(snapshot / "6-bit")
    assert len(calls) == 2


def test_cached_precision_folder_needs_every_shard(monkeypatch, tmp_path):
    from hub.utils import mlx_variants

    folder = tmp_path / "8-bit"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: tmp_path)
    (folder / "._model.safetensors").write_bytes(b"\x00\x05\x16\x07" + b"\0" * 60)
    assert mlx_variants.cached_precision_folder(_REPO, "8-bit") is None
    index = {
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }
    }
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "model-00001-of-00002.safetensors").write_bytes(b"x")
    assert mlx_variants.cached_precision_folder(_REPO, "8-bit") is None
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"x")
    assert mlx_variants.cached_precision_folder(_REPO, "8-bit") == folder
    assert mlx_variants.cached_precision_folder(_REPO, "../8-bit") is None


@pytest.mark.parametrize("variant", ["Q4_K_M", "UD-Q4_K_XL", "Q8_0", "../6-bit", "6-bit/../x"])
def test_gguf_quant_names_never_resolve_as_folders(monkeypatch, variant):
    from hub.utils import mlx_variants

    reads = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: reads.append(a))
    assert mlx_variants.precision_folder_config_dir(_REPO, variant, None) is None
    assert reads == []


@pytest.mark.skipif(
    huggingface_hub.constants.HF_HUB_OFFLINE, reason = "from_identifier's GGUF probe needs the Hub"
)
def test_model_config_carries_the_folder_and_classifies_it(monkeypatch, tmp_path):
    from utils.models import model_config

    folder = tmp_path / "6-bit"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "vision_config": {}}))
    checked = []
    fetched = []

    def _hf_hub_download(
        repo_id,
        filename,
        token = None,
        cache_dir = None,
        **_,
    ):
        fetched.append(filename)
        if filename != "6-bit/config.json":
            raise FileNotFoundError(filename)
        return str(folder / "config.json")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _hf_hub_download)
    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: None)
    monkeypatch.setattr(model_config, "detect_gguf_model_remote", lambda *a, **k: None)
    monkeypatch.setattr(
        model_config, "is_vision_model", lambda name, hf_token = None: checked.append(name) or True
    )
    monkeypatch.setattr(model_config, "detect_audio_type", lambda *a, **k: None)
    monkeypatch.setattr(model_config, "is_model_cached", lambda *a, **k: False)

    config = model_config.ModelConfig.from_identifier(_REPO, gguf_variant = "6-bit")
    assert config.identifier == _REPO
    assert config.gguf_variant == "6-bit"
    assert config.config_dir == str(folder)
    assert config.is_gguf is False
    assert checked == [str(folder)]
    assert fetched == ["6-bit/config.json"]

    checked.clear()
    plain = model_config.ModelConfig.from_identifier(_REPO)
    assert plain.gguf_variant is None and plain.config_dir is None
    assert checked == [_REPO]


def _cached_repo(monkeypatch, tmp_path, repo, folder):
    from utils import hf_cache_settings

    hub = tmp_path / "hub"
    repo_dir = hub / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / ("a" * 40)
    (snapshot / folder).mkdir(parents = True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("a" * 40)
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: hf_cache_settings.HuggingFaceCachePaths(tmp_path, hub, tmp_path / "xet", "studio"),
    )
    monkeypatch.setattr("hub.utils.hf_cache_state.hf_cache_roots", lambda scan_errors = None: [hub])
    return snapshot / folder


def test_speak_uses_the_codec_in_the_loaded_precision_folder(monkeypatch, tmp_path):
    from huggingface_hub import scan_cache_dir
    from hub.services.models import cache_inventory

    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "4bit")
    hub = tmp_path / "hub"
    for path in (folder.parent / "8bit", folder):
        path.mkdir(exist_ok = True)
        (path / "config.json").write_text(json.dumps({"model_type": "lfm3_omni"}))
        (path / "model.safetensors").write_bytes(b"x")
    for path in (folder.parent / "8bit", folder):
        codec = path / "audio_tokenizer"
        codec.mkdir()
        (codec / "config.json").write_text("{}")
        (codec / "model.safetensors").write_bytes(b"x")
        (row,) = cache_inventory._scan_cached_models(
            cache_scans = [scan_cache_dir(hub)], active_hub_cache = hub
        )
        assert row["capabilities"]["can_chat"] and not row["partial"]
        assert row.get("audio_workflows") == (["speak"] if path == folder else None)
        assert row["audio_type"] == ("audio_vlm" if path == folder else None)


def test_a_downloaded_precision_folder_loads_offline(monkeypatch, tmp_path):
    from utils.models import model_config

    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "quantization": {"bits": 6}})
    )
    (folder / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def _no_hub(*args, **kwargs):
        raise AssertionError("an offline load of a downloaded folder must not reach the Hub")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _no_hub)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _no_hub)
    monkeypatch.setattr(model_config, "is_model_cached", lambda *a, **k: True)

    config = model_config.ModelConfig.from_identifier(_REPO, gguf_variant = "6-bit")
    assert config.identifier == _REPO
    assert config.gguf_variant == "6-bit"
    assert config.is_gguf is False

    from hub.utils.mlx_variants import download_precision_folder

    assert download_precision_folder(_REPO, "6-bit", None) == str(folder)


@pytest.mark.parametrize("cached", ["folder", "embedding", "stray", "unfinished", "root"])
def test_a_repo_of_precision_folders_lists_and_loads_as_a_folder(monkeypatch, tmp_path, cached):
    from huggingface_hub import scan_cache_dir

    from hub.services.models import cache_inventory, local_inventory
    from hub.utils.download_manifest import ExpectedFile, write_manifest
    from utils.models import model_config

    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    hub, sha = tmp_path / "hub", "a" * 40
    root, siblings = folder.parents[1] / ("0" * 40), [folder.parent / n for n in ("3bit", "mxfp4")]
    extra = {"root": [root], "folder": siblings, "stray": siblings[:1]}
    for path in (folder, *extra.get(cached, [])):
        path.mkdir(parents = True, exist_ok = True)
        (path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        (path / "model.safetensors").write_bytes(b"x")
    if cached == "root":  # a whole-repo vision download at an older commit, then a folder download
        (root / "config.json").write_text(
            json.dumps({"model_type": "qwen2_5_vl", "vision_config": {}})
        )
        os.utime(root, (0, 0))
        files = [
            ExpectedFile(n, (root / n).stat().st_size) for n in ("config.json", "model.safetensors")
        ]
        write_manifest(
            "model", _REPO, None, files, hub_cache = hub, commit_hash = root.name, metadata_derived = True
        )
    if cached == "embedding":
        (folder / "modules.json").write_text("[]")
    if cached == "stray":  # a root config alone, and another cache's repo dir with no snapshots
        (folder.parent / "config.json").write_text("{}")
        (tmp_path / "other" / folder.parents[2].name / "blobs").mkdir(parents = True)
        roots = [hub, tmp_path / "other"]
        monkeypatch.setattr(
            "hub.utils.hf_cache_state.hf_cache_roots", lambda scan_errors = None: roots
        )
    if cached == "unfinished":
        files = [ExpectedFile("6-bit/model.safetensors", 9)]
        meta = dict(hub_cache = hub, commit_hash = sha, metadata_derived = True)
        write_manifest("model", _REPO, "6-bit", files, **meta)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(model_config, "is_model_cached", lambda *a, **k: True)
    monkeypatch.setattr("utils.hardware.hardware.is_apple_silicon", lambda: True)
    # A bare id opens a cached folder only when no revision holds a root checkpoint.
    config = model_config.ModelConfig.from_identifier(_REPO)
    loads = cached in ("folder", "embedding", "stray")
    assert config.gguf_variant == ("mxfp4" if cached == "folder" else "6-bit" if loads else None)
    (row,) = cache_inventory._scan_cached_models(
        cache_scans = [scan_cache_dir(hub)], active_hub_cache = hub
    )
    (local,) = [r for r in local_inventory._scan_hf_cache(hub) if r.model_format != "gguf"]
    caps = [row["capabilities"], local.capabilities.model_dump()]
    if cached == "root":
        from hub.utils.mlx_variants import bare_root_snapshot, stranded_root
        from routes import inference

        assert [row["partial"], local.partial, *(c["can_chat"] for c in caps)] == [0, 0, 1, 1]
        assert not any(c["requires_variant"] for c in caps)
        assert inference._the_revision_that_loads([root], _REPO) == [folder.parent, root]
        assert bare_root_snapshot(_REPO) == root == stranded_root(_REPO) == Path(config.config_dir)
        assert config.is_vision  # classified by the root it opens, not refs/main's text folder
        for name in (
            "config.json",
            "model.safetensors",
        ):
            (folder.parent / name).write_bytes(b"{}")
        assert bare_root_snapshot(_REPO) == folder.parent and stranded_root(_REPO) is None
        plain = hub / "models--o--plain" / "snapshots" / sha
        (plain / "fp8").mkdir(parents = True)  # a precision name alone is no MLX folder
        for name in ("model.safetensors", "fp8/model.safetensors"):
            (plain / name).write_bytes(b"x")
        rows = [r for r in local_inventory._scan_hf_cache(hub) if "plain" in r.id]
        assert rows and not any(r.partial or r.capabilities.requires_variant for r in rows)
        return
    assert [row["partial"], local.partial] == [cached == "unfinished"] * 2
    assert [
        (c["can_chat"], c["requires_variant"], c["can_train"] or c["supports_lora"]) for c in caps
    ] == [(cached != "embedding" and loads, loads, False)] * 2
    if cached == "folder":  # another cache's copy loads by the folder's own path
        scans = cache_inventory._scan_cached_models(
            cache_scans = [scan_cache_dir(hub)], active_hub_cache = tmp_path
        )
        far = local_inventory._scan_hf_cache(hub, active_cache = False)
        assert {scans[0]["load_id"], far[0].load_id} == {str(folder.parent / "mxfp4")}
        (hub / "models--o--cfg" / "snapshots" / sha / "8-bit").mkdir(parents = True)
        (hub / "models--o--cfg" / "snapshots" / sha / "8-bit" / "config.json").write_text("{}")
        (hub / "models--o--cfg" / "blobs").mkdir()
        (hub / "models--o--cfg" / "blobs" / "w.incomplete").write_bytes(b"x")
        (cfg,) = [r for r in local_inventory._scan_hf_cache(hub) if "cfg" in r.id]
        assert (cfg.partial, cfg.runtime, cfg.artifact_kind, cfg.inventory_id.split(":")[1]) == (
            True,
            "transformers",
            "transformers_model",
            "safetensors",
        )


@pytest.mark.parametrize("active_copy", ["none", "config_only", "missing_shard", "complete"])
def test_a_precision_folder_in_a_previous_cache_loads_offline(
    monkeypatch, tmp_path, tmp_cache_home_allowed, active_copy
):
    from hub.utils import hf_cache_state
    from utils import hf_cache_settings
    from utils.models import model_config

    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", _REAL_HF_CACHE_ROOTS)
    store = {}
    monkeypatch.setattr(hf_cache_settings, "_EXPLICIT_CACHE_ENV", {})
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(
        "storage.studio_db.get_app_setting", lambda key, fallback = None: store.get(key, fallback)
    )
    monkeypatch.setattr("storage.studio_db.upsert_app_settings", store.update)
    monkeypatch.setattr("hub.utils.paths.legacy_hf_cache_dir", lambda: tmp_path / "legacy")
    monkeypatch.setattr("hub.utils.paths.hf_default_cache_dir", lambda: tmp_path / "unused")

    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    index = {"weight_map": dict(zip("ab", shards))}
    files = {
        "config.json": json.dumps({"model_type": "qwen3", "vision_config": {}}).encode(),
        "model.safetensors.index.json": json.dumps(index).encode(),
        "model-00001-of-00002.safetensors": b"x" * 100,
        "model-00002-of-00002.safetensors": b"y" * 100,
    }

    def write(hub, names):
        repo_dir = hub / f"models--{_REPO.replace('/', '--')}"
        folder = repo_dir / "snapshots" / ("a" * 40) / "4-bit"
        folder.mkdir(parents = True)
        (repo_dir / "refs").mkdir()
        (repo_dir / "refs" / "main").write_text("a" * 40)
        for name in names:
            (folder / name).write_bytes(files[name])
        return folder

    previous = write(hf_cache_settings.get_hf_cache_paths().hub_cache, files)
    hf_cache_settings.set_hf_cache_home(str(tmp_path / "custom"))
    active = {"config_only": ["config.json"], "missing_shard": list(files)[:3]}.get(active_copy)
    expected = previous
    if active_copy == "complete":
        # The bigger shard tells the active copy apart by size.
        expected = write(hf_cache_settings.get_hf_cache_paths().hub_cache, files)
        (expected / shards[0]).write_bytes(b"z" * 150)
    elif active is not None:
        write(hf_cache_settings.get_hf_cache_paths().hub_cache, active)

    answer = asyncio.run(gguf_variants._mlx_precision_variants_answer(_REPO, None, offline = True))
    (row,) = answer.response.variants
    assert row.downloaded and answer.response.has_vision
    assert row.size_bytes == sum(path.stat().st_size for path in expected.iterdir())

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def _no_hub(*args, **kwargs):
        raise AssertionError("an offline load of a downloaded folder must not reach the Hub")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _no_hub)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _no_hub)
    monkeypatch.setattr(model_config, "is_model_cached", lambda *a, **k: True)
    config = model_config.ModelConfig.from_identifier(_REPO, gguf_variant = "4-bit")
    assert config.is_gguf is False and config.config_dir == str(expected)

    from hub.utils.mlx_variants import download_precision_folder

    assert download_precision_folder(_REPO, "4-bit", None) == str(expected)
    if expected != previous:
        return

    (previous / "model-00002-of-00002.safetensors").unlink()
    answer = asyncio.run(gguf_variants._mlx_precision_variants_answer(_REPO, None, offline = True))
    assert not any(row.downloaded for row in answer.response.variants)


def test_the_download_manager_plans_a_precision_folder(monkeypatch):
    from hub.workers import hf_download

    monkeypatch.setattr(
        hf_download,
        "_model_info_with_retry",
        lambda repo_id, token: SimpleNamespace(siblings = _siblings()),
    )
    plan = hf_download._gguf_variant_target_plan(_REPO, "6-bit", None)
    assert plan is not None
    assert all(name.startswith("6-bit/") for name in plan.target_filenames)
    assert plan.download_size_bytes == 23 * GB + 103_000
    assert hf_download._gguf_variant_target_plan(_REPO, "mtp", None) is None


def test_a_gguf_variant_keeps_its_own_plan():
    from hub.utils.gguf_plan import resolve_variant_plan

    siblings = _siblings({"m-Q4_K_M.gguf": 5 * GB, "m-Q8_0.gguf": 9 * GB, **_folder("4-bit", [GB])})
    plan = resolve_variant_plan(siblings, "Q4_K_M")
    assert plan.target_filenames == ("m-Q4_K_M.gguf",)


def test_a_failed_folder_probe_never_falls_back_to_the_root(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    from hub.utils import mlx_variants

    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: None)

    def _raise(error):
        def _download(*args, **kwargs):
            raise error

        return _download

    from huggingface_hub.errors import EntryNotFoundError

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _raise(EntryNotFoundError("404")))
    assert mlx_variants.precision_folder_config_dir(_REPO, "6-bit", None) is None
    for error in (LocalEntryNotFoundError("offline"), ConnectionError("reset")):
        monkeypatch.setattr("huggingface_hub.hf_hub_download", _raise(error))
        with pytest.raises(type(error)):
            mlx_variants.precision_folder_config_dir(_REPO, "6-bit", None)


def test_a_rejected_token_still_downloads_a_public_folder(monkeypatch, tmp_path):
    from hub.utils import mlx_variants

    tokens = []

    def _snapshot_download(
        repo_id,
        allow_patterns = None,
        token = None,
        cache_dir = None,
    ):
        tokens.append(token)
        if token == "expired":
            raise PermissionError("401 Client Error: Unauthorized")
        (tmp_path / "6-bit").mkdir(exist_ok = True)
        (tmp_path / "6-bit" / "config.json").write_text("{}")
        (tmp_path / "6-bit" / "model.safetensors").write_bytes(b"x")
        return str(tmp_path)

    def _retry(read, hf_token):
        try:
            return read(hf_token)
        except PermissionError:
            return read(False)

    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: None)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot_download)
    monkeypatch.setattr("hub.utils.hf_tokens.call_with_anonymous_retry", _retry)
    assert mlx_variants.download_precision_folder(_REPO, "6-bit", "expired") == str(
        tmp_path / "6-bit"
    )
    assert tokens == ["expired", False]


def test_the_root_duplicate_is_found_by_content_not_size(monkeypatch):
    sizes = {**_SIZES, **_folder("4bit-dwq", [5 * GB, 5 * GB, 6 * GB])}
    _no_gguf_rows(monkeypatch)
    _fake_hub(monkeypatch, sizes = sizes)
    response = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO)).response
    assert response.default_variant == "4-bit"
    _fake_hub(monkeypatch, sizes = sizes, content = lambda name: name)
    response = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO)).response
    assert response.default_variant is None


def test_a_resumed_folder_download_rebuilds_its_plan_from_the_manifest():
    from hub.utils.gguf_plan import plan_from_expected_files, resolve_variant_plan

    siblings = _siblings({"m-Q4_K_M.gguf": 5 * GB, **_SIZES})
    folder = resolve_variant_plan(siblings, "6-bit")
    resumed = plan_from_expected_files("6-bit", folder.expected_files)
    assert resumed.main_hashes == folder.main_hashes != frozenset()
    assert resumed.target_filenames == folder.target_filenames
    gguf = resolve_variant_plan(siblings, "Q4_K_M")
    assert plan_from_expected_files("Q4_K_M", gguf.expected_files) == gguf


def test_memory_estimate_prices_the_picked_folder(monkeypatch, tmp_path):
    from core.inference import mlx_memory
    from routes import inference as ri

    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    (folder / "config.json").write_text(json.dumps({"model_type": "raon1_mini"}))
    (folder / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(ri, "_estimate_hf_cache_roots", lambda: [str(tmp_path / "hub")])
    config = SimpleNamespace(
        path = _REPO, identifier = _REPO, is_local = False, is_lora = False, is_gguf = False
    )
    assert ri._local_mlx_model_dir(SimpleNamespace(**vars(config), gguf_variant = None)) is None
    assert ri._local_mlx_model_dir(SimpleNamespace(**vars(config), gguf_variant = "6-bit")) == str(
        folder
    )
    (folder.parent / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (folder.parent / "model.safetensors").write_bytes(b"x")
    picked = ri._local_mlx_model_dir(SimpleNamespace(**vars(config), gguf_variant = "6-bit"))
    assert picked == str(folder)
    assert mlx_memory._snapshot_config(picked)["model_type"] == "raon1_mini"


@pytest.mark.parametrize(
    "resident_folder, requested, expected",
    [
        (None, None, "reuse"),
        ("6-bit", None, "reload"),
        ("6-bit", "bare", "reuse"),
        ("6-bit", "6-bit", "reuse"),
        ("6-bit", "8bit", "reload"),
        ("6-bit", "6-BIT", "reload"),
        (None, "6-bit", "reload"),
    ],
)
def test_a_request_reuses_only_the_resident_precision_folder(
    monkeypatch, resident_folder, requested, expected
):
    from hub.services.models import account_access
    from hub.utils import mlx_variants
    from models.inference import LoadRequest
    from routes import inference

    calls = []
    if requested == "bare":
        requested = None
        monkeypatch.setattr(mlx_variants, "bare_load_precision_folder", lambda repo: "6-bit")

    def _record(step):
        def _stop(*args, **kwargs):
            calls.append(step)
            raise RuntimeError(step)

        return _stop

    backend = SimpleNamespace(
        active_model_name = _REPO,
        models = {
            _REPO: {
                "engine": "auto",
                "gguf_variant": resident_folder,
                "precision_folder": resident_folder,
            }
        },
        get_loading_model = lambda: None,
        loading_models = (),
        set_parallel_slots = _record("reuse"),
        load_model = _record("load"),
    )
    llama = SimpleNamespace(is_loaded = False, is_active = False, model_identifier = None)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: llama)
    monkeypatch.setattr(inference, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(
        inference, "_resolve_model_identifier_for_request", lambda *a, **k: (_REPO, _REPO, False)
    )
    monkeypatch.setattr(account_access, "require_model_access", lambda *a, **k: None)
    for name in (
        "_mlx_runtime_settings_match",
        "_non_gguf_runtime_settings_match",
        "_resident_audio_placement_matches",
        "_resident_context_satisfies",
    ):
        monkeypatch.setattr(inference, name, lambda *a, **k: True)
    fastapi_request = SimpleNamespace(
        app = SimpleNamespace(state = SimpleNamespace(llama_parallel_slots = 1))
    )
    with pytest.raises(Exception):
        asyncio.run(
            inference._load_model_impl(
                LoadRequest(model_path = _REPO, gguf_variant = requested),
                fastapi_request,
                current_subject = "user",
            )
        )
    assert (calls[:1] == ["reuse"]) == (expected == "reuse")


def test_a_caller_refused_the_cache_learns_nothing_from_it(monkeypatch, tmp_path):
    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (folder / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: folder.parent)
    _fake_hub(monkeypatch)
    _no_gguf_rows(monkeypatch)
    rows = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO)).response.variants
    assert [v.quant for v in rows if v.downloaded] == ["6-bit"]
    _no_gguf_rows(monkeypatch, cache_authorized = False)
    rows = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO)).response.variants
    assert rows and not any(v.downloaded for v in rows)
    answer = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO, offline = True))
    assert not answer.response.variants


def test_offline_lists_a_cached_precision_folder(monkeypatch, tmp_path):
    from fastapi import HTTPException

    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (folder / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    answer = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO, offline = True))
    assert [(v.quant, v.downloaded) for v in answer.response.variants] == [("6-bit", True)]
    assert answer.response.variant_format == "mlx"
    with pytest.raises(HTTPException) as missing:
        asyncio.run(gguf_variants.get_gguf_variants_answer("org/absent", offline = True))
    assert missing.value.status_code == 404


def test_the_resident_folder_survives_the_worker_hop():
    from core.inference.orchestrator import _mirrored_model_entry

    assert (
        _mirrored_model_entry({"precision_folder": "6-bit"}, _REPO)["precision_folder"] == "6-bit"
    )
    worker = (Path(__file__).resolve().parents[1] / "core/inference/worker.py").read_text(
        encoding = "utf-8"
    )
    projection = worker[worker.index('"gguf_variant",\n') :][:200]
    assert '"precision_folder",' in projection


def _blob_cached(folder: Path, shards: dict[str, str]) -> None:
    blobs = next(p for p in folder.parents if p.name.startswith("models--")) / "blobs"
    blobs.mkdir(exist_ok = True)
    index = {"weight_map": dict(zip(shards, shards))}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "config.json").write_text("{}")
    for name, sha in shards.items():
        (blobs / sha).write_bytes(b"w" * 8)
        (folder / name).symlink_to(blobs / sha)


_A, _B, _C = "a" * 64, "b" * 64, "c" * 64
_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
_WEIGHTS, _TOKENS = dict(zip(_SHARDS, (_A, _B))), []


def _hub_files(monkeypatch, files):
    siblings = [SimpleNamespace(rfilename = n, size = 8, lfs = {"sha256": h}) for n, h in files.items()]
    hub = SimpleNamespace(tags = ["mlx"], library_name = None, pipeline_tag = None, siblings = siblings)
    info = SimpleNamespace(model_info = lambda *a, **k: hub if files else 1 / 0)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token = None: _TOKENS.append(token) or info)
    monkeypatch.setattr("hub.utils.gguf._hub_listings", {})  # the Hub's contents changed
    for name in (
        "UNSLOTH_STUDIO_HUB_SOURCE",
        "TRANSFORMERS_OFFLINE",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        monkeypatch.delenv(name, raising = False)


def test_a_precision_folder_whose_second_shard_changed_offers_an_update(monkeypatch, tmp_path):
    folder = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    _blob_cached(folder, _WEIGHTS)
    _no_gguf_rows(monkeypatch)

    def rows(second, **kwargs):
        files = {"6-bit/config.json": _C, f"6-bit/{_SHARDS[0]}": _A, f"6-bit/{_SHARDS[1]}": second}
        _hub_files(monkeypatch, {**files, "8-bit/config.json": _C, "8-bit/model.safetensors": _C})
        answer = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO, **kwargs))
        return {v.quant: (v.downloaded, v.update_available) for v in answer.response.variants}

    assert rows(_B) == {"6-bit": (True, False), "8-bit": (False, False)}
    assert rows(_C) == {"6-bit": (True, True), "8-bit": (False, False)}
    assert rows(_C, prefer_local_cache = True)["6-bit"] == (True, False)
    for name in _SHARDS:  # a copy without blob symlinks is judged by its commit's hashes
        (folder / name).unlink()
        (folder / name).write_bytes(b"w" * 8)
    commit = {f"6-bit/{name}": sha for name, sha in _WEIGHTS.items()}
    monkeypatch.setattr(gguf_variants, "_snapshot_file_hashes", lambda *a: commit)
    assert rows(_C)["6-bit"] == (True, True)
    # Under ModelScope, Hugging Face's own hashes catch a lagging mirror.
    up = lambda name: SimpleNamespace(rfilename = name, size = 8, lfs = {"sha256": _C})  # noqa: E731
    upstream = [up("6-bit/extra.safetensors"), up(f"8-bit/{_SHARDS[1]}")]
    monkeypatch.setattr(gguf_variants, "hf_upstream_siblings", lambda repo: upstream)
    # Upstream-only files and another folder's same-named shard are not this folder's update.
    assert rows(_B)["6-bit"] == (True, False)
    upstream.append(up(f"6-bit/{_SHARDS[1]}"))
    assert rows(_B) == {"6-bit": (True, True), "8-bit": (False, False)}
    _hub_files(monkeypatch, {"8-bit/config.json": _C, "8-bit/model.safetensors": _C})
    dropped = asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO)).response.variants
    # A cached folder the Hub no longer lists stays downloaded and unflagged.
    assert {v.quant: (v.downloaded, v.update_available) for v in dropped} == {
        "6-bit": (True, False),
        "8-bit": (False, False),
    }
    monkeypatch.setattr(gguf_variants, "hf_env_offline", lambda: True)
    assert rows(_C)["6-bit"] == (True, False)


def test_a_root_check_reads_commit_hashes_upstream_hashes_and_a_short_cache(monkeypatch, tmp_path):
    from hub.utils.mlx_variants import root_checkpoint_update_available

    snapshot = _cached_repo(monkeypatch, tmp_path, _REPO, "")
    _blob_cached(snapshot, _WEIGHTS)
    for name in _SHARDS:  # No blob symlinks, and every shard is the same size.
        (snapshot / name).unlink()
        (snapshot / name).write_bytes(b"w" * 8)
    commit, upstream = dict(_WEIGHTS), []
    monkeypatch.setattr(gguf_variants, "_snapshot_file_hashes", lambda *a: commit)
    monkeypatch.setattr(gguf_variants, "hf_upstream_siblings", lambda repo: upstream)
    _hub_files(monkeypatch, {**_WEIGHTS, _SHARDS[1]: _C})
    check = lambda: root_checkpoint_update_available(_REPO, None)  # noqa: E731
    assert check() is True
    asked = len(_TOKENS)
    commit[_SHARDS[1]] = _C
    assert check() is False and len(_TOKENS) == asked  # the Hub's answer is reused for a while
    upstream.append(
        SimpleNamespace(rfilename = "model-extra.safetensors", size = 8, lfs = {"sha256": _A})
    )
    assert check() is False
    upstream.append(SimpleNamespace(rfilename = _SHARDS[0], size = 8, lfs = {"sha256": _C}))
    assert check() is True


def test_a_far_cache_row_loads_refs_main_over_a_newer_mtime(tmp_path):
    from huggingface_hub import scan_cache_dir

    from hub.services.models import cache_inventory, local_inventory

    repo = tmp_path / "hub" / "models--o--m"
    for commit in ("a" * 40, "b" * 40):
        (repo / "snapshots" / commit).mkdir(parents = True)
        (repo / "snapshots" / commit / "config.json").write_text("{}")
        (repo / "snapshots" / commit / "model.safetensors").write_bytes(commit.encode())
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    os.utime(repo / "snapshots" / ("a" * 40), (2e9, 2e9))  # a later fetch into the older revision
    scans = [scan_cache_dir(repo.parent)]
    (row,) = cache_inventory._scan_cached_models(cache_scans = scans, active_hub_cache = tmp_path)
    far = lambda: local_inventory._scan_hf_cache(repo.parent, active_cache = False)[0].load_id  # noqa: E731
    assert row["load_id"] == far() == str((repo / "snapshots" / ("b" * 40)).resolve())
    a = str((repo / "snapshots" / ("a" * 40)).resolve())
    b = repo / "snapshots" / ("b" * 40)
    (b / "model.safetensors").rename(b / "pytorch_model.bin")
    (row,) = cache_inventory._scan_cached_models(
        cache_scans = [scan_cache_dir(repo.parent)], active_hub_cache = tmp_path
    )
    assert row["load_id"] == far() == a
    (b / "pytorch_model.bin").rename(b / "adapter_model.safetensors")
    assert far() == a
    (b / "adapter_model.safetensors").rename(b / "model-00001-of-00002.safetensors")
    assert far() == a
    (b / "model-00001-of-00002.safetensors").rename(b / "model.safetensors")
    (repo / "snapshots" / ("a" * 40) / "m-Q4_K_M.gguf").write_bytes(b"GGUF")
    os.utime(
        repo / "snapshots" / ("a" * 40), (2e9, 2e9)
    )  # a coarse-mtime filesystem can tie it with b
    rows = local_inventory._scan_hf_cache(repo.parent, active_cache = False)
    assert {(r.model_format, r.load_id) for r in rows} == {("gguf", a), ("safetensors", a)}


def test_a_root_checkpoint_update_is_judged_by_the_snapshot_a_load_opens(monkeypatch, tmp_path):
    snapshot = _cached_repo(monkeypatch, tmp_path, _REPO, "")
    _blob_cached(snapshot, _WEIGHTS)
    changed, extra = {**_WEIGHTS, _SHARDS[1]: _C}, {**_WEIGHTS, "model-extra.safetensors": _C}

    def stale(files, load_path = None):
        precision = {"config.json": _C, "model.safetensors.index.json": _C, "4-bit/config.json": _C}
        precision["4-bit/model.safetensors"] = _C
        _hub_files(monkeypatch, files and {**precision, **files})
        answer = gguf_variants.checkpoint_update_response(_REPO, None, load_path)
        return asyncio.run(answer).update_available

    assert [stale(_WEIGHTS), stale(changed), stale(extra)] == [False, True, True]
    with pytest.raises(gguf_variants.HTTPException, match = "did not answer") as unanswered:
        stale({})
    assert unanswered.value.status_code == 503
    # Counted: a cached drafter and its new shard. Not: a weightless folder or skipped duplicate.
    (snapshot / "dspark").mkdir()
    (snapshot / "dspark" / "d.safetensors").symlink_to(snapshot.parents[1] / "blobs" / _A)
    (snapshot / "mtp").mkdir()
    (snapshot / "mtp" / "config.json").write_text("{}")
    nested = ("dspark/d", "dspark/e", "mtp/m", "consolidated")
    verdicts = [stale({**_WEIGHTS, f"{d}.safetensors": _C}) for d in nested]
    assert verdicts == [True, True, False, False]
    repo_blob = snapshot.parent.parent / "blobs" / _B
    repo_blob.rename(shared := repo_blob.with_name("d" * 64))
    repo_blob.symlink_to(shared)
    assert stale(_WEIGHTS) is False
    (snapshot.parent.parent / "refs" / "main").unlink()
    assert [stale(changed), stale(changed, str(snapshot))] == [False, True]
    with pytest.raises(gguf_variants.HTTPException):
        stale(changed, str(tmp_path / "elsewhere"))
    monkeypatch.setattr(gguf_variants.account_access, "managed_account", lambda: True)
    checked = []
    grant = lambda ref, **kw: checked.append((ref, kw))  # noqa: E731
    monkeypatch.setattr(gguf_variants.account_access, "require_model_access", grant)
    assert stale(changed, str(snapshot)) is True and _TOKENS[-1] is False
    assert checked == [(_REPO, {"hf_token": None})]
    monkeypatch.setattr(gguf_variants, "hub_cached_read_refused", lambda *a, **k: True)
    assert stale(changed, str(tmp_path / "elsewhere")) is False
    monkeypatch.setattr(gguf_variants, "hf_env_offline", lambda: True)
    checked.clear()
    assert stale(changed, str(snapshot)) is False and checked == []


@pytest.mark.parametrize("sibling", ["finished", "unfinished"])
def test_a_sibling_folder_outlives_a_later_folder_download(monkeypatch, tmp_path, sibling):
    from huggingface_hub import constants

    from hub.utils import download_manifest as dm
    from hub.utils.mlx_variants import cached_precision_folder
    from hub.workers import hf_download as w

    old = _cached_repo(monkeypatch, tmp_path, _REPO, "6-bit")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (old / name).write_text("{}")
    (old / "._config.json").write_bytes(b"\x00\x05\x16\x07" + b"\0" * 60)
    if sibling == "unfinished":
        sha = "f" * 64
        files = [dm.ExpectedFile("6-bit/model.safetensors", 99, sha)]
        dm.write_manifest(
            "model",
            _REPO,
            "6-bit",
            files,
            hub_cache = old.parents[3],
            commit_hash = "a" * 40,
            metadata_derived = True,
        )
    assert (cached_precision_folder(_REPO, "6-bit") == old) is (sibling == "finished")
    # An older ledger entry, even if it still verifies, yields to the refs/main copy.
    (old.parents[1] / ("c" * 40) / "6-bit").mkdir(parents = True)
    (old.parents[1] / ("c" * 40) / "6-bit" / "config.json").write_text("{}")
    ledger = old.parents[3] / ".locks" / old.parents[2].name / "studio-folders.json"
    ledger.parent.mkdir(parents = True, exist_ok = True)
    older = {"commit": "c" * 40, "sequence": 0, "files": [["6-bit/config.json", 2, None]]}
    ledger.write_text(json.dumps({"6-bit": older}))

    def transfer(**kwargs):
        folder = old.parents[1] / ("b" * 40) / "8-bit"
        folder.mkdir(parents = True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_text("w")
        return str(folder.parent)

    # With no plan, a job records the folders readers admit.
    expected = [
        dm.ExpectedFile("8-bit/config.json", 2),
        dm.ExpectedFile("8-bit/model.safetensors", 1),
    ]
    expected = expected if sibling == "finished" else []
    w._pinned_snapshot_download(
        transfer, "b" * 40, repo_id = _REPO, expected_files = expected, records_folders = True
    )
    assert (old.parents[2] / "refs" / "main").read_text() == "b" * 40
    assert cached_precision_folder(_REPO, "8-bit") == old.parent.parent / ("b" * 40) / "8-bit"
    from hub.utils.precision_ledger import read_ledger

    assert read_ledger(old.parents[2])["8-bit"]["commit"] == "b" * 40
    assert (cached_precision_folder(_REPO, "6-bit") == old) is (sibling == "finished")
    answer = asyncio.run(gguf_variants._mlx_precision_variants_answer(_REPO, None, offline = True))
    downloaded = {row.quant for row in answer.response.variants if row.downloaded}
    assert downloaded == ({"6-bit", "8-bit"} if sibling == "finished" else {"8-bit"})
    from routes import inference as ri

    config = SimpleNamespace(path = _REPO, identifier = _REPO, is_local = False, is_gguf = False)
    picked = ri._local_mlx_model_dir(SimpleNamespace(**vars(config), gguf_variant = "6-bit"))
    assert picked == (str(old) if sibling == "finished" else None)
    (old / "._config.json").unlink()  # macOS cleanup must not unrecord the folder
    assert (cached_precision_folder(_REPO, "6-bit") == old) is (sibling == "finished")
    if sibling == "unfinished":
        # With no plan, a job must never record the vetoed copy.
        w._pinned_snapshot_download(
            lambda **kwargs: str(old.parent), "a" * 40, repo_id = _REPO, records_folders = True
        )
        assert cached_precision_folder(_REPO, "6-bit") is None
    # A recorded file the completeness check ignores still counts.
    (old / "tokenizer.json").unlink()
    assert cached_precision_folder(_REPO, "6-bit") is None


def _publish(repo, commit, files, on_publish):
    import hashlib

    from hub.utils import download_manifest as dm
    from hub.workers import hf_download as w

    def transfer(**kwargs):
        for name, data in files.items():
            blob = repo / "blobs" / hashlib.sha256(data).hexdigest()
            blob.parent.mkdir(exist_ok = True)
            blob.write_bytes(data)
            (repo / "snapshots" / commit / name).parent.mkdir(parents = True, exist_ok = True)
            (repo / "snapshots" / commit / name).symlink_to(blob)
        return str(repo / "snapshots" / commit)

    expected = [dm.ExpectedFile(n, len(d), hashlib.sha256(d).hexdigest()) for n, d in files.items()]
    w._pinned_snapshot_download(
        transfer,
        commit,
        repo_id = _REPO,
        expected_files = expected,
        records_folders = True,
        on_publish = on_publish,
    )


def test_an_update_reclaims_only_the_copies_it_superseded(monkeypatch, tmp_path):
    import hashlib

    from huggingface_hub import constants

    from hub.utils import download_manifest as dm
    from hub.workers import hf_download as w

    repo = _cached_repo(monkeypatch, tmp_path, _REPO, "").parents[1]
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(repo.parent))

    def publish(commit, files, on_publish):
        _publish(repo, commit, files, on_publish)

    root = {"config.json": b"{}", "model.safetensors": b"r1"}
    folder = lambda data: {
        f"6-bit/{n}": d for n, d in {"config.json": b"{}", "model.safetensors": data}.items()
    }
    # Files the root job skips and an unfetched folder, then a renamed shard and a sidecar.
    skipped = ["m-Q8_0.gguf", "onnx/m.onnx", "model.onnx", "pytorch_model.bin", "lora/a"]
    others = {name: c.encode() for name, c in zip(skipped, "qoxpl")}
    old = {"model-00001-of-00002.safetensors": b"s1", "mtp/w.safetensors": b"m1"}
    eight = {"8-bit/config.json": b"{}", "8-bit/model.safetensors": b"e"}
    publish("a" * 40, {**root, **folder(b"f1"), **eight, **others, **old}, None)
    f1 = repo / "blobs" / hashlib.sha256(b"f1").hexdigest()
    (store := repo.parent / "store").write_bytes(f1.read_bytes())
    f1.unlink()
    f1.symlink_to(store)  # a shared-store blob, two hops from the snapshot
    os.utime(repo / "snapshots" / ("a" * 40), (1, 1))
    publish("b" * 40, folder(b"f2"), lambda state: w._reclaim_mlx_copies(_REPO, "6-bit", state))
    blobs = lambda: {b.read_bytes() for b in (repo / "blobs").iterdir()}
    assert not (repo / "snapshots" / ("a" * 40) / "6-bit").exists() and b"f1" not in blobs()
    assert (repo / "snapshots" / ("a" * 40)).stat().st_mtime == 1  # still ranks as the older root
    new = {"model.safetensors": b"r2", "mtp/w.safetensors": b"m2", "m-Q8_0.gguf": b"q2"}  # q2: torn
    publish("c" * 40, {**root, **new}, w._reclaim_replaced_mlx_root(_REPO))
    a = repo / "snapshots" / ("a" * 40)
    assert not any((a / name).exists() for name in ("config.json", "model.safetensors", *old))
    assert all((a / name).exists() for name in (*eight, *others))
    assert blobs() == {b"{}", b"e", b"f2", b"r2", b"m2", b"q2", *others.values()}
    # A repo not named as MLX is never reclaimed.
    assert w._reclaim_replaced_mlx_root("o/plain-model") is None
    # A whole-repo job publishing only folders supersedes those folders, never the root.
    publish(
        "d" * 40,
        {"8-bit/config.json": b"{}", "8-bit/model.safetensors": b"e2"},
        w._reclaim_replaced_mlx_root(_REPO),
    )
    assert (repo / "snapshots" / ("c" * 40) / "model.safetensors").exists() and b"e" not in blobs()
    sha = "9" * 64
    dm.write_manifest(
        "model", _REPO, "8-bit", [dm.ExpectedFile("8-bit/x", 1, sha)], hub_cache = repo.parent
    )
    assert sha in w._variant_blob_hashes(_REPO)  # a whole-repo job leaves this paused partial


def test_an_update_requested_in_lowercase_reclaims_the_folder_it_replaced(monkeypatch, tmp_path):
    from huggingface_hub import constants

    from hub.workers import hf_download as w

    repo = _cached_repo(monkeypatch, tmp_path, _REPO, "").parents[1]
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(repo.parent))
    folder = lambda data: {"BF16/config.json": b"{}", "BF16/model.safetensors": data}
    _publish(repo, "a" * 40, folder(b"old"), None)
    os.utime(repo / "snapshots" / ("a" * 40), (1, 1))
    # The stored answer names the folder in lowercase; the plan keeps the Hub's spelling.
    plan = SimpleNamespace(target_filenames = tuple(folder(b"")), main_hashes = frozenset())
    _publish(repo, "b" * 40, folder(b"new"), w._variant_reclaimer(_REPO, "bf16", plan, None))
    assert not (repo / "snapshots" / ("a" * 40) / "BF16" / "model.safetensors").exists()
    assert b"old" not in {b.read_bytes() for b in (repo / "blobs").iterdir()}


def test_a_folder_update_keeps_a_gguf_cached_inside_the_folder(monkeypatch, tmp_path):
    from huggingface_hub import constants

    from hub.workers import hf_download as w

    repo = _cached_repo(monkeypatch, tmp_path, _REPO, "").parents[1]
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(repo.parent))
    folder = lambda data: {"4-bit/config.json": b"{}", "4-bit/model.safetensors": data}
    nested = {"4-bit/m-Q4_K_M.gguf": b"quant", "4-bit/lora/adapter_model.safetensors": b"lora"}
    _publish(repo, "a" * 40, {**folder(b"old"), **nested}, None)
    os.utime(repo / "snapshots" / ("a" * 40), (1, 1))
    _publish(
        repo, "b" * 40, folder(b"new"), lambda state: w._reclaim_mlx_copies(_REPO, "4-bit", state)
    )
    old = repo / "snapshots" / ("a" * 40) / "4-bit"
    assert not (old / "model.safetensors").exists() and (old / "m-Q4_K_M.gguf").exists()
    assert (old / "lora" / "adapter_model.safetensors").exists()
    assert {b"quant", b"lora"} <= {b.read_bytes() for b in (repo / "blobs").iterdir()}


@pytest.mark.parametrize("apple", [True, False])
def test_a_bare_id_looks_for_cached_folders_only_where_mlx_loads(monkeypatch, apple):
    from hub.utils import mlx_variants
    from utils.models import model_config

    seen = []
    monkeypatch.setattr("utils.hardware.hardware.is_apple_silicon", lambda: apple)
    monkeypatch.setattr(mlx_variants, "bare_load_precision_folder", lambda i: seen.append(i))
    monkeypatch.setattr(mlx_variants, "stranded_root", lambda i: seen.append(i))
    monkeypatch.setattr(model_config, "is_model_cached", lambda *a, **k: True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Named like any repo: an MLX repo can be known by its card alone.
    try:
        model_config.ModelConfig.from_identifier("someone/Llama-4bit")
    except Exception:
        pass
    assert seen == (["someone/Llama-4bit"] * 2 if apple else [])


@pytest.mark.parametrize("target", ["BF16/m-BF16.gguf", "BF16/model.safetensors"])
def test_a_variant_update_reclaims_by_what_it_downloaded(monkeypatch, target):
    from hub.services.models import deletion
    from hub.workers import hf_download as w

    calls = []
    monkeypatch.setattr(
        deletion, "reclaim_replaced_gguf_variant", lambda *a, **k: calls.append("gguf")
    )
    monkeypatch.setattr(w, "_reclaim_mlx_copies", lambda *a: calls.append("mlx"))
    plan = SimpleNamespace(target_filenames = (target,), main_hashes = frozenset({"h"}))
    w._variant_reclaimer(_REPO, "BF16", plan, None)(w._MainRefState(published_commit = "c" * 40))
    assert calls == ["gguf" if target.endswith(".gguf") else "mlx"]


def test_the_latest_started_folder_job_owns_the_ledger_entry(tmp_path):
    from hub.utils.download_manifest import ExpectedFile
    from hub.utils.precision_ledger import read_ledger
    from hub.workers import hf_download as w

    repo_dir, lock_dir = tmp_path / "models--o--m", tmp_path / ".locks" / "models--o--m"
    lock_dir.mkdir(parents = True)
    files = [ExpectedFile("8-bit/config.json", 2), ExpectedFile("8-bit/model.safetensors", 1)]
    locks, sequences = [], {}
    for commit in (c * 40 for c in "90abcdef"):
        folder = repo_dir / "snapshots" / commit / ("6-bit" if commit[0] == "9" else "8-bit")
        folder.mkdir(parents = True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_text("w")
        locks.append(w._main_ref_owner_lock(lock_dir, commit[:32]))
        sequences[commit] = w._update_main_ref(repo_dir, commit = commit, owner = commit[:32])
    # An earlier-started job finishing last must not replace the folder.
    for commit, holder in (("a", "a"), ("b", "b"), ("d", "d"), ("c", "d")):
        w._update_main_ref(
            repo_dir,
            sequence = sequences[commit * 40],
            verified = True,
            expected_files = files,
            repo_id = "o/m",  # refs/main's older 8-bit never displaces a job's own
            records_folders = True,
        )
        assert read_ledger(repo_dir)["8-bit"]["commit"] == holder * 40
    torn = repo_dir / "snapshots" / ("f" * 40) / "8-bit"
    (torn / "model.safetensors").rename(torn / _SHARDS[0])
    index = {"weight_map": dict(zip("ab", _SHARDS))}
    (torn / "model.safetensors.index.json").write_text(json.dumps(index))
    plan = [ExpectedFile(f"8-bit/{p.name}", p.stat().st_size) for p in torn.iterdir()]
    for commit, records in (("e", False), ("f", True)):
        w._update_main_ref(
            repo_dir,
            sequence = sequences[commit * 40],
            verified = True,
            expected_files = files if commit == "e" else plan,
            records_folders = records,
        )
        assert read_ledger(repo_dir)["8-bit"]["commit"] == "d" * 40
    # A job that does not win refs/main still records its own folder.
    sixes = [ExpectedFile(f.path.replace("8-bit", "6-bit"), f.size) for f in files]
    w._update_main_ref(
        repo_dir,
        sequence = sequences["9" * 40],
        verified = True,
        expected_files = sixes,
        records_folders = True,
    )
    assert (repo_dir / "refs" / "main").read_text() != "9" * 40
    assert read_ledger(repo_dir)["6-bit"]["commit"] == "9" * 40
    for lock in locks:
        lock.release()


@pytest.mark.parametrize("mover", ["fetch", "probe"])
def test_a_load_time_fetch_keeps_the_folders_refs_main_held(monkeypatch, tmp_path, mover):
    from hub.utils import mlx_variants as v

    def ckpt(folder):
        folder.mkdir(parents = True, exist_ok = True)
        for name in ("config.json", "model.safetensors"):
            (folder / name).write_text("{}")
        return folder

    old = ckpt(_cached_repo(monkeypatch, tmp_path, _REPO, "4-bit"))
    new = ckpt(old.parents[1] / ("b" * 40) / "8-bit")

    def move(*args, **kwargs):
        (old.parents[2] / "refs" / "main").write_text("b" * 40)
        return str(new / "config.json") if mover == "probe" else str(new.parent)

    monkeypatch.setattr("huggingface_hub.snapshot_download", move)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", move)
    load = v.download_precision_folder if mover == "fetch" else v.precision_folder_config_dir
    assert Path(load(_REPO, "8-bit", None)) == new
    assert v.cached_precision_folders(_REPO) == {"4-bit": old, "8-bit": new}
    fresh = ckpt(new.parent / "4-bit")  # refs/main's copy outranks the entry
    assert v.cached_precision_folder(_REPO, "4-bit") == fresh


def test_a_finder_file_does_not_veto_a_bootstrapped_folder(monkeypatch, tmp_path):
    from hub.utils import mlx_variants as v

    old = _cached_repo(monkeypatch, tmp_path, _REPO, "4-bit")
    new = old.parents[1] / ("b" * 40) / "8-bit"
    for folder in (old, new):
        folder.mkdir(parents = True, exist_ok = True)
        for name in ("config.json", "model.safetensors"):
            (folder / name).write_text("{}")
    (old / ".DS_Store").write_bytes(b"x")

    def move(*args, **kwargs):
        (old.parents[2] / "refs" / "main").write_text("b" * 40)
        return str(new.parent)

    monkeypatch.setattr("huggingface_hub.snapshot_download", move)
    v.download_precision_folder(_REPO, "8-bit", None)
    (old / ".DS_Store").write_bytes(b"rewritten by Finder")
    assert v.cached_precision_folders(_REPO)["4-bit"] == old


def test_an_update_check_asks_the_hub_once_for_a_repo(monkeypatch, tmp_path):
    from hub.utils import mlx_variants

    snapshot = _cached_repo(monkeypatch, tmp_path, _REPO, "")
    _blob_cached(snapshot, _WEIGHTS)
    monkeypatch.setattr(gguf_variants, "hf_upstream_siblings", lambda repo: [])
    _hub_files(monkeypatch, {**_WEIGHTS, _SHARDS[1]: _C, "config.json": _C})

    # The picker's order: the variants of the row, then the whole checkpoint.
    before = len(_TOKENS)
    asyncio.run(gguf_variants.get_gguf_variants_answer(_REPO))
    assert len(_TOKENS) == before + 1
    assert asyncio.run(gguf_variants.checkpoint_update_response(_REPO, None)).update_available
    assert len(_TOKENS) == before + 1

    # Another credential gets its own answer.
    assert mlx_variants.root_checkpoint_update_available(_REPO, "hf_other") is True
    assert _TOKENS[before + 1 :] == ["hf_other"]


def test_an_update_check_waits_out_a_rate_limit(monkeypatch, tmp_path):
    snapshot = _cached_repo(monkeypatch, tmp_path, _REPO, "")
    _blob_cached(snapshot, _WEIGHTS)
    _hub_files(monkeypatch, _WEIGHTS)
    asked = []

    class _Limited(Exception):
        response = SimpleNamespace(status_code = 429, headers = {"Retry-After": "30"})

    def model_info(*_args, **_kwargs):
        asked.append(1)
        raise _Limited

    monkeypatch.setattr(
        "huggingface_hub.HfApi", lambda token = None: SimpleNamespace(model_info = model_info)
    )
    for _ in range(2):
        with pytest.raises(gguf_variants.HTTPException, match = "did not answer") as limited:
            asyncio.run(gguf_variants.checkpoint_update_response(_REPO, None))
        assert limited.value.status_code == 503
    assert len(asked) == 1
