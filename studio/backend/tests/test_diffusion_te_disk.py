# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dense text encoders: twin reads, full-disk fallback notes, and the bf16 encoder's disk room check."""

from __future__ import annotations

import hashlib
import json
import os
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_dense_twins as twins  # noqa: E402
import core.inference.diffusion_te_prequant as tpq  # noqa: E402
from core.inference import diffusion as dmod  # noqa: E402
from core.inference.diffusion_families import _FAMILIES  # noqa: E402

CUDA_BF16 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)


@pytest.fixture(autouse = True)
def _hub_cache(monkeypatch, tmp_path):
    import huggingface_hub.constants as hc

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setattr(hc, "HF_HUB_CACHE", str(root))
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(root))
    monkeypatch.delenv(twins.DENSE_TWINS_ENV, raising = False)
    return root


def _snapshot(
    root,
    repo,
    files,
    *,
    symlinks = True,
    rev = "r1",
    xet_layout = False,
):
    """A Hub cache snapshot of ``repo`` holding ``files``; blobs are named by sha256, or by Xet hash with ``xet_layout``."""
    repo_dir = root / f"models--{repo.replace('/', '--')}"
    snap = repo_dir / "snapshots" / rev
    (repo_dir / "refs").mkdir(parents = True, exist_ok = True)
    (repo_dir / "refs" / "main").write_text(rev)
    (repo_dir / "blobs").mkdir(parents = True, exist_ok = True)
    for name, data in files.items():
        dest = snap / name
        dest.parent.mkdir(parents = True, exist_ok = True)
        if symlinks:
            if xet_layout:
                key = hashlib.sha256(b"xet" + data).hexdigest()
                blob = root / "blobs" / key[:2] / key
                blob.parent.mkdir(parents = True, exist_ok = True)
            else:
                blob = repo_dir / "blobs" / hashlib.sha256(data).hexdigest()
            blob.write_bytes(data)
            dest.symlink_to(blob)
        else:
            dest.write_bytes(data)
    return snap


def _tiny_encoder_files():
    import transformers
    from safetensors.torch import save_file

    config = transformers.BertConfig(
        vocab_size = 32,
        hidden_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        intermediate_size = 32,
    )
    torch.manual_seed(0)
    model = transformers.BertModel(config).eval()
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        single = os.path.join(tmp, "model.safetensors")
        save_file(state, single, metadata = {"format": "pt"})
        names = sorted(state)
        half = len(names) // 2
        shard_a, shard_b = os.path.join(tmp, "a.safetensors"), os.path.join(tmp, "b.safetensors")
        save_file({k: state[k] for k in names[:half]}, shard_a, metadata = {"format": "pt"})
        save_file({k: state[k] for k in names[half:]}, shard_b, metadata = {"format": "pt"})
        data = {p: open(p, "rb").read() for p in (single, shard_a, shard_b)}
        digest = twins.tensor_digest([single])
        assert digest == twins.tensor_digest([shard_a, shard_b])
    index = {
        "metadata": {},
        "weight_map": {
            **{k: "model-00001-of-00002.safetensors" for k in names[:half]},
            **{k: "model-00002-of-00002.safetensors" for k in names[half:]},
        },
    }
    return (
        model,
        config,
        data[single],
        (data[shard_a], data[shard_b]),
        json.dumps(index).encode(),
        digest,
    )


@pytest.fixture
def tiny(monkeypatch):
    model, config, single, shards, index, digest = _tiny_encoder_files()
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    xet = lambda b: hashlib.sha256(b"xet" + b).hexdigest()  # noqa: E731
    group = twins.TwinGroup(
        component = "text_encoder",
        tensor_digest = digest,
        copies = (
            twins.TwinCopy(
                repos = ("o/Base", "m/Base"),
                files = (
                    (
                        "model-00001-of-00002.safetensors",
                        len(shards[0]),
                        sha(shards[0]),
                        xet(shards[0]),
                    ),
                    (
                        "model-00002-of-00002.safetensors",
                        len(shards[1]),
                        sha(shards[1]),
                        xet(shards[1]),
                    ),
                ),
                index = "model.safetensors.index.json",
            ),
            twins.TwinCopy(
                repos = ("o/Turbo", "m/Turbo-FP8"),
                files = (("model.safetensors", len(single), sha(single), xet(single)),),
            ),
        ),
    )
    monkeypatch.setattr(twins, "TWIN_GROUPS", (group,))
    cfg = json.dumps(config.to_dict()).encode()
    model_index = json.dumps({"text_encoder": ["transformers", "BertModel"]}).encode()
    base_files = {
        "model_index.json": model_index,
        "text_encoder/config.json": cfg,
        "text_encoder/model-00001-of-00002.safetensors": shards[0],
        "text_encoder/model-00002-of-00002.safetensors": shards[1],
        "text_encoder/model.safetensors.index.json": index,
    }
    turbo_files = {
        "model_index.json": model_index,
        "text_encoder/config.json": cfg,
        "text_encoder/model.safetensors": single,
    }
    return types.SimpleNamespace(
        model = model, group = group, base_files = base_files, turbo_files = turbo_files, single = single
    )


def test_the_qwen_image_21_encoder_pins_cover_both_releases_and_their_mirrors():
    fam = next(f for f in _FAMILIES if f.name == "qwen-image-2.1")
    group = next(g for g in twins.TWIN_GROUPS if g.component == "text_encoder")
    repos = {r for c in group.copies for r in c.repos}
    assert {fam.base_repo, *fam.named_variant_bases} <= repos
    assert {"unsloth/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1-Turbo-FP8"} <= repos
    # Same tensor bytes; only the safetensors headers differ in size.
    sizes = [sum(size for _n, size, _s, _x in c.files) for c in group.copies]
    assert all(17_534_247_392 < s < 17_534_247_392 + 5 * 2**20 for s in sizes)


def test_a_load_without_its_own_encoder_reads_the_cached_twin(tiny, _hub_cache):
    base = _snapshot(_hub_cache, "o/Base", tiny.base_files)
    turbo = _snapshot(
        _hub_cache, "o/Turbo", {k: v for k, v in tiny.turbo_files.items() if "safetensors" not in k}
    )
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") == str(base / "text_encoder")
    assert twins.dense_twin_folder(str(turbo), "text_encoder") == str(base / "text_encoder")
    assert twins.dense_twin_folder("m/Turbo-FP8", "text_encoder") == str(base / "text_encoder")
    out = twins.dense_twin_pipe_kwargs(str(turbo), dtype = torch.float32)
    loaded = out["text_encoder"]
    for (name, ref), (name2, got) in zip(
        tiny.model.state_dict().items(), loaded.state_dict().items()
    ):
        assert name == name2 and torch.equal(ref, got)


def test_its_own_cached_encoder_wins_and_the_kill_switch_turns_twins_off(
    tiny, _hub_cache, monkeypatch
):
    _snapshot(_hub_cache, "o/Base", tiny.base_files)
    turbo = _snapshot(_hub_cache, "o/Turbo", tiny.turbo_files)
    assert twins.dense_twin_folder(str(turbo), "text_encoder") is None
    assert twins.dense_twin_pipe_kwargs(str(turbo), dtype = torch.float32) == {}
    bare = _snapshot(
        _hub_cache, "o/Turbo", {"model_index.json": tiny.turbo_files["model_index.json"]}, rev = "r2"
    )
    assert twins.dense_twin_folder(str(bare), "text_encoder") is not None
    monkeypatch.setenv(twins.DENSE_TWINS_ENV, "0")
    assert twins.dense_twin_folder(str(bare), "text_encoder") is None


def test_a_twin_whose_blob_is_not_the_pinned_file_is_not_used(tiny, _hub_cache):
    files = dict(tiny.base_files)
    # Same size, different bytes (a re-upload): the blob name (its sha256) no longer matches the pin.
    blob = bytearray(files["text_encoder/model-00002-of-00002.safetensors"])
    blob[-1] ^= 0xFF
    files["text_encoder/model-00002-of-00002.safetensors"] = bytes(blob)
    _snapshot(_hub_cache, "o/Base", files)
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") is None


def test_a_cache_without_symlinks_is_verified_by_its_tensor_headers(tiny, _hub_cache, monkeypatch):
    # Without symlinks the file keeps its name, so the headers' tensor digest decides.
    base = _snapshot(_hub_cache, "o/Base", tiny.base_files, symlinks = False)
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") == str(base / "text_encoder")
    monkeypatch.setattr(
        twins, "TWIN_GROUPS", (twins.TwinGroup("text_encoder", "0" * 64, tiny.group.copies),)
    )
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") is None


def _listing(files, group_copy):
    return {
        name: (
            len(data),
            hashlib.sha256(data).hexdigest() if name.endswith(".safetensors") else None,
        )
        for name, data in files.items()
    }


def test_the_plan_leaves_out_the_second_copy(tiny, _hub_cache, monkeypatch):
    _snapshot(_hub_cache, "o/Base", tiny.base_files)
    listed = _listing(tiny.turbo_files, None)
    base_files = list(listed)
    sizes = {n: s for n, (s, _k) in listed.items()}
    keys = {n: k for n, (_s, k) in listed.items() if k}
    total = sum(sizes.values())
    expected = dmod._drop_dense_twin_files("o/Turbo", base_files, sizes, keys, total)
    assert "text_encoder/model.safetensors" not in base_files
    assert "text_encoder/config.json" in base_files and "model_index.json" in base_files
    assert expected == total - len(tiny.single)
    assert "text_encoder/model.safetensors" not in sizes


def test_the_plan_keeps_a_listing_that_is_not_the_pinned_copy(tiny, _hub_cache, monkeypatch):
    _snapshot(_hub_cache, "o/Base", tiny.base_files)
    listed = _listing(tiny.turbo_files, None)
    keys = {n: k for n, (_s, k) in listed.items() if k}
    keys["text_encoder/model.safetensors"] = "f" * 64
    base_files = list(listed)
    sizes = {n: s for n, (s, _k) in listed.items()}
    total = sum(sizes.values())
    assert dmod._drop_dense_twin_files("o/Turbo", base_files, sizes, keys, total) == total
    assert "text_encoder/model.safetensors" in base_files
    other = list(listed)
    assert dmod._drop_dense_twin_files("o/Base", other, dict(sizes), {}, total) == total


def test_the_te_prequant_fallback_counts_a_cached_twin_as_the_dense_encoder(
    tiny, _hub_cache, monkeypatch
):
    _snapshot(_hub_cache, "o/Base", tiny.base_files)
    turbo = _snapshot(
        _hub_cache, "o/Turbo", {"model_index.json": tiny.turbo_files["model_index.json"]}
    )
    assert tpq._dense_component_cached(str(turbo), "text_encoder") is False
    assert tpq._dense_component_cached(str(turbo), "text_encoder", twins = True) is True
    fetched = []
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: fetched.append(a) or str(turbo)
    )
    assert tpq._fetch_dense_components(
        str(turbo), ["text_encoder"], hf_token = None, local_files_only = False, twins = True
    )
    assert fetched == []


def _full_disk(monkeypatch, *, dense_cached: bool):
    import shutil

    import core.inference.media_locality as ml
    import huggingface_hub

    def fake_load(
        base,
        component,
        source,
        *,
        failures = None,
        **kwargs,
    ):
        failures.append("[Errno 28] No space left on device")
        return None

    monkeypatch.setattr(tpq, "load_prequant_text_encoder", fake_load)
    monkeypatch.setattr(tpq, "_held_locally", lambda *a, **k: False)
    monkeypatch.setattr(tpq, "te_prequant_sources_confirmed", lambda *a, **k: True)
    monkeypatch.setattr(ml, "_hosted_component_cached", lambda *a, **k: dense_cached)

    class _Api:
        def __init__(self, *a, **k):
            pass

        def get_paths_info(self, repo, paths, **k):
            return [types.SimpleNamespace(size = 9_349_769_248)]

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    usage = shutil.disk_usage
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda p: types.SimpleNamespace(total = 10**12, used = 0, free = 1_500_000_000),
    )
    return usage


def test_an_int8_encoder_that_did_not_fit_on_disk_says_so_and_loads_the_cached_dense(
    monkeypatch, caplog
):
    import logging

    _full_disk(monkeypatch, dense_cached = True)
    tpq.take_te_fallback_notes()
    fam = next(f for f in _FAMILIES if f.name == "qwen-image-2.1")
    logger = logging.getLogger("te_disk_test")
    with caplog.at_level(logging.WARNING, logger = "te_disk_test"), tpq.auto_te_request(True):
        out = tpq.te_prequant_pipe_kwargs(
            fam,
            fam.base_repo,
            te_quant_mode = "int8",
            target = CUDA_BF16,
            dtype = None,
            logger = logger,
            dense_source = "/staged",
        )
    assert out == {}
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "present but could not be loaded" not in text
    assert "not enough disk space" in text
    assert "9.3 GB" in text and "1.5 GB is free" in text
    notes = tpq.take_te_fallback_notes()
    assert len(notes) == 1 and "not enough disk space" in notes[0]
    assert tpq.take_te_fallback_notes() == []


def test_an_int8_encoder_that_did_not_fit_with_no_dense_fallback_names_the_disk(monkeypatch):
    _full_disk(monkeypatch, dense_cached = False)
    fam = next(f for f in _FAMILIES if f.name == "qwen-image-2.1")
    with tpq.auto_te_request(True), pytest.raises(RuntimeError, match = "not enough disk space"):
        tpq.te_prequant_pipe_kwargs(
            fam,
            fam.base_repo,
            te_quant_mode = "int8",
            target = CUDA_BF16,
            dtype = None,
            dense_source = "/staged",
            local_files_only = True,
        )


@pytest.mark.parametrize(
    "text, full",
    [
        ("[Errno 28] No space left on device", True),
        ("IO Error: No space left on device (os error 28)", True),
        ("[WinError 112] There is not enough space on the disk", True),
        ("[Errno 122] Disk quota exceeded", True),
        ("checkpoint scheme 'fp8' != 'int8'", False),
        ("", False),
    ],
)
def test_disk_full_detection(text, full, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(free = 0))
    assert (tpq.disk_full_detail(text, None) is not None) is full


def _te_listing(monkeypatch, size):
    info = types.SimpleNamespace(
        siblings = [
            types.SimpleNamespace(rfilename = "text_encoder/config.json", size = 1500),
            types.SimpleNamespace(rfilename = "text_encoder/model.safetensors", size = size),
            types.SimpleNamespace(rfilename = "transformer/model.safetensors", size = 4 * size),
        ]
    )
    monkeypatch.setattr(dmod.hub_reachability, "model_info", lambda *a, **k: info)


def _free(monkeypatch, gb):
    import shutil
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda p: types.SimpleNamespace(total = 10**13, used = 0, free = int(gb * 1e9)),
    )


@pytest.mark.parametrize(
    "free_gb, declined", [(10, True), (19.0, True), (20.0, False), (500, False)]
)
def test_the_bf16_encoder_is_not_kept_when_its_download_does_not_fit(
    monkeypatch, free_gb, declined
):
    _te_listing(monkeypatch, 17_534_340_584)
    _free(monkeypatch, free_gb)
    note = dmod._te_bf16_auto_disk_shortfall("Qwen/Qwen-Image-2.1-Turbo", None)
    assert (note is not None) is declined
    if declined:
        assert "17.5 GB download" in note and f"{free_gb:.1f} GB is free" in note


def test_a_cached_dense_encoder_or_twin_needs_no_disk(monkeypatch, tiny, _hub_cache):
    # Twin cached, so nothing to download: the pick stands even on a full disk.
    _snapshot(_hub_cache, "o/Base", tiny.base_files)
    _snapshot(_hub_cache, "o/Turbo", {"model_index.json": tiny.turbo_files["model_index.json"]})
    _te_listing(monkeypatch, len(tiny.single))
    _free(monkeypatch, 0)
    assert dmod._te_bf16_auto_disk_shortfall("o/Turbo", None) is None
    # A load that may not read the twin (CUDA fp16 / fp32) downloads its own copy: that needs the disk.
    assert dmod._te_bf16_auto_disk_shortfall("o/Turbo", None, twins = False) is not None
    monkeypatch.setenv(twins.DENSE_TWINS_ENV, "0")
    assert dmod._te_bf16_auto_disk_shortfall("o/Turbo", None) is not None


def test_an_unanswerable_listing_leaves_the_pick_alone(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(dmod.hub_reachability, "model_info", boom)
    _free(monkeypatch, 0)
    assert dmod._te_bf16_auto_disk_shortfall("Qwen/Qwen-Image-2.1-Turbo", None) is None


def test_the_room_check_declines_bf16_on_a_full_disk_and_records_why(monkeypatch):
    from core.inference import diffusion_memory as mem

    b = dmod.DiffusionBackend.__new__(dmod.DiffusionBackend)
    target = types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16, backend = "cpu", ordinal = None)
    b._target_for_ordinal = lambda *_a, **_k: target
    b._pipeline_planned_denoiser_scheme = lambda *_a, **_k: None
    b._bf16_table_plan = lambda *_a, **_k: object()
    monkeypatch.setattr(
        dmod,
        "snapshot_device_memory",
        lambda *_a, **_k: mem.DeviceMemory("cpu", "cpu", "discrete_vram", 1, 1),
    )
    monkeypatch.setattr(dmod, "te_bf16_auto_fits", lambda plan: (True, "fits"))
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda base, *a, **k: base)
    _te_listing(monkeypatch, 17_534_340_584)
    fam = next(f for f in _FAMILIES if f.name == "qwen-image-2.1")
    kwargs = {"repo_id": "Qwen/Qwen-Image-2.1-Turbo"}
    _free(monkeypatch, 500)
    assert b._te_bf16_auto_room(fam, "Qwen/Qwen-Image-2.1-Turbo", "pipeline", kwargs) is True
    assert "_te_bf16_disk_note" not in kwargs
    _free(monkeypatch, 5)
    assert b._te_bf16_auto_room(fam, "Qwen/Qwen-Image-2.1-Turbo", "pipeline", kwargs) is False
    assert "not picked" in kwargs["_te_bf16_disk_note"]


def test_a_twin_cached_at_a_pinned_commit_without_refs_main_is_found(tiny, _hub_cache):
    # A load pinned to a commit writes the snapshot but no refs/main: the twin is still found.
    base = _snapshot(_hub_cache, "o/Base", tiny.base_files)
    (_hub_cache / "models--o--Base" / "refs" / "main").unlink()
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") == str(base / "text_encoder")


def test_an_hf_xet_writer_error_while_too_little_is_free_counts_as_a_full_disk(monkeypatch):
    import shutil

    import huggingface_hub

    class _Api:
        def __init__(self, *a, **k):
            pass

        def get_paths_info(self, repo, paths, **k):
            return [types.SimpleNamespace(size = 9_349_769_248)]

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    src = types.SimpleNamespace(
        kind = "repo", location = "unsloth/Qwen-Image-2.1-FP8", filename = "f.safetensors"
    )
    text = "Task error: File reconstruction error: Internal Writer Error: Failed to send data: receiver dropped"
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(free = 4_000_000_000))
    assert tpq.disk_full_detail(text, src, downloading = False) is None
    note = tpq.disk_full_detail(text, src, downloading = True)
    assert note is not None and "9.3 GB" in note and "4.0 GB is free" in note
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(free = 50_000_000_000))
    assert tpq.disk_full_detail(text, src, downloading = True) is None


def test_huggingface_hub_1x_xet_named_blobs_are_verified(tiny, _hub_cache):
    """Regression (L4 run): the twin was refused on the sha256 of a hub 1.x Xet-named blob."""
    base = _snapshot(_hub_cache, "o/Base", tiny.base_files, xet_layout = True)
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") == str(base / "text_encoder")


def test_the_real_pins_carry_both_hashes():
    group = next(g for g in twins.TWIN_GROUPS if g.component == "text_encoder")
    for copy in group.copies:
        for _name, _size, sha, xet in copy.files:
            assert len(sha) == len(xet) == 64 and sha != xet


def test_a_partly_cached_own_copy_reads_the_twin_the_plan_left_it_to(tiny, _hub_cache):
    # An interrupted earlier download left one of the two shards: the plan drops both, so the load must read the twin.
    _snapshot(_hub_cache, "o/Turbo", tiny.turbo_files)
    partial = {
        k: v for k, v in tiny.base_files.items() if not k.endswith("00002-of-00002.safetensors")
    }
    base = _snapshot(_hub_cache, "o/Base", partial)
    listed = _listing(tiny.base_files, None)
    base_files = list(listed)
    sizes = {n: s for n, (s, _k) in listed.items()}
    keys = {n: k for n, (_s, k) in listed.items() if k}
    dmod._drop_dense_twin_files("o/Base", base_files, sizes, keys, sum(sizes.values()))
    assert not any(n.endswith(".safetensors") for n in base_files)
    assert twins.dense_twin_folder(str(base), "text_encoder") is not None
    # Weight files the pin does not name (the repo changed its layout) still win.
    _snapshot(_hub_cache, "o/Base", {**partial, "text_encoder/other.safetensors": b"x"}, rev = "r2")
    assert (
        twins.dense_twin_folder(
            str(_hub_cache / "models--o--Base" / "snapshots" / "r2"), "text_encoder"
        )
        is None
    )


def test_a_cache_without_symlinks_refuses_a_copy_whose_payload_differs(tiny, _hub_cache):
    # Same header, same size, different tensor bytes (a fine-tuned re-upload): only the file hash can tell.
    files = dict(tiny.base_files)
    blob = bytearray(files["text_encoder/model-00002-of-00002.safetensors"])
    blob[-1] ^= 0xFF
    files["text_encoder/model-00002-of-00002.safetensors"] = bytes(blob)
    _snapshot(_hub_cache, "o/Base", files, symlinks = False)
    snap = _hub_cache / "models--o--Base" / "snapshots" / "r1"
    shards = [str(snap / n) for n in files if n.endswith(".safetensors")]
    assert twins.tensor_digest(shards) == tiny.group.tensor_digest
    assert twins.dense_twin_folder("o/Turbo", "text_encoder") is None


@pytest.mark.parametrize(
    "device, dtype, ok",
    [
        ("cuda", torch.bfloat16, True),
        ("cuda", torch.float16, False),
        ("cuda", torch.float32, False),
        ("mps", torch.float16, True),
        ("cpu", torch.float32, True),
    ],
)
def test_twins_only_where_the_small_host_route_cannot_engage(monkeypatch, device, dtype, ok):
    # A CUDA fp16 / fp32 load would widen the twin's bf16 encoder in host RAM outside the small-host decision.
    backend = dmod.DiffusionBackend.__new__(dmod.DiffusionBackend)
    monkeypatch.setattr(
        backend,
        "_target_for_ordinal",
        lambda fam, ordinal: types.SimpleNamespace(device = device, dtype = dtype),
    )
    monkeypatch.delenv("UNSLOTH_DIFFUSION_SMALL_HOST", raising = False)
    assert backend._dense_twins_ok(None, None) is ok


def test_own_shards_without_their_index_read_the_twin(tiny, _hub_cache):
    # The plan counts the own copy incomplete without its index and leaves it all to the twin.
    _snapshot(_hub_cache, "o/Turbo", tiny.turbo_files)
    files = {
        k: v
        for k, v in tiny.base_files.items()
        if not k.endswith("index.json") or k == "model_index.json"
    }
    base = _snapshot(_hub_cache, "o/Base", files)
    assert twins.dense_twin_folder(str(base), "text_encoder") is not None
