# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib

from .test_hf_download_pinned_revision import _NEW, _OLD, _commits, _repo_dir, _run, hub_factory  # noqa: F401


def test_gguf_update_on_a_no_symlink_cache_frees_the_replaced_quant(
    monkeypatch, tmp_path, hub_factory
):
    monkeypatch.setenv("HF_HUB_DISABLE_SYMLINKS", "1")
    hub = hub_factory()
    shared = {
        "model-Q8_0.gguf": b"GGUF" + hashlib.sha256(b"q8").digest() * 512,
        "mmproj-F16.gguf": b"GGUF" + hashlib.sha256(b"mmproj").digest() * 256,
    }
    for files in hub.commits.values():
        files.update(shared)
    snapshots = _repo_dir(tmp_path) / "snapshots"

    for variant in ("Q4_K_M", "Q8_0"):
        proc = _run(hub, tmp_path, "--variant", variant)
        assert proc.returncode == 0, proc.stderr[-2000:]
    old_files = {p.name: p for p in (snapshots / _OLD).iterdir()}
    assert {"model-Q4_K_M.gguf", "model-Q8_0.gguf", "mmproj-F16.gguf"} <= set(old_files)
    assert not any(p.is_symlink() for p in old_files.values())

    hub.head = _NEW
    proc = _run(hub, tmp_path, "--variant", "Q4_K_M")
    assert proc.returncode == 0, proc.stderr[-2000:]

    assert (_repo_dir(tmp_path) / "refs" / "main").read_text() == _NEW
    assert (snapshots / _NEW / "model-Q4_K_M.gguf").read_bytes() == _commits()[_NEW][
        "model-Q4_K_M.gguf"
    ]
    assert not old_files["model-Q4_K_M.gguf"].exists()
    assert old_files["model-Q8_0.gguf"].read_bytes() == shared["model-Q8_0.gguf"]
    assert old_files["mmproj-F16.gguf"].read_bytes() == shared["mmproj-F16.gguf"]
