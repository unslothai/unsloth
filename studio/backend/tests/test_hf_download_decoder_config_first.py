# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A picture model's decoder config arrives with the first files, so the decoder's kernels build beside the rest."""

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from hub.workers import hf_download

from .test_hf_download_file_concurrency import _BACKEND, _COMMIT, _WORKER, _serve

CONFIG = "vae/config.json"


def _model(config = True):
    files = {f"text_encoder/model-{i}.safetensors": b"%d" % i * 4096 for i in range(9)}
    if config:
        files[CONFIG] = json.dumps({"_class_name": "AutoencoderKL"}).encode()
    files["vae/diffusion_pytorch_model.safetensors"] = b"v" * 4096
    return files


class _InOrder(dict):
    """The server counts each file it sends here: keep the order too."""

    def __init__(self):
        super().__init__()
        self.order = []

    def __setitem__(self, name, count):
        self.order.append(name)
        super().__setitem__(name, count)


def _download(tmp_path, files):
    stats = {"lock": threading.Lock(), "gets": _InOrder(), "live": 0, "peak": 0}
    server = _serve(files, stats)
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env.update(
        HF_ENDPOINT = f"http://127.0.0.1:{server.server_address[1]}",
        HF_HOME = str(tmp_path / "hf"),
        HF_HUB_CACHE = str(tmp_path / "hf" / "hub"),
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
        HF_HUB_DISABLE_XET = "1",
        HF_HUB_ENABLE_HF_TRANSFER = "0",
        HF_HUB_DISABLE_TELEMETRY = "1",
        HF_HUB_OFFLINE = "0",
    )
    command = [sys.executable, str(_WORKER), "--repo-id", "fake/repo", "--transport", "http"]
    wanted = tmp_path / "files.json"
    wanted.write_text(json.dumps(list(files)), encoding = "utf-8")
    command += ["--variant", "diffusion", "--files-json", str(wanted)]
    try:
        proc = subprocess.run(
            command, cwd = str(_BACKEND), env = env, capture_output = True, text = True, timeout = 120
        )
    finally:
        server.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    root = tmp_path / "hf" / "hub" / "models--fake--repo"
    for name, data in files.items():
        assert (root / "snapshots" / _COMMIT / name).read_bytes() == data
    assert not list((root / "blobs").glob("*.incomplete"))
    return stats["gets"]


def test_the_config_comes_with_the_first_files_and_only_once(tmp_path):
    files = _model()
    gets = _download(tmp_path, files)
    assert dict(gets) == {name: 1 for name in files}
    assert gets.order.index(CONFIG) <= 4  # the worker reads at most four files at a time


def test_a_model_without_a_decoder_config_downloads_as_before(tmp_path):
    files = _model(config = False)
    assert dict(_download(tmp_path, files)) == {name: 1 for name in files}


@pytest.mark.parametrize("broken", (OSError("no net"), None))
def test_a_failed_early_fetch_changes_nothing(monkeypatch, broken):
    import huggingface_hub

    asked, done = [], []

    def one_file(repo_id, name, **kwargs):
        asked.append((repo_id, name, kwargs))
        if broken is not None:
            raise broken

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", one_file)
    transfer = hf_download._decoder_config_first(
        lambda **kwargs: done.append(kwargs) or "path", ["a", CONFIG]
    )
    kwargs = {
        "repo_id": "a/b",
        "revision": _COMMIT,
        "token": "t",
        "allow_patterns": ["a", CONFIG],
    }
    assert transfer(**kwargs) == "path"
    assert done == [kwargs]
    assert asked == [("a/b", CONFIG, {"revision": _COMMIT, "token": "t"})]


def test_a_stopped_download_does_not_wait_for_the_early_fetch(monkeypatch):
    import huggingface_hub

    release = threading.Event()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: release.wait(30))

    def stopped(**kwargs):
        sys.exit(130)

    began = time.monotonic()
    try:
        with pytest.raises(SystemExit):
            hf_download._decoder_config_first(stopped, [CONFIG])(repo_id = "a/b", revision = _COMMIT)
        assert time.monotonic() - began < 3
    finally:
        release.set()
