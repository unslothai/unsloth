# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load that refuses a damaged model file and uses other weights tells the user which file, once."""

import dataclasses
import os
import threading

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion, video  # noqa: E402
from core.inference import diffusion_prequant as pq  # noqa: E402
from .test_diffusion_backend import _run_te_load, _stub_te_run_load  # noqa: E402

NAME = "Model-INT8-ConvRot.safetensors"
CACHED = os.path.join("hub", "models--unsloth--Model-FP8", "snapshots", "abc", NAME)


class Int8Tensor:
    def __init__(self, flip = 0):
        self.qdata = torch.arange(32, dtype = torch.int8).reshape(4, 8) ^ flip
        self.scale, self.zero_point = torch.ones(4, 1), torch.zeros(4, 1, dtype = torch.int8)


def _check(path, flip = 0):
    meta = {"fingerprint": pq.packed_weight_fingerprint({"a.weight": Int8Tensor()})}
    return pq._verify_packed_fingerprint({"a.weight": Int8Tensor(flip)}, meta, path = path)


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(pq, "_verified_marker", lambda *a: None)
    pq.take_damaged_file_notice()


def test_a_good_file_leaves_no_notice():
    assert _check(CACHED)
    assert pq.take_damaged_file_notice() is None


def test_a_damaged_download_names_the_file_and_the_repo_to_delete():
    assert not _check(CACHED, flip = 1)
    text = pq.take_damaged_file_notice()
    assert (
        text.startswith(f"{NAME} is damaged")
        and "delete unsloth/Model-FP8 in the Model hub" in text
    )
    assert pq.take_damaged_file_notice() is None


def test_a_users_own_file_is_named_without_its_folder():
    assert not _check(os.path.join("home", "me", NAME), flip = 1)
    text = pq.take_damaged_file_notice()
    assert NAME in text and "me" + os.sep not in text and "Model hub" not in text


@pytest.mark.parametrize("state", [diffusion._LoadState, video._VideoLoadState])
def test_the_published_state_takes_the_notice(state):
    field = {f.name: f for f in dataclasses.fields(state)}["load_notice"]
    assert not _check(CACHED, flip = 1)
    assert NAME in field.default_factory()
    assert field.default_factory() is None


def _in_thread(fn):
    out = []
    worker = threading.Thread(target = lambda: out.append(fn()))
    worker.start()
    worker.join()
    return out[0]


def test_a_load_never_takes_the_notice_of_another_load():
    assert not _check(CACHED, flip = 1)
    assert _in_thread(pq.take_damaged_file_notice) is None
    assert not _in_thread(lambda: _check(CACHED, flip = 1))
    assert NAME in pq.take_damaged_file_notice()
    assert pq.take_damaged_file_notice() is None


def test_a_load_after_a_failed_one_has_no_notice(monkeypatch):
    base = "unsloth/Qwen-Image-2.1"
    _stub_te_run_load(monkeypatch, base = base, base_bytes = 300, cache = {}, file_bytes = {})
    seen = []

    def refused_then_failed(_backend):
        seen.append(_check(CACHED, flip = 1))
        raise RuntimeError("no memory for the dense weights")

    def clean(_backend):
        seen.append(pq.take_damaged_file_notice())

    for on_load in (refused_then_failed, clean):
        _run_te_load(monkeypatch, on_load, repo_id = base, model_kind = "pipeline")
    assert seen == [False, None]


def test_sd_cpp_status_has_no_notice():
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend
    from models.inference import DiffusionStatusResponse

    assert not _check(CACHED, flip = 1)
    assert DiffusionStatusResponse(**SdCppDiffusionBackend().status()).load_notice is None
