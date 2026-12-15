# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The video side of test_replace_load_frees_old_pipe: a replacement video load frees the old pipe at its teardown."""

from __future__ import annotations

import threading
import weakref

from .test_replace_load_frees_old_pipe import _Holder, _storage_ref, _teardown_spy, _wait_loaded
from core.inference.video import VideoBackend

# The module's autouse fixtures too: without them a CPU-only host's RAM check refuses LTX-2 (a 52 GB runner did).
from .test_video_backend import (  # noqa: F401
    _assume_the_restricted_load_is_available,
    _FakePipeline,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    fake_runtime,
)


def test_video_replacement_load_frees_the_old_pipe_before_the_new_load(
    fake_runtime, tmp_path, monkeypatch
):
    built = []
    original_from_pretrained = _FakePipeline.from_pretrained.__func__

    def from_pretrained(cls, *a, **kwargs):
        pipe = original_from_pretrained(cls, *a, **kwargs)
        holder = _Holder()
        pipe.weight, pipe.encode_prompt = holder.weight, holder.encode_prompt
        built.append(None if not refs else (refs[0].expired(), refs[1]() is None))
        return pipe

    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(from_pretrained))
    refs: list = []
    seen = _teardown_spy(monkeypatch, VideoBackend, "_teardown_state_locked", refs)
    monkeypatch.setattr(VideoBackend, "_prefetch_files", lambda self, *a, **k: None, raising = False)

    dirs = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        (d / "model.gguf").write_bytes(b"weights")
        dirs.append(str(d))
    backend = VideoBackend()
    kw = dict(gguf_filename = "model.gguf", base_repo = "Lightricks/LTX-2", family_override = "ltx-2")
    backend.begin_load(dirs[0], local_files_only = True, **kw)
    _wait_loaded(backend, dirs[0])
    refs[:] = [_storage_ref(backend._state.pipe), weakref.ref(backend._state.pipe)]
    seen.clear()

    backend.begin_load(dirs[1], local_files_only = True, **kw)  # no unload first
    _wait_loaded(backend, dirs[1])
    assert seen, "the replacement load never ran the teardown"
    assert seen[0]["thread"] != threading.main_thread().name
    assert seen[0]["storage_dead"] and seen[0]["pipe_dead"], seen
    assert built[-1] == (True, True), f"the old pipe was alive when the new one was built: {built}"
    backend.unload()
