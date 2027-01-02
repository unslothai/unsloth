# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4 from a folder: a second model file that was added or replaced is used by the next Load."""

import numpy as np
import torch
from safetensors.torch import load_file
from test_ideogram4_single_files import tiny  # pytest fixture
from test_ideogram46_single_files import _write_gguf

from core.inference import diffusion, media_load_ids as ids, same_media_load as reuse
from core.inference.diffusion_ideogram4 import unconditional_path_for
from models.inference import DiffusionLoadRequest


def test_new_matching_partner_beats_resident_fallback(tiny, tmp_path):
    torch.set_num_threads(1)
    pair = tiny / "files" / "bf16"
    first = tmp_path / "ideogram4-Q8_0.gguf"
    fallback = tmp_path / "ideogram4_unconditional-Q4_0.gguf"
    exact = tmp_path / "ideogram4_unconditional-Q8_0.gguf"
    _write_gguf(first, load_file(pair / "ideogram4_bf16.safetensors"), "Q8_0")
    second = load_file(pair / "ideogram4_unconditional_bf16.safetensors")
    _write_gguf(fallback, second, "Q4_0")
    assert unconditional_path_for(first) == str(fallback)
    request = DiffusionLoadRequest(model_path = str(tmp_path), gguf_filename = first.name)
    # Only the loader needs the tiny local stand-in for the default base repository.
    kw = dict(gguf_filename = request.gguf_filename, base_repo = str(tiny / "base"))
    engine = diffusion.DiffusionBackend()

    def load():
        engine.validate_load_request(request.model_path, **kw)
        engine.load_pipeline(request.model_path, local_files_only = True, **kw)

    def draw():
        return np.asarray(
            engine.generate(
                prompt = "a red cube",
                width = 256,
                height = 256,
                steps = 20,
                guidance = 7.0,
                seed = 0,
            )["images"][0]
        )

    ids._reset_for_tests()
    try:
        key = reuse.load_key(request, None, engine)
        assert key is not None
        prior = ids.admitting("diffusion", engine, "first")
        load()
        ids.admitted("diffusion", engine, "first", prior, key)
        previous = draw()
        _write_gguf(exact, second, "Q8_0")
        assert unconditional_path_for(first) == str(exact)
        now = reuse.load_key(request, None, engine)
        assert now is not None
        # routes/inference.py:61049: rejoin returns immediately without loading.
        kept = ids.rejoin("diffusion", engine, "again", lambda k, s: reuse.same_load(k, now, s))
        if not kept:
            engine.unload()
            load()
        reloaded = draw()
        if kept:
            assert np.array_equal(previous, reloaded)
        engine.unload()
        load()
        fresh = draw()
        assert not np.array_equal(previous, fresh)
        different = int(np.any(reloaded != fresh, axis = 2).sum())
        assert different == 0, f"rejoined={kept}, {different} pixels differ from a fresh load"
    finally:
        ids._reset_for_tests()
        engine.unload()
