# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A workflow's cached encode_prompt keeps the base pipeline alive until cyclic GC."""

import weakref

import pytest

from core.inference import diffusion
from core.inference.diffusion_families import detect_family


@pytest.mark.parametrize("cache", ["_aux_pipes", "_cn_pipes", "both", "none"])
def test_workflow_weights_released_by_unload(monkeypatch, cache):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_MB", "1")
    backend = diffusion.DiffusionBackend()

    class Pipe:
        def __init__(self, transformer):
            self.transformer = transformer

        def encode_prompt(self, prompt):
            return prompt

    def setup():
        repo = "Tongyi-MAI/Z-Image-Turbo"
        base = Pipe(torch.nn.Linear(4, 4))
        backend._state = diffusion._LoadState(
            base, detect_family(repo), repo, repo, "cpu", "float32", False, kind = "pipeline"
        )
        assert diffusion.prompt_cache.install(base)
        refs = [weakref.ref(base), weakref.ref(base.transformer.weight)]
        for name in ("_aux_pipes", "_cn_pipes"):
            if cache not in (name, "both"):
                continue
            workflow = Pipe(base.transformer)
            assert diffusion.prompt_cache.install(workflow, lora_owner = base)
            getattr(backend, name)[name] = workflow
            refs.append(weakref.ref(workflow))
        return refs

    refs = setup()
    assert all(ref() is not None for ref in refs)
    assert not backend.unload()["loaded"]
    # A second gc.collect() here would hide the bug.
    assert all(ref() is None for ref in refs)
