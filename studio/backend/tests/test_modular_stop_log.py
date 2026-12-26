# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop leaves a modular pipeline as an exception: no traceback for it, one for every other error."""

from __future__ import annotations

import inspect
import logging

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers.modular_pipelines")

from core.inference import diffusion_flux3, stop_pacing, video  # noqa: E402

LOGGER = "diffusers.modular_pipelines.modular_pipeline"


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _run(exc):
    from diffusers.modular_pipelines import ModularPipelineBlocks, SequentialPipelineBlocks

    class _Raises(ModularPipelineBlocks):
        def __call__(self, components, state):
            raise exc

    class _Inner(SequentialPipelineBlocks):
        block_classes = [_Raises]
        block_names = ["step"]

    class _Outer(SequentialPipelineBlocks):
        block_classes = [_Inner]
        block_names = ["denoise"]

    handler = _Lines()
    logger = logging.getLogger(LOGGER)
    logger.addHandler(handler)
    try:
        with pytest.raises(type(exc)):
            _Outer().init_pipeline()()
    finally:
        logger.removeHandler(handler)
    return [line for line in handler.lines if "Traceback" in line]


@pytest.fixture(autouse = True)
def _installed():
    stop_pacing.quiet_modular_stop(diffusion_flux3._Flux3Interrupted)
    stop_pacing.quiet_modular_stop()


@pytest.mark.parametrize(
    "exc",
    [
        stop_pacing.StopRequested("stopped"),
        video._VideoGenerationCancelled("stopped"),
        diffusion_flux3._Flux3Interrupted(),
    ],
    ids = lambda e: type(e).__name__,
)
def test_a_stop_leaves_no_traceback(exc):
    assert _run(exc) == []


def test_a_real_error_still_leaves_one():
    lines = _run(ValueError("a real fault"))
    assert lines and "a real fault" in lines[0]


def test_an_error_after_a_stop_still_leaves_one():
    _run(stop_pacing.StopRequested("stopped"))
    assert _run(RuntimeError("later fault"))


def test_both_modular_loaders_install_it():
    assert "quiet_modular_stop(_Flux3Interrupted)" in inspect.getsource(
        diffusion_flux3._Flux3KleinPipelineMixin.modular_pipeline
    )
    source = inspect.getsource(video)
    assert source.index("quiet_modular_stop()\n") < source.index("ModularPipeline.from_pretrained(")
