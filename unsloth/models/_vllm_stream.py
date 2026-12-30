# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""An in-process vLLM engine called from another thread than the one that built it."""

import functools
import threading

__all__ = ["keep_vllm_on_its_stream"]


def _engine_stream(llm_engine):
    # LLMEngine -> InprocClient -> EngineCore -> UniProcExecutor -> WorkerWrapperBase -> Worker -> model runner.
    # None: vLLM runs in its own processes, or this version copies from the calling thread's stream.
    core = getattr(llm_engine, "engine_core", None)
    core = getattr(core, "engine_core", core)
    worker = getattr(getattr(core, "model_executor", None), "driver_worker", None)
    runner = getattr(getattr(worker, "worker", worker), "model_runner", None)
    return getattr(runner, "main_stream", None)


def keep_vllm_on_its_stream(llm):
    """vLLM computes on a CUDA stream of its own, current only in the thread that built the engine, and its copies to
    the CPU wait for that stream. The first step of any other thread ran elsewhere, so tokens were read before they were
    ready: a request could lose one and never finish."""
    import torch

    engine = getattr(llm, "llm_engine", llm)
    if engine is None or getattr(engine, "_unsloth_on_its_stream", False):
        return llm
    ready = threading.local()
    ready.done = True  # this thread built the engine

    def on_its_stream(original):
        @functools.wraps(original)
        def call(*args, **kwargs):
            if not getattr(ready, "done", False):
                ready.done = True
                stream = _engine_stream(engine)
                if isinstance(stream, torch.cuda.Stream):
                    # After this thread's own work, such as an optimizer step on the shared LoRA.
                    stream.wait_stream(torch.cuda.current_stream(stream.device))
                    torch.cuda.set_stream(stream)
            return original(*args, **kwargs)

        return call

    for name in ("step", "add_lora"):
        original = getattr(engine, name, None)
        if original is not None:
            setattr(engine, name, on_its_stream(original))
    engine._unsloth_on_its_stream = True
    return llm
