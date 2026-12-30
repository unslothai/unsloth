# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import functools
import threading
import weakref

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
    """Call it in the thread that built the engine. vLLM computes on a CUDA stream that is current only in that thread,
    and its copies to the CPU wait for that stream: a step on another one read tokens before they were ready."""
    import torch

    engine = getattr(llm, "llm_engine", llm)
    if engine is None or getattr(engine, "_unsloth_on_its_stream", False):
        return llm
    # Not later: vLLM caches the current stream of the first thread that reads it.
    stream = _engine_stream(engine)
    if not isinstance(stream, torch.cuda.Stream):
        return llm
    ready = threading.local()
    ready.done = True
    # vLLM's gc.freeze() hides the engine from gc: a reference cycle would keep it on the GPU.
    engine_ref = weakref.ref(engine)

    def on_its_stream(original):
        @functools.wraps(original)
        def call(*args, **kwargs):
            if not getattr(ready, "done", False):
                # After this thread's own work, such as an optimizer step on the shared LoRA.
                stream.wait_stream(torch.cuda.current_stream(stream.device))
                torch.cuda.set_stream(stream)
                ready.done = True
            return original(engine_ref(), *args, **kwargs)

        return call

    for name in ("step", "add_lora"):
        original = getattr(type(engine), name, None)
        if original is not None:
            setattr(engine, name, on_its_stream(original))
    engine._unsloth_on_its_stream = True
    return llm
