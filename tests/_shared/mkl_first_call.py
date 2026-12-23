# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One small math call as soon as torch is imported, so no test makes the process's first one from several threads.

oneMKL's vector math (torch.tanh, exp, log, sqrt, erf, sin, cos on the CPU) picks its kernels on the first call,
without a lock: in about 2% of processes one of two threads then ran a low accuracy kernel, up to 3e-4 off
(pytorch/pytorch#188792). A test that compares two runs bit for bit, or within 1e-4, failed at random.
``unsloth.import_fixes.settle_mkl_vector_math`` does the same for users; many spawned gloo ranks never import unsloth.
"""

from __future__ import annotations

import sys


def settle(torch) -> None:
    try:
        if torch.backends.mkl.is_available():
            torch.sqrt(torch.ones(1, dtype = torch.float32, device = "cpu"))
    except Exception:  # noqa: BLE001 - a stand-in torch, or a build without the op
        pass


class _AfterTorch:
    """Calls ``settle`` once torch's import has finished. Stays until then: transformers first only looks torch up."""

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if name != "torch" or self not in sys.meta_path:
            return None
        spec = None
        for finder in sys.meta_path[sys.meta_path.index(self) + 1 :]:
            find = getattr(finder, "find_spec", None)
            spec = None if find is None else find(name, path, target)
            if spec is not None:
                break
        if hasattr(getattr(spec, "loader", None), "exec_module"):
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                settle(module)

            spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    torch = sys.modules.get("torch")
    if torch is not None:
        settle(torch)
    elif not any(type(f).__name__ == _AfterTorch.__name__ for f in sys.meta_path):
        sys.meta_path.insert(0, _AfterTorch())
