# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One small math call as soon as torch is imported: a first one made from several threads can run a low accuracy
kernel (pytorch/pytorch#188792). unsloth.import_fixes does the same, but many spawned gloo ranks never import unsloth."""

from __future__ import annotations

import sys


def settle(torch) -> None:
    try:
        if torch.backends.mkl.is_available():
            torch.sqrt(torch.ones(1, dtype = torch.float32, device = "cpu"))
    except Exception:  # noqa: BLE001 - a stand-in torch, or a build without the op
        pass


class _AfterTorch:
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
