# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Run script.py args with Unsloth's GPU loader on a machine without a card: only device_type.py's check sees one."""

import os
import runpy
import sys
from types import SimpleNamespace

import torch

_CARD = SimpleNamespace(
    name = "CPU",
    major = 8,
    minor = 0,
    total_memory = 24 << 30,
    multi_processor_count = 80,
)


def apply():
    os.environ.update(UNSLOTH_DISABLE_CPU_FALLBACK = "1", ACCELERATE_USE_CPU = "true")
    cuda = torch.cuda
    cuda.is_available = lambda: (
        os.path.basename(sys._getframe(1).f_code.co_filename) == "device_type.py"
    )
    cuda._lazy_init = lambda: None
    cuda.device_count = lambda: 0
    cuda.get_device_name = lambda *args, **kwargs: _CARD.name
    cuda.get_device_capability = lambda *args, **kwargs: (_CARD.major, _CARD.minor)
    cuda.get_device_properties = lambda *args, **kwargs: _CARD
    cuda.mem_get_info = lambda *args, **kwargs: (20 << 30, _CARD.total_memory)
    import unsloth.context_parallel

    unsloth.context_parallel.DEVICE_TYPE_TORCH = "cpu"


if __name__ == "__main__":
    apply()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name = "__main__")
