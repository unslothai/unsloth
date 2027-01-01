# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""HIP's in-place pinning can corrupt copies on shared-RAM AMD chips. Stdlib only: Studio loads this by path."""

import logging
import os
import re
import sys

ENV = "GPU_PINNED_MIN_XFER_SIZE"
KEEP_ENV = "UNSLOTH_ROCM_PIN_COPIES"
NEVER = "4194304"  # MiB
MESSAGE = (
    f"ROCm on a chip that shares the RAM: {ENV}={NEVER}, so that copies do not pin ordinary memory "
    f"({KEEP_ENV}=1 keeps ROCm's default)"
)
GFX1151 = 110501
GFX1151_FIXED_IN = (10, 2)
KFD_NODES = "/sys/class/kfd/kfd/topology/nodes"
# gfx1103, gfx1150, gfx1151, gfx1152, gfx1153 as the kernel writes them
SHARED_RAM_CHIPS = frozenset({110003, 110500, 110501, 110502, 110503})


def _gpu_chips(nodes):
    chips = set()
    for entry in os.listdir(nodes):
        with open(os.path.join(nodes, entry, "properties"), encoding = "utf-8") as f:
            version = re.search(r"\bgfx_target_version\s+(\d+)\b", f.read())
        chip = int(version.group(1)) if version else 0
        if chip:
            chips.add(chip)
    return chips


def _torch_version():
    from importlib.metadata import version
    return version("torch")


def install(
    environ = None,
    platform = None,
    nodes = KFD_NODES,
    torch_version = _torch_version,
):
    """Returns whether it set the variable. Never raises."""
    environ = os.environ if environ is None else environ
    try:
        if not (platform or sys.platform).startswith("linux") or ENV in environ:
            return False
        if environ.get(KEEP_ENV, "").strip().lower() in ("1", "on", "true", "yes"):
            return False
        chips = _gpu_chips(nodes)
        if not chips or not chips <= SHARED_RAM_CHIPS:
            return False
        torch_build = torch_version()
        if "rocm" not in torch_build:
            return False
        # AMD's own wheels say rocmsdk20251116: no number that shows the repair
        rocm = re.search(r"rocm(\d+)\.(\d+)", torch_build)
        if rocm and chips == {GFX1151} and tuple(map(int, rocm.groups())) >= GFX1151_FIXED_IN:
            return False
        environ[ENV] = NEVER
        logging.getLogger(__name__).info(MESSAGE)
        return True
    except Exception:  # noqa: BLE001 - a default must never stop an import
        return False
