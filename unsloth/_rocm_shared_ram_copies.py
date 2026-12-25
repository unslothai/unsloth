# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Linux on Ryzen AI and other AMD chips whose GPU shares the RAM: copies must not pin ordinary memory in place.

To copy a tensor between RAM and GPU memory, AMD's HIP runtime pins the tensor's own pages when it is larger than
1 MiB (ROCm 7.x) or 64 KiB (10.0, 10.1). On a Ryzen AI Max (HIP 7.13) that was short of memory, a model moved to RAM
and back then held whole 4 KiB pages of other data, without any error: in 42 of 65 runs, and in 0 of 51 with this
setting. Only gfx1151 was tested. With ``GPU_PINNED_MIN_XFER_SIZE`` (in MiB) copies go through HIP's own buffer. HIP does
that by itself on gfx1151 from ROCm 10.2 on (ROCm/rocm-systems#10962), on the other chips in 10.2 alone (#13126).

HIP reads it once, at its first call, so this runs before torch loads. Child processes inherit it. A value set by the
user wins; ``UNSLOTH_ROCM_PIN_COPIES=1`` keeps HIP's default. Machines that also have a Radeon card are left alone,
since the setting covers every GPU of the process. Standard library only: Studio loads this file by its path."""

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
    """The chips of every GPU the kernel lists."""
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
    """Sets the variable where it is needed; returns whether it did. Never raises."""
    environ = os.environ if environ is None else environ
    try:
        if not (platform or sys.platform).startswith("linux") or ENV in environ:
            return False
        if environ.get(KEEP_ENV, "").strip().lower() in ("1", "on", "true", "yes"):
            return False
        chips = _gpu_chips(nodes)
        if not chips or not chips <= SHARED_RAM_CHIPS:
            return False
        rocm = re.search(r"rocm(\d+)\.(\d+)", torch_version())
        if rocm is None:
            return False
        if chips == {GFX1151} and tuple(map(int, rocm.groups())) >= GFX1151_FIXED_IN:
            return False
        environ[ENV] = NEVER
        logging.getLogger(__name__).info(MESSAGE)
        return True
    except Exception:  # noqa: BLE001 - a default must never stop an import
        return False
