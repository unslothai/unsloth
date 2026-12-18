# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video's host-RAM preflight inside a capped cgroup: clean mapped page cache (the mmap'd checkpoint) is
reclaimable whether MGLRU has it on the active or the inactive list, so the capacity must not flip with the lists."""

import sys
import types
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from utils import host_memory  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402

GIB = 1024**3
CREDIT_ENV = getattr(vmh3, "H3_HOST_GUARD_CREDIT_MAPPED_ENV", "UNSLOTH_H3_HOST_GUARD_CREDIT_MAPPED")


def _container(tmp_path, monkeypatch, *, mapped_active: bool):
    """A 45 GiB container (a "48 GB" Vast box) at a render: 22 GiB anon + 10 GiB shmem held by Studio, 10 GiB of
    checkpoint page cache, 8 GiB of it mapped, 1 GiB kernel. Only the LRU list of the mapped pages differs."""
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.max").write_text(str(45 * GIB))
    (root / "memory.current").write_text(str(43 * GIB))
    active, inactive = (9 * GIB, 1 * GIB) if mapped_active else (1 * GIB, 9 * GIB)
    (root / "memory.stat").write_text(
        f"anon {22 * GIB}\nfile {20 * GIB}\nshmem {10 * GIB}\ninactive_file {inactive}\n"
        f"active_file {active}\nfile_mapped {8 * GIB}\nfile_dirty 0\nfile_writeback 0\n"
    )
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text("0::/\n")
    monkeypatch.setattr(host_memory, "CGROUP_ROOT", str(root))
    monkeypatch.setattr(host_memory, "PROC_SELF_CGROUP", str(proc))
    monkeypatch.setattr(
        vmh3,
        "_proc_status_kb",
        lambda fields: {"RssAnon": 22 * GIB // 1024, "RssShmem": 10 * GIB // 1024},
    )
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available = 12 * GIB))


def _shortfall():
    # The default Auto load (hosted int8 conditioner streamed, int8 denoiser in one host copy): the 40 GB floor.
    from core.inference.video_minimax_h3_te import H3_TE_QUANT_RESIDENT_GB
    return vmh3.h3_host_ram_shortfall(
        24.0,
        text_encoder_gb = H3_TE_QUANT_RESIDENT_GB["int8"],
        transformer_gb = vmh3.H3_TRANSFORMER_PREQUANT_GB["int8"],
        transformer_streamed = False,
        text_encoder_streamed = True,
    )


@pytest.mark.parametrize("mapped_active", [True, False])
def test_capacity_does_not_flip_with_the_lru_list_of_mapped_pages(
    tmp_path, monkeypatch, mapped_active
):
    monkeypatch.delenv(CREDIT_ENV, raising = False)
    monkeypatch.delenv(vmh3.H3_HOST_GUARD_HELD_ENV, raising = False)
    _container(tmp_path, monkeypatch, mapped_active = mapped_active)
    # 45 - (43 - 10 reclaimable file) = 12 GiB headroom, min(12 available) + 32 held = 44 GiB either way.
    assert vmh3.h3_host_capacity_bytes() == 44 * GIB
    assert _shortfall() is None


def test_kill_switch_restores_the_uncredited_reading(tmp_path, monkeypatch):
    monkeypatch.delenv(vmh3.H3_HOST_GUARD_HELD_ENV, raising = False)
    monkeypatch.setenv(CREDIT_ENV, "0")
    _container(tmp_path, monkeypatch, mapped_active = True)
    # 45 - (43 - 1 inactive - (9 - 8) active unmapped) = 4 GiB headroom + 32 held = 36 GiB (38.7 GB < 40).
    assert vmh3.h3_host_capacity_bytes() == 36 * GIB
    message = _shortfall()
    assert message is not None and "40 GB" in message


def test_a_container_that_really_is_short_is_still_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(CREDIT_ENV, raising = False)
    monkeypatch.delenv(vmh3.H3_HOST_GUARD_HELD_ENV, raising = False)
    _container(tmp_path, monkeypatch, mapped_active = False)
    (tmp_path / "cgroup" / "memory.max").write_text(str(int(29.8 * GIB)))  # the 32 GB Vast box
    assert vmh3.h3_host_capacity_bytes() <= int(29.8 * GIB)
    assert _shortfall() is not None
