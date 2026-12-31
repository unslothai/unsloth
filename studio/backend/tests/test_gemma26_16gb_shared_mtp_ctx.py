# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Gemma-4-26B-A4B UD-Q2_K_XL resident on 16 GB: price the 1-row-per-slot shared MTP width Studio already launches."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import struct
import sys
import tarfile

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("gemma26_16gb_shared_mtp_ctx"),
]

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _launch_plan_harness as h  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402

SWITCH = "UNSLOTH_DRAFT_GRAPH_MEASURED"


def _skip_gguf_val(buf: memoryview, pos: int, vtype: int) -> int:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        return pos + fixed[vtype]
    if vtype == 8:
        (ln,) = struct.unpack_from("<Q", buf, pos)
        return pos + 8 + ln
    if vtype == 9:
        at, ln = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        for _ in range(ln):
            pos = _skip_gguf_val(buf, pos, at)
        return pos
    raise ValueError(vtype)


def _materialize_gemma26_q2_into_q4_slot(models_dir: Path) -> None:
    """Materialize a ~10.3 GB Q2_K Gemma-4-26B-A4B fixture from the stored 26B GGUF header."""
    manifest = json.loads((Path(h.FIXTURES) / "manifest.json").read_text(encoding = "utf-8"))
    root = "unsloth__gemma-4-26B-A4B-it-GGUF"
    q4_rel = f"{root}/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
    q4_orig_size = manifest["files"][q4_rel]["size"]
    with gzip.open(Path(h.FIXTURES) / "headers.tar.gz") as gz:
        tar_bytes = gz.read()
    with tarfile.open(fileobj = io.BytesIO(tar_bytes)) as tar:
        for member in tar.getmembers():
            rel = member.name
            if not rel.startswith(f"{root}/") and not rel.startswith(
                "unsloth__gemma-4-12b-it-GGUF/"
            ):
                continue
            dst = models_dir / rel
            dst.parent.mkdir(parents = True, exist_ok = True)
            raw = bytearray(tar.extractfile(member).read())
            if rel != q4_rel:
                with open(dst, "wb") as fh:
                    fh.write(raw)
                    extend_sparse(fh, manifest["files"][rel]["size"])
                continue
            mv = memoryview(raw)
            _magic, _ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mv, 0)
            pos = 24
            for _ in range(n_kv):
                (klen,) = struct.unpack_from("<Q", mv, pos)
                pos += 8 + klen
                (vt,) = struct.unpack_from("<I", mv, pos)
                pos = _skip_gguf_val(mv, pos + 4, vt)
            entries = []
            for _ in range(n_tensors):
                (nlen,) = struct.unpack_from("<Q", mv, pos)
                tname = bytes(mv[pos + 8 : pos + 8 + nlen]).decode()
                pos += 8 + nlen
                (nd,) = struct.unpack_from("<I", mv, pos)
                pos += 4
                ne = struct.unpack_from(f"<{nd}Q", mv, pos)
                pos += 8 * nd
                tt, old_off = struct.unpack_from("<IQ", mv, pos)
                entries.append((pos, tname, ne, tt, old_off))
                pos += 12
            data_start = (pos + 31) & ~31
            off = 0
            for idx, (epos, tname, ne, tt, old_off) in enumerate(entries):
                next_off = (
                    entries[idx + 1][4] if idx + 1 < len(entries) else q4_orig_size - data_start
                )
                old_sz = next_off - old_off
                if "exps" in tname and tt not in (0, 1, 30):
                    elems = 1
                    for d in ne:
                        elems *= d
                    if elems % 256 == 0:
                        tt = 10  # Q2_K (256 elements / 84 bytes)
                        sz = (elems // 256) * 84
                    else:
                        sz = old_sz
                else:
                    sz = old_sz
                struct.pack_into("<IQ", mv, epos, tt, off)
                off = (off + sz + 31) & ~31
            with open(dst, "wb") as fh:
                fh.write(raw)
                extend_sparse(fh, data_start + off)


def test_gemma26_16gb_shared_mtp_ctx(tmp_path):
    work = tmp_path / "plans"
    _materialize_gemma26_q2_into_q4_slot(work / "models")
    model, card, card50 = (
        "gemma4_26b_a4b_q4kxl",
        ("NVIDIA GeForce RTX 4080", "8.9"),
        ("NVIDIA GeForce RTX 5080", "12.0"),
    )

    def on_4080(**more):
        q2 = {"hide": ("__none__",), "rename": "gemma-4-26B-A4B-it-UD-Q2_K_XL"}
        return {**q2, "cuda_card": card, "total_mib": 16376, "free_mib": 15754, **more}

    longer = {
        "lin_4080": ("cuda-linux", 16, on_4080()),
        "lin_5080": ("cuda-linux", 16, on_4080(cuda_card = card50, total_mib = 16303, free_mib = 15685)),
        # Here the longer context alone would bring the picture encoder back to the card and end shorter than today.
        "lin_5080_edge": (
            "cuda-linux",
            16,
            on_4080(cuda_card = card50, total_mib = 16303, free_mib = 15050),
        ),
        "lin_4080_desk": ("cuda-linux", 16, on_4080(free_mib = 14144)),
        "win_4080_desk": ("cuda-win", 16, on_4080(free_mib = 14584)),
    }
    same = {
        "text_only": ("cuda-linux", 16, on_4080(disable_vision = True)),
        "own_ctx": ("cuda-linux", 16, on_4080(ctx = 65536)),
        "own_draft_ub": ("cuda-linux", 16, on_4080(extra_args = ["--spec-draft-n-ubatch", "32"])),
        "no_shared": (
            "cuda-linux",
            16,
            on_4080(env = {"UNSLOTH_GEMMA_SHARED_MTP_RESIDENT_CTX": "0"}),
        ),
        "spill_12gb": (
            "cuda-linux",
            12,
            {**on_4080(), "cuda_card": None, "total_mib": 12288, "free_mib": 10496},
        ),
        # Measured on NVIDIA only.
        "vulkan": ("vulkan-linux", 16, {**on_4080(), "cuda_card": None}),
    }
    for name in ("spill_12gb", "vulkan"):
        same[name][2].pop("cuda_card")
    cases = {**longer, **same}
    ids = {n: f"{group}|{model}|v{size}|g4|r64|{n}" for n, (group, size, _) in cases.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = h.plan_variants(
        work,
        [(list(ids.values()), {}, release), (list(ids.values()), {SWITCH: "0"}, release)],
        profiles = {n: prof for n, (*_, prof) in cases.items()},
    )
    for name, cid in ids.items():
        after, before = (
            [Path(x).name if "/cells/" in x else x for x in run[cid][2]] for run in (new, old)
        )
        if name in same:
            assert after == before, name
            continue
        assert h.flag(before, "--fit") == "off" and h.flag(before, "--spec-type") == "draft-mtp"
        assert h.flag(before, "--spec-draft-n-ubatch") == "1"
        i = before.index("-c") + 1
        assert 1.08 * int(before[i]) <= int(after[i]) <= 192 * 1024, (name, before[i], after[i])
        assert before[:i] + before[i + 1 :] == after[:i] + after[i + 1 :], name
