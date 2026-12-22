# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk and Muse Glimmer cache pricing against llama-server's own buffer sizes.

Reads the committed header-only GGUF fixtures (no network, no GPU). Measured numbers come from
llama-server b13171-mix-8dc11a8 on an RTX 5090 (NemoChonk-Nano-95B-A7B-Preview, -c 32768, -np 1,
f16 cache):

    llama_kv_cache:      CUDA0 KV buffer size =   256.00 MiB   ( 8 attention layers)
    llama_memory_recurrent: CUDA0 RS buffer size = 54.19 MiB   (R 6.19 MiB, S 48.00 MiB, 40 layers)
    creating indexer KV cache ... llama_kv_cache: CUDA0 KV buffer size = 64.00 MiB
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
BACKEND = TESTS.parent
for p in (str(BACKEND), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _sparse_file import extend_sparse  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

FIXTURES = TESTS / "fixtures" / "launch_plan"
MIB = 1 << 20
NC = "unsloth__NemoChonk-Nano-95B-A7B-Preview-GGUF/"
NC_MAIN = NC + "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
NC_MTP = NC + "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
MUSE = "unsloth__Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"


@pytest.fixture(scope = "module")
def models(tmp_path_factory):
    dest = tmp_path_factory.mktemp("lp_models")
    with open(FIXTURES / "manifest.json", encoding = "utf-8") as f:
        sizes = {k: v["size"] for k, v in json.load(f)["files"].items()}
    want = {NC_MAIN, NC_MTP, MUSE}
    with gzip.open(FIXTURES / "headers.tar.gz") as gz:
        with tarfile.open(fileobj = io.BytesIO(gz.read())) as tar:
            for member in tar.getmembers():
                if member.name not in want:
                    continue
                path = dest / member.name
                path.parent.mkdir(parents = True, exist_ok = True)
                with open(path, "wb") as f:
                    f.write(tar.extractfile(member).read())
                    extend_sparse(f, sizes[member.name])
    return dest


def _backend(path) -> LlamaCppBackend:
    b = LlamaCppBackend()
    b._model_identifier = Path(path).name
    b._read_gguf_metadata(str(path))
    return b


def test_nemochonk_target_kv_matches_llama_server(models):
    b = _backend(models / NC_MAIN)
    assert b._architecture == "nemochonk"
    kv = b._estimate_kv_cache_bytes(32768, None, n_parallel = 1, kv_unified = True)
    # attention 256 MiB + indexer keys 64 MiB + recurrent state 54.19 MiB
    assert kv / MIB == pytest.approx(256 + 64 + 54.1875, abs = 0.01)


def test_nemochonk_indexer_follows_k_type_and_streams(models):
    b = _backend(models / NC_MAIN)
    f16 = b._indexer_kv_bytes(32768, "f16", n_parallel = 1, kv_unified = True)
    q8 = b._indexer_kv_bytes(32768, "q8_0", n_parallel = 1, kv_unified = True)
    assert f16 == 64 * MIB
    assert q8 == pytest.approx(64 * MIB * lc._kv_bytes_per_elem("q8_0") / 2, rel = 1e-6)
    # Per-slot streams pad each slot's cells, like the attention cache.
    split = b._indexer_kv_bytes(32768, "f16", n_parallel = 2, kv_unified = False)
    assert split == 64 * MIB


def test_nemochonk_recurrent_state_is_householder_sized(models):
    b = _backend(models / NC_MAIN)
    # R = 3 * (q + 3 * (q + d_inner)) and S = d_state^2 * n_group per recurrent layer, f32, 32 layers.
    assert b._mamba_recurrent_state_bytes(1) == pytest.approx(54.1875 * MIB, abs = 1)
    assert b._mamba_recurrent_state_bytes(2) == 2 * b._mamba_recurrent_state_bytes(1)


def test_nemochonk_mtp_sidecar_prices_only_the_nextn_block(models):
    b = _backend(models / NC_MAIN)
    draft = b._mtp_draft_kv_bytes(
        32768, drafter_path = str(models / NC_MTP), n_parallel = 1, kv_unified = True
    )
    # One attention layer (blk.40, one KV head of 256, f16): 1 KiB per cell, plus its 128-wide indexer
    # key (256 B; unslothai/llama.cpp 38eddb31 keeps it, MTP SIGSEGVs without it). No recurrent state.
    assert draft == 32768 * (1024 + 256)


def test_muse_glimmer_iswa_kv(models):
    b = _backend(models / MUSE)
    assert b._architecture == "muse-glimmer"
    kv = b._estimate_kv_cache_bytes(32768, None, n_parallel = 1, kv_unified = True, n_ubatch = 512)
    # 13 global layers at 32768 cells + 39 sliding layers at 2048 + 512 cells, 2 KV heads x 128, f16.
    assert kv == (13 * 32768 + 39 * 2560) * 2 * 128 * 2 * 2
