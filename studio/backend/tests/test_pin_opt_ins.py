# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""_pin_opt_in_env: measured opt-in pin switches of the r14.2 prebuilt, set only where they were measured."""

from __future__ import annotations

import functools
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

ALL = (
    "LLAMA_GRAMMAR_INDEX",
    "LLAMA_GRAMMAR_TILES",
    "LLAMA_GRAMMAR_INDEX",
    "LLAMA_GRAMMAR_TILES",
    "GGML_CUDA_FA_SERIAL_KV",
    "GGML_CPU_MMID_LOCAL_WIDE",
    "HSA_USERPTR_FOR_PAGED_MEM",
    "GGML_CPU_FP4_ROWS4",
    "GGML_CUDA_MMQ_FEW_MULTI",
    "LLAMA_SPEC_TREE_N",
    "LLAMA_SPEC_TREE_N",
    "LLAMA_SPEC_TREE_N",
    "LLAMA_MOE_CACHE_INGRAPH_MAPPED",
    "LLAMA_MOE_CACHE_MAP_FIT",
    "LLAMA_DEV_TOPK_NUCLEUS",
    "GGML_ALLOC_PLANS_COPIES",
    "GGML_ALLOC_PLANS_COPIES",
    "LLAMA_LOGITS_BSUM",
    "LLAMA_LM_HOST_FAST",
    "GGML_SCHED_PREFETCH_HEADROOM_MIB",
    *("GGML_CUDA_GRAPH_RESERVE_MIB",) * 2,
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    *("LLAMA_MOE_LAYER_MAJOR_POOL_MIB",) * 54,
    "GGML_CPU_Q4K_ROUTE4",
    "GGML_ALLOC_NEMO_PAIR",
    "LLAMA_NEMOCHONK_LM_MIX",
    "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK",
    "LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT",
    "LLAMA_Q35_ORDER",
    *("GGML_ALLOC_PLANS",) * 4,
    "LLAMA_KV_ROW_PACK",
    "GGML_ALLOC_PLANS",
    "LLAMA_MTP_DRAFT_HEAD_VIEW",
    "LLAMA_SERVER_LM_TAIL_MERGE",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    *("LLAMA_PROMPT_ONE_PASS_MIN",) * 6,
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_KV_LEND",
    "LLAMA_MOE_PROMPT_LEND",
    "LLAMA_MOE_LAYER_MAJOR_STRIDE",
    "LLAMA_PROMPT_ONE_PASS_MIN",
    *("LLAMA_MTP_DRAFT_HEAD_NEMOCHONK",) * 5,
    *("GGML_CUDA_HC_STREAMS",) * 2,
    "LLAMA_MOE_LAYER_MAJOR_STRIDE",
    "LLAMA_GRAPH_SMALL_CACHE_MOE",
    "LLAMA_KV_LEND_DRAFT",
    "LLAMA_PROMPT_ONE_PASS_MIN",
    "LLAMA_MOE_LAYER_MAJOR_LOOP",
    "LLAMA_PROMPT_ONE_PASS_MIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_EXPERTS_AT",
    *("LLAMA_MOE_EXPERTS_AT", "LLAMA_MOE_PROMPT_CHAIN_LAYER", "LLAMA_MOE_PROMPT_JOIN") * 2,
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN",  # Windows, 24 GB
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX",
    "LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER",
    "LLAMA_MOE_PROMPT_JOIN",
    "LLAMA_MOE_PROMPT_JOIN",
    "LLAMA_MOE_PROMPT_JOIN",
    "LLAMA_MOE_PROMPT_JOIN",
    "LLAMA_KV_LEND_KEEP",
    "LLAMA_KV_LEND_KEEP",
    "LLAMA_KV_LEND_KEEP",
    "LLAMA_KV_LEND_KEEP",
    "LLAMA_KV_LEND_KEEP",
    "LLAMA_MOE_PROMPT_CHAIN",
    "GGML_CUDA_HC_UPMIX",
    "LLAMA_MOE_PROMPT_CHAIN",
    "LLAMA_MOE_EXPERTS_AT",
    # 16 GB Gemma 4 on ROCm, beside a user's LLAMA_KV_LEND
    "LLAMA_KV_LEND_CARRY",
    "LLAMA_SERVER_LM_TAIL_MERGE",
    "LLAMA_HIP_PROMPT_DOWN_DMA",
    "GGML_CUDA_POOL_CROSS_FLUSH",
    "GGML_HIP_MMVQ_WIDE",
    "GGML_HIP_MMVQ_WIDE",
    "GGML_HIP_MMVQ_MULTI",
    "GGML_HIP_MMVQ_MULTI",
    "GGML_HIP_MMVQ_DENSE_UNROLL",
    "GGML_HIP_MMVQ_DENSE_UNROLL",  # gfx1200 row
    "GGML_HIP_STEP_FUSE",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "LLAMA_MTP_P_CUM",
    "GGML_HIP_STEP_FUSE",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_CUDA_INPUT_BATCH",
    "GGML_HIP_MMVQ_MULTI",
    "GGML_HIP_MMVQ_DENSE_UNROLL",
    "GGML_HIP_STEP_FUSE",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_HIP_MMVQ_WIDE",
    "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK",
    "GGML_CUDA_HC_STREAMS",
    "GGML_CUDA_MOE_REDUCE_COL_GRID",
    "GGML_HIP_PROMPT_GFX11",
    # gfx1200 with the expert cache
    "GGML_HIP_HC_PROMPT_FUSE",
    "GGML_HIP_GDN_CHUNK16",
    "GGML_HIP_LI_WMMA",
    "GGML_HIP_MM_F32_WMMA",
    "GGML_HIP_HC_UPMIX",
    # Qwen4 prompt kernels on gfx1201
    "GGML_HIP_MOE_FFN_WMMA",
    "GGML_HIP_GDN_CHUNK16",
    "GGML_HIP_LI_WMMA",
    "GGML_HIP_MM_F32_WMMA",
    "GGML_HIP_HC_UPMIX",
    "LLAMA_QSA_BIT_MASK",
    "GGML_HIP_FA_256_GROUP",
    "GGML_HIP_FA_256_Q8",
    "GGML_HIP_MOE_FFN_WMMA",
    "GGML_HIP_GDN_CHUNK16",
    "GGML_HIP_LI_WMMA",
    "GGML_HIP_MM_F32_WMMA",
    "GGML_HIP_HC_UPMIX",
    "GGML_HIP_FA_256_GROUP",
    "GGML_HIP_PROMPT_GFX11",
    "GGML_HIP_MOE_FFN_WMMA",
    "GGML_HIP_GDN_CHUNK16",
    "GGML_HIP_MM_F32_WMMA",
    "GGML_HIP_FA_256_GROUP",
    "GGML_HIP_PROMPT_GFX11",
    "GGML_HIP_MOE_FFN_WMMA",
    "GGML_HIP_MM_F32_WMMA",
    "LLAMA_DFLASH_PROMPT_TAIL",  # Muse Glimmer
    "LLAMA_SERVER_CKPT_MIN_SPAN",
    "LLAMA_SERVER_CKPT_MIN_SPAN",
    "LLAMA_SERVER_CKPT_MIN_SPAN",
    "LLAMA_MOE_LAYER_MAJOR_GROW_MIB",
    "GGML_HIP_FA_512_GROUP",  # Gemma 4
    "LLAMA_SWA_KV_MAX",
    "LLAMA_SWA_KV_MAX",
    "LLAMA_INKLING_DENSE_NMAX",
    "LLAMA_INKLING_DENSE_NMAX",
    "GGML_HIP_FA_STEP_SKIP",
    "GGML_HIP_FA_STEP_SKIP",
    "LLAMA_MOE_BORROW_VISITS",
    "GGML_HIP_FA_WMMA_512",
    "GGML_HIP_MMQ_F16_WMMA",
    "GGML_VK_SITU",
    "GGML_VK_FA_DIRECT_512",
    *("GGML_VK_MOE_SUM",) * 2,
    # Inkling 2: gfx1201 and gfx1151 on Linux, gfx1151 on Windows
    "GGML_HIP_FA_128_BANDED",
    "GGML_HIP_MOE_FFN_SITU",
    "GGML_HIP_PROMPT_GFX11",
    "GGML_HIP_MM_F32_WMMA",
    "LLAMA_INKLING_BANDED_CAUSAL_SEQS",
    "GGML_HIP_FA_128_BANDED",
    "GGML_HIP_MOE_FFN_SITU",
    "GGML_HIP_PROMPT_GFX11",
    "GGML_HIP_MM_F32_WMMA",
    "LLAMA_INKLING_BANDED_CAUSAL_SEQS",
    "LLAMA_MOE_CACHE_EARLY_RESIDENT",
    "GGML_CPU_FA_QUERY_TILES",
    "GGML_CPU_FA_PACK_K8",
    "GGML_CPU_FA_DECODE_ROWS",
    "GGML_CPU_FA_V4",
    "GGML_CPU_REPACK_Q51",
    "GGML_CPU_REPACK_MMID_GEMM",
    "LLAMA_MOE_CACHE_SEED",
    "GGML_CPU_Q8_THREE",
    "LLAMA_MOE_PROMPT_STAGE_LOOP",
    "GGML_CUDA_BLAS_PREINIT",
    "LLAMA_KV_RANGE",
    "GGML_CUDA_SKIP_IDLE_CELLS",
    "LLAMA_KV_RANGE",  # 24 GB
    "LLAMA_KV_RANGE",  # RTX Spark
    "LLAMA_SERVER_IDLE_SAVE",
    "LLAMA_SERVER_RAM_GUARD_MAC",
    "LLAMA_SERVER_PROMPT_SHARE",
    *("LLAMA_SERVER_WRITE_SHARE",) * 3,
    "LLAMA_SERVER_PROMPT_SHARE",
    "LLAMA_SERVER_PROMPT_SHARE",
    "GGML_CUDA_HC_STEP_FUSE",
    "GGML_CUDA_Q8_1_ONCE",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    *(
        "GGML_CUDA_HC_STEP_FUSE",
        "GGML_CUDA_Q8_1_ONCE",
        "LLAMA_RS_PENDING_FIRST",
        "GGML_CUDA_GET_ROWS_JOIN",
    )
    * 5,
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_MOE_MISS_STREAM",
    "GGML_CUDA_HC_PRE_FINE",
    *(
        "GGML_CUDA_QSA_INDEX_STEP",
        "GGML_CUDA_QSA_STEP_SELECT",
        "GGML_CUDA_MIXER_STREAM_PAD",
    )
    * 3,
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "GGML_CUDA_MIXER_STREAM_PAD",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_CUDA_HC_STEP_FUSE",  # RTX 30, 48 GB
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "GGML_CUDA_MIXER_STREAM_PAD",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "LLAMA_MOE_CACHE_IDS_IN_PLACE",
    "GGML_CUDA_CACHE_ASSIGN_QUICK",
    "LLAMA_MTP_DRAFT_HEAD_TYPE",
    "LLAMA_MTP_DRAFT_HEAD_TYPE",
    "LLAMA_MOE_CPU_MISS",
    "LLAMA_MOE_CPU_MISS",
    "LLAMA_MOE_CPU_POOL",
    "LLAMA_MOE_CPU_MISS",
    "LLAMA_SHARE_ENCODER_BUFFERS",
    "LLAMA_MMPROJ_VISIT",
    "LLAMA_MMPROJ_VISIT_FREE_MIB",
    "GGML_SCHED_PREFETCH_HEADROOM_MIB",
    "LLAMA_ROWS_AHEAD",
    "LLAMA_ROWS_AHEAD",
    "LLAMA_QSA_PROMPT_RANGE",
    "LLAMA_QSA_ALLFIT_MAX_TOKENS",
    "LLAMA_QSA_ALLFIT_MAX_TOKENS",
    "LLAMA_QSA_ALLFIT_MAX_TOKENS",
    *("LLAMA_DFLASH2_P_CUM",) * 4,
    "LLAMA_MOE_PROMPT_IDS_ONCE",
    "LLAMA_SPEC_DEPTH_LOAD",
    "GGML_METAL_FA_SPARSE_TENSOR",
    "GGML_METAL_CONV_ROWS",
    "GGML_METAL_GDN_BLOCKS",
    "GGML_METAL_MM_ID_SUB",
    "GGML_METAL_MM_ID_MAP_CHUNKS",
    # NemoChonk on an Apple M5
    "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK",
    "GGML_METAL_FA_SPARSE_TENSOR_RUNS",
    "LLAMA_QSA_BIT_MASK",
    "GGML_METAL_MMA_ROWS_MORE",
    "GGML_METAL_FUSION_WIDE",
    "GGML_METAL_TOP_K_BLOCKS",
    "LLAMA_MTP_CHAIN",
    "GGML_METAL_MM_ID_NAX",
    "GGML_METAL_MM_ID_NAX",
    "GGML_METAL_HC_BRANCH",
    "GGML_METAL_QSA_SCORES",
    "GGML_METAL_SITU",
    "GGML_METAL_MM_F16_ACT",
)
SWITCHES = tuple(row.switch for row in lc._PIN_OPT_INS)
LIBS = {
    "libllama.so.1.1.1": ("LLAMA_GRAMMAR_INDEX",),
    "libllama-common.so.1.1.1": ("LLAMA_GRAMMAR_TILES",),
    "libggml-cuda.so": ("GGML_CUDA_FA_SERIAL_KV", "GGML_CUDA_MMQ_FEW_MULTI"),
    "libggml-cpu-x64.so": ("GGML_CPU_MMID_LOCAL_WIDE", "GGML_CPU_FP4_ROWS4"),
}
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
DSPARK = ["--spec-type", "draft-dspark"]
DFLASH = ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7"]
CACHE = ["--moe-cache-mib", "auto"]
CPU_EXPERTS = ["-ot", "blk\\..*_exps\\.=CPU"]
GRAMMAR = ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in SWITCHES + ALL:
        monkeypatch.delenv(name, raising = False)
    # Host gate of the CPU row: an AMD Linux x86 box unless a test says otherwise.
    monkeypatch.setattr(lc, "_linux_x86_cpu_vendor", lambda *a, **k: "AuthenticAMD")
    _clear()
    yield
    _clear()


def _build(tmp_path: Path, libs = None) -> str:
    for name, keys in (LIBS if libs is None else libs).items():
        data = b"\x7fELF" + b"\0" * 32 + b"".join(k.encode() + b"\0" for k in keys) + b"\0" * 32
        (tmp_path / name).write_bytes(data)
    if (tmp_path / "libllama.so.1.1.1").exists():
        (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(server)


def _run(
    binary,
    args,
    env = None,
    arch = "gemma4",
    backend = "cuda",
    n_gpus = 1,
    **kw,
):
    env = {} if env is None else env
    cmd = [binary, "-m", "m.gguf", *args]
    done = lc._pin_opt_in_env(cmd, env, architecture = arch, backend = backend, n_gpus = n_gpus, **kw)
    return done, env


def test_gemma_plain_gets_the_grammar_pair_only(tmp_path):
    done, env = _run(_build(tmp_path), [])
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]
    assert env == {"LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1"}


def test_gemma_mtp_cache_launch(tmp_path):
    done, env = _run(_build(tmp_path), [*MTP, *CACHE])
    assert set(done) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES", "GGML_CUDA_FA_SERIAL_KV"}
    assert all(v == "1" for v in env.values())
    # The env form of the cache size counts as well.
    done, env = _run(str(tmp_path / "llama-server"), [], env = {"LLAMA_ARG_MOE_CACHE_MIB": "9000"})
    assert "GGML_CUDA_FA_SERIAL_KV" in done


def test_qwen4_gets_the_grammar_rows_only(tmp_path):
    done, env = _run(_build(tmp_path), [*MTP, *CACHE], arch = "qwen4exp")
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]
    assert env == {"LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1"}


def test_small_qwen35_on_the_gpu_gets_the_grammar_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    args = ["--fit", "off", "-ngl", "-1", "--spec-default"]
    shape = {"qwen35.embedding_length": 4096, "qwen35.block_count": 32}
    monkeypatch.setattr(lc, "_argv_gguf_ints_match", lambda _c, _e, want: want == shape)

    def enabled(extra = (), **kw):
        return _run(binary, [*args, *extra], arch = "qwen35", **kw)[0]

    for n_embd, want in ((4096, GRAMMAR), (2560, GRAMMAR), (5120, [])):
        monkeypatch.setitem(shape, "qwen35.embedding_length", n_embd)
        assert enabled() == want, n_embd
    monkeypatch.setitem(shape, "qwen35.embedding_length", 4096)
    assert enabled(weights_on_cpu = True) == enabled(["-ngl", "12"]) == enabled(MTP) == []
    assert enabled(env = {GRAMMAR[0]: "0"}) == []
    assert enabled(env = {GRAMMAR[1]: "0"}) == GRAMMAR[:1]
    monkeypatch.setenv("UNSLOTH_GRAMMAR_INDEX", "off")
    assert enabled() == []


def test_inkling_gets_nothing_on_gpu_launches(tmp_path):
    # DSPARK_PAIR (#701) did not engage under Studio's Auto argv, so it is not wired.
    for arch in ("inkling2", "inkling2_loop"):
        done, env = _run(
            _build(tmp_path) if arch == "inkling2" else str(tmp_path / "llama-server"),
            DSPARK,
            arch = arch,
        )
        assert done == [] and env == {}


def test_cpu_experts_wide(tmp_path):
    done, env = _run(_build(tmp_path), CPU_EXPERTS, arch = "qwen4exp")
    assert done == [*GRAMMAR, "GGML_CPU_MMID_LOCAL_WIDE"]
    # A MoE cache launch is not the measured -ot exps=CPU plan.
    done, env = _run(str(tmp_path / "llama-server"), [*CPU_EXPERTS, *CACHE], arch = "qwen4exp")
    assert done == GRAMMAR
    # Tiled MM forced by the user: the switch would be ignored anyway, leave it.
    done, env = _run(
        str(tmp_path / "llama-server"),
        CPU_EXPERTS,
        env = {"GGML_CPU_TILED_MM_FORCE": "1"},
        arch = "qwen4exp",
    )
    assert done == GRAMMAR


def test_cpu_experts_wide_needs_amd(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_linux_x86_cpu_vendor", lambda *a, **k: "GenuineIntel")
    done, _ = _run(_build(tmp_path), CPU_EXPERTS, arch = "qwen4exp")
    assert done == GRAMMAR
    # =on lifts backend / GPU-count gates only, never the host gate.
    monkeypatch.setenv("UNSLOTH_CPU_MMID_LOCAL_WIDE", "on")
    done, _ = _run(str(tmp_path / "llama-server"), CPU_EXPERTS, arch = "qwen4exp")
    assert done == GRAMMAR


def test_build_without_the_pins_is_left_alone(tmp_path):
    libs = {name: tuple(k + "X" for k in keys) for name, keys in LIBS.items()}
    done, env = _run(_build(tmp_path, libs), [*MTP, *CACHE])
    assert done == [] and env == {}


def test_other_models_are_left_alone(tmp_path):
    binary = _build(tmp_path)
    for arch in ("qwen35", "nemochonk", None, ""):
        done, env = _run(binary, [*MTP, *CACHE, *DSPARK], arch = arch)
        assert done == [] and env == {}


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "unified", "unknown"])
def test_backend_gate(tmp_path, backend):
    done, _ = _run(_build(tmp_path), [*MTP, *CACHE], backend = backend)
    # The grammar rows are host-side and stay; the CUDA-measured rows do not.
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]


def test_multi_gpu_gate(tmp_path):
    done, _ = _run(_build(tmp_path), [*MTP, *CACHE], n_gpus = 2)
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]
    # Unknown GPU count is not a refusal.
    done, _ = _run(str(tmp_path / "llama-server"), [*MTP, *CACHE], n_gpus = None)
    assert "GGML_CUDA_FA_SERIAL_KV" in done


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_user_value_wins(tmp_path, value):
    binary = _build(tmp_path)
    user = {"GGML_CUDA_FA_SERIAL_KV": value, "LLAMA_GRAMMAR_INDEX": value}
    done, env = _run(binary, [*CACHE], env = dict(user))
    assert "GGML_CUDA_FA_SERIAL_KV" not in done and "LLAMA_GRAMMAR_INDEX" not in done
    assert env["GGML_CUDA_FA_SERIAL_KV"] == value and env["LLAMA_GRAMMAR_INDEX"] == value
    # TILES was measured stacked on INDEX: it follows the user's INDEX choice.
    assert ("LLAMA_GRAMMAR_TILES" in done) == (value == "1")


def test_kill_switch_and_force(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv("UNSLOTH_GEMMA_FA_SERIAL_KV", "0")
    monkeypatch.setenv("UNSLOTH_GRAMMAR_INDEX", "off")
    done, env = _run(binary, CACHE)
    assert done == []  # TILES needs INDEX
    assert env == {}
    # =on lifts the backend and GPU-count gates, never the build check or the model.
    monkeypatch.setenv("UNSLOTH_GEMMA_FA_SERIAL_KV", "on")
    done, _ = _run(binary, CACHE, backend = "rocm", n_gpus = 2)
    assert done == ["GGML_CUDA_FA_SERIAL_KV"]
    done, _ = _run(binary, CACHE, arch = "qwen4exp", backend = "cuda")
    assert done == []


def test_rows_are_the_audited_switches():
    assert tuple(row.env for row in lc._PIN_OPT_INS) == ALL
    # Rows of one env (card classes of one switch) share its kill switch; no switch serves two envs.
    pairs = {(row.env, row.switch) for row in lc._PIN_OPT_INS}
    assert len({sw for _env, sw in pairs}) == len(pairs) == len(set(ALL))
    assert all(s.startswith("UNSLOTH_") for s in SWITCHES)


def test_spawn_env_is_a_copy(tmp_path):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "gemma4"
    backend._mtp_draft_gpu_backend = lambda binary: "cuda"
    base = {"PATH": "/usr/bin"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *CACHE]
    out = backend._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin"}
    assert out == {
        "PATH": "/usr/bin",
        "LLAMA_GRAMMAR_INDEX": "1",
        "LLAMA_GRAMMAR_TILES": "1",
        "GGML_CUDA_FA_SERIAL_KV": "1",
    }
    # A CPU-only spawn keeps only the host-side rows; another model gets None (the caller keeps its env).
    out = backend._pin_opt_in_spawn_env(cmd, base, (0,), cpu_only = True)
    assert set(out) - set(base) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}
    # The text-only retry passes no cpu_only: a CPU device selection or an empty GPU set reads as CPU.
    for argv, gpus in ((cmd + ["--device", "none"], (0,)), (cmd, ())):
        out = backend._pin_opt_in_spawn_env(argv, base, gpus)
        assert set(out) - set(base) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}
    backend._architecture = "qwen35"
    assert backend._pin_opt_in_spawn_env(cmd, base, (0,)) is None


NVFP4, MXFP4, Q4_K, Q5_K, Q6_K, IQ3_XXS, Q8_0, F32 = 40, 39, 12, 13, 14, 23, 8, 0
FP4 = "GGML_CPU_FP4_ROWS4"
EXPERTS_NVFP4 = (
    ("token_embd.weight", Q8_0),
    ("blk.0.attn_q.weight", Q8_0),
    ("blk.0.ffn_gate_exps.weight", NVFP4),
    ("blk.0.ffn_down_exps.weight", NVFP4),
    ("blk.0.ffn_gate_inp.weight", F32),
)


@pytest.fixture
def x86(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")


def _gguf(
    path: Path,
    tensors,
    arch = "inkling2",
) -> str:
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2)
    out += s("general.architecture") + struct.pack("<I", 8) + s(arch)
    out += s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("bb")
    for name, ggml_type in tensors:
        out += s(name) + struct.pack("<I2QIQ", 2, 64, 64, ggml_type, 0)
    path.write_bytes(out)
    return str(path)


def _sized_gguf(
    path: Path,
    arch: str,
    width: int,
    mtp_layers: int = 1,
) -> str:
    name = arch.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, 3)
    out += struct.pack("<Q", 20) + b"general.architecture" + struct.pack("<IQ", 8, len(name)) + name
    for key, value in (("embedding_length", width), ("nextn_predict_layers", mtp_layers)):
        raw = f"{arch}.{key}".encode()
        out += struct.pack("<Q", len(raw)) + raw + struct.pack("<II", 4, value)
    path.write_bytes(out)
    return str(path)


def _fp4(
    binary,
    model,
    args = (),
    env = None,
    on_cpu = False,
    arch = "nvfp4_arch",
):
    env = {} if env is None else env
    cmd = [binary, "-m", model, *args]
    done = lc._pin_opt_in_env(
        cmd, env, architecture = arch, backend = "cuda", n_gpus = 1, weights_on_cpu = on_cpu
    )
    return done, env


def test_fp4_cpu_only_nvfp4_gets_2(tmp_path, x86):
    binary, model = _build(tmp_path), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    done, env = _fp4(binary, model, on_cpu = True)
    assert done == [FP4] and env == {FP4: "2"}
    done, env = _fp4(binary, model, on_cpu = lambda: True)
    assert env == {FP4: "2"}
    for args in (["--device", "none"], ["-ngl", "0"]):
        assert _fp4(binary, model, args)[1] == {FP4: "2"}
    assert _fp4(binary, model, on_cpu = True, arch = "some_new_arch")[1] == {FP4: "2"}


def test_fp4_gpu_resident_is_left_alone(tmp_path, x86):
    binary, model = _build(tmp_path), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    assert _fp4(binary, model) == ([], {})
    assert _fp4(binary, model, ["-ngl", "99"], on_cpu = lambda: False) == ([], {})


@pytest.mark.parametrize(
    "args, env",
    [
        (["-ot", "blk\\..*_exps\\.=CPU"], {}),
        (["--cpu-moe"], {}),
        (["--n-cpu-moe", "12"], {}),
        ([], {"LLAMA_ARG_N_CPU_MOE": "4"}),
        ([], {"LLAMA_ARG_OVERRIDE_TENSOR": "exps=CPU"}),
    ],
)
def test_fp4_spilled_nvfp4_experts_get_2(tmp_path, x86, args, env):
    binary, model = _build(tmp_path), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    done, out = _fp4(binary, model, args, dict(env))
    assert done == [FP4] and out == {**env, FP4: "2"}


def test_fp4_spill_needs_nvfp4_in_the_experts(tmp_path, x86):
    binary = _build(tmp_path)
    dense_only = _gguf(
        tmp_path / "d.gguf",
        (("blk.0.attn_q.weight", NVFP4), ("blk.0.ffn_gate_exps.weight", Q4_K)),
    )
    assert _fp4(binary, dense_only, ["--cpu-moe"]) == ([], {})
    assert _fp4(binary, dense_only, on_cpu = True)[1] == {FP4: "2"}


def test_fp4_mxfp4_only_is_left_alone_on_x86(tmp_path, x86):
    binary = _build(tmp_path)
    model = _gguf(
        tmp_path / "gpt.gguf",
        (("blk.0.ffn_gate_exps.weight", MXFP4), ("blk.0.attn_q.weight", Q8_0)),
        arch = "gpt-oss",
    )
    assert _fp4(binary, model, on_cpu = True, arch = "gpt-oss") == ([], {})
    assert _fp4(binary, model, ["--cpu-moe"], arch = "gpt-oss") == ([], {})


@pytest.mark.parametrize(
    "platform_name, machine",
    [("linux", "aarch64"), ("darwin", "arm64"), ("darwin", "x86_64"), ("win32", "ARM64")],
)
def test_fp4_needs_an_x86_linux_or_windows_host(tmp_path, monkeypatch, platform_name, machine):
    monkeypatch.setattr(lc.sys, "platform", platform_name)
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising = False)
    assert not lc._x86_64_linux_or_windows()
    binary, model = _build(tmp_path), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    assert _fp4(binary, model, on_cpu = True) == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    assert _fp4(binary, model, on_cpu = True)[1] == {FP4: "2"}


def test_fp4_windows_x64_host_and_dll_name(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr("platform.machine", lambda: "AMD64")
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising = False)
    assert lc._x86_64_linux_or_windows()
    monkeypatch.setattr("platform.machine", lambda: "x86")
    monkeypatch.setenv("PROCESSOR_ARCHITEW6432", "AMD64")
    assert lc._x86_64_linux_or_windows()
    monkeypatch.setattr(lc.sys, "platform", "linux")
    (tmp_path / "ggml-cpu-haswell.dll").write_bytes(b"MZ\0" + FP4.encode() + b"\0")
    assert lc._lib_reads_env(tmp_path, lc._GGML_CPU_FP4_LIB_GLOBS, FP4)


@pytest.mark.parametrize("value", ["0", "", "1", "2"])
def test_fp4_user_value_wins(tmp_path, x86, value):
    binary, model = _build(tmp_path), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    done, env = _fp4(binary, model, env = {FP4: value}, on_cpu = True)
    assert done == [] and env == {FP4: value}


def test_fp4_build_without_the_marker_is_left_alone(tmp_path, x86, monkeypatch):
    libs = {"libggml-cpu-x64.so": ("GGML_CPU_MMID_LOCAL_WIDE",)}
    binary, model = _build(tmp_path, libs), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    asked = []
    monkeypatch.setattr(lc, "_gguf_weight_types", lambda path: asked.append(path))
    assert _fp4(binary, model, on_cpu = lambda: asked.append("probe") or True) == ([], {})
    assert asked == []


def test_fp4_kill_switch(tmp_path, x86, monkeypatch):
    binary, model = _build(tmp_path), _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)
    monkeypatch.setenv("UNSLOTH_CPU_FP4_ROWS4", "off")
    assert _fp4(binary, model, on_cpu = True) == ([], {})
    monkeypatch.setenv("UNSLOTH_CPU_FP4_ROWS4", "on")
    assert _fp4(binary, model) == ([], {})
    assert _fp4(binary, model, on_cpu = True)[1] == {FP4: "2"}


def test_fp4_reads_every_shard_and_fails_closed(tmp_path, x86):
    binary = _build(tmp_path)
    first = _gguf(tmp_path / "M-00001-of-00002.gguf", (("blk.0.attn_q.weight", Q8_0),))
    assert _fp4(binary, first, ["--cpu-moe"]) == ([], {})
    _gguf(tmp_path / "M-00002-of-00002.gguf", (("blk.1.ffn_up_exps.weight", NVFP4),), arch = "")
    assert _fp4(binary, first, ["--cpu-moe"])[1] == {FP4: "2"}
    (tmp_path / "bad.gguf").write_bytes(b"GGUF\3\0\0\0")
    assert _fp4(binary, str(tmp_path / "bad.gguf"), on_cpu = True) == ([], {})
    assert _fp4(binary, str(tmp_path / "missing.gguf"), on_cpu = True) == ([], {})


def test_fp4_header_read_is_cached_per_file_identity(tmp_path, x86, monkeypatch):
    model = tmp_path / "m.gguf"
    _gguf(model, EXPERTS_NVFP4)
    lc._gguf_file_weight_types.cache_clear()
    assert lc._gguf_weight_types(str(model))[0] == frozenset({NVFP4, F32}) - {F32}
    lc._gguf_weight_types(str(model))
    assert lc._gguf_file_weight_types.cache_info().hits == 1
    _gguf(model, (("blk.0.ffn_up_exps.weight", MXFP4), ("blk.0.ffn_gate_exps.weight", Q4_K)))
    import os

    os.utime(model, ns = (1, 1))
    assert lc._gguf_weight_types(str(model)) == (frozenset({MXFP4, Q4_K}), frozenset())


def test_fp4_spawn_env(tmp_path, x86):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "inkling2_loop"
    backend._mtp_draft_gpu_backend = lambda binary: "cuda"
    backend._detected_gpu_count = 1
    base = {"PATH": "/usr/bin"}
    cmd = [_build(tmp_path), "-m", _gguf(tmp_path / "m.gguf", EXPERTS_NVFP4)]
    assert backend._pin_opt_in_spawn_env(cmd, base, (0,)) is None
    for kwargs in ({"cpu_only": True}, {"no_gpu": True}):
        out = backend._pin_opt_in_spawn_env(cmd, base, (0,), **kwargs)
        assert out == {**base, FP4: "2"} and base == {"PATH": "/usr/bin"}
    assert backend._pin_opt_in_spawn_env(cmd, base, ()) == {**base, FP4: "2"}
    backend._detected_gpu_count = 0
    assert backend._pin_opt_in_spawn_env(cmd, base, None) == {**base, FP4: "2"}
    backend._detected_gpu_count = 1
    assert backend._pin_opt_in_spawn_env(cmd, base, None, no_gpu = False) is None
    # Spilled experts also take the AMD-only MMID row.
    out = backend._pin_opt_in_spawn_env(cmd + ["--cpu-moe"], base, (0,))
    assert out == {**base, FP4: "2", "GGML_CPU_MMID_LOCAL_WIDE": "1"}


def test_muse_tree_needs_both_libraries_and_the_measured_draft(tmp_path, x86, monkeypatch):
    tree, compact = "LLAMA_SPEC_TREE_N", "LLAMA_Q4U"
    model = ("libllama.so.1.1.1", (tree, compact))
    common = ("libllama-common.so.1.1.1", (tree, "draft trees of up to"))
    cuda = ("libggml-cuda.so", ("GGML_CUDA_U4_FORCE",))
    args = [
        "-m",
        "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        "--model-draft",
        "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "--spec-type",
        "ngram-mod,draft-dflash",
        "--spec-draft-n-max",
        "7",
        "--spec-draft-sampling",
        "probabilistic",
        "--spec-draft-n-ubatch",
        "68",
        "--parallel",
        "4",
        "--kv-unified",
        "--flash-attn",
        "on",
        "-ngl",
        "-1",
        "--fit",
        "off",
    ]
    card = dict(arch = "muse-glimmer", cuda_sm = 86, gpu_free_mib = [23851])
    binary = _build(tmp_path, dict([model, common, cuda]))
    off = ([], {})
    assert _run(binary, args, **card) == ([tree], {tree: "32", compact: "1"})
    rtx40 = {**card, "cuda_sm": 89}
    assert _run(binary, args, **rtx40) == off  # this build's trees read rows that were not drafted
    (tmp_path / "repaired").mkdir()
    repaired = (common[0], (*common[1], "LLAMA_MTP_P_CUM"))
    repaired = _build(tmp_path / "repaired", dict([model, repaired, cuda]))
    for sm in (86, 89):
        on = _run(repaired, args, **{**card, "cuda_sm": sm})
        assert on == ([tree], {tree: "32", compact: "1"}), sm
    for sm in (75, 120):
        assert _run(repaired, args, **{**card, "cuda_sm": sm}) == off
    for value in ("auto", "-1"):
        assert _run(binary, [*args, "--spec-draft-ngl", value], **card)[0] == [tree]
    assert _run(binary, [*args, "--spec-draft-ngl", "0"], **card) == off
    solo = [arg.removeprefix("ngram-mod,") for arg in args]  # the launch with pictures on 24 GB
    assert "draft-dflash" in solo
    assert _run(binary, solo, **card) == ([tree], {tree: "32", compact: "1"})
    assert _run(binary, solo, **{**card, "cuda_sm": 120}) == off
    for slots in (1, 2, 3):
        few = args.copy()
        few[few.index("--parallel") + 1] = str(slots)
        few[few.index("--spec-draft-n-ubatch") + 1] = "64"
        if slots == 1:
            few.remove("--kv-unified")
        want = ([tree], {tree: "32", compact: "1"}) if slots < 3 else off
        assert _run(binary, few, **card) == want
        assert _run(binary, [*few, "--spec-draft-n-ubatch", "68"], **card) == off
        toggle = "--kv-unified" if slots == 1 else "--no-kv-unified"
        assert _run(binary, [*few, toggle], **card) == off
        assert _run(binary, few, **{**card, "cuda_sm": 120}) == off
    for change in (
        dict(cuda_sm = 75),
        dict(cuda_sm = 120),
        dict(gpu_free_mib = [22000]),
        dict(n_gpus = 2),
        dict(backend = "rocm"),
        dict(weights_on_cpu = True),
    ):
        assert _run(binary, args, **{**card, **change}) == off
    for extra in (
        ["--draft-max", "15"],
        ["--model-draft", "other.gguf"],
        ["-m", "other.gguf"],
        ["--cache-type-k", "q8_0"],
        ["--fit", "on"],
        ["--parallel", "1"],
        ["--spec-draft-n-ubatch", "16"],
        ["--spec-draft-sampling", "greedy"],
    ):
        assert _run(binary, args + extra, **card) == off
    for key in (tree, compact, "LLAMA_SPEC_TREE_DEPTH", "GGML_CUDA_U4_BITS"):
        assert _run(binary, args, env = {key: "0"}, **card) == ([], {key: "0"})
    incomplete = (
        [model, common],
        [model, cuda],
        [common, cuda],
        [(model[0], (tree,)), common, cuda],
        [(model[0], (compact,)), common, cuda],
        [model, (common[0], (tree,)), cuda],
    )
    for i, libs in enumerate(incomplete):
        folder = tmp_path / str(i)
        folder.mkdir()
        assert _run(_build(folder, dict(libs)), args, **card) == off
    rtx50 = {
        **card,
        "cuda_sm": 120,
        "cuda_name": "NVIDIA GeForce RTX 5090",
        "gpu_free_mib": [31261],
    }
    alone = args.copy()
    alone[alone.index("--parallel") + 1] = "1"
    alone[alone.index("--spec-draft-n-ubatch") + 1] = "64"
    alone.remove("--kv-unified")
    want = ([tree], {tree: "32", compact: "1"})
    assert _run(repaired, alone, **rtx50) == want
    assert _run(binary, alone, **rtx50) == off
    assert _run(repaired, args, **rtx50) == want
    pictures = ["--mmproj", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"]
    assert _run(repaired, args + pictures, **rtx50) == want
    assert _run(repaired, alone + pictures, **rtx50) == off
    for name in ("LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL"):
        done, env = _run(repaired, alone, env = {name: pictures[1]}, **rtx50)
        assert tree not in done and tree not in env
    two = args.copy()
    two[two.index("--parallel") + 1] = "2"
    two[two.index("--spec-draft-n-ubatch") + 1] = "64"
    assert _run(repaired, two, **rtx50) == off
    for change in (
        dict(gpu_free_mib = [23851]),
        dict(gpu_free_mib = None),
        dict(cuda_sm = 121),
        dict(cuda_name = "NVIDIA RTX PRO 4500 Blackwell"),
        dict(n_gpus = 2),
        dict(weights_on_cpu = True),
    ):
        assert _run(repaired, alone, **{**rtx50, **change}) == off
    for extra in (["--spec-draft-n-max", "10"], ["--fit", "on"], ["--cache-type-k", "q8_0"]):
        assert _run(repaired, alone + extra, **rtx50) == off
    typed = [arg.removeprefix("ngram-mod,") for arg in alone]
    assert "draft-dflash" in typed and _run(repaired, typed, **rtx50) == off
    with monkeypatch.context() as windows:
        windows.setattr(lc.sys, "platform", "win32")
        assert _run(repaired, alone, **rtx50) == off
    with monkeypatch.context() as wsl:
        wsl.setattr(lc, "_is_wsl", lambda: True)
        assert _run(repaired, args, **rtx50) == off
    monkeypatch.setenv("UNSLOTH_MUSE_DFLASH_TREE", "off")
    assert _run(binary, args, **card) == off
    assert _run(repaired, alone, **rtx50) == off


def test_muse_dflash2_gets_mmq_few_multi(tmp_path):
    binary = _build(tmp_path)
    done, env = _run(binary, DFLASH, arch = "muse-glimmer")
    assert done == ["GGML_CUDA_MMQ_FEW_MULTI"] and env == {"GGML_CUDA_MMQ_FEW_MULTI": "1"}
    done, _ = _run(binary, [], env = {"LLAMA_ARG_SPEC_TYPE": "draft-dflash"}, arch = "muse-glimmer")
    assert done == ["GGML_CUDA_MMQ_FEW_MULTI"]


def test_mmq_few_multi_only_where_measured(tmp_path):
    binary = _build(tmp_path)
    for args, arch, backend, n_gpus in (
        ([], "muse-glimmer", "cuda", 1),
        (MTP, "muse-glimmer", "cuda", 1),
        (DFLASH, "qwen4exp", "cuda", 1),
        (DFLASH, "muse-glimmer", "rocm", 1),
        (DFLASH, "muse-glimmer", "vulkan", 1),
        (DFLASH, "muse-glimmer", "cuda", 2),
    ):
        done, _ = _run(binary, args, arch = arch, backend = backend, n_gpus = n_gpus)
        assert "GGML_CUDA_MMQ_FEW_MULTI" not in done, (args, arch, backend, n_gpus)
    old = tmp_path / "old"
    old.mkdir()
    done, env = _run(
        _build(old, {"libggml-cuda.so": ("GGML_CUDA_FA_SERIAL_KV",)}), DFLASH, arch = "muse-glimmer"
    )
    assert done == [] and env == {}


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_mmq_few_multi_user_value_wins(tmp_path, value):
    done, env = _run(
        _build(tmp_path), DFLASH, env = {"GGML_CUDA_MMQ_FEW_MULTI": value}, arch = "muse-glimmer"
    )
    assert done == [] and env == {"GGML_CUDA_MMQ_FEW_MULTI": value}


def test_mmq_few_multi_kill_switch(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv("UNSLOTH_MMQ_FEW_MULTI", "0")
    done, env = _run(binary, DFLASH, arch = "muse-glimmer")
    assert done == [] and env == {}
    # =on lifts the GPU-count gate, never the drafter or the build check.
    monkeypatch.setenv("UNSLOTH_MMQ_FEW_MULTI", "on")
    done, _ = _run(binary, DFLASH, arch = "muse-glimmer", n_gpus = 2)
    assert done == ["GGML_CUDA_MMQ_FEW_MULTI"]
    done, _ = _run(binary, MTP, arch = "muse-glimmer", n_gpus = 2)
    assert done == []


BSUM, HOST_FAST = "LLAMA_LOGITS_BSUM", "LLAMA_LM_HOST_FAST"
SWITCH_LIBS = {"libllama.so.1.1.1": (HOST_FAST,), "libllama-common.so.1.1.1": (BSUM,)}


@pytest.mark.parametrize(
    "arch,args,free,want",
    [
        ("inkling2", [], 24100, BSUM),
        ("inkling2", CACHE, 15900, BSUM),
        ("gemma4", [*MTP, *CACHE], 15900, HOST_FAST),
        ("gemma4", [*MTP, *CACHE], 11900, None),
        ("gemma4", MTP, 24100, None),
        ("qwen4exp", CACHE, 24100, None),
        ("llama", CACHE, 24100, None),
    ],
)
def test_draw_and_host_input_switches(tmp_path, monkeypatch, arch, args, free, want):
    binary = _build(tmp_path, SWITCH_LIBS)

    def switches(**kw):
        got = _run(binary, args, arch = arch, gpu_free_mib = [free], **kw)[1]
        return {k: v for k, v in got.items() if k in (BSUM, HOST_FAST)}

    assert switches() == ({want: "1"} if want else {})
    for backend in ("rocm", "vulkan", "cpu"):
        assert switches(backend = backend) == {}
    if want:
        assert switches(env = {want: "0"}) == {want: "0"}
        monkeypatch.setenv(next(r.switch for r in lc._PIN_OPT_INS if r.env == want), "0")
        assert switches() == {}


FLOOR = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB"
FLOOR_LIBS = {"libllama.so.1.1.1": (FLOOR,)}


@pytest.mark.parametrize(
    "arch,args,free,want",
    [
        ("qwen4exp", CACHE, 15900, "192"),
        ("qwen4exp", CACHE, 24100, None),
        ("qwen4exp", CACHE, 11900, None),
        ("qwen4exp", [], 15900, None),
        ("gemma4", CACHE, 15900, None),
    ],
)
def test_prompt_free_floor_only_on_16_gb(tmp_path, monkeypatch, arch, args, free, want):
    binary = _build(tmp_path, FLOOR_LIBS)

    def value(**kw):
        return _run(binary, args, arch = arch, gpu_free_mib = [free], **kw)[1].get(FLOOR)

    assert value() == want
    assert value(backend = "rocm") is None
    assert value(env = {FLOOR: "300"}) == "300"
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "0")
    assert value() is None


GRAPHS = "GGML_CUDA_GRAPH_RESERVE_MIB"
GRAPH_LIBS = {**FLOOR_LIBS, "libggml-cuda.so.1.2.0": (GRAPHS,)}
LOCKED = ["--load-mode", "none"]
Q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
DFLASH_SPEC = ["--spec-type", "draft-dflash"]
Q4_10 = ("Q4_K_XL", 9680, "32768", "1536", "512", (*Q8, "--spec-type", "none"))
IQ3_12 = ("IQ3_XXS", 11700, "32768", "1536", "512", (*MTP, *LOCKED))
Q4_16 = ("Q4_K_XL", 15750, "65536", "1024", "512", (*MTP, *LOCKED))
IQ3_16 = ("IQ3_XXS", 15750, "65536", "1024", "1024", (*DFLASH_SPEC, *LOCKED))
Q8_ALONE = (*Q8, "--spec-type", "none")
Q4_8 = ("Q4_K_XL", 7300, "32768", "1024", "512", (*Q8_ALONE, *LOCKED))
IQ3_8 = ("IQ3_XXS", 6900, *Q4_8[2:])
PARTIAL = {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "224"}
LOW_REST = ("288", "224")


def _qwen4(quant, _free, ctx, ubatch, target, more):
    model = f"/m/Qwen4-35B-A3B-UD-{quant}-00001-of-00002.gguf"
    launch = ["-c", ctx, "--ubatch-size", ubatch, "--fit", "on", "--fit-target", target]
    return ["-m", model, *launch, *CACHE, *more]


def _but(launch, **changed):
    names = ("quant", "free", "ctx", "ubatch", "target", "more")
    return tuple(changed.get(n, v) for n, v in zip(names, launch))


@pytest.mark.parametrize(
    "launch,want,target",
    [
        (Q4_10, ("128", "288"), None),
        (IQ3_12, ("384", "384"), None),
        (Q4_16, ("288", "224"), "608"),
        (IQ3_16, ("256", "384"), None),
        (Q4_8, ("416", "416"), "864"),
        (_but(Q4_8, free = 8192), ("416", "416"), "864"),
        (IQ3_8, ("416", "416"), "864"),
        (_but(IQ3_8, free = 7169), (None, None), None),
        (_but(Q4_8, more = Q8_ALONE), ("416", "416"), "864"),
        (_but(IQ3_8, more = Q8_ALONE), (None, None), None),
        (_but(Q4_8, ubatch = "512"), (None, None), None),
        (_but(Q4_8, target = "768"), (None, None), None),
        (_but(Q4_10, free = 7650), (None, None), None),
        (_but(Q4_10, ubatch = "1024"), (None, None), None),
        (_but(Q4_10, more = ("--spec-type", "none")), (None, None), None),
        (_but(Q4_10, quant = "IQ3_XXS"), (None, None), None),
        (_but(IQ3_12, free = 9680), (None, None), None),
        (_but(IQ3_12, ctx = "131072"), (None, None), None),
        (_but(IQ3_12, ubatch = "2048"), (None, None), None),
        (_but(IQ3_12, more = tuple(MTP)), (None, None), None),
        (_but(IQ3_12, quant = "Q4_K_XL"), (None, None), None),
        (_but(Q4_16, more = tuple(MTP)), ("192", None), None),
        (_but(Q4_16, more = (*DFLASH_SPEC, *LOCKED)), ("192", None), None),
        (_but(Q4_16, quant = "Q5_K_XL"), ("192", None), None),
        (_but(Q4_16, target = "768"), ("192", None), None),
        (_but(Q4_16, free = 24100), (None, None), None),
        (_but(Q4_16, free = 14500), LOW_REST, "608"),
        (_but(Q4_16, free = 13312), (None, None), None),
        (_but(Q4_16, free = 14500, target = "768"), (None, None), None),
        (_but(IQ3_16, more = tuple(DFLASH)), ("192", None), None),
        (_but(IQ3_16, ctx = "131328"), ("192", None), None),
        (_but(IQ3_16, ctx = "32768"), ("192", None), None),
    ],
)
def test_qwen4_keeps_256_mib_beside_its_long_prompts(tmp_path, monkeypatch, launch, want, target):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, GRAPH_LIBS)
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", FLOOR_LIBS)
    args, free = _qwen4(*launch), launch[1]
    low = want == LOW_REST and free < 15360

    def env_of(
        binary = binary,
        env = None,
        args = args,
        **kw,
    ):
        card = {"cuda_sm": 89} if low else {}
        kw = {"arch": "qwen4exp", "gpu_free_mib": [free], **card, **kw}
        return _run(binary, args, env = {**PARTIAL, **(env or {})}, **kw)[1]

    def values(*a, **kw):
        got = env_of(*a, **kw)
        return got.get(FLOOR), got.get(GRAPHS)

    def raised(
        env,
        args = args,
        free = (free,),
    ):
        out = lc._prompt_free_floor_argv([binary, *args], env, "qwen4exp", free)
        return out and out[1:]

    assert values() == want
    assert raised(env_of()) == (_qwen4(*_but(launch, target = target)) if target else None)
    assert raised({}) is None and raised(env_of(), free = (free, free)) is None
    generic = ("192", None) if 15360 < free <= 17408 else (None, None)
    if want != generic:
        assert values(old) == generic
        assert values(env = {"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "300"}) == generic
        assert values(env = {GRAPHS: "100"})[1] == "100"
        monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
        assert values() == generic
        monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    if low:
        assert values(cuda_sm = 86) == generic
        assert values(env = {GRAPHS: "100"}) == (generic[0], "100")
    assert values(env = {FLOOR: "300"}) == ("300", None)
    assert values(backend = "rocm") == (None, None)
    assert values(gpu_free_mib = [free, free], n_gpus = 2) == (None, None)
    both = env_of()
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "0")
    assert values() == (None, None) and raised(both) is None


def test_qwen4_q4_on_16_gb_needs_a_build_with_partial_groups(tmp_path, monkeypatch):
    """Without them Studio plans --fit-target 1024, and nothing was measured there."""
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    kw = {"arch": "qwen4exp", "gpu_free_mib": [Q4_16[1]]}
    got = _run(_build(tmp_path, GRAPH_LIBS), _qwen4(*Q4_16), **kw)[1]
    assert got.get(FLOOR) == "192" and GRAPHS not in got


QWEN36 = "/m/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"


def _qwen36(
    model = QWEN36,
    ft = "512",
    more = CACHE,
):
    return ["-m", model, "--fit", "on", "--fit-target", ft, *more]


@pytest.mark.parametrize(
    "args,free,want",
    [
        (_qwen36(more = [*CACHE, *LOCKED]), 15900, "320"),
        (_qwen36(more = [*CACHE, *LOCKED]), 9900, "320"),
        (_qwen36(), 9900, "320"),
        (_qwen36(), 10900, "320"),
        (_qwen36(), 11900, "256"),
        (_qwen36(ft = "640"), 11900, "256"),
        (_qwen36(), 11500, "320"),
        (_qwen36(), 14000, "256"),
        (_qwen36(), 15000, "256"),
        (_qwen36(), 15900, "320"),
        (_qwen36(ft = "704"), 15900, "320"),
        (_qwen36(ft = "1024"), 15900, None),
        (_qwen36(more = [*CACHE, "--spec-default"]), 15900, "320"),
        (_qwen36(), 7800, None),
        (_qwen36(ft = "736"), 22850, "320"),
        (_qwen36(ft = "736"), 17500, "320"),
        (_qwen36(ft = "978"), 22500, "320"),
        (_qwen36(ft = "256"), 22850, None),
        (_qwen36(ft = "512"), 22850, None),
        (_qwen36(ft = "736", more = [*CACHE, *MTP]), 22850, None),
        (_qwen36(QWEN36.replace("Qwen3.6", "Qwen3.5"), ft = "736"), 22850, None),
        (_qwen36(), 25000, None),
        (_qwen36(ft = "256"), 15900, None),
        (_qwen36(more = []), 15900, None),
        (_qwen36(more = [*CACHE, *MTP]), 15900, None),
        (_qwen36(more = [*CACHE, "--spec-type", "mtp"]), 15900, None),
        (_qwen36(more = [*CACHE, "--model-draft", "/m/draft.gguf"]), 15900, None),
        (_qwen36(QWEN36.replace("Q4_K_XL", "Q5_K_XL")), 15900, None),
        (_qwen36(QWEN36.replace("Qwen3.6", "Qwen3.5")), 15900, None),
    ],
)
def test_qwen36_prompt_groups_stop_sooner(tmp_path, monkeypatch, args, free, want):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, GRAPH_LIBS)

    def env_of(**kw):
        kw = {"arch": "qwen35moe", "gpu_free_mib": [free], **kw}
        return _run(binary, args, **kw)[1]

    def value(**kw):
        return env_of(**kw).get(FLOOR)

    assert value() == want
    assert env_of().get(GRAPHS) == want
    assert env_of(env = {GRAPHS: "128"})[GRAPHS] == "128"
    assert value(backend = "rocm") is None
    assert value(gpu_free_mib = [free, free], n_gpus = 2) is None
    assert value(env = {FLOOR: "128"}) == "128"
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert value() is None
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "0")
    assert value() is None


def test_gpt_oss_20b_prompt_groups_stop_sooner(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, GRAPH_LIBS)

    def room(
        free = 11700,
        model = "/m/gpt-oss-20b-UD-Q4_K_XL.gguf",
        ft = "512",
        more = CACHE,
        **kw,
    ):
        kw = {"arch": "gpt-oss", "gpu_free_mib": [free], **kw}
        got = _run(binary, _qwen36(model, ft, more), **kw)[1]
        return got.get(FLOOR), got.get(GRAPHS)

    for free in (8450, 9900, 11700, 12900):
        assert room(free) == ("320", "320"), free
    assert room(model = "/m/gpt-oss-20b-F16.gguf") == ("320", "320")
    none = (None, None)
    assert room(7800) == room(16000) == none
    # A small --fit-target set by hand leaves no room for the CUDA graphs: Qwen3.6 then wrote at half speed.
    assert room(ft = "256") == none
    assert room(ft = "736") == ("320", "320")
    assert room(more = []) == none
    assert room(more = [*CACHE, *MTP]) == none
    assert room(model = "/m/gpt-oss-120b-UD-Q4_K_XL.gguf") == none
    assert room(backend = "rocm") == none
    assert room(env = {FLOOR: "128", GRAPHS: "128"}) == ("128", "128")
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert room() == none
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "0")
    assert room() == none


@pytest.mark.parametrize("quant", ["UD-IQ3_XXS", "UD-Q4_K_XL"])
def test_the_longer_qwen4_context_on_24_gb_keeps_room_for_prompts(tmp_path, monkeypatch, quant):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, GRAPH_LIBS)

    def room(
        ctx = "107264",
        ft = "1152",
        free = 17750,
        ub = "2048",
    ):
        args = [
            "-m",
            f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
            "-c",
            ctx,
            "--ubatch-size",
            ub,
        ]
        args += [
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--model-draft",
            "/m/dflash.gguf",
        ]
        args += ["--spec-type", "draft-dflash", "--fit", "on", "--fit-target", ft, *CACHE]
        got = _run(binary, args, arch = "qwen4exp", gpu_free_mib = [free])[1]
        return got.get(FLOOR), got.get(GRAPHS)

    assert room() == room(ft = "1344") == room(free = 25200) == ("320", "320")
    for other in (dict(ctx = "65536"), dict(ft = "256"), dict(ub = "1536")):
        assert room(**other) != ("320", "320"), other


def test_short_prompts_beside_a_long_chat_take_no_mask_over_the_whole_memory(tmp_path, monkeypatch):
    name = "LLAMA_QSA_ALLFIT_MAX_TOKENS"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (name,)})

    def value(
        slots = "2",
        more = (),
        fit = "off",
        **kw,
    ):
        args = [*(["--parallel", slots] if slots else []), "--fit", fit, *more]
        return _run(binary, args, **{"arch": "qwen4exp", **kw})[1].get(name)

    assert value() == value("4") == value(n_gpus = 2) == "64"
    assert value("1") is value("") is None
    assert value("", env = {"LLAMA_ARG_N_PARALLEL": "4"}) == "64"
    assert value(env = {name: "0"}) == "0"
    assert value(arch = "gemma4") is None
    # Part of the model in RAM without the expert cache, as in a PC with 16 GB of RAM, on any card.
    assert value(more = CPU_EXPERTS) == value(more = ["--cpu-moe"]) == "64"
    for free in (15827, 20992, 23084, 31800):
        assert value(fit = "on", gpu_free_mib = [free]) == "64"
    assert value("1", fit = "on") is value(more = CACHE) is None
    assert value(backend = "vulkan") == value(fit = "on", backend = "vulkan") == "64"
    assert value("1", backend = "vulkan") is value(more = CACHE, backend = "vulkan") is None
    for backend in ("rocm", "cpu"):
        assert value(backend = backend) is None
    for off in ("0", "off"):
        monkeypatch.setenv("UNSLOTH_QSA_ALLFIT_LIMIT", off)
        assert value() == value("1") == value(fit = "on") == value(more = CACHE) == "0"
        assert value(env = {name: "32"}) == "32"
        assert value(backend = "vulkan") == "0"
        assert value(arch = "gemma4") is value(backend = "rocm") is value(backend = "cpu") is None
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libllama.so.1.1.1": ()})
    assert name not in _run(old, ["--parallel", "2", "--fit", "off"], arch = "qwen4exp")[1]
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._mtp_draft_gpu_backend = lambda _binary: "cuda"
    cmd = [binary, "-m", "m.gguf", "--parallel", "2", "--fit", "off"]
    assert backend._pin_opt_in_spawn_env(cmd, {}, (0,)) == {name: "0"}


@pytest.mark.parametrize(
    "file, identifier, header, radeon, want",
    [
        ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", None, None, True, "64"),
        ("model.gguf", "unsloth/Qwen4-35B-A3B-GGUF", None, True, "64"),
        ("my-finetune.gguf", None, "Qwen4 35B A3B", True, "64"),
        ("Qwen4-35B-A3B-UD-Q4_K_XL.gguf", None, None, False, None),
        ("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf", None, None, True, None),
        ("model.gguf", "unsloth/Qwen3.8-Flash-Next-GGUF", None, True, None),
    ],
)
def test_the_vulkan_mask_limit_is_for_qwen4_on_radeon_cards(
    tmp_path, file, identifier, header, radeon, want
):
    name = "LLAMA_QSA_ALLFIT_MAX_TOKENS"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (name,)})
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._model_identifier = identifier
    backend._gguf_general_name = header
    backend._mtp_draft_gpu_backend = lambda _binary: "vulkan"
    backend._vulkan_card_is_radeon = lambda _binary: radeon
    cmd = [binary, "-m", f"/m/{file}", "--parallel", "2", "--fit", "off"]
    assert (backend._pin_opt_in_spawn_env(cmd, {}, (0,)) or {}).get(name) == want


@pytest.mark.parametrize("free, want", [(24080, "64"), (23084, "64"), (20992, None), (15900, None)])
def test_two_chats_beside_the_moe_cache_take_no_mask_over_the_whole_memory(
    tmp_path, monkeypatch, free, want
):
    name = "LLAMA_QSA_ALLFIT_MAX_TOKENS"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (name,)})

    def value(slots = "2", **kw):
        args = ["--parallel", slots, "--fit", "on", *CACHE]
        return _run(binary, args, **{"arch": "qwen4exp", "gpu_free_mib": [free], **kw})[1].get(name)

    assert value() == value("4") == want
    assert value("1") is value(arch = "gemma4") is value(backend = "rocm") is None
    assert value(gpu_free_mib = [free, free], n_gpus = 2) is None
    assert value(env = {name: "0"}) == "0"
    monkeypatch.setenv("UNSLOTH_QSA_ALLFIT_LIMIT", "0")
    assert value() == "0"


def _whole(
    quant = "Q4_K_M",
    slots = "4",
    more = DFLASH,
):
    model = f"/m/Qwen4-35B-A3B-UD-{quant}-00001-of-00002.gguf"
    return ["-m", model, "--parallel", slots, "-ngl", "-1", "--fit", "off", *more]


@pytest.mark.parametrize(
    "args,free,sm,want",
    [
        (_whole(), 24109, 89, "320"),
        (_whole(slots = "2"), 24109, 89, "320"),
        (_whole(slots = "1"), 24109, 89, None),
        (_whole(), 24109, 86, None),
        (_whole(), 24109, 120, None),
        (_whole(), 31800, 89, None),
        (_whole("Q4_K_S"), 24109, 89, "320"),
        (_whole("Q4_K_S", slots = "1"), 24109, 89, "320"),
        (_whole("Q4_K_S"), 24109, 86, "320"),
        (_whole("Q4_K_S"), 24109, 120, None),
        (_whole("IQ4_XS"), 24109, 89, None),
        (_whole("Q4_K_XL"), 24109, 89, None),
        (_whole(more = []), 24109, 89, None),
        (_whole(more = MTP), 24109, 89, None),
        (_whole(more = [*DFLASH, *CACHE]), 24109, 89, None),
        (_whole(more = [*DFLASH, "--fit", "on"]), 24109, 89, None),
        (_whole(more = [*DFLASH, "--n-cpu-moe", "8"]), 24109, 89, None),
        (_whole("Q4_K_S", more = [*DFLASH, "-ot", "exps=CPU"]), 24109, 89, None),
    ],
)
def test_four_long_chats_leave_memory_beside_a_whole_model_and_drafter(
    tmp_path, monkeypatch, args, free, sm, want
):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    binary = _build(tmp_path, GRAPH_LIBS)

    def value(**kw):
        kw = {"arch": "qwen4exp", "gpu_free_mib": [free], "cuda_sm": sm, **kw}
        return _run(binary, args, **kw)[1].get(GRAPHS)

    assert value() == want
    assert value(env = {GRAPHS: "128"}) == "128"
    assert value(backend = "rocm") is None
    assert value(gpu_free_mib = [free, free], n_gpus = 2) is None
    for name, there in (("_x86_64_linux", False), ("_is_wsl", True)):
        with monkeypatch.context() as patch:
            patch.setattr(lc, name, lambda there = there: there)
            assert value() is None
    monkeypatch.setenv("UNSLOTH_DFLASH_BESIDE_GRAPH_RESERVE", "0")
    assert value() is None


def test_qwen36_gets_its_fit_target_with_the_floor(monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_lib_reads_env", lambda *_: True)
    both = {FLOOR: "320", GRAPHS: "320"}

    def raised(
        env = both,
        free = (15900,),
        arch = "qwen35moe",
        cmd = None,
    ):
        return lc._prompt_free_floor_argv(["llama-server", *(cmd or _qwen36())], env, arch, free)

    assert raised() == ["llama-server", *_qwen36(ft = "704")]
    small = {FLOOR: "256", GRAPHS: "256"}
    assert raised(env = small, free = (11900,)) == ["llama-server", *_qwen36(ft = "640")]
    assert raised(cmd = _qwen36(ft = "704")) is None
    assert raised(cmd = _qwen36(ft = "1024")) is None
    assert raised(env = {}) is None
    assert raised(env = {FLOOR: "128"}) is None
    assert raised(free = (24100,)) is None
    assert raised(free = (15900, 15900)) is None
    assert raised(free = None) is None
    assert raised(arch = "qwen4") is None
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "1")
    assert raised(free = (24100,)) == ["llama-server", *_qwen36(ft = "704")]
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "0")
    assert raised() is None


def test_qwen36_needs_a_build_that_limits_its_recorded_graphs(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, FLOOR_LIBS)
    assert FLOOR not in _run(binary, _qwen36(), arch = "qwen35moe", gpu_free_mib = [15900])[1]


HEADROOM = "GGML_SCHED_PREFETCH_HEADROOM_MIB"
HEADROOM_LIBS = {"libggml-base.so.1.2.0": (HEADROOM,)}
SPILLED = ["--fit", "on", "--fit-target", "512", *MTP]
QWEN38 = {"LLAMA_MTP_VERIFY_KV": "1"}


@pytest.mark.parametrize(
    "args,env,free,want",
    [
        (SPILLED, QWEN38, 15900, "128"),
        (SPILLED, {}, 15900, None),
        (SPILLED, QWEN38, 24100, None),
        (["--fit", "off", *MTP], QWEN38, 15900, None),
        (["--fit", "on", "--fit-target", "1024", *MTP], QWEN38, 15900, None),
        ([*SPILLED, *CACHE], QWEN38, 15900, None),
    ],
)
def test_prefetch_headroom_only_for_a_spilled_qwen38(tmp_path, monkeypatch, args, env, free, want):
    binary = _build(tmp_path, HEADROOM_LIBS)

    def value(extra = None, **kw):
        child = {**env, **(extra or {})}
        kw = {"arch": "qwen35", "gpu_free_mib": [free], **kw}
        return _run(binary, args, env = child, **kw)[1].get(HEADROOM)

    assert value() == want
    assert value(backend = "rocm") is None
    assert value({HEADROOM: "300"}) == "300"
    monkeypatch.setenv("UNSLOTH_QWEN38_PREFETCH_HEADROOM", "0")
    assert value() is None


NUCLEUS = "LLAMA_DEV_TOPK_NUCLEUS"
NUCLEUS_LIBS = {**LIBS, "libllama-common.so.1.1.1": ("LLAMA_GRAMMAR_TILES", NUCLEUS)}


@pytest.mark.parametrize("arch", ["gemma4", "gpt-oss", "llama", "nemochonk", "qwen35"])
def test_nucleus_any_model_on_cuda(tmp_path, arch):
    done, env = _run(_build(tmp_path, NUCLEUS_LIBS), [], arch = arch)
    assert NUCLEUS in done and env[NUCLEUS] == "1"


@pytest.mark.parametrize(
    "backend", ["cpu", "rocm", "vulkan", "metal", "sycl", "unified", "unknown"]
)
def test_nucleus_only_where_the_device_top_k_runs(tmp_path, backend):
    done, env = _run(_build(tmp_path, NUCLEUS_LIBS), [], arch = "gpt-oss", backend = backend)
    assert done == [] and env == {}


def test_qwen4_keeps_its_memory_plans_when_split_over_two_cards(tmp_path, monkeypatch, linux):
    key = "GGML_ALLOC_PLANS_COPIES"
    binary = _build(tmp_path, {"libggml-base.so": (key,)})
    model = ["-m", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]
    whole = [*model, "-ngl", "-1", "--fit", "off", *MTP]
    two = {"arch": "qwen4exp", "n_gpus": 2}
    on, off = ([key], {key: "1"}), ([], {})
    assert _run(binary, whole, **two) == on
    assert _run(binary, whole + ["--split-mode", "layer"], **two) == on
    for change in (
        {"n_gpus": 1}, {"n_gpus": None}, {"n_gpus": 3}, {"arch": "qwen35"},
        {"backend": "vulkan"}, {"backend": "cpu"},
    ):  # fmt: skip
        assert _run(binary, whole, **{**two, **change}) == off, change
    for extra in (
        ["--split-mode", "tensor"], ["--split-mode", "none"], ["--fit", "on"], ["-ngl", "20"],
        ["-ot", "exps=CPU"], ["--no-kv-offload"], CACHE,
        ["-m", "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"], ["-m", "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf"],
    ):  # fmt: skip
        assert _run(binary, whole + extra, **two) == off, extra
    assert _run(binary, whole[: -len(MTP)], **two) == off
    for value in ("0", "1"):
        assert _run(binary, whole, env = {key: value}, **two) == ([], {key: value})
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old, {"libggml-base.so": ("GGML_ALLOC_PLANS",)}), whole, **two) == off
    with monkeypatch.context() as m:
        m.setattr(lc, "_is_wsl", lambda: True)
        assert _run(binary, whole, **two) == off
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        assert _run(binary, whole, **two) == off
    monkeypatch.setenv("UNSLOTH_MULTI_GPU_PLANS", "off")
    assert _run(binary, whole, **two) == off
    monkeypatch.setenv("UNSLOTH_MULTI_GPU_PLANS", "on")
    assert _run(binary, whole, **{**two, "backend": "rocm", "n_gpus": 3}) == on
    assert _run(binary, whole, **{**two, "n_gpus": 1}) == off


@pytest.mark.parametrize(
    "names, sms, on",
    [
        (["NVIDIA RTX 4000 Ada Generation"] * 2, (89, 89), True),
        (["NVIDIA RTX A4000"] * 2, (86, 86), True),
        (["NVIDIA GeForce RTX 5070 Ti"] * 2, (120, 120), False),
        (["NVIDIA GeForce RTX 2080 Ti"] * 2, (75, 75), False),
        (["NVIDIA RTX A4000"] * 2, (), False),
        (["NVIDIA RTX A4000"] * 2, (86,), False),
        (["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4080"], (89, 89), False),
        (["NVIDIA GeForce RTX 4090", "NVIDIA GeForce GTX 1660"], (89, 75), False),
        (["NVIDIA RTX A4000"] * 2 + ["NVIDIA GeForce GT 1030"], (86, 86, 61), True),
        ([], (89, 89), False),
    ],
)
def test_only_timed_pairs_keep_their_memory_plans(tmp_path, monkeypatch, linux, names, sms, on):
    from utils.hardware import nvidia

    key = "GGML_ALLOC_PLANS_COPIES"
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = "qwen4exp"
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _binary: "cuda", raising = False)
    monkeypatch.setattr(
        nvidia, "query_rows", lambda *a, **k: [[str(i), name] for i, name in enumerate(names)]
    )
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: dict(enumerate(sms)))
    )
    cmd = [
        _build(tmp_path, {"libggml-base.so": (key,)}),
        *("-m", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "-ngl", "-1", "--fit", "off", *MTP),
    ]

    def value(ids = (0, 1)):
        return (b._pin_opt_in_spawn_env(cmd, {}, ids, no_gpu = False) or {}).get(key)

    assert value() == ("1" if on else None)
    assert value(None) is None
    assert value((0, 2)) is None
    monkeypatch.setenv("UNSLOTH_MULTI_GPU_PLANS", "on")
    assert value() == "1"


def test_qwen4_keeps_its_memory_plans_on_two_or_three_radeon_cards(tmp_path, monkeypatch, linux):
    key = "GGML_ALLOC_PLANS_COPIES"
    binary = _build(tmp_path, {"libggml-base.so": (key,)})
    whole = ["-m", "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", "-ngl", "-1", "--fit", "off"]
    two = {"arch": "qwen4exp", "backend": "rocm", "n_gpus": 2}
    on, off = ([key], {key: "1"}), ([], {})
    for change in ({}, {"n_gpus": 3}):
        assert _run(binary, whole, **{**two, **change}) == on, change
        assert _run(binary, whole + MTP, **{**two, **change}) == on, change
    for change in (
        {"n_gpus": 1}, {"n_gpus": None}, {"n_gpus": 4}, {"arch": "qwen35"},
        {"backend": "cuda"}, {"backend": "vulkan"}, {"backend": "cpu"},
    ):  # fmt: skip
        assert _run(binary, whole, **{**two, **change}) == off, change
    for extra in (
        ["--split-mode", "tensor"], ["--split-mode", "none"], ["--fit", "on"], ["-ngl", "20"],
        ["-ot", "exps=CPU"], ["--no-kv-offload"], CACHE, ["-m", "Qwen3.8-Flash-Next-UD-IQ3_S.gguf"],
    ):  # fmt: skip
        assert _run(binary, whole + extra, **two) == off, extra
    for value in ("0", "1"):
        assert _run(binary, whole, env = {key: value}, **two) == ([], {key: value})
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old, {"libggml-base.so": ("GGML_ALLOC_PLANS",)}), whole, **two) == off
    with monkeypatch.context() as m:
        m.setattr(lc, "_is_wsl", lambda: True)
        assert _run(binary, whole, **two) == off
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        assert _run(binary, whole, **two) == off
    monkeypatch.setenv("UNSLOTH_MULTI_GPU_PLANS", "off")
    assert _run(binary, whole, **two) == off


@pytest.mark.parametrize("torch_sees_them", [True, False])
@pytest.mark.parametrize(
    "archs, ids, on",
    [
        (["gfx1100", "gfx1100"], (0, 1), True),
        (["gfx1100", "gfx1101"], (0, 1), True),
        (["gfx1100"] * 3, (0, 1, 2), True),
        (["gfx1100", "gfx1100", "gfx1036"], (0, 1), True),
        (["gfx1036", "gfx1100", "gfx1100"], (1, 2), True),
        (["gfx1100", "gfx1036"], (0, 1), False),
        (["gfx1100"] * 4, (0, 1, 2, 3), False),
        (["gfx1100"] * 2, (0,), False),
        (["gfx1100"] * 2, None, False),
        (["gfx1100"] * 2, (0, 2), False),
        (["gfx1201", "gfx1201"], (0, 1), False),
        (["gfx1100", "gfx1201"], (0, 1), False),
        (["gfx1030", "gfx1030"], (0, 1), False),
        ([], (0, 1), False),
    ],
)
def test_only_rx_7000_cards_keep_their_memory_plans(
    tmp_path, monkeypatch, linux, archs, ids, on, torch_sees_them
):
    from utils.hardware import amd

    key = "GGML_ALLOC_PLANS_COPIES"
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = "qwen4exp"
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _binary: "rocm", raising = False)
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "_rocm_arch_by_physical_id",
        staticmethod(lambda: dict(enumerate(archs)) if torch_sees_them else {}),
    )
    monkeypatch.setattr(
        amd, "amd_kfd_gpu_gfx_targets", lambda *a: [] if torch_sees_them else list(archs)
    )
    cmd = [
        _build(tmp_path, {"libggml-base.so": (key,)}),
        *("-m", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "-ngl", "-1", "--fit", "off", *MTP),
    ]

    def value(env = {}):
        return (b._pin_opt_in_spawn_env(cmd, env, ids, no_gpu = False) or {}).get(key)

    assert value() == ("1" if on else None)
    monkeypatch.setenv("UNSLOTH_MULTI_GPU_PLANS", "0")
    assert value() is None
    monkeypatch.setenv("UNSLOTH_MULTI_GPU_PLANS", "on")
    assert value() == ("1" if len(ids or ()) > 1 else None)


def test_nucleus_gates(tmp_path, monkeypatch):
    binary = _build(tmp_path, NUCLEUS_LIBS)
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old), [], arch = "llama") == ([], {})
    assert _run(binary, [], arch = "llama", n_gpus = 2) == ([], {})
    assert NUCLEUS in _run(binary, [], arch = "llama", n_gpus = None)[0]
    for value in ("0", "", "1"):
        done, env = _run(binary, [], env = {NUCLEUS: value}, arch = "llama")
        assert done == [] and env == {NUCLEUS: value}
    for args in (["-ngl", "0"], ["--device", "none"]):
        assert _run(binary, args, arch = "llama") == ([], {})
    env = {}
    assert (
        lc._pin_opt_in_env(
            [binary, "-m", "m.gguf"],
            env,
            architecture = "llama",
            backend = "cuda",
            n_gpus = 1,
            weights_on_cpu = True,
        )
        == []
        and env == {}
    )
    monkeypatch.setenv("UNSLOTH_DEV_TOPK_NUCLEUS", "off")
    assert _run(binary, [], arch = "llama") == ([], {})
    monkeypatch.setenv("UNSLOTH_DEV_TOPK_NUCLEUS", "on")
    assert _run(binary, [], arch = "llama", backend = "rocm", n_gpus = 2)[1] == {NUCLEUS: "1"}
    assert _run(binary, ["-ngl", "0"], arch = "llama") == ([], {})


ROUTE4 = "GGML_CPU_Q4K_ROUTE4"
ROUTE4_LIBS = {"libggml-cpu-icelake.so": (ROUTE4,)}
GEMMA_Q4K = (
    ("token_embd.weight", Q8_0),
    ("blk.0.attn_q.weight", Q8_0),
    ("blk.0.ffn_gate_up_exps.weight", Q4_K),
    ("blk.0.ffn_down_exps.weight", Q8_0),
    ("blk.0.ffn_gate_inp.weight", F32),
)


@pytest.fixture
def vnni(monkeypatch):
    monkeypatch.setattr(lc, "_cpu_has_avx512_vnni", lambda: True)


def _route4(
    binary,
    model,
    args = (),
    env = None,
    on_cpu = False,
    arch = "gemma4",
    backend = "cuda",
):
    env = {} if env is None else env
    cmd = [binary, "-m", model, *args]
    done = lc._pin_opt_in_env(
        cmd, env, architecture = arch, backend = backend, n_gpus = 1, weights_on_cpu = on_cpu
    )
    return done, env


def test_route4_cpu_only_gemma_q4k(tmp_path, vnni):
    binary, model = (
        _build(tmp_path, ROUTE4_LIBS),
        _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4"),
    )
    assert _route4(binary, model, on_cpu = True, backend = "cpu") == ([ROUTE4], {ROUTE4: "1"})
    for args in (["--device", "none"], ["-ngl", "0"]):
        assert _route4(binary, model, args)[1] == {ROUTE4: "1"}


@pytest.mark.parametrize(
    "args, env",
    [
        (["-ot", "blk\\..*_exps\\.=CPU"], {}),
        (["--n-cpu-moe", "12"], {}),
        ([], {"LLAMA_ARG_N_CPU_MOE": "4"}),
    ],
)
def test_route4_spilled_q4k_experts(tmp_path, vnni, args, env):
    binary, model = (
        _build(tmp_path, ROUTE4_LIBS),
        _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4"),
    )
    done, out = _route4(binary, model, args, dict(env), backend = "rocm")
    assert done == [ROUTE4] and out == {**env, ROUTE4: "1"}


def test_route4_left_alone(tmp_path, vnni, monkeypatch):
    binary, model = (
        _build(tmp_path, ROUTE4_LIBS),
        _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4"),
    )
    assert _route4(binary, model) == ([], {})
    assert _route4(binary, model, on_cpu = True, arch = "qwen4exp") == ([], {})
    q8 = _gguf(tmp_path / "q8.gguf", (("blk.0.ffn_gate_up_exps.weight", Q8_0),), arch = "gemma4")
    assert _route4(binary, q8, on_cpu = True) == ([], {})
    old = tmp_path / "old"
    old.mkdir()
    assert _route4(
        _build(old, {"libggml-cpu-icelake.so": ("GGML_CPU_Q4K_ROUTE4X",)}), model, on_cpu = True
    ) == ([], {})
    for value in ("0", "", "1"):
        assert _route4(binary, model, env = {ROUTE4: value}, on_cpu = True) == ([], {ROUTE4: value})
    monkeypatch.setenv("UNSLOTH_CPU_Q4K_ROUTE4", "off")
    assert _route4(binary, model, on_cpu = True) == ([], {})


def test_route4_needs_avx512_vnni(tmp_path, monkeypatch):
    binary, model = (
        _build(tmp_path, ROUTE4_LIBS),
        _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4"),
    )
    monkeypatch.setattr(lc, "_cpu_has_avx512_vnni", lambda: False)
    assert _route4(binary, model, on_cpu = True) == ([], {})
    monkeypatch.setenv("UNSLOTH_CPU_Q4K_ROUTE4", "on")
    assert _route4(binary, model, on_cpu = True) == ([], {})


def test_route4_windows_dll(tmp_path, vnni):
    binary = _build(tmp_path, {"ggml-cpu-icelake.dll": (ROUTE4,)})
    model = _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4")
    assert _route4(binary, model, on_cpu = True)[1] == {ROUTE4: "1"}


@pytest.mark.parametrize(
    "platform_name, machine", [("darwin", "arm64"), ("linux", "aarch64"), ("win32", "ARM64")]
)
def test_vnni_probe_needs_x86_64(monkeypatch, platform_name, machine):
    lc._cpu_has_avx512_vnni.cache_clear()
    monkeypatch.setattr(lc.sys, "platform", platform_name)
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising = False)
    try:
        assert lc._cpu_has_avx512_vnni() is False
    finally:
        lc._cpu_has_avx512_vnni.cache_clear()


PAIR, MIX, Q35 = "GGML_ALLOC_NEMO_PAIR", "LLAMA_NEMOCHONK_LM_MIX", "LLAMA_Q35_ORDER"
NEW_LIBS = {
    "libggml-base.so": (PAIR,),
    "libllama.so.1.1.1": ("LLAMA_GRAMMAR_INDEX", MIX, Q35),
}


def test_nemochonk_moe_cache_launch_gets_pair_and_mix(tmp_path):
    binary = _build(tmp_path, NEW_LIBS)
    assert _run(binary, CACHE, arch = "nemochonk") == ([PAIR, MIX], {PAIR: "1", MIX: "1"})
    assert _run(binary, [], env = {"LLAMA_ARG_MOE_CACHE_MIB": "9000"}, arch = "nemochonk")[0] == [
        PAIR,
        MIX,
    ]
    assert _run(binary, [], arch = "nemochonk") == ([], {})
    assert _run(binary, ["--moe-cache-mib", "0"], arch = "nemochonk") == ([], {})
    assert not {PAIR, MIX} & set(_run(binary, CACHE, arch = "qwen4exp")[0])
    for backend in ("rocm", "vulkan", "metal", "cpu", "unified"):
        assert _run(binary, CACHE, arch = "nemochonk", backend = backend) == ([], {})
    assert _run(binary, CACHE, arch = "nemochonk", n_gpus = 2) == ([], {})


def test_nemochonk_mix_is_stacked_on_the_pair_pack(tmp_path, monkeypatch):
    binary = _build(tmp_path, NEW_LIBS)
    for value in ("0", ""):
        done, env = _run(binary, CACHE, env = {PAIR: value}, arch = "nemochonk")
        assert done == [] and env == {PAIR: value}
    assert _run(binary, CACHE, env = {PAIR: "1"}, arch = "nemochonk") == ([MIX], {PAIR: "1", MIX: "1"})
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_PAIR_PACK", "off")
    assert _run(binary, CACHE, arch = "nemochonk") == ([], {})
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_PAIR_PACK", "on")
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_LM_MIX", "off")
    assert _run(binary, CACHE, arch = "nemochonk") == ([PAIR], {PAIR: "1"})


def test_nemochonk_rows_dormant_without_the_markers(tmp_path):
    assert _run(_build(tmp_path), CACHE, arch = "nemochonk") == ([], {})
    only_pair = tmp_path / "pair"
    only_pair.mkdir()
    assert _run(
        _build(only_pair, {"libggml-base.so": (PAIR,), "libllama.so.1.1.1": ()}),
        CACHE,
        arch = "nemochonk",
    )[0] == [PAIR]


def test_mtp_draft_head_in_place_for_a_dense_qwen(tmp_path, monkeypatch):
    view = "LLAMA_MTP_DRAFT_HEAD_VIEW"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (view,)})
    mtp = ["--spec-type", "draft-mtp"]
    assert _run(binary, mtp, arch = "qwen35") == ([view], {view: "1"})
    assert _run(binary, ["--spec-type", "ngram-mod,draft-mtp"], arch = "qwen35")[0] == [view]
    assert _run(binary, [], arch = "qwen35") == ([], {})
    assert _run(binary, ["--spec-type", "ngram-mod"], arch = "qwen35") == ([], {})
    for arch in ("qwen35moe", "qwen4exp", "gemma4"):
        assert _run(binary, mtp, arch = arch) == ([], {})
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert _run(binary, mtp, arch = "qwen35", backend = backend) == ([], {})
    assert _run(binary, mtp, env = {view: "0"}, arch = "qwen35") == ([], {view: "0"})
    monkeypatch.setenv("UNSLOTH_MTP_DRAFT_HEAD_VIEW", "off")
    assert _run(binary, mtp, arch = "qwen35") == ([], {})


def test_kept_buffer_plans_on_the_timed_launches(tmp_path, monkeypatch):
    plans = "GGML_ALLOC_PLANS"
    binary = _build(tmp_path, {"libggml-base.so": (plans,)})
    whole = ["--fit", "off", "-ngl", "-1"]
    shape = {"qwen35.embedding_length": 4096, "qwen35.block_count": 32}
    monkeypatch.setattr(lc, "_argv_gguf_ints_match", lambda _c, _e, want: want == shape)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    for n_embd, want in (
        (4096, ([plans], {plans: "1"})),
        (2560, ([plans], {plans: "1"})),
        (5120, ([], {})),
    ):
        monkeypatch.setitem(shape, "qwen35.embedding_length", n_embd)
        assert _run(binary, whole, arch = "qwen35") == want
    monkeypatch.setitem(shape, "qwen35.embedding_length", 4096)
    assert _run(binary, [*whole, "--spec-default"], arch = "qwen35")[0] == [plans]
    monkeypatch.setitem(shape, "qwen35.block_count", 33)
    assert _run(binary, whole, arch = "qwen35")[0] == [plans]
    assert _run(binary, [*whole, *MTP], arch = "qwen35") == ([], {})
    monkeypatch.setitem(shape, "qwen35.block_count", 32)
    for drafter in (MTP, DSPARK, DFLASH, ["--spec-type", "draft-eagle3"], ["-md", "d.gguf"]):
        assert _run(binary, [*whole, *drafter], arch = "qwen35") == ([], {}), drafter
    by_env = {"LLAMA_ARG_SPEC_DRAFT_MODEL": "d.gguf"}
    assert _run(binary, whole, env = by_env, arch = "qwen35")[0] == []
    assert _run(binary, whole) == ([], {})
    assert _run(binary, [*whole, *CACHE], arch = "qwen35") == ([], {})
    assert _run(binary, whole, env = {"LLAMA_ARG_MOE_CACHE_MIB": "auto"}, arch = "qwen35")[0] == []
    assert _run(binary, ["--fit", "on"], arch = "qwen35") == ([], {})
    assert _run(binary, ["--fit", "off", "-ngl", "20"], arch = "qwen35") == ([], {})
    assert _run(binary, whole, arch = "qwen4exp") == ([], {})
    assert _run(binary, whole, arch = "qwen35", n_gpus = 2) == ([], {})
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert _run(binary, whole, arch = "qwen35", backend = backend) == ([], {})
    assert _run(binary, whole, env = {plans: "0"}, arch = "qwen35") == ([], {plans: "0"})
    monkeypatch.setitem(shape, "qwen35.block_count", 64)
    assert _run(binary, whole, arch = "qwen35") == ([], {})
    monkeypatch.setitem(shape, "qwen35.block_count", 32)
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _run(binary, whole, arch = "qwen35") == ([], {})
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc.sys, "platform", "win32")
    windows = tmp_path / "windows"
    windows.mkdir()
    windows = _build(windows, {"ggml-base.dll": (plans,)})
    assert _run(windows, whole, arch = "qwen35") == ([plans], {plans: "1"})
    for args in ([*whole, *MTP], [*whole, *CACHE], ["--fit", "on"]):
        assert _run(windows, args, arch = "qwen35") == ([], {}), args
    assert _run(windows, whole, arch = "qwen35", backend = "vulkan") == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    assert _run(binary, whole, arch = "qwen35") == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setenv("UNSLOTH_ALLOC_PLANS", "off")
    assert _run(binary, whole, arch = "qwen35") == ([], {})
    monkeypatch.delenv("UNSLOTH_ALLOC_PLANS")
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old, {"libggml-base.so": ()}), whole, arch = "qwen35") == ([], {})


def test_nemochonk_shares_the_output_matrix_only_for_the_pair_with_equal_bytes(
    tmp_path, monkeypatch
):
    head, share = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT"
    names = (head, "LLAMA_MTP_DRAFT_HEAD_EXTRA", share)
    q4, q8 = (
        "/m/NemoChonk-Nano-95B-A7B-UD-Q4_K_XL-00001-of-00002.gguf",
        "/m/mtp-NemoChonk-Q8_0.gguf",
    )

    def run(
        model = q4,
        draft = q8,
        platform = "linux",
        names = names,
        free = (30991,),
    ):
        monkeypatch.setattr(lc.sys, "platform", platform)
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        binary = _build(folder, {"libllama.so.1.1.1": names})
        args = ["-m", model, "--model-draft", draft, *MTP, *CACHE, "--load-mode", "none"]
        env = {"LLAMA_SHARE_COMPUTE_BUFFERS": "1"}
        return share in _run(binary, args, env = env, arch = "nemochonk", gpu_free_mib = free)[0]

    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    assert run()
    assert not run(model = q4.replace("Q4_K_XL", "Q3_K_XL"))
    assert not run(draft = q8.replace("Q8_0", "BF16"))
    assert not run(platform = "win32")
    assert not run(names = names[:2])
    assert not run(free = (24100,))


def test_nemochonk_lends_and_drafts_with_the_short_head_on_16gb(tmp_path, monkeypatch):
    head, lend = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "LLAMA_KV_LEND"
    markers = (head, "LLAMA_MTP_DRAFT_HEAD_EXTRA", lend, "KV lend: a MoE cache of ")
    markers += ("MoE cache kept (LLAMA_KV_LEND_KEEP)",)
    binary = _build(tmp_path, {"libllama.so.1.1.1": markers})
    model = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    drafter = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    plan = ["-m", model, "--model-draft", drafter, *MTP, *CACHE, "--parallel", "2"]
    plan += ["-c", "286720", "--fit-target", "512", "--fit", "on"]

    def run(extra = (), **change):
        env = {}
        card = {"gpu_free_mib": (15700,), "cuda_sm": 120}
        args = [*plan, *extra]
        _run(binary, args, env = env, arch = "nemochonk", **{**card, **change})
        assert (env.get("LLAMA_KV_LEND_KEEP") == "2") == (lend in env)
        assert (env.get("LLAMA_SHARE_COMPUTE_BUFFERS") == "0") == (lend in env)
        free = card["gpu_free_mib"] if "gpu_free_mib" not in change else change["gpu_free_mib"]
        again = lc._nemochonk_card16_fit_target_argv(args, env, "nemochonk", free)
        if again:
            _run(binary, again, env = env, arch = "nemochonk", **{**card, **change})
        return lend in env, head in env

    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert run() == run(["--load-mode", "none"]) == run(cuda_sm = 89) == (True, True)
    assert run(["-c", "65536"]) == run(["--parallel", "1"]) == (True, True)
    for extra in (
        ["--spec-draft-n-max", "4"],
        ["--spec-type", "ngram-mod"],
    ):
        assert run(extra) == (True, False), extra
    for extra in (
        ["-m", model.replace("IQ2_XXS", "Q4_K_XL")],
        ["--model-draft", drafter.replace("Q8_0", "BF16")],
        ["-c", "32768"],
        ["--moe-cache-mib", "0"],
        ["--ubatch-size", "1024"],
        ["-ub", "256"],
    ):
        assert run(extra) == (False, False), extra
    assert run(["--ubatch-size", "1024"], gpu_free_mib = (17200,)) == (False, False)
    assert run(["--ubatch-size", "512"], gpu_free_mib = (17200,)) == (True, True)
    assert lc._nemochonk_lends_16gb(plan, {})
    assert not lc._nemochonk_lends_16gb(plan, {"LLAMA_ARG_UBATCH": "1024"})
    assert not lc._nemochonk_lends_16gb([x for x in plan if x not in MTP], {})
    for change in ({"gpu_free_mib": (13000,)}, {"gpu_free_mib": (15700, 15700)}, {"n_gpus": 2}):
        assert run(**change) == (False, False), change
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert run() == (False, False)


def test_nemochonk_lends_and_drafts_with_the_short_head_on_32gb(tmp_path, monkeypatch):
    head, lend, share = (
        "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK",
        "LLAMA_KV_LEND",
        "LLAMA_SHARE_COMPUTE_BUFFERS",
    )
    markers = (head, "LLAMA_MTP_DRAFT_HEAD_EXTRA", lend, "KV lend: a MoE cache of ")
    markers += ("MoE cache kept (LLAMA_KV_LEND_KEEP)",)
    binary = _build(tmp_path, {"libllama.so.1.1.1": markers})
    model = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    drafter = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    plan = ["-m", model, "--model-draft", drafter, *MTP, *CACHE, "--parallel", "2"]
    plan += ["-c", "487424", "--fit-target", "978", "--fit", "on", "--ubatch-size", "2048"]
    plan += ["--spec-draft-n-ubatch", "256"]

    def run(
        extra = (),
        total = (32109,),
        **change,
    ):
        env = {share: "1"}
        card = {"gpu_free_mib": (27088,), "cuda_sm": 120}
        args = [*plan, *extra]
        _run(binary, args, env = env, arch = "nemochonk", **{**card, **change})
        assert env[share] == ("0" if lend in env else "1")
        assert (env.get("LLAMA_KV_LEND_KEEP") == "2") == (lend in env)
        again = lc._nemochonk_card32_fit_target_argv(args, env, "nemochonk", total)
        if again:
            assert "1170" in again
            _run(binary, again, env = env, arch = "nemochonk", **{**card, **change})
        return lend in env, head in env

    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert run() == run(gpu_free_mib = (24704,)) == (True, True)
    assert run(["--spec-draft-n-max", "4"]) == run(cuda_sm = 89) == (True, False)
    for extra in (
        ["-m", model.replace("IQ2_XXS", "Q4_K_XL")],
        ["--model-draft", drafter.replace("Q8_0", "BF16")],
        ["--spec-type", "ngram-mod"],
        ["--spec-draft-n-ubatch", "512"],
        ["--ubatch-size", "1024"],
        ["--parallel", "1"],
        ["-c", "32768"],
        ["--moe-cache-mib", "0"],
        ["--fit", "off"],
    ):
        assert run(extra) == (False, False), extra
    for change in ({"gpu_free_mib": (31000,)}, {"gpu_free_mib": (27088, 27088)}, {"n_gpus": 2}):
        assert run(**change) == (False, False), change
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert run() == (False, False)


@pytest.mark.parametrize(
    "total, planned, kept",
    [
        (32607, 978, 1170),
        (32760, 982, 1170),
        (32760, 2006, 2194),
        (34000, 1020, None),
        (40536, 1024, None),
    ],
)
def test_nemochonk_lends_only_with_the_reserve_of_a_32gb_card(
    tmp_path, linux, monkeypatch, total, planned, kept
):
    head, floor = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", lc._LM_GROW_FLOOR_ENV
    reads = (LEND, floor, head, "LLAMA_MTP_DRAFT_HEAD_EXTRA", *KEPT_LOGS)
    b = object.__new__(lc.LlamaCppBackend)
    b._architecture = "nemochonk"
    b._detected_gpu_free_mib, b._detected_gpu_total_mib = (27088,), (total,)
    b._mtp_draft_gpu_backend = lambda binary: "cuda"
    b._single_cuda_gpu_sm = lambda gpu: 120
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET", raising = False)
    cmd = [_build(tmp_path, {"libllama.so.1.1.1": reads})]
    cmd += ["-m", "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
    cmd += ["--model-draft", "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", *MTP, *CACHE]
    cmd += ["--parallel", "2", "-c", "487424", "--fit", "on", "--fit-target", str(planned)]
    cmd += ["--ubatch-size", "2048", "--spec-draft-n-ubatch", "256"]
    base = {"LLAMA_SHARE_COMPUTE_BUFFERS": "1"}
    env = b._pin_opt_in_spawn_env(cmd, base, (0,), user_args = ()) or base
    argv = b._cache_fit_target_spawn_argv(cmd, env, (0,), ())
    assert argv[argv.index("--fit-target") + 1] == str(kept or planned)
    assert (LEND in env, env.get(floor)) == ((True, "304") if kept else (False, None))
    assert (head in env) == (kept == 1170)
    for typed in ("8192", "20480"):
        monkeypatch.setenv(LEND, typed)
        env = b._pin_opt_in_spawn_env(cmd, {**base, LEND: typed}, (0,), user_args = ()) or {}
        assert head not in env


def test_nemochonk_prompts_use_the_lent_memory_where_that_was_timed(tmp_path, monkeypatch):
    lend, floor = "LLAMA_MOE_PROMPT_LEND", "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB"
    markers = ("LLAMA_KV_LEND", "KV lend: a MoE cache of ", "MoE cache kept (LLAMA_KV_LEND_KEEP)")
    new = _build(tmp_path, {"libllama.so.1.1.1": (*markers, lend, floor)})
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libllama.so.1.1.1": (*markers, lend)})
    model = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    drafter = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    plan = ["-m", model, "--model-draft", drafter, *MTP, *CACHE, "-c", "286720"]
    plan += ["--fit-target", "768", "--fit", "on", "--load-mode", "none", "--parallel", "2"]

    def run(
        extra = (),
        binary = new,
        ram = 57000,
        **change,
    ):
        env = {}
        monkeypatch.setattr(
            lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram)
        )
        card = {"gpu_free_mib": (15700,), "cuda_sm": 120}
        _run(binary, [*plan, *extra], env = env, arch = "nemochonk", **{**card, **change})
        assert env.get("LLAMA_KV_LEND") or change.get("gpu_free_mib")
        assert env.get(floor) == ("768" if lend in env else None)
        return lend in env

    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert run() and run(["--parallel", "1"]) and run(cuda_sm = 89)
    assert not run(["--parallel", "3"]) and not run(["--parallel", "4"])
    assert not run(cuda_sm = 75) and not run(cuda_sm = 86)
    assert not run(ram = 40 * 1024) and not run(ram = None)
    assert not run(["--load-mode", "mmap"])
    assert not run(gpu_free_mib = (23736,))
    assert not run(binary = old)
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_LEND", "off")
    assert not run()


def test_nemochonk_on_16gb_lends_nothing_beside_a_memory_setting_of_the_user(tmp_path, monkeypatch):
    names = ("LLAMA_KV_LEND", "LLAMA_MOE_PROMPT_LEND", "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK")
    markers = ("KV lend: a MoE cache of ", "MoE cache kept (LLAMA_KV_LEND_KEEP)")
    markers += ("LLAMA_MOE_PROMPT_LEND_FLOOR_MIB", "LLAMA_MTP_DRAFT_HEAD_EXTRA")
    binary = _build(tmp_path, {"libllama.so.1.1.1": (*names, *markers)})
    plan = [binary, "-m", "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "--model-draft"]
    plan += ["/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", *MTP, *CACHE, "-c", "286720"]
    plan += ["--fit", "on", "--load-mode", "none", "--parallel", "2"]

    def run(
        typed = (),
        as_auto = None,
        target = None,
        as_auto_draft = False,
        card = (16303, "NVIDIA GeForce RTX 5080"),
    ):
        backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
        backend._architecture = "nemochonk"
        backend._mtp_draft_gpu_backend = lambda _binary: "cuda"
        backend._detected_gpu_free_mib, backend._detected_gpu_total_mib = (15700,), (card[0],)
        backend._single_cuda_gpu_sm = lambda _gpu: 120
        backend._cuda_card_name = lambda _gpu: card[1]
        backend._as_auto_fit_target = as_auto
        backend._as_auto_draft_ubatch = as_auto_draft
        cmd = [*plan, "--fit-target", str(target or 512), *typed]
        env = backend._pin_opt_in_spawn_env(cmd, {}, (0,), user_args = list(typed)) or {}
        return tuple(name in env for name in names)

    for name in ("LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_SPEC_DRAFT_N_UBATCH"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 57000)
    )
    everything, nothing = (True, True, True), (False, False, False)
    assert run() == everything
    # Larger cards with as much left do not get the reserve, and no laptop was timed.
    for card in (
        (24564, "NVIDIA GeForce RTX 4090"),
        (32607, "NVIDIA GeForce RTX 5090"),
        (49140, "NVIDIA RTX 6000 Ada Generation"),
        (16303, "NVIDIA GeForce RTX 5080 Laptop GPU"),
    ):
        assert run(card = card) == nothing, card
    for typed in (
        ["--fit-target", "256"],
        ["-fitt", "512"],
        ["--fit-target", "768"],
        ["-fitt", "1024"],
    ):
        assert run(typed) == nothing, typed
    # Auto's plan in place of the typed values leaves them out of the arguments.
    assert run(as_auto = 512.0) == run(as_auto = 768.0, target = 768) == nothing
    monkeypatch.setenv("LLAMA_ARG_FIT_TARGET", "768")
    assert run() == nothing
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET")
    flag = "--spec-draft-n-ubatch"
    for typed in ([flag, "512"], [f"{flag}=256"], ["--spec_draft_n_ubatch", "128"]):
        assert run(typed) == nothing, typed
    assert run(as_auto_draft = True) == nothing
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "512")
    assert run() == nothing
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
    assert run() == everything
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert run() == nothing


def test_nemochonk_draft_head_on_the_measured_24gb_launch(tmp_path, monkeypatch):
    head, rows = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "LLAMA_MTP_DRAFT_HEAD_EXTRA"
    switch = "UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (head, rows)})
    model = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    drafter = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    plan = ["-m", model, "--model-draft", drafter, *MTP, *CACHE, "--load-mode", "none"]
    plan += ["--parallel", "2", "-c", "272384", "--ubatch-size", "1024"]
    plan += ["--fit-target", "1815", "--fit", "on"]
    lent = {"LLAMA_KV_LEND": "20480", "LLAMA_SHARE_COMPUTE_BUFFERS": "0"}

    def run(
        extra = (),
        env = lent,
        **change,
    ):
        card = {"gpu_free_mib": (23736,), "cuda_sm": 89, "cuda_name": "NVIDIA GeForce RTX 4090"}
        env = dict(env)
        _run(binary, [*plan, *extra], env = env, arch = "nemochonk", **{**card, **change})
        assert env.get(rows) == ("512" if head in env else None)
        return head in env

    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert run() and run(["-c", "284416"], gpu_free_mib = (24130,))
    for slots in ("1", "3", "4"):
        assert run(["--parallel", slots])
    # Other programs on the card: the shorter context of Auto.
    for free, ctx, on in ((17408, "77312", False), (17424, "77568", True), (22528, "234496", True)):
        assert run(["-c", ctx], gpu_free_mib = (free,)) is on, free
    assert not run(["-c", "65536"], gpu_free_mib = (20480,))
    # "on" must not reach what was not timed either.
    for value in (None, "on"):
        if value:
            monkeypatch.setenv(switch, value)
        assert run()
        for extra in (
            ["-m", model.replace("IQ2_XXS", "Q4_K_XL")],
            ["--model-draft", drafter.replace("Q8_0", "BF16")],
            ["--spec-type", "ngram-mod"],
            ["--spec-draft-n-max", "4"],
            ["--parallel", "5"],
            ["-c", "65536"],
            ["--ubatch-size", "2048"],
            ["--batch-size", "4096"],
            ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
            ["--fit-target", "736"],
            ["--fit-target", "2000"],
            ["--load-mode", "mmap"],
        ):
            assert not run(extra), (value, extra)
        for change in (
            {"cuda_sm": 86, "cuda_name": "NVIDIA GeForce RTX 3090"},
            {"cuda_name": "NVIDIA GeForce RTX 4090 D"},
            {"cuda_name": "NVIDIA RTX 4500 Ada Generation"},
            {"cuda_name": "Tesla L4"},
            {"cuda_name": None},
            {"gpu_free_mib": (15900,)},
            {"gpu_free_mib": (23736, 23736)},
            {"n_gpus": 2},
            {"env": {"LLAMA_SHARE_COMPUTE_BUFFERS": "0"}},
        ):
            assert not run(**change), (value, change)
    monkeypatch.setenv(switch, "0")
    assert not run()
    monkeypatch.delenv(switch)
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert not run()
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert not run()


def test_nemochonk_draft_head_stays_off_where_studio_lowers_the_micro_batch_of_a_typed_context(
    monkeypatch,
):
    seen = []
    monkeypatch.setattr(lc, "_pin_opt_in_env", lambda *a, rows, **kw: seen.append(rows) or [])
    backend = lc.LlamaCppBackend()
    backend._architecture = "nemochonk"
    backend._detected_gpu_total_mib = (24564,)
    cmd = ["llama-server", "-m", "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
    for lowered in (False, True):
        backend._nemochonk_ub_by_studio = lowered
        backend._pin_opt_in_spawn_env(cmd, {}, (0,))
    for when in (
        lc._nemochonk_draft_head_24gb,
        lc._nemochonk_draft_head_24gb_held,
        lc._nemochonk_gives_back_24gb,
    ):
        assert [any(r.when is when for r in rows) for rows in seen] == [True, False]


def test_nemochonk_on_a_shared_24gb_card_leaves_a_launch_set_by_hand_alone(monkeypatch):
    seen = []
    monkeypatch.setattr(lc, "_pin_opt_in_env", lambda *a, rows, **kw: seen.append(rows) or [])
    backend = lc.LlamaCppBackend()
    backend._architecture = "nemochonk"
    backend._detected_gpu_total_mib = (24564,)
    for by_hand in (False, True):
        backend._nemochonk_by_hand = by_hand
        backend._pin_opt_in_spawn_env(["llama-server", "-m", "/m/Nemo-UD-IQ2_XXS.gguf"], {}, (0,))
    held = (lc._nemochonk_lends_24gb_held, lc._nemochonk_draft_head_24gb_held)
    for when, stays in (*((w, False) for w in held), (lc._nemochonk_draft_head_24gb, True)):
        assert [any(r.when is when for r in rows) for rows in seen] == [True, stays]
    assert backend._nemochonk_held_total_mib() is None


def test_nemochonk_gives_the_context_memory_back_on_the_measured_24gb_launch(tmp_path, monkeypatch):
    keep, shrink, first = (
        "LLAMA_KV_LEND_KEEP",
        "LLAMA_KV_LEND_SHRINK",
        "LLAMA_KV_LEND_SHRINK_FIRST",
    )
    marker = lc._KV_LEND_KEEP_MARKER.decode()
    binary = _build(tmp_path, {"libllama.so.1.1.1": (keep, shrink, first, marker)})
    plan = ["-m", "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
    plan += ["--model-draft", "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", *MTP, *CACHE]
    plan += ["--load-mode", "none", "--parallel", "1", "-c", "441344", "--ubatch-size", "1024"]
    plan += ["--fit-target", "1815", "--fit", "on"]

    def run(extra = (), **change):
        card = {"gpu_free_mib": (23736,), "cuda_sm": 89, "cuda_name": "NVIDIA GeForce RTX 4090"}
        env = {"LLAMA_KV_LEND": "20480", "LLAMA_SHARE_COMPUTE_BUFFERS": "0"}
        _run(binary, [*plan, *extra], env = env, arch = "nemochonk", **{**card, **change})
        assert "LLAMA_KV_LEND_STEP" not in env
        return tuple(env.get(name) for name in (keep, shrink, first))

    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    nothing = (None, None, None)
    assert run() == ("2", "1", "1")
    for extra in (
        ["--parallel", "2"],
        ["--parallel", "4"],
        ["-c", "65536"],
        ["--fit-target", "736"],
    ):
        assert run(extra) == nothing, extra
    assert run(cuda_sm = 86, cuda_name = "NVIDIA GeForce RTX 3090") == nothing
    monkeypatch.setenv("UNSLOTH_KV_LEND_KEEP", "0")
    assert run() == nothing


def test_nemochonk_draft_head_on_a_spark_that_holds_the_model(tmp_path, monkeypatch):
    head, rows = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "LLAMA_MTP_DRAFT_HEAD_EXTRA"
    binary = _build(tmp_path, {"llama.dll": (head, rows)})
    model = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    drafter = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    whole = ["-m", model, "--model-draft", drafter, *MTP, "-ngl", "-1", "--fit", "off"]
    whole += ["--parallel", "4", "-c", "751872"]
    spark = {"arch": "nemochonk", "backend": "unified", "cuda_sm": 121}
    given = ([head], {head: "1", rows: "512"})
    off = ([], {})

    def host(system, machine):
        monkeypatch.setattr(lc.sys, "platform", system)
        monkeypatch.setattr(lc.platform, "machine", lambda: machine)

    for system, machine in (("win32", "ARM64"), ("linux", "aarch64")):
        host(system, machine)
        assert _run(binary, whole, **spark) == given
        for value in ("auto", "on"):
            monkeypatch.setenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD", value)
            for args in (
                [a.replace("IQ2_XXS", "Q4_K_XL") for a in whole],
                [a.replace("Q8_0", "BF16") for a in whole],
                [*whole, "--spec-draft-n-max", "3"],
                [*whole, "--spec-type", "ngram-mod"],
                [*whole, "-ngl", "20"],
                [*whole, "--fit", "on"],
            ):
                assert _run(binary, args, **spark) == off, (value, args)
            for other in ({"cuda_sm": 120}, {"cuda_sm": None}, {"backend": "rocm"}):
                assert _run(binary, whole, **{**spark, **other}) == off, (value, other)
        monkeypatch.setenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD", "off")
        assert _run(binary, whole, **spark) == off
        monkeypatch.delenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD")
    for system, machine in (("darwin", "arm64"), ("linux", "x86_64"), ("win32", "AMD64")):
        host(system, machine)
        assert _run(binary, whole, **spark) == off


NEMOCHONK_JOINS = tuple(
    "GGML_CUDA_" + name
    for name in ("HC_STREAMS", "SOFTCAP_RELU_SQR", "GDP_INPUTS", "GDP_OUTPUT", "GDP_CONCAT")
)
# Older builds read the first two as well, but only for Qwen4.
NEMOCHONK_OLD_JOINS = (
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_CUDA_MOE_MISS_STREAM",
    "LLAMA_NEMOCHONK_PENDING_FIRST",
)


@pytest.mark.parametrize("card", ("4090", "5090", "R9700"))
def test_nemochonk_joins_its_small_kernels_on_the_measured_cards(tmp_path, monkeypatch, card):
    model = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    base = ["-m", model, "--model-draft", "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", *MTP]
    kw, start = {"arch": "nemochonk", "cuda_name": f"NVIDIA GeForce RTX {card}"}, {}
    if card == "4090":
        plan = [*base, *CACHE, "--load-mode", "none", "--parallel", "2", "-c", "284416"]
        plan += ["--ubatch-size", "1024", "--fit-target", "1815", "--fit", "on"]
        kw |= {"gpu_free_mib": (24130,), "cuda_sm": 89}
        start = {"LLAMA_KV_LEND": "20480", "LLAMA_SHARE_COMPUTE_BUFFERS": "0"}
        want = {*NEMOCHONK_JOINS, *NEMOCHONK_OLD_JOINS}
    else:
        plan = [*base, "-ngl", "-1", "--fit", "off", "--parallel", "4", "-c", "108544"]
        kw |= {"gpu_free_mib": (32100,), "cuda_sm": 120}
        want = {
            *NEMOCHONK_JOINS,
            "GGML_CUDA_GET_ROWS_JOIN",
            "LLAMA_NEMOCHONK_PENDING_FIRST",
            "GGML_CUDA_JOIN_PROMPTS",
        }
        if card == "R9700":
            kw = {
                **kw,
                "backend": "rocm",
                "hip_arch": "gfx1201",
                "cuda_sm": None,
                "cuda_name": None,
            }
            want = set(NEMOCHONK_JOINS)
    lib = "libggml-hip.so" if card == "R9700" else "libggml-cuda.so"
    llama = {"libllama.so": NEMOCHONK_OLD_JOINS[2:]}

    def joins(
        build,
        extra = (),
        env = start,
        **change,
    ):
        env = _run(build, [*plan, *extra], env = dict(env), **{**kw, **change})[1]
        names = (*NEMOCHONK_JOINS, *NEMOCHONK_OLD_JOINS, "GGML_CUDA_JOIN_PROMPTS")
        return {name for name in names if env.get(name) == "1"}

    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    new = _build(tmp_path / "new", {lib: (*NEMOCHONK_JOINS, *NEMOCHONK_OLD_JOINS[:2]), **llama})
    old = _build(tmp_path / "old", {lib: NEMOCHONK_OLD_JOINS[:2], **llama})
    switch = "UNSLOTH_NEMOCHONK_STEP_KERNELS"
    assert joins(new) == want
    assert joins(old) == set()  # a llama.cpp without the new kernels keeps its launch
    assert joins(new, env = {**start, "GGML_CUDA_GDP_CONCAT": "0"}) == want - {"GGML_CUDA_GDP_CONCAT"}
    if card != "R9700":
        monkeypatch.setenv(switch, "on")  # adds no launch that was not timed
        for change in (
            {"cuda_name": "NVIDIA GeForce RTX 3090", "cuda_sm": 86},
            {"cuda_name": f"NVIDIA GeForce RTX {card} D"},
            {"cuda_name": None},
            {"gpu_free_mib": (16000,)},
            {"n_gpus": 2},
        ):
            assert joins(new, **change) == set(), change
        monkeypatch.delenv(switch)
    for extra in (
        ["-m", model.replace("IQ2_XXS", "Q4_K_XL")],
        ["--spec-draft-n-max", "4"],
        ["--spec-type", "ngram-mod"],
    ):
        assert joins(new, extra) == set(), extra
    assert not joins(new, arch = "qwen4exp") & set(NEMOCHONK_JOINS)
    monkeypatch.setenv(switch, "0")
    assert joins(new) == set()
    monkeypatch.delenv(switch)
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert joins(new) == set()


def test_nemochonk_joins_its_small_kernels_only_as_auto_plans_the_launch(monkeypatch):
    seen = []
    monkeypatch.setattr(lc, "_pin_opt_in_env", lambda *a, rows, **kw: seen.append(rows) or [])
    backend = lc.LlamaCppBackend()
    backend._architecture = "nemochonk"
    cmd = ["llama-server", "-m", "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
    switch = "UNSLOTH_NEMOCHONK_STEP_KERNELS"
    for by_hand, value in ((False, ""), (True, ""), (True, "on")):
        backend._set_by_hand = by_hand
        monkeypatch.setenv(switch, value)
        backend._pin_opt_in_spawn_env(cmd, {}, (0,))
    assert [any(r.switch == switch for r in rows) for rows in seen] == [True, False, True]


def test_nemochonk_draft_head_on_the_measured_plans_for_32gb(tmp_path, monkeypatch):
    mapped, head = "LLAMA_MOE_CACHE_INGRAPH_MAPPED", "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK"
    rows, share = "LLAMA_MTP_DRAFT_HEAD_EXTRA", "LLAMA_SHARE_COMPUTE_BUFFERS"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (mapped, head, rows)})
    plan = [*MTP, *CACHE]

    def run(
        args = plan,
        shared = "1",
        free = (30991,),
        binary = binary,
        **kw,
    ):
        env = {share: shared, **kw.pop("env", {})}
        return _run(binary, args, env = env, arch = "nemochonk", gpu_free_mib = free, **kw)

    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert run() == ([mapped, head], {share: "1", mapped: "1", head: "1", rows: "512"})
    # 128 GB of RAM: the experts are loaded, not mapped
    pinned = [*plan, "--load-mode", "none"]
    assert run(pinned) == ([head], {share: "1", head: "1", rows: "512"})
    assert run([*MTP, "--moe-cache-mib", "8704", "--load-mode", "none"])[0] == []
    assert run(pinned, shared = "0")[0] == run([*CACHE, "--load-mode", "none"])[0] == []
    assert run(shared = "0")[0] == run(CACHE)[0] == [mapped]
    for free in ((24100,), (28672,), (33793,), (30991, 30991), None):
        assert run(free = free)[0] == [mapped], free
    assert run(n_gpus = 2)[0] == run(backend = "rocm")[0] == []
    done, env = run(env = {rows: "0"})
    assert head in done and env[rows] == "0"
    assert run(env = {head: "0"})[1][head] == "0"
    early = tmp_path / "early"
    early.mkdir()
    assert run(binary = _build(early, {"libllama.so.1.1.1": (mapped, head)}))[0] == [mapped]
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD", "0")
    assert run()[0] == [mapped]
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD")
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert run()[0] == [mapped]
    monkeypatch.setattr(lc, "_x86_64_linux_or_windows", lambda: True)
    assert run()[0] == [mapped]
    assert run(pinned) == ([head], {share: "1", head: "1", rows: "512"})


STRIDE, LM_BATCH = "LLAMA_MOE_LAYER_MAJOR_STRIDE", "LLAMA_MOE_LAYER_MAJOR_BATCH"


def test_nemochonk_prompt_groups_where_the_ubatch_does_not_divide_the_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    binary = _build(tmp_path, {"libllama-common.so.1.1.1": (STRIDE,)})
    card = {"arch": "nemochonk", "gpu_free_mib": (30991,)}
    plan = ["--ubatch-size", "1536", *CACHE]
    on = {STRIDE: "1", LM_BATCH: "8192"}
    for args in (plan, [*plan, "-b", "2048"], [*plan, *MTP]):
        assert _run(binary, args, **card) == ([STRIDE], on), args
    log = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}
    assert _run(binary, plan, env = dict(log), **card) == ([STRIDE], {**log, **on})
    # llama.cpp groups these itself, or runs without the Auto cache
    for args in (["-ub", "1024"], ["-ub", "2048"], ["-ub", "1536", "-b", "3072"], ["-ub", "x"], []):
        assert _run(binary, [*args, *CACHE], **card) == ([], {}), args
    for args in (plan[:2], [*plan[:2], "--moe-cache-mib", "8704"]):
        assert _run(binary, args, **card) == ([], {}), args
    for other in (
        {**card, "arch": "qwen4exp"},
        {**card, "backend": "rocm"},
        {**card, "n_gpus": 2},
        {**card, "gpu_free_mib": (23400,)},
        {**card, "gpu_free_mib": None},
    ):
        assert _run(binary, plan, **other) == ([], {}), other
    for env in ({LM_BATCH: "4096"}, {"LLAMA_MOE_LAYER_MAJOR": "0"}, {STRIDE: "0"}):
        assert _run(binary, plan, env = dict(env), **card) == ([], env)
    for switch in ("UNSLOTH_MOE_PROMPT_GROUP_STRIDE", "UNSLOTH_MOE_GROUPS"):
        monkeypatch.setenv(switch, "0")
        assert _run(binary, plan, **card) == ([], {}), switch
        monkeypatch.delenv(switch)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc, "_x86_64_linux_or_windows", lambda: True)
    pinned = [*plan, "--load-mode", "none"]
    assert _run(binary, plan, **card) == ([], {})
    assert _run(binary, pinned, **card) == ([STRIDE], on)
    monkeypatch.setattr(lc, "_x86_64_linux_or_windows", lambda: False)
    assert _run(binary, pinned, **card) == ([], {})


def test_nemochonk_reads_long_prompts_in_one_pass_on_the_measured_launch_only(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    name, member = "LLAMA_PROMPT_ONE_PASS_MIN", "LLAMA_MOE_PROMPT_BY_MEMBER"
    reads = (name, member, "LLAMA_BATCH_CUTS_BALANCE")
    binary = _build(tmp_path, {"libllama.so.1.1.1": reads})
    model = "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
    plan = ["-m", model, "--ubatch-size", "1024", "--fit", "on", *CACHE, *MTP]
    plan += ["--fit-target", "1815", "--load-mode", "none"]
    lent = {"LLAMA_KV_LEND": "20480"}
    card = {"arch": "nemochonk", "gpu_free_mib": (24092,), "cuda_sm": 86}
    on = {
        **lent,
        name: "12000",
        "LLAMA_SERVER_CKPT_INCALL": "1",
        "LLAMA_MOE_PROMPT_LEND": "1",
        member: "1",
        LM_BATCH: "8192",
        "LLAMA_BATCH_CUTS_BALANCE": "0",
        "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "576",
    }
    for args in (plan, [*plan, "-b", "2048"]):
        assert _run(binary, args, env = dict(lent), **card) == ([name], on), args
    for args in (
        [*plan, "-ub", "2048"],
        [*plan, "-b", "4096"],
        [*plan, "--fit", "off"],
        [*plan, "--moe-cache-mib", "8704"],
        [*plan, "--fit-target", "1024"],
        [a for a in plan if a not in ("--fit-target", "1815")],
        [*plan, "-m", model.replace("Q4_K_XL", "IQ3_XXS")],
        plan[:-2],  # 64 GB of RAM: the experts stay mapped from the file
        [a for a in plan if a not in MTP],
    ):
        assert _run(binary, args, env = dict(lent), **card) == ([], lent), args
    for other in (
        {"arch": "qwen4exp"},
        {"backend": "rocm"},
        {"n_gpus": 2},
        {"gpu_free_mib": (15900,)},
        {"gpu_free_mib": (30991,)},
        {"gpu_free_mib": None},
        {"cuda_sm": 89},
        {"cuda_sm": None},
    ):
        assert _run(binary, plan, env = dict(lent), **{**card, **other}) == ([], lent), other
    for typed in ({name: "0"}, {member: "0"}, {LM_BATCH: "4096"}, {"LLAMA_ARG_BATCH": "2048"}):
        assert _run(binary, plan, env = {**lent, **typed}, **card) == ([], {**lent, **typed})
    bare = [a for a in plan if a not in ("--fit-target", "1815")]
    small = {**lent, "LLAMA_ARG_FIT_TARGET": "512"}
    assert _run(binary, bare, env = dict(small), **card) == ([], small)
    assert _run(binary, plan, **card) == ([], {})
    for switch in ("UNSLOTH_MOE_PROMPT_ONE_PASS", "UNSLOTH_MOE_GROUPS"):
        monkeypatch.setenv(switch, "0")
        assert _run(binary, plan, env = dict(lent), **card) == ([], lent), switch
        monkeypatch.delenv(switch)
    for i, lost in enumerate(reads):
        (folder := tmp_path / str(i)).mkdir()
        old = _build(folder, {"libllama.so.1.1.1": [r for r in reads if r != lost]})
        assert _run(old, plan, env = dict(lent), **card) == ([], lent), lost
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _run(binary, plan, env = dict(lent), **card) == ([], lent)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert _run(binary, plan, env = dict(lent), **card) == ([], lent)


def test_gemma4_12gb_prompt_groups_on_the_lending_launch_only(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, {"libllama-common.so.1.1.1": (STRIDE,)})
    lent = {"LLAMA_KV_LEND": "8192", "LLAMA_KV_LEND_KEEP": "2"}

    def groups(
        ub = "1536",
        extra = (),
        env = lent,
        model = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        draft = MTP,
        free = (11278,),
        **kw,
    ):
        args = ["-m", model, "--ubatch-size", ub, "--parallel", "1", *CACHE, *draft, *extra]
        got = _run(binary, args, env = dict(env), arch = "gemma4", gpu_free_mib = free, **kw)[1]
        return got.get(STRIDE), got.get(LM_BATCH), got.get("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB")

    assert groups() == groups(extra = ["-b", "2048"]) == ("all", "4096", "288")
    none = (None, None, None)
    assert groups(ub = "2048") == groups(extra = ["-b", "3072"]) == none
    assert groups(ub = "1120", free = (11100,)) == groups()
    assert groups(extra = ["--parallel", "4"]) == groups(extra = ["--fit", "off"]) == none
    assert groups(env = {}) == groups(env = {**lent, "LLAMA_KV_LEND_KEEP": "0"}) == none
    assert groups(model = "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf") == none
    assert groups(free = (9680,)) == groups(free = (15900,)) == groups(free = None) == none
    assert groups(backend = "rocm") == groups(n_gpus = 2) == none
    assert groups(draft = ()) == none
    assert groups(env = {**lent, LM_BATCH: "2048"}) == (None, "2048", None)
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_GROUP_STRIDE", "0")
    assert groups() == none
    monkeypatch.delenv("UNSLOTH_MOE_PROMPT_GROUP_STRIDE")
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert groups() == none


def test_nemochonk_prompt_groups_need_a_build_that_reads_the_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    binary = _build(tmp_path, {"libllama-common.so.1.1.1": (LM_BATCH,)})
    args = ["-ub", "1536", *CACHE]
    assert _run(binary, args, arch = "nemochonk", gpu_free_mib = (30991,)) == ([], {})


def test_q35_order_dense_qwen35_on_one_cuda_gpu(tmp_path, monkeypatch):
    binary = _build(tmp_path, NEW_LIBS)
    assert _run(binary, [], arch = "qwen35") == ([Q35], {Q35: "1"})
    for arch in ("qwen35moe", "qwen4exp", "gemma4"):
        assert Q35 not in _run(binary, [], arch = arch)[0]
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert _run(binary, [], arch = "qwen35", backend = backend) == ([], {})
    assert _run(binary, [], arch = "qwen35", n_gpus = 2) == ([], {})
    stock = tmp_path / "stock"
    stock.mkdir()
    assert _run(_build(stock), [], arch = "qwen35") == ([], {})
    for value in ("0", "", "1"):
        assert _run(binary, [], env = {Q35: value}, arch = "qwen35") == ([], {Q35: value})
    monkeypatch.setenv("UNSLOTH_Q35_ORDER", "off")
    assert _run(binary, [], arch = "qwen35") == ([], {})


TAIL = "LLAMA_SERVER_LM_TAIL_MERGE"


def _server_build(
    tmp_path: Path,
    keys,
    name = "llama-server",
) -> str:
    _build(tmp_path, {})
    server = tmp_path / name
    server.write_bytes(
        b"\x7fELF" + b"\0" * 32 + b"".join(k.encode() + b"\0" for k in keys) + b"\0" * 32
    )
    return str(server)


@pytest.mark.parametrize("arch", ["nemochonk", "qwen4exp", "gemma4", "llama"])
def test_tail_merge_any_model_on_one_cuda_gpu(tmp_path, arch):
    assert _run(_server_build(tmp_path, (TAIL,)), [*MTP, *CACHE], arch = arch) == (
        [TAIL],
        {TAIL: "1"},
    )


def test_tail_merge_in_the_server_impl_library(tmp_path):
    binary = _build(tmp_path, {"libllama-server-impl.so": (TAIL,)})
    assert _run(binary, [], arch = "nemochonk") == ([TAIL], {TAIL: "1"})


def test_tail_merge_gates(tmp_path, monkeypatch):
    binary = _server_build(tmp_path, (TAIL,))
    stock = tmp_path / "stock"
    stock.mkdir()
    assert _run(_server_build(stock, ("LLAMA_SERVER_CKPT_TAIL_FUSE",)), [], arch = "nemochonk") == (
        [],
        {},
    )
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert _run(binary, [], arch = "nemochonk", backend = backend) == ([], {})
    assert _run(binary, CACHE, arch = "qwen4exp", backend = "rocm") == ([TAIL], {TAIL: "1"})
    assert _run(binary, [], arch = "qwen4exp", backend = "rocm") == ([], {})
    assert _run(binary, ["--moe-cache-mib", "0"], arch = "qwen4exp", backend = "rocm") == ([], {})
    for arch in ("gemma4", "nemochonk", "inkling2"):
        assert _run(binary, CACHE, arch = arch, backend = "rocm") == ([], {})
    for backend in ("vulkan", "metal", "cpu"):
        assert _run(binary, CACHE, arch = "qwen4exp", backend = backend) == ([], {})
    assert _run(binary, CACHE, arch = "qwen4exp", backend = "rocm", n_gpus = 2) == ([], {})
    assert _run(binary, [*CACHE, "-ngl", "0"], arch = "qwen4exp", backend = "rocm") == ([], {})
    assert _run(binary, [], arch = "nemochonk", n_gpus = 2) == ([], {})
    for value in ("0", "", "2"):
        assert _run(binary, [], env = {TAIL: value}, arch = "nemochonk") == ([], {TAIL: value})
    monkeypatch.setenv("UNSLOTH_SERVER_LM_TAIL_MERGE", "off")
    assert _run(binary, [], arch = "nemochonk") == ([], {})
    assert _run(binary, CACHE, arch = "qwen4exp", backend = "rocm") == ([], {})


HIP_DOWN_DMA = "LLAMA_HIP_PROMPT_DOWN_DMA"
EARLY_RES = "LLAMA_MOE_CACHE_EARLY_RESIDENT"
EARLY_MARK = "LLAMA_MOE_CACHE_EARLY_SCOPE"
FA_TILES = "GGML_CPU_FA_QUERY_TILES"
FA_PACK8 = "GGML_CPU_FA_PACK_K8"
REPACK_MMID = "GGML_CPU_REPACK_MMID_GEMM"


def _experts(
    up,
    gate,
    down,
    block = 0,
):
    return tuple(
        (f"blk.{block}.ffn_{role}_exps.weight", t)
        for role, t in (("up", up), ("gate", gate), ("down", down))
    )


def test_hip_prompt_down_dma_rocm_qwen4_spilled_only(tmp_path, monkeypatch):
    binary = _build(tmp_path, {"libllama.so.1.1.1": (HIP_DOWN_DMA,)})
    model = _gguf(tmp_path / "q4.gguf", _experts(Q4_K, Q4_K, Q6_K))
    cache = [*CACHE, "-m", model]
    assert _run(binary, cache, arch = "qwen4exp", backend = "rocm") == (
        [HIP_DOWN_DMA],
        {HIP_DOWN_DMA: "1"},
    )
    assert _run(
        binary,
        ["-m", model],
        env = {"LLAMA_ARG_MOE_CACHE_MIB": "6873"},
        arch = "qwen4exp",
        backend = "rocm",
    )[0] == [HIP_DOWN_DMA]
    for args, extra_env in (
        (["-m", model], {}),
        (["-m", model, "--moe-cache-mib", "0"], {}),
        ([*cache, "--load-mode", "dio"], {}),
        (cache, {"LLAMA_ARG_LOAD_MODE": "dio"}),
        (cache, {"LLAMA_MOE_CACHE_DIRECT_IO": "1"}),
    ):
        assert _run(binary, args, env = dict(extra_env), arch = "qwen4exp", backend = "rocm")[0] == []
    for arch in ("gemma4", "inkling2", "nemochonk"):
        assert _run(binary, cache, arch = arch, backend = "rocm") == ([], {})
    for backend in ("cuda", "vulkan", "metal", "cpu"):
        assert _run(binary, cache, arch = "qwen4exp", backend = backend) == ([], {})
    assert _run(binary, cache, arch = "qwen4exp", backend = "rocm", n_gpus = 2) == ([], {})
    for value in ("0", "", "1"):
        assert _run(binary, cache, env = {HIP_DOWN_DMA: value}, arch = "qwen4exp", backend = "rocm") == (
            [],
            {HIP_DOWN_DMA: value},
        )
    monkeypatch.setenv("UNSLOTH_HIP_PROMPT_DOWN_DMA", "off")
    assert _run(binary, cache, arch = "qwen4exp", backend = "rocm") == ([], {})
    monkeypatch.setenv("UNSLOTH_HIP_PROMPT_DOWN_DMA", "on")
    assert _run(binary, cache, arch = "qwen4exp", backend = "rocm", n_gpus = 2)[0] == [HIP_DOWN_DMA]


def test_hip_prompt_down_dma_needs_a_layer_of_supported_expert_types(tmp_path, monkeypatch):
    binary = _build(tmp_path, {"libllama.so.1.1.1": (HIP_DOWN_DMA,)})

    def _set(name, tensors):
        model = _gguf(tmp_path / name, tensors)
        return _run(binary, [*CACHE, "-m", model], arch = "qwen4exp", backend = "rocm")[0] != []

    dense = (("blk.0.ffn_up.weight", Q4_K), ("blk.0.ffn_down.weight", Q6_K))
    for i, (types, want) in enumerate(
        (
            ((Q4_K, Q4_K, Q5_K), True),
            ((Q5_K, Q4_K, Q6_K), True),
            ((Q4_K, Q4_K, Q4_K), False),
            ((Q6_K, Q4_K, Q6_K), False),
            ((Q4_K, Q6_K, Q6_K), False),
            ((IQ3_XXS, IQ3_XXS, Q5_K), False),
            ((Q8_0, Q8_0, Q8_0), False),
        )
    ):
        assert _set(f"{i}.gguf", (*_experts(*types), *dense)) is want, types
    iq3 = _experts(IQ3_XXS, IQ3_XXS, IQ3_XXS)
    assert _set("one_layer.gguf", (*iq3, *_experts(Q4_K, Q4_K, Q6_K, block = 1)))
    assert not _set(
        "apart.gguf",
        (*_experts(Q4_K, Q4_K, IQ3_XXS), *_experts(IQ3_XXS, IQ3_XXS, Q6_K, block = 1)),
    )
    q4 = _experts(Q4_K, Q4_K, Q6_K)
    _gguf(tmp_path / "S-00002-of-00002.gguf", q4[2:], arch = "")
    assert _set("S-00001-of-00002.gguf", q4[:2])
    (tmp_path / "S-00002-of-00002.gguf").unlink()
    assert not _set("S-00001-of-00002.gguf", q4[:2])
    monkeypatch.setenv("UNSLOTH_HIP_PROMPT_DOWN_DMA", "on")
    assert not _set("on.gguf", iq3)


HIP_MULTI = "GGML_HIP_MMVQ_MULTI"
HIP_UNROLL = "GGML_HIP_MMVQ_DENSE_UNROLL"


def test_hip_mmvq_dense_mtp_on_one_rdna4_card_only(tmp_path, monkeypatch):
    binary = _build(tmp_path, {"libggml-hip.so": (HIP_MULTI, HIP_UNROLL)})
    q4 = {"arch": "qwen4exp", "backend": "rocm"}
    on = ([HIP_MULTI, HIP_UNROLL], {HIP_MULTI: "1", HIP_UNROLL: "8"})
    for gfx in ("gfx1201", "GFX1201:sramecc-", lambda: "gfx1201"):
        for args in (MTP, [*MTP, *CACHE]):
            assert _run(binary, args, hip_arch = gfx, **q4) == on
            assert _run(binary, args, arch = "gemma4", backend = "rocm", hip_arch = gfx) == on
    for args in (MTP, [*MTP, *CACHE]):
        assert _run(binary, args, hip_arch = "gfx1200", **q4) == ([HIP_UNROLL], {HIP_UNROLL: "8"})
    for value in ("", "4"):
        assert _run(binary, MTP, env = {HIP_UNROLL: value}, hip_arch = "gfx1200", **q4) == (
            [],
            {HIP_UNROLL: value},
        )
    assert _run(binary, CACHE, hip_arch = "gfx1200", **q4) == ([], {})
    assert _run(binary, MTP, arch = "gemma4", backend = "rocm", hip_arch = "gfx1200") == ([], {})
    for gfx in ("gfx1100", "gfx1151", "gfx1030", "", None, lambda: None):
        assert _run(binary, MTP, hip_arch = gfx, **q4) == ([], {})
    for args in ([], CACHE, DFLASH, DSPARK, [*MTP, "-ngl", "0"]):
        assert _run(binary, args, hip_arch = "gfx1201", **q4) == ([], {})
    for arch in ("inkling2", "nemochonk", "llama"):
        assert _run(binary, MTP, arch = arch, backend = "rocm", hip_arch = "gfx1201") == ([], {})
    for backend in ("cuda", "vulkan", "unified", "cpu", "unknown"):
        assert _run(binary, MTP, arch = "qwen4exp", backend = backend, hip_arch = "gfx1201") == ([], {})
    assert _run(binary, MTP, hip_arch = "gfx1201", n_gpus = 2, **q4) == ([], {})
    for value in ("0", "", "1"):
        done, env = _run(binary, MTP, env = {HIP_MULTI: value}, hip_arch = "gfx1201", **q4)
        assert done == [HIP_UNROLL] and env == {HIP_MULTI: value, HIP_UNROLL: "8"}
    monkeypatch.setenv("UNSLOTH_HIP_MMVQ_MULTI", "off")
    assert _run(binary, MTP, hip_arch = "gfx1201", **q4) == ([HIP_UNROLL], {HIP_UNROLL: "8"})
    monkeypatch.setenv("UNSLOTH_HIP_MMVQ_DENSE_UNROLL", "off")
    assert _run(binary, MTP, hip_arch = "gfx1201", **q4) == ([], {})
    for name in ("UNSLOTH_HIP_MMVQ_MULTI", "UNSLOTH_HIP_MMVQ_DENSE_UNROLL"):
        monkeypatch.setenv(name, "on")
    assert _run(binary, MTP, hip_arch = "gfx1151", **q4) == on
    assert _run(binary, [], hip_arch = "gfx1201", **q4) == ([], {})


STEP_FUSE = ("GGML_HIP_STEP_FUSE", "LLAMA_RS_PENDING_FIRST", "GGML_CUDA_GET_ROWS_JOIN")


def test_hip_step_fuse_on_an_r9700_that_holds_the_whole_qwen4(tmp_path, monkeypatch):
    machine = ["x86_64"]
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: machine[0])
    libs = {"libggml-hip.so": (STEP_FUSE[0], STEP_FUSE[2]), "libllama.so": (STEP_FUSE[1],)}
    binary = _build(tmp_path, libs)
    file = ["-m", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]
    gpu = [*file, "-ngl", "-1", "--fit", "off"]
    whole = [*gpu, *MTP]
    r9700 = {"arch": "qwen4exp", "backend": "rocm", "hip_arch": "gfx1201", "gpu_free_mib": (32554,)}
    off = ([], {})
    assert _run(binary, whole, **r9700) == (list(STEP_FUSE), dict.fromkeys(STEP_FUSE, "1"))
    other_file = [a.replace("Q4_K_XL", "IQ3_XXS") for a in whole]
    for args in ([*file, *MTP], gpu, [*gpu, *DFLASH], [*whole, "-ngl", "0"], other_file):
        assert _run(binary, args, **r9700) == off, args
    for other in (
        *({"hip_arch": gfx} for gfx in ("gfx1200", "gfx1100", "gfx1150", "gfx1030", "", None)),
        *({"arch": arch} for arch in ("gemma4", "inkling2", "nemochonk", "qwen35")),
        *({"backend": b} for b in ("cuda", "vulkan", "unified", "cpu", "unknown")),
        *({"gpu_free_mib": free} for free in ((16100,), None)),
        {"n_gpus": 2},
    ):
        assert _run(binary, whole, **{**r9700, **other}) == off, other
    machine[0] = "aarch64"
    assert _run(binary, whole, **r9700) == off
    machine[0] = "x86_64"
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, whole, **r9700) == off
    monkeypatch.setattr(lc.sys, "platform", "linux")
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libggml-hip.so": STEP_FUSE[2:], "libllama.so": STEP_FUSE[1:2]})
    assert _run(old, whole, **r9700) == off
    assert _run(binary, whole, env = {STEP_FUSE[0]: "0"}, **r9700) == ([], {STEP_FUSE[0]: "0"})
    monkeypatch.setenv("UNSLOTH_HIP_STEP_FUSE", "off")
    assert _run(binary, whole, **r9700) == off


THIRD_DRAFT = "LLAMA_MTP_P_CUM"
R9700 = {"arch": "qwen4exp", "backend": "rocm", "hip_arch": "gfx1201", "gpu_free_mib": (32554,)}
MTP3 = ["-m", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "-ngl", "-1", "--fit", "off"]
MTP3 += ["--parallel", "1", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]


def _third_draft_build(path, *common):
    path.mkdir(exist_ok = True)
    hip = {"libggml-hip.so": (STEP_FUSE[0], STEP_FUSE[2]), "libllama.so": (STEP_FUSE[1],)}
    return _build(path, {**hip, "libllama-common.so.1.2.0": common})


def test_third_draft_only_when_sure_on_an_r9700(tmp_path, linux, monkeypatch):
    binary = _third_draft_build(tmp_path / "new", THIRD_DRAFT)
    done, env = _run(binary, MTP3, **R9700)
    assert done == [*STEP_FUSE, THIRD_DRAFT] and env[THIRD_DRAFT] == "2:1e-6,3:0.8"

    def value(
        args = MTP3,
        lib = binary,
        env = None,
        **card,
    ):
        return _run(lib, args, env = env, **{**R9700, **card})[1].get(THIRD_DRAFT)

    for args in (
        [*MTP3, "--spec-draft-n-max", "2"],
        [*MTP3, "--spec-draft-n-max", "4"],
        [*MTP3, "--parallel", "2"],
        [*MTP3, "--spec-type", "ngram-mod"],
        [*MTP3, "--spec-draft-adaptive"],
        [*MTP3, "-ngl", "20"],
        [*MTP3, "--moe-cache-mib", "9000"],
        [a.replace("UD-Q4_K_XL", "UD-Q4_K_M") for a in MTP3],
    ):
        assert value(args) is None, args
    for card in (
        *({"hip_arch": gfx} for gfx in ("gfx1200", "gfx1100", "gfx1151", "", None)),
        *({"backend": b} for b in ("cuda", "vulkan", "unified", "cpu")),
        *({"gpu_free_mib": free} for free in ((16100,), None)),
        {"arch": "nemochonk"},
        {"n_gpus": 2},
    ):
        assert value(**card) is None, card
    assert value(lib = _third_draft_build(tmp_path / "old", "LLAMA_MTP_P_CUMULATIVE")) is None
    assert value(env = {THIRD_DRAFT: "0"}) == "0"
    for switch in ("UNSLOTH_MTP_THIRD_DRAFT", "UNSLOTH_HIP_STEP_FUSE"):
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            assert value() is None, switch
    monkeypatch.setattr(sys, "platform", "win32")
    assert value() is None


@pytest.mark.parametrize(
    "asked, user_args, model, on",
    [
        (None, (), "qwen4", True),
        (3, (), "qwen4", False),
        (None, ("--spec-draft-n-max", "3"), "qwen4", False),
        (None, (), "flash-next", False),
    ],
)
def test_a_typed_draft_count_and_flash_next_keep_every_third_draft(
    tmp_path, linux, monkeypatch, asked, user_args, model, on
):
    b = object.__new__(lc.LlamaCppBackend)
    b._architecture, b._spec_draft_n_max, b._detected_gpu_free_mib = "qwen4exp", asked, (32554,)
    backend = lc.LlamaCppBackend
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda self, binary = None: "rocm")
    monkeypatch.setattr(b, "_is_qwen4_model", lambda path = None: model == "qwen4")
    seen = []
    monkeypatch.setattr(lc, "_pin_opt_in_env", lambda *a, rows = (), **kw: seen.extend(rows) or [])
    cmd = [_third_draft_build(tmp_path / "new", THIRD_DRAFT), *MTP3]
    b._pin_opt_in_spawn_env(cmd, {}, (0,), cpu_only = False, no_gpu = False, user_args = user_args)
    assert (THIRD_DRAFT in {row.env for row in seen}) is on


def test_nemochonk_writing_set_on_an_r9700_that_holds_it(tmp_path, monkeypatch):
    head, rows = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "LLAMA_MTP_DRAFT_HEAD_EXTRA"
    multi, wide = "GGML_HIP_MMVQ_MULTI", "GGML_HIP_MMVQ_WIDE"
    hip = (multi, "GGML_HIP_MMVQ_DENSE_UNROLL", STEP_FUSE[0], STEP_FUSE[2], wide)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    binary = _build(tmp_path, {"libggml-hip.so": hip, "libllama.so": (STEP_FUSE[1], head, rows)})
    model = ["-m", "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
    drafter = ["--model-draft", "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"]
    gpu = [*model, *drafter, "-ngl", "-1", "--fit", "off", "--parallel", "4", "-c", "157440"]
    whole = [*gpu, *MTP]
    r9700 = {
        "arch": "nemochonk",
        "backend": "rocm",
        "hip_arch": "gfx1201",
        "gpu_free_mib": (32554,),
    }
    done, env = _run(binary, whole, **r9700)
    assert done == [head, wide, multi, "GGML_HIP_MMVQ_DENSE_UNROLL", *STEP_FUSE]
    assert env == {**dict.fromkeys(done, "1"), "GGML_HIP_MMVQ_DENSE_UNROLL": "8", rows: "512"}
    off = ([], {})
    three = [*gpu, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    other_file = [a.replace("UD-IQ2_XXS", "UD-IQ1_S") for a in whole]
    for args in (three, gpu, [*gpu, *DFLASH], [*whole, "-ngl", "20"], other_file):
        assert _run(binary, args, **r9700) == off, args
    for other in (
        *({"hip_arch": gfx} for gfx in ("gfx1200", "gfx1100", "gfx1151", "gfx1030", "", None)),
        *({"backend": b} for b in ("cuda", "vulkan", "unified", "cpu", "unknown")),
        *({"gpu_free_mib": free} for free in ((16100,), None)),
        {"n_gpus": 2},
    ):
        assert _run(binary, whole, **{**r9700, **other}) == off, other
    monkeypatch.setenv("UNSLOTH_HIP_MMVQ_MULTI", "off")
    done, env = _run(binary, whole, **r9700)
    assert done == [head, wide, "GGML_HIP_MMVQ_DENSE_UNROLL", *STEP_FUSE] and multi not in env
    monkeypatch.delenv("UNSLOTH_HIP_MMVQ_MULTI")
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD", "off")
    done, env = _run(binary, whole, **r9700)
    assert head not in env and rows not in env and wide in env
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, whole, **r9700) == off


def test_strix_halo_joins_the_small_jobs_of_qwen4_on_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    joins = (*STEP_FUSE, "GGML_CUDA_INPUT_BATCH")
    libs = {"libggml-hip.so": (joins[0], joins[2], joins[3]), "libllama.so": (joins[1],)}
    binary = _build(tmp_path, libs)
    file = ["-m", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]
    whole = [*file, "-ngl", "-1", "--fit", "off", *MTP]
    strix = {"arch": "qwen4exp", "hip_arch": "gfx1151", "gpu_free_mib": (100418,)}
    off = ([], {})
    for backend in ("rocm", "unified"):
        got = _run(binary, whole, backend = backend, **strix)
        assert (set(got[0]), got[1]) == (set(joins), dict.fromkeys(joins, "1"))
        for args in ([*file, *MTP, "--fit", "on"], whole[: -len(MTP)], [*whole, "-ngl", "0"]):
            assert _run(binary, args, backend = backend, **strix) == off, args
    assert _run(binary, whole, backend = "vulkan", **strix) == off
    monkeypatch.setenv("UNSLOTH_HIP_INPUT_BATCH", "off")
    assert set(_run(binary, whole, backend = "rocm", **strix)[0]) == set(STEP_FUSE)
    monkeypatch.setenv("UNSLOTH_HIP_STEP_FUSE", "off")
    assert _run(binary, whole, backend = "rocm", **strix) == off
    monkeypatch.delenv("UNSLOTH_HIP_STEP_FUSE")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, whole, backend = "rocm", **strix) == off


@pytest.mark.parametrize("free", [32554, 30000, 26000])
def test_hip_step_fuse_stays_off_when_other_programs_leave_room_for_an_expert_cache_only(
    tmp_path, monkeypatch, free
):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    libs = {"libggml-hip.so": (STEP_FUSE[0], STEP_FUSE[2]), "libllama.so": (STEP_FUSE[1],)}
    binary = _build(tmp_path, libs)
    file = ["-m", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", *MTP]
    kw = {"arch": "qwen4exp", "backend": "rocm", "hip_arch": "gfx1201", "gpu_free_mib": (free,)}
    for args in ([*file, *CACHE, "--fit", "on"], [*file, *CACHE, "-ngl", "-1", "--fit", "off"]):
        assert not set(STEP_FUSE) & set(_run(binary, args, **kw)[0]), args
    assert not set(STEP_FUSE) & set(
        _run(binary, [*file, "-ngl", "-1"], env = {"LLAMA_ARG_MOE_CACHE_MIB": "auto"}, **kw)[0]
    )


HIP_WIDE = "GGML_HIP_MMVQ_WIDE"
WHOLE = ["-ngl", "-1", "--fit", "off"]


def test_hip_mmvq_wide_qwen38_27b_mtp_on_one_gfx1201_card_only(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libggml-hip.so": (HIP_WIDE, HIP_MULTI)})
    on = ([HIP_WIDE, HIP_MULTI], {HIP_WIDE: "1", HIP_MULTI: "1"})
    off = ([], {})
    model = [*WHOLE, "-m", _sized_gguf(tmp_path / "27b.gguf", "qwen35", 5120)]
    r9700 = {"arch": "qwen35", "backend": "rocm", "hip_arch": "gfx1201"}
    assert _run(binary, [*MTP, *model], **r9700) == on
    for args in ([], CACHE, DFLASH):
        assert _run(binary, [*args, *model], **r9700) == off
    for spilled in (["--fit", "on"], ["-ngl", "20"], ["-ngl", "0"]):
        assert _run(binary, [*MTP, *model, *spilled], **r9700) == off
    small = [*WHOLE, "-m", _sized_gguf(tmp_path / "9b.gguf", "qwen35", 4096)]
    no_mtp = [*WHOLE, "-m", _sized_gguf(tmp_path / "no_mtp.gguf", "qwen35", 5120, 0)]
    (tmp_path / "broken.gguf").write_bytes(b"GGUF")
    for other in (
        small,
        no_mtp,
        [*WHOLE, "-m", str(tmp_path / "broken.gguf")],
        [*WHOLE, "-m", str(tmp_path / "none.gguf")],
    ):
        assert _run(binary, [*MTP, *other], **r9700) == off
    for change in (
        {"hip_arch": "gfx1200"},
        {"hip_arch": "gfx1100"},
        {"hip_arch": "gfx1150"},
        {"hip_arch": None},
        {"backend": "vulkan"},
        {"backend": "cuda"},
        {"n_gpus": 2},
    ):
        assert _run(binary, [*MTP, *model], **{**r9700, **change}) == off
    assert _run(binary, [*MTP, *model], env = {HIP_WIDE: "0"}, **r9700) == ([], {HIP_WIDE: "0"})
    monkeypatch.setenv("UNSLOTH_HIP_MMVQ_WIDE", "off")
    assert _run(binary, [*MTP, *model], **r9700) == off
    monkeypatch.delenv("UNSLOTH_HIP_MMVQ_WIDE")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, [*MTP, *model], **r9700) == off


def test_hip_mmvq_wide_qwen38_27b_mtp_on_strix_halo(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libggml-hip.so": (HIP_WIDE, HIP_MULTI)})
    model = [*WHOLE, "-m", _sized_gguf(tmp_path / "27b.gguf", "qwen35", 5120)]
    small = [*WHOLE, "-m", _sized_gguf(tmp_path / "9b.gguf", "qwen35", 4096)]
    for backend in ("rocm", "unified"):
        strix = {"arch": "qwen35", "backend": backend, "hip_arch": "gfx1151"}
        assert _run(binary, [*MTP, *model], **strix) == ([HIP_WIDE], {HIP_WIDE: "1"})
        for args in (model, [*MTP, *small], [*MTP, *model, "--fit", "on"]):
            assert _run(binary, args, **strix) == ([], {})


def test_hip_mmvq_wide_leaves_the_other_models_as_they_were(tmp_path):
    binary = _build(tmp_path, {"libggml-hip.so": (HIP_WIDE, HIP_MULTI)})
    for arch in ("qwen4exp", "gemma4", "qwen35moe", "llama", "inkling2"):
        model = [*WHOLE, "-m", _sized_gguf(tmp_path / f"{arch}.gguf", arch, 5120)]
        kept = [HIP_MULTI] if arch in ("qwen4exp", "gemma4") else []
        got = _run(binary, [*MTP, *model], arch = arch, backend = "rocm", hip_arch = "gfx1201")
        assert got == (kept, dict.fromkeys(kept, "1"))


def test_hip_mmvq_multi_for_qwen35_needs_a_library_with_wide(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libggml-hip.so": (HIP_MULTI, HIP_UNROLL)})
    model = [*WHOLE, "-m", _sized_gguf(tmp_path / "27b.gguf", "qwen35", 5120)]
    got = _run(binary, [*MTP, *model], arch = "qwen35", backend = "rocm", hip_arch = "gfx1201")
    assert got == ([], {})


LEND_DRAFT = "LLAMA_KV_LEND_DRAFT"


def test_kv_lend_draft_qwen4_mtp_on_a_16gb_rx_9060_xt_only(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    lends = ("LLAMA_KV_LEND", lc._KV_LEND_FREE_KEEP_MARKER.decode())
    binary = _build(tmp_path, {"libllama.so": (*lends, LEND_DRAFT)})
    args = [*MTP, "--moe-cache-mib", "auto", "-c", "145920", "-m", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]
    card = {"arch": "qwen4exp", "backend": "rocm", "hip_arch": "gfx1200", "gpu_free_mib": [15900]}

    def on(
        args = args,
        build = binary,
        env = None,
        **change,
    ):
        return _run(build, args, env = env, **{**card, **change})[1].get(LEND_DRAFT)

    assert on() == "1"
    for change in (
        {"backend": "cuda"},
        {"backend": "vulkan"},
        {"hip_arch": "gfx1201"},
        {"hip_arch": None},
        {"gpu_free_mib": [32000]},
        {"arch": "gemma4"},
        {"n_gpus": 2},
        {"env": {"LLAMA_KV_LEND": "0"}},
    ):
        assert on(**change) is None, change
    assert on([a for a in args if a not in MTP]) is None
    assert on([a.replace("Q4_K_XL", "IQ3_XXS") for a in args]) is None
    assert on(env = {LEND_DRAFT: "0"}) == "0"
    (tmp_path / "old").mkdir()
    assert on(build = _build(tmp_path / "old", {"libllama.so": lends})) is None
    monkeypatch.setenv("UNSLOTH_KV_LEND_DRAFT", "off")
    assert on() is None
    monkeypatch.delenv("UNSLOTH_KV_LEND_DRAFT")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert on() is None


def test_qwen4_q4_k_m_lends_with_its_prompt_room_on_a_16gb_rx_9060_xt_only(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    pool, reserve = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB"
    llama = ("LLAMA_KV_LEND", lc._KV_LEND_FREE_KEEP_MARKER.decode(), LEND_DRAFT, pool)
    binary = _build(
        tmp_path, {"libllama.so": llama, "libggml-hip.so": (reserve, "GGML_HIP_FREE_WAIT_MS")}
    )
    launch = {
        "--spec-type": "draft-mtp",
        "--moe-cache-mib": "auto",
        "-c": "172544",
        "-ub": "1024",
        "-ctk": "q8_0",
        "-ctv": "q8_0",
        "--fit": "on",
        "--fit-target": "992",
        "-m": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    }
    card = {"arch": "qwen4exp", "backend": "rocm", "hip_arch": "gfx1200", "gpu_free_mib": [15900]}
    want = {"LLAMA_KV_LEND": "20480", LEND_DRAFT: "1", pool: "544", reserve: "384"}

    def got(
        args = None,
        build = binary,
        **change,
    ):
        argv = [x for pair in {**launch, **(args or {})}.items() for x in pair]
        env = _run(build, argv, **{**card, **change})[1]
        return {name: env[name] for name in want if env.get(name) == want[name]}

    assert got() == want
    for change in (
        {"backend": "cuda"},
        {"backend": "vulkan"},
        {"hip_arch": "gfx1201"},
        {"hip_arch": None},
        {"gpu_free_mib": [14700]},
        {"gpu_free_mib": [32000]},
        {"n_gpus": 2},
        {"args": {"-m": "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"}},
        {"args": {"-c": "65536"}},
        {"args": {"-ctk": "f16", "-ctv": "f16"}},
    ):
        assert got(**change) == {}, change
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libllama.so": llama, "libggml-hip.so": (reserve,)})
    assert got(build = old) == {}
    for switch in ("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "UNSLOTH_KV_LEND"):
        with monkeypatch.context() as m:
            m.setenv(switch, "0")
            assert "LLAMA_KV_LEND" not in got(), switch

    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._mtp_draft_gpu_backend = lambda binary: "rocm"
    backend._rocm_arch_by_physical_id = lambda: {0: "gfx1200"}
    backend._card_class_free_mib = lambda: [15900]
    cmd = [binary, *(x for pair in launch.items() for x in pair)]

    def spawned(env, user_args = ()):
        out = backend._pin_opt_in_spawn_env(cmd, env, (0,), user_args = user_args) or {}
        return {name: out[name] for name in want if name in out}

    assert spawned({}) == want
    assert spawned({}, ("--fit-target", "992")) == {}
    assert spawned({pool: "128"}) == {}
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert got() == {}


HIP_FA_512 = "GGML_HIP_FA_512_GROUP"


def test_hip_fa_512_whole_gemma4_moe_on_one_gfx1201_card(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.delenv("UNSLOTH_HIP_PROMPT_KERNELS", raising = False)
    binary = _build(tmp_path, {"libggml-hip.so": (HIP_FA_512,)})
    moe = _gguf(tmp_path / "moe.gguf", _experts(Q4_K, Q4_K, Q5_K))
    dense = _gguf(tmp_path / "dense.gguf", (("blk.0.ffn_up.weight", Q4_K),))
    whole = ["--parallel", "4", "--flash-attn", "on", "-ngl", "-1", "--fit", "off"]
    g4 = {"arch": "gemma4", "backend": "rocm", "hip_arch": "gfx1201"}
    on, off = ([HIP_FA_512], {HIP_FA_512: "1"}), ([], {})
    assert _run(binary, [*whole, "-m", moe], **g4) == on
    assert _run(binary, [*whole, *MTP, "-m", moe], **g4) == on
    assert _run(binary, [*whole, "-m", dense], **g4) == off
    for extra in (["--fit", "on"], CACHE, ["--flash-attn", "off"], ["--cache-type-k", "q8_0"]):
        assert _run(binary, [*whole, *extra, "-m", moe], **g4) == off
    for change in (
        {"hip_arch": "gfx1200"},
        {"hip_arch": "gfx1151"},
        {"hip_arch": None},
        {"arch": "qwen4exp"},
        {"backend": "vulkan"},
        {"backend": "unified"},
        {"n_gpus": 2},
    ):
        assert _run(binary, [*whole, "-m", moe], **{**g4, **change}) == off
    assert _run(binary, [*whole, "-m", moe], env = {HIP_FA_512: "0"}, **g4) == ([], {HIP_FA_512: "0"})
    for switch in ("UNSLOTH_HIP_FA_512_GROUP", "UNSLOTH_HIP_PROMPT_KERNELS"):
        monkeypatch.setenv(switch, "0")
        assert _run(binary, [*whole, "-m", moe], **g4) == off
        monkeypatch.delenv(switch)
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, [*whole, "-m", moe], **g4) == off


GROW = "LLAMA_MOE_LAYER_MAJOR_GROW_MIB"


def test_gemma_prompt_groups_grow_little_on_radeon_cards(tmp_path, monkeypatch):
    import platform

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    binary = _build(tmp_path, {"libllama.so": (GROW,), "libggml-hip.so": ()})
    launch = ["--fit", "on", "--fit-target", "768", *MTP, *CACHE]
    rocm = {"backend": "rocm", "hip_arch": "gfx1201", "gpu_free_mib": [11891]}
    on, off = ([GROW], {GROW: "32"}), ([], {})
    for free in ([8000], [11891], [14300], [15900], None):
        assert _run(binary, launch, **{**rocm, "gpu_free_mib": free}) == on, free
    for args in (["--fit", "on", *MTP], ["--fit", "on", *CACHE], [*launch, "--fit", "off"]):
        assert _run(binary, args, **rocm) == off
    for change in (
        {"arch": "qwen4exp"},
        {"backend": "cuda"},
        {"backend": "vulkan"},
        {"n_gpus": 2},
    ):
        assert _run(binary, launch, **{**rocm, **change}) == off
    assert _run(binary, launch, env = {GROW: "0"}, **rocm) == ([], {GROW: "0"})
    with monkeypatch.context() as m:
        m.setattr(platform, "machine", lambda: "aarch64")
        assert _run(binary, launch, **rocm) == off
    monkeypatch.setenv("UNSLOTH_GEMMA_HIP_GROUP_GROWTH", "0")
    assert _run(binary, launch, **rocm) == off


SWA_MAX = "LLAMA_SWA_KV_MAX"


def test_swa_kv_max_three_gemma_sizes_on_one_gfx1201_card(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libllama.so": (SWA_MAX,), "libggml-hip.so": ()})
    on, off = ([SWA_MAX], {SWA_MAX: "1"}), ([], {})
    fa = ["--flash-attn", "on", "-ngl", "-1", "--fit", "off"]
    (tmp_path / "broken.gguf").write_bytes(b"GGUF")
    unread = [["-m", str(tmp_path / name)] for name in ("broken.gguf", "none.gguf")]
    for arch, width, others in (
        ("gemma3", 3840, (2560, 2816, 5376)),
        ("gemma4", 3840, ()),
        ("gemma4", 2816, (1536, 2560, 5376)),
    ):
        rocm = {"arch": arch, "backend": "rocm", "hip_arch": "gfx1201"}
        model = ["-m", _sized_gguf(tmp_path / f"{arch}.gguf", arch, width)]
        for args in (fa, [*fa, *MTP], [*fa, "--parallel", "4", "--kv-unified"]):
            assert _run(binary, [*args, *model], **rocm) == on
        for other in others:
            sized = ["-m", _sized_gguf(tmp_path / f"{arch}_{other}.gguf", arch, other)]
            assert _run(binary, [*fa, *sized], **rocm) == off
        for bad in unread:
            assert _run(binary, [*fa, *bad], **rocm) == off
        for gfx in ("gfx1200", "gfx1100", "gfx1151", "gfx1030", "", None):
            strix = gfx == "gfx1151" and (arch, width) == ("gemma4", 2816)
            assert _run(binary, [*fa, *model], **{**rocm, "hip_arch": gfx}) == (
                on if strix else off
            )
        spilled = (["--fit", "on"], CACHE, ["-ngl", "20"], ["-ngl", "0"])
        for extra in (*spilled, ["--flash-attn", "off"], ["--cache-type-k", "q8_0"]):
            assert _run(binary, [*fa, *extra, *model], **rocm) == off
        for change in ({"backend": b} for b in ("cuda", "vulkan", "unified", "cpu", "unknown")):
            assert _run(binary, [*fa, *model], **{**rocm, **change}) == off
        assert _run(binary, [*fa, *model], n_gpus = 2, **rocm) == off
        for value in ("0", "2"):
            got = _run(binary, [*fa, *model], env = {SWA_MAX: value}, **rocm)
            assert got == ([], {SWA_MAX: value})
    for arch in ("gemma2", "gemma3n", "muse-glimmer", "inkling2", "qwen4exp"):
        sized = ["-m", _sized_gguf(tmp_path / f"{arch}.gguf", arch, 2816)]
        got = _run(binary, [*fa, *sized], arch = arch, backend = "rocm", hip_arch = "gfx1201")
        assert got == off
    monkeypatch.setenv("UNSLOTH_SWA_KV_MAX", "0")
    assert _run(binary, [*fa, *model], **rocm) == off
    monkeypatch.delenv("UNSLOTH_SWA_KV_MAX")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, [*fa, *model], **rocm) == off


def test_inkling_r9700_skips_masked_cells_only_in_the_timed_launch(tmp_path, monkeypatch, x86):
    dense, skip = "LLAMA_INKLING_DENSE_NMAX", "GGML_HIP_FA_STEP_SKIP"
    binary = _build(tmp_path, {"libllama.so": (dense,), "libggml-hip.so": (skip,)})
    args = [
        "-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--parallel", "2", "--kv-unified",
        "--flash-attn", "on", "-ngl", "-1", "--fit", "off", *DSPARK, "--spec-draft-n-max", "2",
    ]  # fmt: skip
    card = dict(arch = "inkling2_loop", backend = "rocm", hip_arch = "gfx1201", gpu_free_mib = [32558])
    want = ([dense, skip], {dense: "8", skip: "1"})
    assert _run(binary, args, **card) == want
    assert _run(binary, args + ["--ubatch-size", "512"], **card) == want
    assert _run(binary, args + ["--parallel", "4"], **card) == want
    for quant in ("IQ1_S", "Q3_K_XL", "Q8_K_XL"):
        file = ["-m", f"Inkling-2-Mini-UD-{quant}.gguf"]
        assert _run(binary, args + file, **card) == want
    alone = args[: args.index(DSPARK[0])]
    assert _run(binary, alone + ["--parallel", "4", "--spec-default"], **card) == want
    assert skip not in _run(binary, alone, **card)[1]
    for change in (
        dict(hip_arch = "gfx1200"), dict(gpu_free_mib = [16000]), dict(backend = "cuda"),
        dict(arch = "gemma4"), dict(n_gpus = 2), dict(weights_on_cpu = True),
    ):  # fmt: skip
        assert skip not in _run(binary, args, **{**card, **change})[1]
    for extra in (
        ["--parallel", "3"], ["--fit", "on"], ["--no-kv-unified"], ["--ubatch-size", "1024"],
        ["--spec-draft-n-max", "4"], ["-m", "other.gguf"], ["--cache-type-v", "q8_0"],
        ["-m", "Inkling-2-Large-UD-Q4_K_XL.gguf"], ["--flash-attn", "off"], CACHE, MTP,
    ):  # fmt: skip
        assert skip not in _run(binary, args + extra, **card)[1]
    assert skip not in _run(binary, args, env = {dense: "4"}, **card)[1]
    for extra in (["--cache-type-v", "q8_0"], ["--fit", "on"], ["--flash-attn", "off"]):
        for four in (args, alone):
            timed = [*four, "--parallel", "4"]
            assert skip in _run(binary, timed, env = {dense: "8"}, **card)[1]
            assert skip not in _run(binary, timed + extra, env = {dense: "8"}, **card)[1]
        assert skip not in _run(binary, args + extra, env = {dense: "8"}, **card)[1]
    assert _run(binary, args, env = {skip: "0"}, **card)[1][skip] == "0"
    old = tmp_path / "old"
    old.mkdir()
    before = ([dense], {dense: "8"})
    assert _run(_build(old, {"libllama.so": (dense,)}), args, **card) == before
    monkeypatch.setenv("UNSLOTH_HIP_FA_STEP_SKIP", "off")
    assert _run(binary, args, **card) == before


def test_inkling_strix_halo_skips_masked_cells_only_in_the_timed_launch(tmp_path, monkeypatch, x86):
    dense, skip = "LLAMA_INKLING_DENSE_NMAX", "GGML_HIP_FA_STEP_SKIP"
    binary = _build(tmp_path, {"libllama.so": (dense,), "libggml-hip.so": (skip,)})
    args = [
        "-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--parallel", "4", "--kv-unified",
        "--flash-attn", "on", "-ngl", "-1", "--fit", "off", *DSPARK, "--spec-draft-n-max", "2",
    ]  # fmt: skip
    pool = dict(arch = "inkling2_loop", hip_arch = "gfx1151", gpu_free_mib = [100418])
    want = ([dense, skip], {dense: "8", skip: "1"})
    for backend in ("unified", "rocm"):
        card = {**pool, "backend": backend}
        for ubatch in ([], ["--ubatch-size", "512"], ["--ubatch-size", "1024"]):
            assert _run(binary, args + ubatch, **card) == want
        assert _run(binary, args + ["-m", "Inkling-2-Mini-UD-Q3_K_XL.gguf"], **card) == want
        alone = args[: args.index(DSPARK[0])]
        for extra in ([], ["--spec-default"], ["--ubatch-size", "1024"]):
            assert _run(binary, alone + extra, **card) == want
        for other in (
            alone + ["--parallel", "2"], alone + ["--ubatch-size", "2048"],
            args + ["--parallel", "2"], args + ["--ubatch-size", "2048"],
            args + ["-m", "other.gguf"], args + ["--cache-type-v", "q8_0"],
        ):  # fmt: skip
            assert skip not in _run(binary, other, **card)[1]
        for free in ([47843], None):
            assert skip not in _run(binary, args, **{**card, "gpu_free_mib": free})[1]
        assert skip not in _run(binary, args, env = {dense: "4"}, **card)[1]
    assert skip not in _run(binary, args, **{**pool, "backend": "vulkan"})[1]
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    assert skip not in _run(binary, args, **{**pool, "backend": "unified"})[1]


def test_inkling_on_a_16gb_radeon_borrows_once_visited_layers_first(tmp_path, monkeypatch, x86):
    key = "LLAMA_MOE_BORROW_VISITS"
    binary = _build(tmp_path, {"libllama.so": (key,)})
    args = [
        "-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--parallel", "2", "--kv-unified", "--fit", "on",
        "--ubatch-size", "2048", "--load-mode", "none", "--moe-cache-mib", "auto",
        "--spec-type", "ngram-mod",
    ]  # fmt: skip
    card = dict(arch = "inkling2_loop", backend = "rocm", hip_arch = "gfx1200", gpu_free_mib = [16200])
    assert _run(binary, args, **card) == ([key], {key: "1"})
    for change in (
        dict(hip_arch = "gfx1201"), dict(gpu_free_mib = [12000]), dict(gpu_free_mib = [24000]),
        dict(backend = "cuda"), dict(backend = "vulkan"), dict(arch = "qwen4exp"), dict(n_gpus = 2),
    ):  # fmt: skip
        assert key not in _run(binary, args, **{**card, **change})[1]
    for extra in (
        ["--parallel", "1"], ["--ubatch-size", "1024"], ["--load-mode", "mmap"],
        ["--moe-cache-mib", "4096"], ["-m", "other.gguf"], DSPARK,
    ):  # fmt: skip
        assert key not in _run(binary, args + extra, **card)[1]
    assert _run(binary, args, env = {key: "0"}, **card) == ([], {key: "0"})
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old, {"libllama.so": ()}), args, **card) == ([], {})
    monkeypatch.setattr(lc.platform, "machine", lambda: "aarch64")
    assert _run(binary, args, **card) == ([], {})
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("UNSLOTH_MOE_BORROW_VISITS", "off")
    assert _run(binary, args, **card) == ([], {})


def test_gemma4_26b_packs_the_rows_of_shared_caches_on_a_4090(tmp_path, monkeypatch, x86):
    key = "LLAMA_KV_ROW_PACK"
    binary = _build(tmp_path, {"libllama.so": (key,)})
    args = [
        "-m", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "--parallel", "2", "--kv-unified",
        "--flash-attn", "on", "-ngl", "-1", "--fit", "off", *MTP,
    ]  # fmt: skip
    q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    card = dict(cuda_sm = 89, gpu_free_mib = [24065])
    want = ([key], {key: "1"})
    assert _run(binary, args, **card) == want
    assert _run(binary, args + ["--parallel", "4", *q8], **card) == want
    for change in (
        dict(cuda_sm = 86), dict(cuda_sm = 120), dict(gpu_free_mib = [16000]),
        dict(gpu_free_mib = [32000]), dict(backend = "rocm"), dict(arch = "qwen4exp"),
        dict(n_gpus = 2), dict(weights_on_cpu = True),
    ):  # fmt: skip
        assert _run(binary, args, **{**card, **change}) == ([], {})
    for extra in (
        ["--parallel", "1"], ["--parallel", "4"], q8, ["--no-kv-unified"], ["--fit", "on"], CACHE,
        ["--flash-attn", "off"], ["-m", "other.gguf"], ["-ngl", "20"],
    ):  # fmt: skip
        assert _run(binary, args + extra, **card) == ([], {})
    assert _run(binary, args[: -len(MTP)], **card) == ([], {})
    assert _run(binary, args, env = {key: "0"}, **card) == ([], {key: "0"})
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old, {"libllama.so": ()}), args, **card) == ([], {})
    monkeypatch.setenv("UNSLOTH_KV_ROW_PACK", "off")
    assert _run(binary, args, **card) == ([], {})


def test_gemma4_26b_with_its_drafter_keeps_buffer_plans_on_an_r9700(tmp_path, monkeypatch, x86):
    plans, compact = "GGML_ALLOC_PLANS", "GGML_ALLOC_PLANS_COMPACT"
    binary = _build(tmp_path, {"libggml-base.so": (plans, compact)})
    args = [
        "-m", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "--parallel", "4", "--kv-unified",
        "--flash-attn", "on", "--ubatch-size", "1120", "-ngl", "-1", "--fit", "off", *MTP,
    ]  # fmt: skip
    card = dict(backend = "rocm", hip_arch = "gfx1201", gpu_free_mib = [32558])
    assert _run(binary, args, **card) == ([plans], {plans: "1", compact: "64"})
    for change in (
        dict(hip_arch = "gfx1200"), dict(hip_arch = "gfx1151"), dict(gpu_free_mib = [16000]),
        dict(backend = "vulkan"), dict(backend = "cuda", hip_arch = None, cuda_sm = 120),
        dict(arch = "qwen4exp"), dict(n_gpus = 2), dict(weights_on_cpu = True),
    ):  # fmt: skip
        assert _run(binary, args, **{**card, **change}) == ([], {})
    for extra in (
        ["--parallel", "2"], ["--ubatch-size", "512"], ["--fit", "on"], CACHE,
        ["--cache-type-k", "q8_0"], ["-m", "other.gguf"], ["-ngl", "20"],
    ):  # fmt: skip
        assert _run(binary, args + extra, **card) == ([], {})
    assert _run(binary, args[: -len(MTP)], **card) == ([], {})
    assert _run(binary, args, env = {plans: "0"}, **card) == ([], {plans: "0"})
    old = tmp_path / "old"
    old.mkdir()
    assert _run(_build(old, {"libggml-base.so": (plans,)}), args, **card) == ([], {})
    monkeypatch.setenv("UNSLOTH_ALLOC_PLANS", "off")
    assert _run(binary, args, **card) == ([], {})


def test_small_steps_after_a_long_prompt_on_strix_halo_and_gfx1201(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    dense = "LLAMA_INKLING_DENSE_NMAX"
    binary = _build(tmp_path, {"libllama.so": (SWA_MAX, dense), "libggml-hip.so": ()})
    off, whole, fitted = ([], {}), ["--fit", "off"], ["--fit", "on"]
    fa = ["--flash-attn", "on", "-ngl", "-1", "--parallel", "4", "--kv-unified", *whole]
    gemma = [*fa, "-m", _sized_gguf(tmp_path / "g.gguf", "gemma4", 2816)]
    small = [*fa, "-m", _sized_gguf(tmp_path / "s.gguf", "gemma4", 3840)]
    ink = [*fa, "-m", _sized_gguf(tmp_path / "i.gguf", "inkling2", 2816)]
    g_1151 = {"arch": "gemma4", "backend": "unified", "hip_arch": "gfx1151"}
    i_1151 = {**g_1151, "arch": "inkling2"}
    i_1201 = {"arch": "inkling2", "backend": "rocm", "hip_arch": "gfx1201"}
    g_on, i_on = ([SWA_MAX], {SWA_MAX: "1"}), ([dense], {dense: "8"})
    for gpus in (1, None):
        for extra in ([], MTP, fitted):
            assert _run(binary, [*gemma, *extra], n_gpus = gpus, **g_1151) == g_on
            assert _run(binary, [*ink, *extra], n_gpus = gpus, **i_1151) == i_on
    assert _run(binary, ink, **i_1201) == i_on
    assert _run(binary, ink, **{**i_1201, "hip_arch": "gfx1200"}) == i_on
    assert _run(binary, [*ink, *fitted], **i_1201) == off
    assert _run(binary, small, **g_1151) == off
    for cmd, card in ((gemma, g_1151), (ink, i_1151), (ink, i_1201)):
        for extra in (CACHE, ["-ngl", "20"], ["-ngl", "0"], ["--flash-attn", "off"]):
            assert _run(binary, [*cmd, *extra], **card) == off
        assert _run(binary, [*cmd, "--cache-type-k", "q8_0"], **card) == off
        for change in ({"backend": "vulkan"}, {"backend": "cuda"}, {"hip_arch": "gfx1030"}):
            assert _run(binary, cmd, **{**card, **change}) == off
        assert _run(binary, cmd, **{**card, "n_gpus": 2}) == off
        name = SWA_MAX if cmd is gemma else dense
        assert _run(binary, cmd, env = {name: "0"}, **card) == ([], {name: "0"})
    monkeypatch.setenv("UNSLOTH_SWA_KV_MAX", "0")
    monkeypatch.setenv("UNSLOTH_INKLING_ROCM_SMALL_STEPS", "0")
    assert (
        _run(binary, gemma, **g_1151)
        == _run(binary, ink, **i_1151)
        == _run(binary, ink, **i_1201)
        == off
    )
    monkeypatch.delenv("UNSLOTH_SWA_KV_MAX")
    monkeypatch.delenv("UNSLOTH_INKLING_ROCM_SMALL_STEPS")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert (
        _run(binary, gemma, **g_1151)
        == _run(binary, ink, **i_1151)
        == _run(binary, ink, **i_1201)
        == off
    )


def test_swa_kv_max_needs_a_llama_library_that_reads_it(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libllama.so": (), "libggml-hip.so": (SWA_MAX,)})
    model = _sized_gguf(tmp_path / "m.gguf", "gemma4", 2816)
    args = ["--flash-attn", "on", "-ngl", "-1", "--fit", "off", "-m", model]
    assert _run(binary, args, arch = "gemma4", backend = "rocm", hip_arch = "gfx1201") == ([], {})


def test_rx_9060_xt_is_known_without_rocm_torch():
    listed = [("ROCm0", "AMD Radeon RX 9060 XT (16304 MiB, 16236 MiB free)")]
    assert lc._hip_listed_arch(listed) == "gfx1200"
    assert "gfx1200" not in lc._HIP_HC_PROMPT_FUSE_ARCHS


def test_hip_mmvq_dense_needs_a_build_that_reads_it(tmp_path):
    binary = _build(tmp_path, {"libggml-hip.so": ()})

    def _arch():
        raise AssertionError("a build without the switch must not pay the arch probe")

    assert _run(binary, MTP, arch = "qwen4exp", backend = "rocm", hip_arch = _arch) == ([], {})


POOL_FLUSH = "GGML_CUDA_POOL_CROSS_FLUSH"
PICTURES = ["--mmproj", "/m/mmproj-BF16.gguf"]


def test_pool_flush_on_rocm_when_the_picture_encoder_is_on_the_card(tmp_path, monkeypatch):
    binary = _build(tmp_path, {"libggml-hip.so": (POOL_FLUSH,), "libggml-cuda.so": (POOL_FLUSH,)})
    on = ([POOL_FLUSH], {POOL_FLUSH: "1"})
    for arch in ("qwen35", "gemma4", "qwen4exp", "llama"):
        for args in (PICTURES, [*PICTURES, *MTP], ["--mmproj=/m/mmproj-BF16.gguf"]):
            for n_gpus in (1, 2, None):
                assert _run(binary, args, arch = arch, backend = "rocm", n_gpus = n_gpus) == on
    by_env = {"LLAMA_ARG_MMPROJ": "/m/mmproj-BF16.gguf"}
    assert _run(binary, [], env = dict(by_env), backend = "rocm") == (on[0], {**by_env, **on[1]})
    # No projector, or one kept in RAM: nothing to share the card with.
    for args in ([], MTP, [*PICTURES, "--no-mmproj-offload"]):
        assert _run(binary, args, backend = "rocm") == ([], {})
    for backend in ("cuda", "vulkan", "unified", "cpu", "unknown"):
        assert _run(binary, PICTURES, backend = backend) == ([], {})
    for value in ("0", "", "1"):
        got = _run(binary, PICTURES, env = {POOL_FLUSH: value}, backend = "rocm")
        assert got == ([], {POOL_FLUSH: value})
    monkeypatch.setenv("UNSLOTH_POOL_CROSS_FLUSH", "0")
    assert _run(binary, PICTURES, backend = "rocm") == ([], {})


def test_pool_flush_reads_the_rocm_library(tmp_path):
    for name, reads in (("libggml-hip.so", ()), ("libggml-cuda.so", (POOL_FLUSH,))):
        assert _run(_build(tmp_path, {name: reads}), PICTURES, backend = "rocm") == ([], {})


def test_pool_flush_on_windows(tmp_path):
    binary = _build(tmp_path, {"ggml-hip.dll": (POOL_FLUSH,)})
    assert _run(binary, PICTURES, backend = "rocm") == ([POOL_FLUSH], {POOL_FLUSH: "1"})


COL_GRID = "GGML_CUDA_MOE_REDUCE_COL_GRID"


def test_moe_reduce_col_grid_qwen4_on_strix_halo_rocm_only(tmp_path, monkeypatch):
    binary = _build(tmp_path, {"libggml-hip.so": (COL_GRID,)})
    q4 = {"arch": "qwen4exp", "hip_arch": "gfx1151"}
    on = ([COL_GRID], {COL_GRID: "1"})
    for backend in ("rocm", "unified"):
        for args in ([], MTP):
            assert _run(binary, args, backend = backend, **q4) == on
        for gfx in ("gfx1201", "gfx1200", "gfx1100", "", None):
            got = _run(binary, [], arch = "qwen4exp", backend = backend, hip_arch = gfx)
            assert got == ([], {})
    for backend in ("cuda", "vulkan", "cpu", "unknown"):
        assert _run(binary, [], backend = backend, **q4) == ([], {})
    for arch in ("gemma4", "inkling2", "nemochonk"):
        assert _run(binary, [], arch = arch, backend = "unified", hip_arch = "gfx1151") == ([], {})
    assert _run(binary, ["-ngl", "0"], backend = "unified", **q4) == ([], {})
    assert _run(binary, [], backend = "unified", n_gpus = 2, **q4) == ([], {})
    for value in ("0", "1"):
        got = _run(binary, [], env = {COL_GRID: value}, backend = "unified", **q4)
        assert got == ([], {COL_GRID: value})
    (tmp_path / "cuda").mkdir()
    cuda = _build(tmp_path / "cuda", {"libggml-cuda.so": (COL_GRID,)})
    assert _run(cuda, [], backend = "unified", **q4) == ([], {})
    monkeypatch.setenv("UNSLOTH_MOE_REDUCE_COL_GRID", "off")
    assert _run(binary, [], backend = "unified", **q4) == ([], {})


FA512 = "GGML_HIP_FA_WMMA_512"
FA512_MARK = "head-512 prompt attention (n_q > 8, 8+ query heads per K/V head)"


@pytest.mark.parametrize("system, lib", [("linux", "libggml-hip.so"), ("win32", "ggml-hip.dll")])
def test_hip_fa_wmma_512_gemma4_on_strix_halo_needs_the_exact_sum(
    tmp_path, monkeypatch, system, lib
):
    monkeypatch.setattr(lc.sys, "platform", system)
    binary = _build(tmp_path, {lib: (FA512, FA512_MARK)})
    gemma = {"arch": "gemma4", "hip_arch": "gfx1151"}
    on = ([FA512], {FA512: "1"})
    for backend in ("rocm", "unified"):
        for args in ([], MTP):
            assert _run(binary, args, backend = backend, **gemma) == on
        for gfx in ("gfx1150", "gfx1201", "gfx1200", "gfx1100", "", None):
            assert _run(binary, [], backend = backend, hip_arch = gfx) == ([], {})
    for backend in ("cuda", "vulkan", "cpu", "unknown"):
        assert _run(binary, [], backend = backend, **gemma) == ([], {})
    for arch in ("qwen4exp", "inkling2", "nemochonk"):
        assert _run(binary, [], arch = arch, backend = "rocm", hip_arch = "gfx1151") == ([], {})
    assert _run(binary, ["-ngl", "0"], backend = "rocm", **gemma) == ([], {})
    for value in ("0", "1"):
        got = _run(binary, [], env = {FA512: value}, backend = "rocm", **gemma)
        assert got == ([], {FA512: value})
    # b13559 reads the switch too, but its sum loses 6% at 32K cells.
    (tmp_path / "old").mkdir()
    old_text = "head-512 prompt attention (n_q > 8, F16 K/V)"
    old = _build(tmp_path / "old", {lib: (FA512, old_text)})
    assert _run(old, [], backend = "rocm", **gemma) == ([], {})
    monkeypatch.setenv("UNSLOTH_HIP_FA_WMMA_512", "on")
    assert _run(old, [], backend = "rocm", **gemma) == ([], {})
    monkeypatch.setenv("UNSLOTH_HIP_FA_WMMA_512", "off")
    assert _run(binary, [], backend = "rocm", **gemma) == ([], {})
    monkeypatch.delenv("UNSLOTH_HIP_FA_WMMA_512")
    assert _run(binary, [], backend = "rocm", **gemma) == on


F16_PROMPT = "GGML_HIP_MMQ_F16_WMMA"


def test_hip_f16_prompt_gemma4_26b_on_strix_halo_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libggml-hip.so": (F16_PROMPT,)})
    dense = _gguf(tmp_path / "dense.gguf", [("blk.0.ffn_down.weight", Q4_K)], arch = "gemma4")

    def run(
        args = WHOLE,
        model = _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4"),
        backend = "rocm",
        **kw,
    ):
        kw.setdefault("hip_arch", "gfx1151")
        return _run(binary, ["-m", model, *args], backend = backend, **kw)

    on = ([F16_PROMPT], {F16_PROMPT: "1"})
    for backend in ("rocm", "unified"):
        assert run([*WHOLE, *MTP], backend = backend) == on
        assert run(hip_arch = "gfx1151:xnack-", backend = backend) == on
        for gfx in ("gfx1150", "gfx1201", "gfx1200", "gfx1100", "", None):
            assert run(hip_arch = gfx, backend = backend) == ([], {})
    assert run(["--fit", "on"]) == run(["--fit", "on", "--fit-target", "1152"]) == on
    assert run(["--fit", "on", *CPU_EXPERTS]) == run(["--fit", "on", *CACHE]) == ([], {})
    assert run(model = dense) == ([], {})
    for backend in ("cuda", "vulkan", "cpu", "unknown"):
        assert run(backend = backend) == ([], {})
    for arch in ("qwen4exp", "qwen38", "inkling2"):
        assert run(arch = arch) == ([], {})
    for args in ([*WHOLE, *CACHE], [*WHOLE, *CPU_EXPERTS], ["-ngl", "0", "--fit", "off"]):
        assert run(args) == ([], {})
    assert run(n_gpus = 2) == ([], {})
    for value in ("0", "1"):
        assert run(env = {F16_PROMPT: value}) == ([], {F16_PROMPT: value})
    for switch in ("UNSLOTH_HIP_MMQ_F16_WMMA", "UNSLOTH_HIP_PROMPT_KERNELS"):
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            assert run() == ([], {})
    with monkeypatch.context() as m:
        m.setattr(lc.sys, "platform", "win32")
        assert run() == ([], {})
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libggml-hip.so": (FA512,)})
    model = _gguf(tmp_path / "old" / "g.gguf", GEMMA_Q4K, arch = "gemma4")
    assert _run(old, ["-m", model, *WHOLE], backend = "rocm", hip_arch = "gfx1151") == ([], {})


VK_SITU = "GGML_VK_SITU"


@pytest.mark.parametrize(
    "system, lib", [("linux", "libggml-vulkan.so"), ("win32", "ggml-vulkan.dll")]
)
def test_vk_situ_inkling2_on_strix_halo(tmp_path, monkeypatch, x86, system, lib):
    monkeypatch.setattr(lc.sys, "platform", system)
    binary = _build(tmp_path, {lib: (VK_SITU,)})
    ink = {"arch": "inkling2_loop", "backend": "vulkan", "hip_arch": "gfx1151"}
    on = ([VK_SITU], {VK_SITU: "1"})
    for args in (WHOLE, [*WHOLE, *DSPARK]):
        assert _run(binary, args, **ink) == on
        assert _run(binary, args, **{**ink, "arch": "inkling2"}) == on
    for change in (
        {"arch": "inkling"},
        {"arch": "gemma4"},
        {"arch": "qwen4exp"},
        {"backend": "cuda"},
        {"backend": "rocm"},
        {"backend": "unified"},
        {"hip_arch": None},
        {"n_gpus": 2},
    ):
        assert _run(binary, WHOLE, **{**ink, **change}) == ([], {}), change
    assert _run(binary, [*WHOLE, *CACHE], **ink) == ([], {})
    for value in ("0", "1"):
        assert _run(binary, WHOLE, env = {VK_SITU: value}, **ink) == ([], {VK_SITU: value})
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {lib: ("GGML_VK_HC_POST_NORM",)})
    assert _run(old, WHOLE, **ink) == ([], {})
    monkeypatch.setenv("UNSLOTH_VK_SITU", "0")
    assert _run(binary, WHOLE, **ink) == ([], {})


@pytest.mark.parametrize(
    "names, on",
    [
        (["AMD Radeon(TM) 8060S Graphics"], True),
        (["AMD Radeon Graphics (RADV GFX1151)"], True),
        (["AMD Radeon Graphics (RADV STRIX_HALO)"], True),  # Mesa 26
        (["AMD Radeon(TM) 8050S Graphics"], True),
        (["AMD Radeon 780M Graphics (RADV PHOENIX)"], False),
        (["AMD Radeon AI PRO R9700 (RADV GFX1201)"], False),
        (["Intel(R) Arc(TM) 140V GPU"], False),
        (["AMD Radeon(TM) 8060S Graphics", "AMD Radeon RX 9070 XT"], False),
        ([], False),
    ],
)
def test_vk_situ_reads_the_chip_from_the_vulkan_device_name(tmp_path, monkeypatch, x86, names, on):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary = _build(tmp_path, {"libggml-vulkan.so": (VK_SITU,)})
    backend = lc.LlamaCppBackend()
    backend._architecture = "inkling2_loop"
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_mtp_draft_gpu_backend", staticmethod(lambda *a, **k: "vulkan")
    )
    rows = [
        {"index": i, "name": n, "is_igpu": True, "type_known": True} for i, n in enumerate(names)
    ]
    monkeypatch.setattr(lc.LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda *a, **k: rows))
    env = backend._pin_opt_in_spawn_env([binary, "-m", "m.gguf", *WHOLE], {}, None, cpu_only = False)
    assert (env or {}).get(VK_SITU) == ("1" if on else None)


VK_FA512 = "GGML_VK_FA_DIRECT_512"


def test_vk_gemma4_prompts_with_the_windows_driver(tmp_path, monkeypatch, x86):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    width = {"gemma4.embedding_length": 1536}
    monkeypatch.setattr(lc, "_argv_gguf_ints_match", lambda _c, _e, want: want == width)
    both = (VK_FA512, "GGML_VK_ARGMAX_TOPK")
    binary = _build(tmp_path, {"ggml-vulkan.dll": both})
    gemma = {"arch": "gemma4", "backend": "vulkan"}
    on = ([VK_FA512], {VK_FA512: "2"})
    for change in ({}, {"n_gpus": 2}, {"hip_arch": "gfx1151"}):
        assert _run(binary, WHOLE, **{**gemma, **change}) == on, change
    for change in (
        {"arch": "qwen4exp"},
        {"arch": "gemma3"},
        {"backend": "cuda"},
        {"backend": "rocm"},
        {"backend": "cpu"},
    ):
        assert _run(binary, WHOLE, **{**gemma, **change}) == ([], {}), change
    for size, want in ((2560, on), (3840, ([], {})), (2816, ([], {})), (5376, ([], {}))):
        width["gemma4.embedding_length"] = size
        assert _run(binary, WHOLE, **gemma) == want, size
    width["gemma4.embedding_length"] = 1536
    assert _run(binary, ["-ngl", "0"], **gemma) == ([], {})
    for value in ("0", "1", "2"):
        assert _run(binary, WHOLE, env = {VK_FA512: value}, **gemma) == ([], {VK_FA512: value})
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_VK_FA_DIRECT_512", "0")
        assert _run(binary, WHOLE, **gemma) == ([], {})
    for i, names in enumerate(((VK_FA512,), ("GGML_VK_SITU",))):
        (tmp_path / f"old{i}").mkdir()
        old = _build(tmp_path / f"old{i}", {"ggml-vulkan.dll": names})
        assert _run(old, WHOLE, **gemma) == ([], {}), names
    monkeypatch.setattr(lc.sys, "platform", "linux")
    linux = _build(tmp_path, {"libggml-vulkan.so": both})
    assert _run(linux, WHOLE, **gemma) == ([], {})


IDLE_SAVE = "LLAMA_SERVER_IDLE_SAVE"


@pytest.mark.parametrize("lib", ["llama-server", "libllama-server-impl.so"])
def test_server_saves_idle_chats_of_qwen4_on_24_gb(tmp_path, x86, monkeypatch, lib):
    server = _build(tmp_path, {lib: (IDLE_SAVE,)})
    blob = b"\x7fELF" + b"\0" * 32 + IDLE_SAVE.encode() + b"\0" * 32
    repaired = blob + lc._IDLE_SAVE_REPAIR_MARKER + b"\0" * 32
    target = Path(server).parent / lib
    slots = ["--parallel", "4"]

    def run(args = slots, **kw):
        kw.setdefault("gpu_free_mib", [23600])
        kw.setdefault("arch", "qwen4exp")
        return _run(server, args, **kw)

    on = ([IDLE_SAVE], {IDLE_SAVE: "1"})
    target.write_bytes(blob)  # b13683-mix-5be9c23 and older: the switch without the repair
    assert run() == ([], {})
    monkeypatch.setenv("UNSLOTH_SERVER_IDLE_SAVE", "on")
    assert run() == ([], {})
    monkeypatch.delenv("UNSLOTH_SERVER_IDLE_SAVE")
    target.write_bytes(repaired)
    assert run() == run([*slots, *DFLASH]) == run([*slots, *CACHE]) == on
    for free in ([11500], [15900], [31000], None, [23600, 23600]):
        assert run(gpu_free_mib = free) == ([], {}), free
    assert run(["--parallel", "1"]) == run([*slots, "-ngl", "0"]) == ([], {})
    for arch in ("qwen35", "gemma4", "inkling2"):
        assert run(arch = arch) == ([], {})
    for backend in ("rocm", "vulkan", "unified", "metal", "cpu"):
        assert run(backend = backend) == ([], {})
    for value in ("0", "1"):
        assert run(env = {IDLE_SAVE: value}) == ([], {IDLE_SAVE: value})
    with monkeypatch.context() as m:
        m.setattr(lc.sys, "platform", "win32")
        assert run() == ([], {})
    monkeypatch.setenv("UNSLOTH_SERVER_IDLE_SAVE", "off")
    assert run() == ([], {})


@pytest.mark.parametrize(
    "model, identifier, header, qwen4",
    [
        ("Qwen4-35B-A3B-UD-Q4_K_XL.gguf", None, None, True),
        ("model.gguf", "unsloth/Qwen4-35B-A3B-GGUF", None, True),
        ("model.gguf", None, "Qwen4 35B A3B", True),
        ("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", None, None, False),
        ("model.gguf", "unsloth/Qwen3.8-Flash-Next-GGUF", None, False),
        ("model.gguf", None, "Qwen3.8 Flash Next", False),
    ],
)
def test_idle_save_leaves_out_flash_next(
    tmp_path, x86, monkeypatch, model, identifier, header, qwen4
):
    server = _build(tmp_path, {"libllama-server-impl.so": (IDLE_SAVE,)})
    with open(Path(server).parent / "libllama-server-impl.so", "ab") as f:
        f.write(lc._IDLE_SAVE_REPAIR_MARKER + b"\0" * 32)
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._model_identifier = identifier
    backend._gguf_general_name = header
    backend._detected_gpu_free_mib = [23600]
    backend._detected_gpu_count = 1
    backend._mtp_draft_gpu_backend = lambda binary: "cuda"
    cmd = [server, "-m", model, "--parallel", "2"]

    def value(env = {}):
        out = backend._pin_opt_in_spawn_env(cmd, env, (0,), no_gpu = False)
        return (out or env).get(IDLE_SAVE)

    assert value() == ("1" if qwen4 else None)
    assert value({IDLE_SAVE: "1"}) == "1"
    assert value({IDLE_SAVE: "0"}) == "0"
    monkeypatch.setenv("UNSLOTH_SERVER_IDLE_SAVE", "on")
    assert value() == "1"
    monkeypatch.setenv("UNSLOTH_SERVER_IDLE_SAVE", "off")
    assert value() is None


def test_moe_cache_early_resident_gemma4_cuda_needs_safe_scope_marker(tmp_path, monkeypatch):
    safe = _build(tmp_path, {"libllama.so.1.1.1": (EARLY_RES, EARLY_MARK)})
    assert _run(safe, [*MTP, *CACHE], arch = "gemma4") == ([EARLY_RES], {EARLY_RES: "1"})
    unsafe_dir = tmp_path / "unsafe"
    unsafe_dir.mkdir()
    unsafe = _build(unsafe_dir, {"libllama.so.1.1.1": (EARLY_RES,)})
    assert _run(unsafe, [*MTP, *CACHE], arch = "gemma4") == ([], {})
    assert _run(
        safe, [], env = {"LLAMA_ARG_SPEC_TYPE": "draft-mtp", "LLAMA_ARG_MOE_CACHE_MIB": "9000"}
    )[0] == [EARLY_RES]
    for arch in ("inkling2", "inkling2_loop", "qwen4exp", "nemochonk"):
        assert _run(safe, [*MTP, *CACHE], arch = arch) == ([], {})
        assert _run(safe, [*DSPARK, *CACHE], arch = arch) == ([], {})
    for spec in ([], ["--spec-type", "ngram-mod"], DSPARK, DFLASH):
        assert _run(safe, [*spec, *CACHE], arch = "gemma4") == ([], {}), spec
    assert _run(safe, MTP, arch = "gemma4") == ([], {})
    assert _run(safe, [*MTP, "--moe-cache-mib", "0"], arch = "gemma4") == ([], {})
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert _run(safe, [*MTP, *CACHE], arch = "gemma4", backend = backend) == ([], {})
    assert _run(safe, [*MTP, *CACHE], arch = "gemma4", n_gpus = 2) == ([], {})
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_EARLY_RESIDENT", "off")
    assert _run(safe, [*MTP, *CACHE], arch = "gemma4") == ([], {})
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_EARLY_RESIDENT", "on")
    assert _run(unsafe, [*MTP, *CACHE], arch = "gemma4") == ([], {})
    assert _run(safe, [*MTP, *CACHE], arch = "gemma4", n_gpus = 2)[0] == [EARLY_RES]
    assert _run(safe, CACHE, arch = "gemma4") == ([], {})
    assert _run(safe, [*MTP, *CACHE], arch = "inkling2") == ([], {})


FA_ROWS = "GGML_CPU_FA_DECODE_ROWS"
FA_V4 = "GGML_CPU_FA_V4"


def test_cpu_fa_mtp_decode_stack(tmp_path, x86, vnni, monkeypatch):
    model = _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4")
    binary = _build(tmp_path, {"libggml-cpu-zen4.so": (FA_ROWS, FA_V4)})
    chain = ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3"]

    def run(
        args = chain,
        env = None,
        **kwargs,
    ):
        return _route4(binary, model, args, env, on_cpu = True, **kwargs)[0]

    assert run() == [FA_ROWS, FA_V4]
    assert run([], {"LLAMA_ARG_SPEC_TYPE": "mtp"}) == [FA_ROWS, FA_V4]
    for args in ([], DSPARK, DFLASH, ["--spec-type", "ngram-mod"]):
        assert run(args) == []
    for args in (["-fa", "off"], ["-ctk", "q8_0"], ["--cache-type-v", "q4_0"]):
        assert run([*chain, *args]) == []
    assert run(env = {"LLAMA_ARG_CACHE_TYPE_V": "q8_0"}) == []
    assert run(env = {"GGML_CPU_FA_DECODE_SPLIT": "1"}) == []
    assert run(arch = "qwen35") == []
    for args in ([], CPU_EXPERTS, ["--cpu-moe"]):
        assert _route4(binary, model, [*chain, *args])[0] == []
    assert _route4(binary, model, [*chain, "-ngl", "0"])[0] == [FA_ROWS, FA_V4]
    dense = _gguf(tmp_path / "dense.gguf", (("blk.0.attn_q.weight", Q4_K),), arch = "gemma4")
    assert _route4(binary, dense, chain, on_cpu = True)[0] == []
    for value in ("", "0", "trace"):
        env = {FA_ROWS: value}
        assert run(env = env) == []
        assert env == {FA_ROWS: value}
        env = {FA_V4: value}
        assert run(env = env) == [FA_ROWS]
        assert env == {FA_ROWS: "1", FA_V4: value}
    monkeypatch.setenv("UNSLOTH_CPU_FA_V4", "off")
    assert run() == [FA_ROWS]
    monkeypatch.delenv("UNSLOTH_CPU_FA_V4")
    monkeypatch.setenv("UNSLOTH_CPU_FA_DECODE_ROWS", "off")
    assert run() == []
    monkeypatch.delenv("UNSLOTH_CPU_FA_DECODE_ROWS")
    monkeypatch.setattr(lc, "_cpu_has_avx512_vnni", lambda: False)
    assert run() == [FA_ROWS]
    monkeypatch.setattr(lc, "_linux_x86_cpu_vendor", lambda: "GenuineIntel")
    assert run() == []


REPACK_Q51 = "GGML_CPU_REPACK_Q51"


def test_cpu_repack_q51(tmp_path, x86, vnni, monkeypatch):
    q51 = (*GEMMA_Q4K[:3], ("blk.0.ffn_down_exps.weight", 7), GEMMA_Q4K[4])
    model = _gguf(tmp_path / "g.gguf", q51, arch = "gemma4")
    binary = _build(tmp_path, {"libggml-cpu-zen4.so": (REPACK_Q51,)})

    def run(
        args = (),
        env = None,
        **kwargs,
    ):
        return _route4(binary, model, list(args), env, on_cpu = True, **kwargs)[0]

    assert run() == run(MTP) == [REPACK_Q51]
    assert _route4(binary, model, ["-ngl", "0"])[0] == [REPACK_Q51]
    for args in ([], CPU_EXPERTS, ["--cpu-moe"], CACHE):
        assert _route4(binary, model, args)[0] == []
    for args in (["--no-repack"], ["-nr"], CACHE):
        assert run(args) == []
    assert run(env = {"LLAMA_ARG_REPACK": "0"}) == []
    assert run(arch = "qwen4exp") == []
    assert run(env = {REPACK_Q51: "0"}) == []
    other = _gguf(tmp_path / "q8.gguf", GEMMA_Q4K, arch = "gemma4")
    assert _route4(binary, other, on_cpu = True)[0] == []
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libggml-cpu-zen4.so": ("GGML_CPU_FA_QUERY_TILES",)})
    assert REPACK_Q51 not in _route4(old, model, on_cpu = True)[0]
    monkeypatch.setenv("UNSLOTH_CPU_REPACK_Q51", "off")
    assert run() == []
    monkeypatch.delenv("UNSLOTH_CPU_REPACK_Q51")
    monkeypatch.setattr(lc, "_cpu_has_avx512_vnni", lambda: False)
    assert run() == [REPACK_Q51]  # AVX2 has its own packed form
    monkeypatch.setattr(lc, "_linux_x86_cpu_vendor", lambda: "GenuineIntel")
    assert run() == []


def test_cpu_repack_q51_needs_ram_for_the_model(tmp_path, x86, monkeypatch):
    model = _gguf(tmp_path / "g.gguf", (("blk.0.ffn_down_exps.weight", 7),), arch = "gemma4")
    os.truncate(model, 3 * 1024 * 1024)
    binary = _build(tmp_path, {"libggml-cpu-zen4.so": (REPACK_Q51,)})
    for avail, expected in ((3, [REPACK_Q51]), (2, []), (None, [])):
        monkeypatch.setattr(
            lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda a = avail: a)
        )
        assert _route4(binary, model, on_cpu = True)[0] == expected, avail


@pytest.mark.parametrize("keys, expected", [((), []), ((FA_ROWS,), [FA_ROWS]), ((FA_V4,), [])])
def test_cpu_fa_mtp_decode_needs_build_support(tmp_path, x86, vnni, keys, expected):
    binary = _build(tmp_path, {"libggml-cpu-zen4.so": keys})
    model = _gguf(tmp_path / "g.gguf", GEMMA_Q4K, arch = "gemma4")
    assert _route4(binary, model, MTP, on_cpu = True)[0] == expected


def test_cpu_fa_query_tiles_and_pack_k8_cpu_only_x86(tmp_path, x86, monkeypatch):
    binary = _build(tmp_path, {"libggml-cpu-zen4.so": (FA_TILES, FA_PACK8)})
    for on_cpu, args in ((True, ()), (False, ("--device", "none")), (False, ("-ngl", "0"))):
        env: dict = {}
        done = lc._pin_opt_in_env(
            [binary, "-m", "m.gguf", *args],
            env,
            architecture = "gemma4",
            backend = "cpu" if on_cpu else "cuda",
            n_gpus = 0 if on_cpu else 1,
            weights_on_cpu = on_cpu,
        )
        assert done == [FA_TILES, FA_PACK8], (on_cpu, args, done)
        assert env == {FA_TILES: "1", FA_PACK8: "1"}
    env_q: dict = {}
    assert lc._pin_opt_in_env(
        [binary, "-m", "m.gguf"],
        env_q,
        architecture = "qwen35",
        backend = "cpu",
        n_gpus = 0,
        weights_on_cpu = True,
    ) == [FA_TILES]
    for args in ((), ("-ot", "blk\\..*_exps\\.=CPU"), ("--cpu-moe",)):
        assert _run(binary, args, arch = "gemma4") == ([], {})
    for bad_args, bad_env in (
        (("--flash-attn", "off"), {}),
        (("-fa", "0"), {}),
        ((), {"LLAMA_ARG_FLASH_ATTN": "off"}),
        (("--cache-type-k", "q8_0"), {}),
        (("--cache-type-v", "q8_0"), {}),
        ((), {"LLAMA_ARG_CACHE_TYPE_K": "q4_0"}),
    ):
        env_bad = dict(bad_env)
        assert (
            lc._pin_opt_in_env(
                [binary, "-m", "m.gguf", *bad_args],
                env_bad,
                architecture = "gemma4",
                backend = "cpu",
                weights_on_cpu = True,
            )
            == []
        )
    monkeypatch.setenv("UNSLOTH_CPU_FA_QUERY_TILES", "0")
    assert (
        lc._pin_opt_in_env(
            [binary, "-m", "m.gguf"],
            {},
            architecture = "gemma4",
            backend = "cpu",
            weights_on_cpu = True,
        )
        == []
    )
    monkeypatch.setenv("UNSLOTH_CPU_FA_QUERY_TILES", "on")
    monkeypatch.setenv("UNSLOTH_CPU_FA_PACK_K8", "off")
    assert lc._pin_opt_in_env(
        [binary, "-m", "m.gguf"],
        {},
        architecture = "gemma4",
        backend = "cpu",
        weights_on_cpu = True,
    ) == [FA_TILES]
    assert _run(binary, (), arch = "gemma4") == ([], {})
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    assert (
        lc._pin_opt_in_env(
            [binary, "-m", "m.gguf"],
            {},
            architecture = "gemma4",
            backend = "cpu",
            weights_on_cpu = True,
        )
        == []
    )


def test_cpu_repack_mmid_gemm_cpu_only_gpt_oss_mxfp4(tmp_path, x86, monkeypatch):
    binary = _build(tmp_path, {"libggml-cpu-zen4.so": (REPACK_MMID,)})
    mxfp4_moe = _gguf(
        tmp_path / "gpt.gguf",
        (("blk.0.ffn_gate_exps.weight", MXFP4), ("blk.0.attn_q.weight", Q8_0)),
        arch = "gpt-oss",
    )
    q8_moe = _gguf(
        tmp_path / "gpt_q8.gguf",
        (("blk.0.ffn_gate_exps.weight", Q8_0), ("blk.0.attn_q.weight", MXFP4)),
        arch = "gpt-oss",
    )

    def run_mmid(
        model,
        args = (),
        env = None,
        on_cpu = False,
        arch = "gpt-oss",
        binary = binary,
    ):
        out = {} if env is None else dict(env)
        done = lc._pin_opt_in_env(
            [binary, "-m", model, *args],
            out,
            architecture = arch,
            backend = "cpu" if on_cpu else "cuda",
            n_gpus = 0 if on_cpu else 1,
            weights_on_cpu = on_cpu,
        )
        return done, out

    assert run_mmid(mxfp4_moe, on_cpu = True) == ([REPACK_MMID], {REPACK_MMID: "1"})
    for args in (("--device", "none"), ("-ngl", "0")):
        assert run_mmid(mxfp4_moe, args)[0] == [REPACK_MMID], args
    assert run_mmid(mxfp4_moe, ("-nr", "--repack"), on_cpu = True)[0] == [REPACK_MMID]
    for args in ((), ("--cpu-moe",), ("-ot", "exps=CPU"), ("--cpu-moe", *CACHE)):
        assert run_mmid(mxfp4_moe, args) == ([], {}), args
    assert run_mmid(mxfp4_moe, CACHE, on_cpu = True) == ([], {})
    assert run_mmid(mxfp4_moe, ("--no-repack",), on_cpu = True) == ([], {})
    assert run_mmid(mxfp4_moe, ("--repack", "-nr"), on_cpu = True) == ([], {})
    assert run_mmid(mxfp4_moe, env = {"LLAMA_ARG_REPACK": "0"}, on_cpu = True)[0] == []
    assert run_mmid(mxfp4_moe, env = {"GGML_CPU_TILED_MM_FORCE": "1"}, on_cpu = True)[0] == []
    assert run_mmid(q8_moe, on_cpu = True) == ([], {})
    for arch in ("qwen3moe", "qwen4exp", "gemma4", "inkling2"):
        assert run_mmid(mxfp4_moe, on_cpu = True, arch = arch) == ([], {}), arch
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert run_mmid(mxfp4_moe, on_cpu = True) == ([], {})
    monkeypatch.setenv("UNSLOTH_CPU_REPACK_MMID_GEMM", "on")
    assert run_mmid(mxfp4_moe, on_cpu = True) == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    assert run_mmid(mxfp4_moe, on_cpu = True) == ([], {})
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    assert run_mmid(mxfp4_moe, ("--cpu-moe",)) == ([], {})
    monkeypatch.setenv("UNSLOTH_CPU_REPACK_MMID_GEMM", "off")
    assert run_mmid(mxfp4_moe, on_cpu = True) == ([], {})
    monkeypatch.delenv("UNSLOTH_CPU_REPACK_MMID_GEMM")
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    old_bin = _build(old_dir, {"libggml-cpu-zen4.so": ("GGML_CPU_MMID_LOCAL_WIDE",)})
    asked = []
    monkeypatch.setattr(lc, "_gguf_weight_types", lambda path: asked.append(path))
    assert run_mmid(mxfp4_moe, on_cpu = True, binary = old_bin) == ([], {})
    assert asked == []


LOOP_SEED = "LLAMA_MOE_CACHE_SEED"
LOOP_GUARD = "UNSLOTH_INKLING_CACHE_REFILL_GUARD"
LOOP_KEYS = {
    "inkling2_loop": ("loop.start", "loop.end", "loop.count"),
    "inkling2": ("loop.core_start", "loop.core_end", "num_loops"),
}


def _loop_gguf(
    path: Path,
    layouts,
    start = 1,
    end = 4,
    count = 3,
    scale = 128,
    arch = "inkling2_loop",
) -> str:
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    names = LOOP_KEYS[arch]
    kvs = [s("general.architecture") + struct.pack("<I", 8) + s(arch)]
    kvs += [
        s(f"{arch}.{key}") + struct.pack("<II", 4, value)
        for key, value in zip(names, (start, end, count))
    ]
    kvs.append(s(f"{arch}.loop.varying") + struct.pack("<I?", 7, False))
    tensors = []
    for il, layout in enumerate(layouts):
        if layout is None:
            continue
        ggml_type, rows = layout if isinstance(layout, tuple) else (layout, scale)
        tensors.append(
            s(f"blk.{il}.ffn_down_exps.weight")
            + struct.pack("<I3QIQ", 3, 64, 64, 128, ggml_type, 0)
        )
        tensors.append(s(f"blk.{il}.ffn_down_exps.scale") + struct.pack("<IQIQ", 1, rows, 0, 0))
        tensors.append(s(f"blk.{il}.attn_q.weight") + struct.pack("<I2QIQ", 2, 64, 64, il, 0))
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs + tensors)
    )
    return str(path)


def _lone(path: str) -> tuple:
    return lc._gguf_lone_loop_layers(lc._gguf_shard_stats(path))


@pytest.mark.parametrize("arch", LOOP_KEYS)
def test_lone_loop_layers_from_the_header(tmp_path, arch):
    def lone(name, layouts, **kw):
        return _lone(_loop_gguf(tmp_path / f"{name}.gguf", layouts, arch = arch, **kw))

    assert lone("a", (40, 16, 40, 16, 40)) == (2,)
    assert lone("b", (16, 40, 40, 40, 16)) == ()
    assert lone("c", (40, 40, 40, 40), count = 1) == ()
    assert lone("d", (40, 16, 17, 18), count = 1) == ()
    assert lone("e", (40, 40, (40, 64), 40)) == (2,)


def test_lone_loop_layers_over_every_shard(tmp_path):
    def split(name, first, second):
        paths = [tmp_path / f"{name}-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for path, layouts in zip(paths, (first, second)):
            _loop_gguf(path, layouts)
        return paths

    paths = split("lone", (40, 40, 40, None), (None, None, None, 16))
    assert _lone(str(paths[0])) == (3,)
    assert _lone(str(split("even", (16, 40, None, None), (None, None, 40, 40))[0])) == ()
    paths[1].unlink()
    with pytest.raises(FileNotFoundError):
        _lone(str(paths[0]))


def test_looped_layer_alone_in_its_cache_group_turns_the_refill_off(tmp_path, monkeypatch):
    lone = _loop_gguf(tmp_path / "lone.gguf", (40, 16, 40, 16))
    even = _loop_gguf(tmp_path / "even.gguf", (16, 40, 40, 40))
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    binary = _build(old, {"libllama.so.1.1.1": (LOOP_SEED,)})
    fixed = _build(new, {"libllama.so.1.1.1": (LOOP_SEED, lc._MOE_CACHE_LOOP_FIX_MARKER.decode())})

    def run(
        model = lone,
        args = CACHE,
        env = None,
        arch = "inkling2_loop",
        binary = binary,
        **kw,
    ):
        out = dict(env or {})
        kw = {"backend": "cuda", "n_gpus": 1, **kw}
        done = lc._pin_opt_in_env([binary, "-m", model, *args], out, architecture = arch, **kw)
        return done, out

    on = ([LOOP_SEED], {LOOP_SEED: "0"})
    for backend in ("cuda", "rocm", "vulkan", "unknown"):
        assert run(backend = backend) == on, backend
    assert run(n_gpus = 2) == on
    assert run(args = ("--moe-cache-mib", "1500")) == on
    env = {"LLAMA_ARG_MOE_CACHE_MIB": "auto"}
    assert run(args = (), env = env) == ([LOOP_SEED], {**env, LOOP_SEED: "0"})
    for args in ((), ("--moe-cache-mib", "0")):
        assert run(args = args) == ([], {}), args
    assert run(model = even) == ([], {})
    visits = _loop_gguf(tmp_path / "visits.gguf", (40, 16, 40, 16), arch = "inkling2")
    assert run(model = visits, arch = "inkling2") == on
    assert run(arch = "qwen4exp") == ([], {})
    assert run(model = str(tmp_path / "missing.gguf")) == ([], {})
    assert run(binary = fixed) == ([], {})
    early = tmp_path / "early"
    early.mkdir()
    shared = "a looped layer reads the slots of its first visit"
    assert run(binary = _build(early, {"libllama.so.1.1.1": (LOOP_SEED, shared)})) == on
    assert run(env = {LOOP_SEED: "1"}) == ([], {LOOP_SEED: "1"})
    monkeypatch.setenv(LOOP_GUARD, "on")
    assert run(binary = fixed) == ([], {})
    assert run() == on
    monkeypatch.setenv(LOOP_GUARD, "off")
    assert run() == ([], {})


Q8_THREE = "GGML_CPU_Q8_THREE"


def test_cpu_q8_three_needs_cpu_only_and_two_drafts(tmp_path, x86, monkeypatch):
    binary = _build(tmp_path, {"libggml-cpu-haswell.so": (Q8_THREE,)})

    def run(
        args = MTP,
        env = None,
        on_cpu = True,
        arch = "qwen4exp",
        binary = binary,
    ):
        out = dict(env or {})
        done = lc._pin_opt_in_env(
            [binary, "-m", "m.gguf", *args],
            out,
            architecture = arch,
            backend = "cpu" if on_cpu else "cuda",
            n_gpus = 0 if on_cpu else 1,
            weights_on_cpu = on_cpu,
        )
        assert out.get(Q8_THREE) == ("1" if done else (env or {}).get(Q8_THREE))
        return done

    dspark2 = [*DSPARK, "--spec-draft-n-max", "2"]
    assert run() == [Q8_THREE]
    assert run(["--spec-type", "ngram-mod,draft-mtp", "--draft-max=2"]) == [Q8_THREE]
    assert run(["--spec-type", "draft-mtp"], {"LLAMA_ARG_SPEC_DRAFT_N_MAX": "2"}) == [Q8_THREE]
    assert run(dspark2, arch = "inkling2") == [Q8_THREE]
    assert run([*MTP, "-ngl", "0"], on_cpu = False) == [Q8_THREE]
    for args in (
        [],
        ["--spec-type", "ngram-mod"],
        DSPARK,
        DFLASH,
        [*MTP[:3], "3"],
        [*MTP, "--draft-max", "4"],
    ):
        assert run(args) == [], args
    assert run(["--spec-type", "draft-mtp"], {"LLAMA_ARG_SPEC_DRAFT_N_MAX": "3"}) == []
    assert run(["--spec-type", "draft-mtp"], {"LLAMA_ARG_DRAFT_MAX": "x"}) == []
    for args in (MTP, [*MTP, *CACHE], [*MTP, "--cpu-moe"], [*MTP, *CPU_EXPERTS]):
        assert run(args, on_cpu = False) == [], args
    for arch in ("gemma4", "qwen35", "nemochonk"):
        assert run(arch = arch) == [], arch
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libggml-cpu-zen4.so": ("GGML_CPU_FP4_ROWS4",)})
    assert run(binary = old) == []
    assert run(env = {Q8_THREE: "0"}) == []
    monkeypatch.setenv("UNSLOTH_CPU_Q8_THREE", "off")
    assert run() == []
    monkeypatch.delenv("UNSLOTH_CPU_Q8_THREE")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert run() == []
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    assert run() == []


BLAS_PREINIT = "GGML_CUDA_BLAS_PREINIT"


@pytest.mark.parametrize("arch", ["inkling2", "inkling2_loop"])
def test_inkling_on_radeon_makes_no_hipblas_handle_before_it_needs_one(tmp_path, monkeypatch, arch):
    binary = _build(tmp_path, {"libggml-hip.so": (BLAS_PREINIT,)})
    whole = ["--fit", "off", "-ngl", "-1"]
    run = lambda args = whole, **kw: _run(binary, args, **{"arch": arch, "backend": "rocm", **kw})
    assert run() == ([BLAS_PREINIT], {BLAS_PREINIT: "0"})
    assert run([*whole, "--n-cpu-moe", "1", "--moe-cache-mib", "144"])[0] == [BLAS_PREINIT]
    # --fit measures the free memory after the handle was made.
    for args in ([], ["--fit", "on"], CACHE, [*whole, "--device", "none"]):
        assert run(args)[0] == [], args
    for kw in ({"backend": "cuda"}, {"backend": "vulkan"}, {"n_gpus": 2}, {"arch": "qwen4exp"}):
        assert run(**kw)[0] == [], kw
    assert run(env = {BLAS_PREINIT: "1"})[1] == {BLAS_PREINIT: "1"}
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libggml-hip.so": ("GGML_CUDA_POOL_CROSS_FLUSH",)})
    assert _run(old, whole, arch = arch, backend = "rocm")[0] == []
    monkeypatch.setenv("UNSLOTH_INKLING_ROCM_BLAS_PREINIT", "off")
    assert run()[0] == []


STAGE_LOOP = "LLAMA_MOE_PROMPT_STAGE_LOOP"


@pytest.mark.parametrize("arch", ["inkling2", "inkling2_loop"])
def test_inkling_uploads_looped_down_experts_early(tmp_path, x86, monkeypatch, arch):
    binary = _build(tmp_path, {"libllama.so.1.1.1": (STAGE_LOOP,)})
    assert _run(binary, CACHE, arch = arch, gpu_free_mib = [15000]) == ([STAGE_LOOP], {STAGE_LOOP: "1"})
    for free in ([7600], [12000], None):
        assert _run(binary, CACHE, arch = arch, gpu_free_mib = free)[0] == [], free
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert (
            _run(binary, CACHE, arch = arch, backend = backend, gpu_free_mib = [15000])[0] == []
        ), backend
    assert _run(binary, CACHE, arch = arch, n_gpus = 2, gpu_free_mib = [15000])[0] == []
    assert _run(binary, [*CACHE, "-ngl", "0"], arch = arch, gpu_free_mib = [15000])[0] == []
    assert _run(binary, [], arch = arch, gpu_free_mib = [15000])[0] == []
    _, env = _run(binary, CACHE, env = {STAGE_LOOP: "0"}, arch = arch, gpu_free_mib = [15000])
    assert env == {STAGE_LOOP: "0"}
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_INKLING_STAGE_LOOP", "off")
        assert _run(binary, CACHE, arch = arch, gpu_free_mib = [15000])[0] == []
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, CACHE, arch = arch, gpu_free_mib = [15000])[0] == []


def test_early_down_upload_leaves_other_models_and_older_builds_alone(tmp_path):
    binary = _build(tmp_path, {"libllama.so.1.1.1": (STAGE_LOOP,)})
    for arch in ("gemma4", "qwen4exp", "muse-glimmer", "nemochonk", "qwen35"):
        assert _run(binary, CACHE, arch = arch, gpu_free_mib = [15000])[0] == [], arch
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libllama.so.1.1.1": ("LLAMA_MOE_PROMPT_STAGE_ANY",)})
    assert _run(old, CACHE, arch = "inkling2", gpu_free_mib = [15000]) == ([], {})


@pytest.mark.parametrize("backend, cpu", [("cuda", False), ("cuda", True), ("cpu", True)])
def test_waiting_prompts_get_a_share_with_several_slots(tmp_path, x86, monkeypatch, backend, cpu):
    env, switch = "LLAMA_SERVER_PROMPT_SHARE", "UNSLOTH_SERVER_PROMPT_SHARE"
    run = functools.partial(_run, weights_on_cpu = cpu)
    binary = _build(tmp_path, {"libllama-server-impl.so": (env,)})
    slots = ["--parallel", "2", *MTP]
    on = ([env], {env: "25"})
    assert run(binary, slots, arch = "gemma4", backend = backend) == on
    assert run(binary, slots, arch = "qwen35", backend = backend) == on
    assert run(binary, slots, arch = "gemma4", backend = backend, n_gpus = 2) == on
    for argv in (["--parallel", "1", *MTP], MTP, [*slots, "-np", "1"]):
        assert run(binary, argv, arch = "gemma4", backend = backend) == ([], {})
    assert run(binary, slots, env = {env: "0"}, arch = "gemma4", backend = backend) == (
        [],
        {env: "0"},
    )
    with monkeypatch.context() as m:
        m.setenv(switch, "off")
        assert run(binary, slots, arch = "gemma4", backend = backend) == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "win32")
    for place in (["-ngl", "-1", "--fit", "off"], ["--fit", "on", "--moe-cache-mib", "auto"]):
        got = run(binary, [*slots, *place], arch = "gemma4", backend = backend)
        assert got == (on if backend == "cuda" else ([], {})), place
    monkeypatch.setattr("platform.machine", lambda: "ARM64")
    assert run(binary, slots, arch = "gemma4", backend = backend) == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    assert run(binary, slots, arch = "gemma4", backend = backend) == ([], {})


@pytest.mark.parametrize("backend", ["rocm", "unified", "vulkan"])
def test_the_prompt_share_is_on_for_strix_halo_under_linux_only(
    tmp_path, x86, monkeypatch, backend
):
    env = "LLAMA_SERVER_PROMPT_SHARE"
    binary = _build(tmp_path, {"libllama-server-impl.so": (env,)})
    run = functools.partial(_run, binary, arch = "gemma4", backend = backend)
    slots = ["--parallel", "2", *MTP]
    assert run(slots, hip_arch = "gfx1151") == ([env], {env: "25"})
    assert run(MTP, hip_arch = "gfx1151") == ([], {})
    for other in ("gfx1100", "gfx1200", "gfx1201", None):
        assert run(slots, hip_arch = other) == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert run(slots, hip_arch = "gfx1151") == ([], {})


def test_a_server_without_the_prompt_share_gets_no_switch(tmp_path, x86):
    old = _build(tmp_path, {"libllama-server-impl.so": ("LLAMA_SERVER_PROMPT_CACHE",)})
    assert _run(old, ["--parallel", "4", *MTP], arch = "gemma4") == ([], {})


CHAIN = "LLAMA_MOE_PROMPT_CHAIN"
EXPERTS_AT = "LLAMA_MOE_EXPERTS_AT"
Q4_GGUF = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"
IQ3_GGUF = "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"
POOL = FLOOR
ROOM = {POOL: "384", GRAPHS: "384"}
ROOM_16 = {POOL: "288", GRAPHS: "224"}
ROOM_16_IQ3 = {POOL: "296", GRAPHS: "384"}


def _from_ram(ubatch, model = Q4_GGUF):
    return ["-m", model, *CACHE, "--load-mode", "none", "--ubatch-size", ubatch]


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(lc, "_x86_64_linux_or_windows", lambda: True)


def _prompt_switches(
    tmp_path,
    args = _from_ram("2048"),
    *,
    reads = (CHAIN, EXPERTS_AT),
    arch = "qwen4exp",
    sm = 89,
    free = (24100,),
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    binary = _build(at, {"libllama.so.1.1.1": reads, "llama.dll": reads})
    done, env = _run(binary, args, arch = arch, cuda_sm = sm, gpu_free_mib = free, **kw)
    return {k: env[k] for k in (CHAIN, EXPERTS_AT) if k in done}


@pytest.mark.parametrize(
    "ubatch, model, free, env",
    [
        ("2048", Q4_GGUF, (24100,), {}),
        ("2048", Q4_GGUF, (12000,), ROOM),
        ("1536", Q4_GGUF, (11916,), ROOM),
        ("1024", Q4_GGUF, (16100,), ROOM_16),
        ("1536", IQ3_GGUF, (11916,), ROOM),
        ("1024", IQ3_GGUF, (16100,), ROOM_16_IQ3),
    ],
)
def test_prompt_switches_on_the_measured_launches(tmp_path, linux, ubatch, model, free, env):
    args = _from_ram(ubatch, "/models/" + model)
    got = _prompt_switches(tmp_path, args, free = free, env = dict(env))
    assert got == {CHAIN: "1", EXPERTS_AT: "1"}


@pytest.mark.parametrize(
    "ubatch, free, room", [("1024", 16100, ROOM_16), ("1536", 11916, ROOM), ("2048", 12000, ROOM)]
)
def test_prompt_switches_need_a_launch_that_keeps_256_mib_free(tmp_path, linux, ubatch, free, room):
    def switches(**env):
        return _prompt_switches(tmp_path, _from_ram(ubatch), free = (free,), env = env)

    assert switches() == {}
    for name in room:
        assert switches(**{name: room[name]}) == {}, name
        for less in (str(int(room[name]) - 32), "all"):
            assert switches(**{**room, name: less}) == {}, (name, less)
    assert switches(**room) == {CHAIN: "1", EXPERTS_AT: "1"}


@pytest.mark.parametrize(
    "case",
    [
        {"args": _from_ram("512")},
        {"args": _from_ram("2048", IQ3_GGUF), "free": (16100,), "env": dict(ROOM)},
        {"args": _from_ram("1024", IQ3_GGUF), "free": (16100,), "env": dict(ROOM_16)},
        {"args": _from_ram("1536")},
        {"args": _from_ram("2048", IQ3_GGUF)},
        {"args": _from_ram("2048", "Qwen4-35B-A3B-UD-Q8_K_XL.gguf")},
        {"args": _from_ram("2048", "Qwen4-235B-A22B-UD-Q4_K_XL.gguf")},
        {"args": ["-m", Q4_GGUF, *CACHE, "--load-mode", "none"]},
        {"args": ["-m", Q4_GGUF, *CACHE, "--ubatch-size", "2048"]},
        {"args": [*_from_ram("2048"), "--mlock"]},
        {"args": [*_from_ram("2048"), "--moe-cache-mib", "0"]},
        {"args": ["-m", Q4_GGUF, "--load-mode", "none", "--ubatch-size", "2048"]},
        {"arch": "gemma4"},
        {"arch": "inkling2"},
        {"arch": "qwen35moe"},
        {"sm": 86},
        {"sm": 120},
        {"sm": None},
        {"args": _from_ram("1024"), "free": (7900,), "env": dict(ROOM)},
        {"args": _from_ram("1536"), "free": (10600,), "env": dict(ROOM)},
        {"free": None},
        {"free": (24100, 24100)},
        {"backend": "rocm"},
        {"n_gpus": 2},
        {"reads": ("LLAMA_MOE_PROMPT_UP_DMA",)},
        {"env": {CHAIN: "0"}},
    ],
)
def test_prompt_switches_stay_off_elsewhere(tmp_path, linux, case):
    assert _prompt_switches(tmp_path, **case) == {}


@pytest.mark.parametrize(
    "launch, room",
    [
        (_but(IQ3_12, ctx = "131072", target = "1104"), ROOM),
        (IQ3_16, ROOM_16_IQ3),
        (_but(IQ3_16, ctx = "32768"), ROOM_16_IQ3),
        (_but(IQ3_16, ctx = "49152"), ROOM_16_IQ3),
        (_but(Q4_16, free = 15000), ROOM_16),
        (_but(IQ3_16, free = 14849), ROOM_16_IQ3),
        (_but(IQ3_16, free = 15360), ROOM_16_IQ3),
    ],
)
def test_launches_get_the_room_for_the_prompt_switches_on_rtx_40(
    tmp_path, linux, monkeypatch, launch, room
):
    def build(name, *reads):
        (at := tmp_path / name).mkdir()
        return _build(at, {"libllama.so.1.1.1": reads, "libggml-cuda.so.1.2.0": (GRAPHS,)})

    new, old = build("new", FLOOR, CHAIN, EXPERTS_AT), build("old", FLOOR)

    def env_of(
        launch,
        binary = new,
        **kw,
    ):
        kw = {"arch": "qwen4exp", "gpu_free_mib": [launch[1]], "cuda_sm": 89, **kw}
        kw["env"] = {**PARTIAL, **kw.get("env", {})}
        return _run(binary, _qwen4(*launch), **kw)[1]

    low = lc._prompt_rest_too_low(_qwen4(*launch), PARTIAL, int(room[POOL]), int(room[GRAPHS]))
    want = {**room, CHAIN: "1", EXPERTS_AT: "1"}
    on_rtx_50 = launch[1:3] == (11700, "131072")
    assert {k: v for k, v in env_of(launch).items() if k in want} == want
    if on_rtx_50:
        fast, slow = (env_of(launch, cuda_sm = 120, link_gbps = x) for x in (15.752, 7.88))
        assert {k: v for k, v in fast.items() if k in want} == want
        assert slow.get(POOL) != "384" and CHAIN not in slow
    for got in (
        *(env_of(launch, cuda_sm = sm) for sm in (86, 120, None)),
        env_of(_but(launch, ubatch = "512")),
        env_of(_but(launch, more = tuple(DFLASH))),
        env_of(launch, backend = "rocm"),
        env_of(launch, old),
    ):
        assert low or got.get(POOL) != room[POOL], got
        assert not {CHAIN, EXPERTS_AT} & set(got), got
    limits = lambda env: (env.get(POOL), env.get(GRAPHS))
    off = env_of(launch, env = {CHAIN: "0"})
    assert limits(off) == limits(env_of(launch, old)) and EXPERTS_AT not in off
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    off = env_of(launch)
    assert limits(off) == limits(env_of(launch, old)) and not {CHAIN, EXPERTS_AT} & set(off)


@pytest.mark.parametrize("ctx,free", [("24576", 15754), ("66560", 15754), ("32768", 15000)])
def test_qwen4_iq3_gets_no_prompt_room_at_a_context_that_was_not_timed(tmp_path, linux, ctx, free):
    libs = {"libllama.so.1.1.1": (FLOOR, CHAIN, EXPERTS_AT), "libggml-cuda.so.1.2.0": (GRAPHS,)}
    args = _qwen4(*_but(IQ3_16, ctx = ctx))
    env = _run(_build(tmp_path, libs), args, arch = "qwen4exp", gpu_free_mib = [free], cuda_sm = 89)[1]
    assert not {GRAPHS, CHAIN, EXPERTS_AT} & set(env)


def test_qwen4_iq3_on_a_16_gb_windows_card_with_a_desktop_gets_the_prompt_switches(
    tmp_path, linux, monkeypatch
):
    args = [*_from_ram("1024", IQ3_GGUF), *DFLASH[:-1], "3", "-c", "65536", "--parallel", "2"]
    args += ["--fit", "on", "--fit-target", "2048"]
    every = {CHAIN: "1", EXPERTS_AT: "1", POOL: "192"}

    def run(
        extra = (),
        reads = tuple(every),
        **kw,
    ):
        (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
        kw = {"arch": "qwen4exp", "gpu_free_mib": (15000,), "cuda_sm": 120, **kw}
        kw = {"link_gbps": 15.752, **kw}
        env = _run(_build(at, {"llama.dll": reads}), [*args, *extra], **kw)[1]
        return {k: v for k, v in env.items() if k in every}

    assert run() == {}
    monkeypatch.setattr(sys, "platform", "win32")
    for free in (14337, 15000, 15360, 15361):
        assert run(gpu_free_mib = (free,)) == every, free
    assert run(env = {"LLAMA_KV_LEND": "0"}) == every
    for kw in (
        {"gpu_free_mib": (14336,)},
        {"link_gbps": 7.88},
        {"link_gbps": None},
        {"cuda_sm": 89},
        {"backend": "rocm"},
        {"gpu_free_mib": (15000, 15000), "n_gpus": 2},
        {"env": {"LLAMA_KV_LEND": "8192"}},
        {"reads": (CHAIN, EXPERTS_AT)},
    ):
        assert run(**kw) == {}, kw
    for flag, value in (
        ("-m", Q4_GGUF),
        ("-c", "32768"),
        ("--fit-target", "1024"),
        ("--ubatch-size", "2048"),
        ("--cache-type-k", "q8_0"),
        ("--load-mode", "mmap"),
        ("--spec-type", "draft-mtp"),
    ):
        assert run((flag, value)) == {}, flag
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MOE_EXPERTS_AT", "off")
        assert run() == {CHAIN: "1", POOL: "192"}
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    assert run() == {}


def test_qwen4_with_the_longer_context_on_a_12_gb_windows_card_gets_the_prompt_switches(
    tmp_path, linux, monkeypatch
):
    args = [*_from_ram("1536", IQ3_GGUF), "--spec-type", "draft-mtp", "-c", "131072"]
    args += ["--fit", "on", "--fit-target", "1104"]
    every = {CHAIN: "1", EXPERTS_AT: "1", POOL: "384", "LLAMA_MOE_PROMPT_CHAIN_LAYER": "1"}
    lends = {"LLAMA_KV_LEND": "20480"}

    def run(extra = (), **kw):
        (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
        kw = {"arch": "qwen4exp", "gpu_free_mib": (11700,), "cuda_sm": 120, "env": {**lends}, **kw}
        kw = {"link_gbps": 15.752, **kw}
        env = _run(_build(at, {"llama.dll": tuple(every)}), [*args, *extra], **kw)[1]
        return {k: v for k, v in env.items() if k in every}

    monkeypatch.setattr(sys, "platform", "win32")
    for free in (10600, 11700, 12288):
        assert run(gpu_free_mib = (free,)) == every, free
    q4 = ("-m", Q4_GGUF, "--fit-target", "1024", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0")
    # RTX 40 and RTX 30 get them for UD-Q4_K_XL only.
    few = (*q4, "--fit-target", "1280", "--spec-draft-n-ubatch", "256")
    for sm in (86, 89, 120):
        assert run(q4, cuda_sm = sm) == run(few, cuda_sm = sm) == every, sm
    assert run((*q4, "--fit-target", "1280")) == run((*few, "--fit-target", "1024")) == {}
    for kw in (
        {"env": {}},
        {"env": {"LLAMA_KV_LEND": "0"}},
        {"gpu_free_mib": (10599,)},
        {"gpu_free_mib": (12289,)},
        {"link_gbps": 7.88},
        {"cuda_sm": 89},
    ):
        assert run(**kw) == {}, kw
    for flag, value in (
        ("-m", Q4_GGUF),
        ("-c", "65536"),
        ("--fit-target", "1024"),
        ("--ubatch-size", "1024"),
        ("--load-mode", "mmap"),
        ("--spec-type", "draft-dflash"),
    ):
        assert run((flag, value)) == {}, flag
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MOE_EXPERTS_AT", "off")
        assert run() == {CHAIN: "1", POOL: "384"}
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    assert run() == {}


def test_qwen4_iq3_on_a_12_gb_windows_card_with_32_gb_of_ram_gets_the_prompt_switches(
    tmp_path, linux, monkeypatch
):
    args = [*_from_ram("1536", IQ3_GGUF), "--spec-type", "draft-mtp", "-c", "32768"]
    args += ["--fit", "on", "--fit-target", "1152"]
    every = {CHAIN: "1", EXPERTS_AT: "1", POOL: "384"}

    def run(extra = (), **kw):
        (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
        kw = {"arch": "qwen4exp", "gpu_free_mib": (11700,), "cuda_sm": 120, "env": {}, **kw}
        kw = {"link_gbps": 15.752, **kw}
        libs = {"llama.dll": (*every, "LLAMA_MOE_PROMPT_CHAIN_LAYER")}
        env = _run(_build(at, libs), [*args, *extra], **kw)[1]
        return {k: v for k, v in env.items() if k.startswith("LLAMA_MOE_")}

    monkeypatch.setattr(sys, "platform", "win32")
    for free in (11521, 11700, 12288):
        assert run(gpu_free_mib = (free,)) == every, free
    for kw in (
        {"env": {"LLAMA_KV_LEND": "20480"}},
        {"gpu_free_mib": (11520,)},
        {"gpu_free_mib": (12289,)},
        {"link_gbps": 7.88},
        {"cuda_sm": 89},
        {"backend": "rocm"},
    ):
        assert run(**kw) == {}, kw
    for flag, value in (
        ("-m", Q4_GGUF),
        ("-c", "65536"),
        ("--fit-target", "1024"),
        ("--ubatch-size", "1024"),
        ("--cache-type-k", "q8_0"),
        ("--load-mode", "mmap"),
        ("--spec-type", "draft-dflash"),
    ):
        assert run((flag, value)) == {}, flag


def test_prompt_switches_on_windows_only_for_the_timed_16_gb_launches(tmp_path, linux, monkeypatch):
    both = {CHAIN: "1", EXPERTS_AT: "1"}
    iq3 = [*_from_ram("1024", IQ3_GGUF), *DFLASH]
    timed = {"sm": 120, "free": (15754,), "link_gbps": 15.752}
    assert _prompt_switches(tmp_path, iq3, **timed) == {}
    monkeypatch.setattr(sys, "platform", "win32")
    assert _prompt_switches(tmp_path, iq3, **timed) == both
    assert _prompt_switches(tmp_path, [*_from_ram("1024"), *MTP], **timed) == both
    for args in (iq3, [*_from_ram("1024"), *MTP]):
        env = {"LLAMA_KV_LEND": "0"}
        assert _prompt_switches(tmp_path, args, env = env, **timed) == both
        assert env["LLAMA_KV_LEND"] == "0"
        assert _prompt_switches(tmp_path, args, env = {"LLAMA_KV_LEND": "8192"}, **timed) == {}
    for args in (
        [*_from_ram("1024"), *DFLASH],
        [*_from_ram("2048"), *MTP],
        [*_from_ram("2048", IQ3_GGUF), *DFLASH],
        [*_from_ram("1024", IQ3_GGUF), *MTP],
        [*iq3, "--moe-cache-mib", "0"],
        ["-m", IQ3_GGUF, *CACHE, "--ubatch-size", "1024", *DFLASH],
    ):
        assert _prompt_switches(tmp_path, args, **timed) == {}, args
    for other in (
        {"sm": 89},
        {"sm": 121},
        {"free": (11500,)},
        {"free": (24100,)},
        {"arch": "gemma4"},
        {"backend": "rocm"},
        {"n_gpus": 2},
        {"link_gbps": 7.88},
        {"link_gbps": None},
        {"env": {"LLAMA_KV_LEND": "8192"}},
        {"env": {CHAIN: "0"}},
    ):
        assert _prompt_switches(tmp_path, iq3, **{**timed, **other}) == {}, other
    asked = []
    timed["link_gbps"] = lambda: asked.append(1) or 31.5
    assert _prompt_switches(tmp_path, iq3, **timed) == both and asked
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    assert _prompt_switches(tmp_path, iq3, **timed) == {}


@pytest.mark.parametrize(
    "ids, pci, caps, links, want",
    [
        ((0,), True, {0: 120}, {0: 15.752}, True),
        ((0,), True, {0: 120}, {0: 7.88}, False),
        ((0,), True, {0: 120}, {}, False),
        ((0,), True, {0: 120, 1: 120}, {1: 31.5}, False),
        ((1,), True, {0: 120, 1: 120}, {0: 7.88, 1: 31.5}, True),
        ((0,), False, {0: 120}, {0: 31.5}, True),
        ((0,), False, {0: 120, 1: 120}, {1: 31.5}, False),
        (None, None, {0: 120}, {0: 31.5}, True),
        ((0,), None, {}, {0: 31.5}, True),
    ],
)
def test_the_link_is_the_one_of_the_launch_card(
    tmp_path, linux, monkeypatch, ids, pci, caps, links, want
):
    monkeypatch.setattr(sys, "platform", "win32")
    cls = lc.LlamaCppBackend
    monkeypatch.setattr(cls, "_GPU_IDS_ARE_PCI_INDICES", pci)
    monkeypatch.setattr(cls, "_nvidia_host_links", staticmethod(lambda: links))
    monkeypatch.setattr(cls, "_cuda_compute_caps", staticmethod(lambda: caps))
    monkeypatch.setattr(cls, "_single_cuda_gpu_sm", classmethod(lambda c, i: 120))
    monkeypatch.setattr(cls, "_mtp_draft_gpu_backend", lambda self, b: "cuda")
    backend = cls.__new__(cls)
    backend._architecture = "qwen4exp"
    backend._detected_gpu_free_mib = (15754,)
    reads = (CHAIN, EXPERTS_AT)
    binary = _build(tmp_path, {"libllama.so.1.1.1": reads, "llama.dll": reads})
    cmd = [str(binary), *_from_ram("1024", IQ3_GGUF), *DFLASH]
    out = backend._pin_opt_in_spawn_env(cmd, {}, ids) or {}
    assert (out.get(CHAIN) == "1" == out.get(EXPERTS_AT)) is want


LEND = "LLAMA_KV_LEND"
LENT_24 = {
    LEND: "40960",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
}
Q4_24 = ("Q4_K_XL", 24126, "167168", "2048", "1344", (*DFLASH_SPEC, *LOCKED))
KEPT_LOGS = ("KV lend: a MoE cache of ", "MoE cache kept (LLAMA_KV_LEND_KEEP)")


def test_rtx_30_24_gb_lends_its_kv_cache_with_the_prompt_chain(tmp_path, linux, monkeypatch):
    def build(name, *reads):
        (at := tmp_path / name).mkdir()
        return _build(at, {"libllama.so.1.1.1": reads})

    reads = (LEND, "LLAMA_KV_LEND_REPLY_ROOM", CHAIN, EXPERTS_AT, *KEPT_LOGS)
    new = build("new", *reads)

    def switches(
        launch = Q4_24,
        binary = new,
        **kw,
    ):
        kw = {"arch": "qwen4exp", "gpu_free_mib": [launch[1]], "cuda_sm": 86, **kw}
        kw["env"] = dict(kw.get("env", {}))
        env = _run(binary, _qwen4(*launch), **kw)[1]
        return {k: env[k] for k in (*LENT_24, CHAIN, EXPERTS_AT) if k in env}

    # No EXPERTS_AT: this llama.cpp does not place a cache that a growth keeps.
    both = {**LENT_24, CHAIN: "1"}
    for free, on in ((22528, False), (22529, True), (23851, True), (24576, True), (24577, False)):
        assert switches(_but(Q4_24, free = free)) == (both if on else {}), free
    assert switches(cuda_sm = 89) == {CHAIN: "1", EXPERTS_AT: "1"}
    for nothing in (
        *(switches(cuda_sm = sm) for sm in (75, 120, None)),
        switches(_but(Q4_24, quant = "IQ3_XXS")),
        switches(_but(Q4_24, ubatch = "1024")),
        switches(_but(Q4_24, ctx = "32768")),
        switches(_but(Q4_24, ctx = "65536")),
        switches(_but(Q4_24, more = (*MTP, *LOCKED))),
        switches(_but(Q4_24, more = tuple(DFLASH_SPEC))),
        switches(backend = "rocm"),
        switches(n_gpus = 2),
        *(switches(binary = build(f"no{i}", *reads[:i], *reads[i + 1 :])) for i in (0, 1, 2, 4, 5)),
    ):
        assert nothing == {}
    assert switches(env = {LEND: "0"}) == {LEND: "0"}
    assert switches(env = {CHAIN: "0"}) == {**LENT_24, CHAIN: "0"}
    monkeypatch.setenv("UNSLOTH_KV_LEND", "off")
    assert switches() == {}
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("UNSLOTH_KV_LEND")
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert switches() == {}


def test_rtx_30_24_gb_starts_with_less_chat_memory_in_wsl2(tmp_path, linux, monkeypatch):
    reads = (LEND, "LLAMA_KV_LEND_REPLY_ROOM", CHAIN, *KEPT_LOGS)
    binary = _build(tmp_path, {"libllama.so.1.1.1": reads})

    def launch(wsl):
        monkeypatch.setattr(lc, "_is_wsl", lambda: wsl)
        kw = {"arch": "qwen4exp", "gpu_free_mib": [Q4_24[1]], "cuda_sm": 86, "env": {}}
        return _run(binary, _qwen4(*Q4_24), **kw)[1]

    for switch in ("auto", "on"):
        monkeypatch.setenv("UNSLOTH_KV_LEND", switch)
        native = launch(wsl = False)
        assert native.items() >= LENT_24.items()
        assert launch(wsl = True) == {**native, LEND: "8192"}


def test_rtx_30_24_gb_lends_only_with_the_raised_fit_target(tmp_path, linux, monkeypatch):
    b = object.__new__(lc.LlamaCppBackend)
    b._architecture, b._qsa_pool_inplace = "qwen4exp", True
    b._detected_gpu_free_mib, b._detected_gpu_total_mib = (24126,), (24576,)
    b._mtp_draft_gpu_backend = lambda binary: "cuda"
    b._single_cuda_gpu_sm = lambda gpu: 86
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET", raising = False)
    reads = (LEND, "LLAMA_KV_LEND_REPLY_ROOM", CHAIN, lc._LM_GROW_FLOOR_ENV, *KEPT_LOGS)
    cmd = [_build(tmp_path, {"libllama.so.1.1.1": reads}), *_qwen4(*_but(Q4_24, target = "512"))]

    def launch(user_args = ()):
        env = b._pin_opt_in_spawn_env(cmd, {}, (0,), user_args = user_args) or {}
        argv = b._cache_fit_target_spawn_argv(cmd, env, (0,), user_args)
        return env, argv[argv.index("--fit-target") + 1]

    env, target = launch()
    want = {**LENT_24, CHAIN: "1", lc._LM_GROW_FLOOR_ENV: "320"}
    assert env.items() >= want.items() and target == "1344"
    env, target = launch(("--fit-target", "512"))
    assert not {LEND, CHAIN} & set(env) and target == "512"


def test_a_16_gb_card_with_a_desktop_keeps_the_room_too(tmp_path, linux):
    launch, room, target = Q4_16, ROOM_16, "608"
    binary = _build(
        tmp_path, {"libllama.so.1.1.1": (FLOOR, CHAIN), "libggml-cuda.so.1.2.0": (GRAPHS,)}
    )
    for free, on in (
        (13312, False),
        (13313, True),
        (14848, True),
        (14849, True),
        (15360, True),
        (15361, True),
    ):
        args = _qwen4(*_but(launch, free = free))
        kw = {"arch": "qwen4exp", "gpu_free_mib": [free], "cuda_sm": 89, "env": dict(PARTIAL)}
        env = _run(binary, args, **kw)[1]
        assert (room.items() <= env.items()) == on, free
        raised = lc._prompt_free_floor_argv([binary, *args], env, "qwen4exp", (free,))
        want = [binary, *_qwen4(*_but(launch, free = free, target = target))]
        assert raised == (want if on and target else None), free


Q4_12_DESKTOP = ("Q4_K_XL", 11200, "131072", "1024", "1024", (*Q8, *MTP, *LOCKED))


def test_a_12_gb_card_with_a_desktop_keeps_the_room_too(tmp_path, linux):
    reads = {
        "libllama.so.1.1.1": (FLOOR, CHAIN, EXPERTS_AT),
        "libggml-cuda.so.1.2.0": (GRAPHS, "GGML_CUDA_HC_STEP_FUSE"),
    }
    binary = _build(tmp_path, reads)
    lend = {"LLAMA_KV_LEND": "20480"}

    def env_of(launch = Q4_12_DESKTOP, sm = 89):
        kw = {"arch": "qwen4exp", "gpu_free_mib": [launch[1]], "cuda_sm": sm, "env": dict(lend)}
        return {k: v for k, v in _run(binary, _qwen4(*launch), **kw)[1].items() if k not in lend}

    on = {**ROOM, CHAIN: "1", EXPERTS_AT: "1", "GGML_CUDA_HC_STEP_FUSE": "1"}
    for free, want in ((11136, {}), (11137, on), (11200, on), (11520, on), (11521, {})):
        assert env_of(_but(Q4_12_DESKTOP, free = free)) == want, free
    for sm in (86, 120, None):
        assert env_of(sm = sm) == {}
    for changed in (
        {"ubatch": "512"},
        {"ctx": "65536"},
        {"quant": "IQ3_XXS"},
        {"more": (*MTP, *LOCKED)},
        {"more": (*Q8, *DFLASH_SPEC, *LOCKED)},
        {"more": (*Q8, *MTP)},
    ):
        assert env_of(_but(Q4_12_DESKTOP, **changed)) == {}, changed


@pytest.mark.parametrize("keep, placed, second", [("2", 0, False), ("2", 1, True), ("0", 0, True)])
def test_a_kept_expert_cache_is_read_in_place_only_if_llama_cpp_places_it(
    tmp_path, linux, keep, placed, second
):
    env = {"LLAMA_KV_LEND": "20480", "LLAMA_KV_LEND_KEEP": keep, **ROOM}
    reads = (CHAIN, EXPERTS_AT, *([lc._MOE_CACHE_PLACED_MARKER.decode()] * placed))
    args = _from_ram("1536", IQ3_GGUF)
    got = _prompt_switches(tmp_path, args, free = (11916,), env = env, reads = reads)
    assert got == ({CHAIN: "1", EXPERTS_AT: "1"} if second else {CHAIN: "1"})


RADEON_PROMPTS = (CHAIN, "LLAMA_MOE_PROMPT_IDS_ONCE", "LLAMA_MOE_PROMPT_CHAIN_LAYER")
ROOM_RADEON = {POOL: "544", GRAPHS: "384"}


def _radeon_prompts(
    tmp_path,
    args = _from_ram("1024"),
    reads = RADEON_PROMPTS,
    env = None,
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {
        "arch": "qwen4exp",
        "backend": "rocm",
        "hip_arch": "gfx1201",
        "gpu_free_mib": (15940,),
        **kw,
    }
    env = {**(ROOM_RADEON if env is None else env)}
    env = _run(_build(at, {"libllama.so.1.1.1": reads}), args, env, **kw)[1]
    return {k: env[k] for k in (*RADEON_PROMPTS, MAPPED) if k in env}


@pytest.mark.parametrize("free", [15400, 15940, 17 * 1024])
def test_qwen4_q4_k_xl_on_a_16_gb_r9700_uploads_beside_the_kernels(tmp_path, linux, free):
    args = _from_ram("1024", "/models/" + Q4_GGUF)
    assert _radeon_prompts(tmp_path, args, gpu_free_mib = (free,)) == dict.fromkeys(
        RADEON_PROMPTS, "1"
    )


@pytest.mark.parametrize(
    "case",
    [
        {"args": _from_ram("1024", IQ3_GGUF)},
        {"args": ["-m", Q4_GGUF, *CACHE, "--ubatch-size", "1024"]},
        {"env": {}},
        {"env": {POOL: "544"}},
        {"env": {POOL: "416", GRAPHS: "416"}},
        {"gpu_free_mib": (11704,)},
        {"gpu_free_mib": (32554,)},
        {"gpu_free_mib": None},
        {"n_gpus": 2},
        {"hip_arch": "gfx1200"},
        {"hip_arch": "gfx1101"},
        {"hip_arch": None},
        {"backend": "vulkan"},
        {"arch": "gemma4"},
        *({"reads": tuple(x for x in RADEON_PROMPTS if x != gone)} for gone in RADEON_PROMPTS),
    ],
)
def test_radeon_prompt_switches_stay_off_where_they_were_not_timed(tmp_path, linux, case):
    assert _radeon_prompts(tmp_path, **case) == {}


def test_radeon_prompt_switches_can_be_turned_off(tmp_path, linux, monkeypatch):
    chain, ids_once, layer = RADEON_PROMPTS
    for own, got in (
        ({chain: "0"}, {}),
        ({ids_once: "0"}, {chain: "1"}),
        ({layer: "0"}, {chain: "1", ids_once: "1"}),
    ):
        assert _radeon_prompts(tmp_path, env = {**ROOM_RADEON, **own}) == {**got, **own}
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MOE_PROMPT_CHAIN_LAYER", "off")
        assert _radeon_prompts(tmp_path) == {chain: "1", ids_once: "1"}
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
        assert _radeon_prompts(tmp_path) == {}
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "on")
        assert _radeon_prompts(tmp_path) == dict.fromkeys(RADEON_PROMPTS, "1")
    monkeypatch.setattr(sys, "platform", "win32")
    assert _radeon_prompts(tmp_path) == {}


ON_CARDS = [
    *({"cuda_sm": sm, "link_gbps": 31.5} for sm in (86, 89, 120)),
    *({"backend": "rocm", "hip_arch": gfx} for gfx in ("gfx1200", "gfx1201")),
]


@pytest.mark.parametrize("card", ON_CARDS, ids = str)
def test_a_switch_set_to_on_gives_at_least_what_auto_gives(tmp_path, linux, monkeypatch, card):
    rows = [r for r in lc._PIN_OPT_INS if r.archs is None or "qwen4exp" in r.archs]
    names = {n for r in rows for n in (r.env, *r.requires, *(k for k, _v in r.sets))}
    marks = {m.decode(errors = "replace") for r in rows for m in r.markers}
    libs = ("libllama.so.1.1.1", "libggml-cuda.so.1.2.0", "libggml-hip.so.1.2.0", "libggml-base.so")
    binary = _build(tmp_path, dict.fromkeys((*libs, "libllama-server-impl.so"), (*names, *marks)))
    launches = [
        (free, _qwen4(quant, free, ctx, ubatch, target, more))
        for quant, free, ctx, ubatch, target, more in (
            Q4_10,
            IQ3_12,
            Q4_12_DESKTOP,
            Q4_16,
            IQ3_16,
            ("Q4_K_XL", 7300, "32768", "1024", "512", (*Q8, "--spec-type", "none", *LOCKED)),
            ("Q4_K_XL", 23500, "131072", "2048", "1024", (*MTP, *LOCKED)),
        )
    ]
    every = 0
    for free, args in launches:
        for start in ({}, {"LLAMA_KV_LEND": "20480"}):
            kw = {"arch": "qwen4exp", "gpu_free_mib": [free], **card}
            auto = _run(binary, args, dict(start), **kw)[1]
            every += len(auto) - len(start)
            for name in sorted({r.switch for r in rows}):
                with monkeypatch.context() as m:
                    m.setenv(name, "on")
                    on = _run(binary, args, dict(start), **kw)[1]
                lost = {k: (v, on.get(k)) for k, v in auto.items() if on.get(k) != v}
                assert not lost, (name, free)
    assert every > 30


LAYER, UPMIX = "LLAMA_MOE_PROMPT_CHAIN_LAYER", "GGML_CUDA_HC_UPMIX"
HC_FUSE = "GGML_CUDA_HC_PROMPT_FUSE"
BOTH_16 = {LAYER: "1", UPMIX: "3"}


def _switches_16(
    tmp_path,
    args = _from_ram("1024"),
    *,
    llama = (LAYER,),
    cuda = (UPMIX,),
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    libs = {"libllama.so.1.1.1": (CHAIN, EXPERTS_AT, *llama), "libggml-cuda.so.1.2.0": cuda}
    kw = {"arch": "qwen4exp", "cuda_sm": 89, "gpu_free_mib": (15754,), **kw}
    kw["env"] = dict(kw.get("env") or {**ROOM_16, HC_FUSE: "1"})
    env = _run(_build(at, libs), args, **kw)[1]
    return {k: env[k] for k in BOTH_16 if k in env}


@pytest.mark.parametrize("free", [13400, 14800, 15300, 15754, 16100, 17 * 1024])
def test_qwen4_q4_k_xl_on_a_16_gb_rtx_40_gets_both_prompt_switches(tmp_path, linux, free):
    args = _from_ram("1024", "/models/" + Q4_GGUF)
    assert _switches_16(tmp_path, args, gpu_free_mib = (free,)) == BOTH_16


@pytest.mark.parametrize(
    "case",
    [
        {"args": _from_ram("1024", IQ3_GGUF), "env": {**ROOM_16_IQ3, HC_FUSE: "1"}},
        {"args": _from_ram("1024", "Qwen4-35B-A3B-UD-Q8_K_XL.gguf")},
        {"args": _from_ram("1536"), "gpu_free_mib": (11300,), "env": {**ROOM, HC_FUSE: "1"}},
        {"args": _from_ram("1536"), "gpu_free_mib": (15754,), "env": {**ROOM, HC_FUSE: "1"}},
        {"args": _from_ram("1024"), "gpu_free_mib": (11300,), "env": {**ROOM, HC_FUSE: "1"}},
        {"args": _from_ram("2048"), "gpu_free_mib": (24100,)},
        {"gpu_free_mib": (13300,)},
        {"gpu_free_mib": None},
        {"cuda_sm": 86},
        {"cuda_sm": 120},
        {"cuda_sm": None},
        {"n_gpus": 2},
        {"backend": "rocm"},
        {"arch": "gemma4"},
        {"env": {HC_FUSE: "1"}},
        {
            "env": {**ROOM_16, HC_FUSE: "1", "LLAMA_KV_LEND": "20480", "LLAMA_KV_LEND_KEEP": "2"},
            "llama": (LAYER, lc._MOE_CACHE_PLACED_MARKER.decode()),
        },
        {"llama": (), "cuda": ()},
    ],
)
def test_the_layer_and_tile_switches_stay_off_where_they_were_not_timed(tmp_path, linux, case):
    assert _switches_16(tmp_path, **case) == {}


def test_qwen4_q4_k_xl_on_a_12_gb_rtx_40_gets_the_layer_switch_only(tmp_path, linux):
    kw = {"gpu_free_mib": (11916,), "env": {**ROOM, HC_FUSE: "1", "LLAMA_KV_LEND": "20480"}}
    assert _switches_16(tmp_path, _from_ram("1536"), **kw) == {LAYER: "1"}
    for args in (_from_ram("1024"), _from_ram("2048")):
        assert _switches_16(tmp_path, args, **kw) == {}


def test_qwen4_iq3_xxs_on_a_12_gb_rtx_40_gets_the_layer_switch_only(tmp_path, linux):
    short = {
        "args": _from_ram("1536", IQ3_GGUF),
        "gpu_free_mib": (11705,),
        "env": {**ROOM, HC_FUSE: "1"},
    }
    long = {
        **short,
        "args": [*short["args"], "-c", "131072"],
        "env": {**short["env"], "LLAMA_KV_LEND": "20480", "LLAMA_KV_LEND_KEEP": "2"},
        "llama": (LAYER, lc._MOE_CACHE_PLACED_MARKER.decode()),
    }
    for timed in (short, long):
        assert _switches_16(tmp_path, **timed) == {LAYER: "1"}
        for other in (
            {"args": [*_from_ram("1024", IQ3_GGUF), *timed["args"][len(short["args"]) :]]},
            {"args": [*timed["args"], "--load-mode", "mmap"]},
            {"gpu_free_mib": (11300,)},
            {"gpu_free_mib": (15754,)},
            {"cuda_sm": 86},
            {"cuda_sm": 120},
            {"n_gpus": 2},
            {"env": {**timed["env"], "LLAMA_KV_LEND": "20480", "LLAMA_KV_LEND_KEEP": "0"}},
            {"env": {**timed["env"], POOL: "192"}},
        ):
            assert _switches_16(tmp_path, **{**timed, **other}) == {}, other


def test_the_layer_and_tile_switches_one_by_one(tmp_path, linux, monkeypatch):
    env = {**ROOM_16, HC_FUSE: "1"}
    layer, upmix = {LAYER: "1"}, {UPMIX: "3"}
    assert _switches_16(tmp_path, llama = ()) == upmix
    assert _switches_16(tmp_path, cuda = ()) == layer
    assert _switches_16(tmp_path, env = dict(ROOM_16)) == layer
    assert _switches_16(tmp_path, env = {**env, EXPERTS_AT: "0"}) == upmix
    assert _switches_16(tmp_path, env = {**env, UPMIX: "1"}) == {**layer, UPMIX: "1"}
    assert _switches_16(tmp_path, env = {**env, LAYER: "0"}) == {**upmix, LAYER: "0"}
    for off, left in (
        ("UNSLOTH_MOE_PROMPT_CHAIN", upmix),
        ("UNSLOTH_MOE_PROMPT_CHAIN_LAYER", upmix),
        ("UNSLOTH_CUDA_HC_UPMIX", layer),
    ):
        with monkeypatch.context() as m:
            m.setenv(off, "off")
            assert _switches_16(tmp_path) == left, off


def test_the_layer_and_tile_switches_not_on_windows(tmp_path, linux, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert _switches_16(tmp_path) == {}


LENDS = {**ROOM, "LLAMA_KV_LEND": "20480"}
WHOLE_MAX = "LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX"


KV_Q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]


def _prompts_8_gb(
    tmp_path,
    args,
    *,
    lacks = (),
    **kw,
):
    reads = (CHAIN, EXPERTS_AT, LAYER, WHOLE_MAX, POOL)
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    libs = {
        "libllama.so.1.1.1": tuple(x for x in reads if x not in lacks),
        "libggml-cuda.so": (GRAPHS,),
    }
    kw = {"arch": "qwen4exp", "cuda_sm": 86, "gpu_free_mib": (7300,), "link_gbps": 31.5, **kw}
    env = _run(_build(at, libs), args, **kw)[1]
    return {k: v for k, v in env.items() if k in (*reads, GRAPHS)}


def test_qwen4_iq3_on_an_8_gb_card_gets_the_prompt_switches_together(tmp_path, linux, monkeypatch):
    args = [*_from_ram("1024", IQ3_GGUF), *KV_Q8, "-c", "32768", *MTP]
    get = functools.partial(_prompts_8_gb, tmp_path)
    every = {CHAIN: "1", EXPERTS_AT: "1", LAYER: "1", WHOLE_MAX: "0.10", POOL: "296"}
    for kw in (
        {},
        {"gpu_free_mib": (7690,)},
        {"gpu_free_mib": (8192,)},
        {"cuda_sm": 89, "link_gbps": 15.752},
    ):
        assert get(args, **kw) == every, kw
    assert get(args, env = {WHOLE_MAX: "0.3"}) == {**every, WHOLE_MAX: "0.3"}
    for lacks in (CHAIN, EXPERTS_AT, LAYER, WHOLE_MAX, POOL):
        assert get(args, lacks = (lacks,)) == {}, lacks
    for kw in (
        {"gpu_free_mib": (7296,)},
        {"gpu_free_mib": (8193,)},
        {"gpu_free_mib": (7300, 7300), "n_gpus": 2},
        {"cuda_sm": 75},
        {"cuda_sm": 120},
        {"link_gbps": 7.88},
        {"link_gbps": None},
    ):
        assert get(args, **kw) == {}, kw
    for flag, value in (
        ("-c", "16384"),
        ("--ubatch-size", "512"),
        ("--cache-type-k", "f16"),
        ("--load-mode", "mmap"),
        ("--spec-type", "draft-dflash"),
        ("-m", Q4_GGUF),
    ):
        assert get([*args, flag, value]) == {}, flag
    q4 = [*_from_ram("1024", Q4_GGUF), *KV_Q8, "-c", "32768", "--spec-type", "none"]
    assert get(q4) == {}
    for switch in (
        "UNSLOTH_MOE_PROMPT_CHAIN",
        "UNSLOTH_MOE_EXPERTS_AT",
        "UNSLOTH_MOE_PROMPT_CHAIN_LAYER",
        "UNSLOTH_MOE_LAYER_MAJOR_WHOLE_MAX",
        "UNSLOTH_MOE_PROMPT_FREE_FLOOR",
    ):
        monkeypatch.setenv(switch, "off")
        assert get(args) == {}, switch
        monkeypatch.delenv(switch)
    monkeypatch.setattr(sys, "platform", "win32")
    assert get(args) == {}


def _switches_12_gb(
    tmp_path,
    args = (*_from_ram("1536"), *MTP),
    *,
    reads = (LAYER,),
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {"arch": "qwen4exp", "cuda_sm": 120, "gpu_free_mib": (10600,), **kw}
    kw = {"link_gbps": 15.752, **kw, "env": dict(kw.get("env") or LENDS)}
    env = _run(_build(at, {"libllama.so.1.1.1": (CHAIN, EXPERTS_AT, *reads)}), args, **kw)[1]
    assert env.get(WHOLE_MAX) in (None, "0.10")
    return [k for k in (CHAIN, EXPERTS_AT, LAYER) if env.get(k) == "1"] + [WHOLE_MAX] * (
        WHOLE_MAX in env
    )


@pytest.mark.parametrize("sm", [86, 120])
@pytest.mark.parametrize("free, drafts", [(10600, "2"), (11705, "1")])
def test_qwen4_q4_k_xl_on_a_12_gb_card_gets_the_prompt_switches(tmp_path, linux, free, drafts, sm):
    args = [*_from_ram("1536", "/models/" + Q4_GGUF), *MTP[:-1], drafts]
    kw = {"gpu_free_mib": (free,), "cuda_sm": sm}
    assert _switches_12_gb(tmp_path, args, **kw) == [CHAIN, EXPERTS_AT, LAYER]
    assert _switches_12_gb(tmp_path, args, reads = (), **kw) == [CHAIN, EXPERTS_AT]


@pytest.mark.parametrize(
    "case",
    [
        {"env": ROOM},
        {"env": {"LLAMA_KV_LEND": "20480"}},
        {"env": {**LENDS, "LLAMA_KV_LEND": "0"}},
        {
            "env": {**LENDS, "LLAMA_KV_LEND_KEEP": "2"},
            "reads": (LAYER, lc._MOE_CACHE_PLACED_MARKER.decode()),
        },
        {"args": _from_ram("1536")},
        {"args": [*_from_ram("1024"), *MTP]},
        {"args": [*_from_ram("1536", IQ3_GGUF), *MTP]},
        {"args": [*_from_ram("1536")[:4], "--ubatch-size", "1536", *MTP]},
        {"gpu_free_mib": (10240,)},
        {"gpu_free_mib": (13313,)},
        {"gpu_free_mib": (10600, 10600), "n_gpus": 2},
        {"cuda_sm": 75},
        {"link_gbps": 7.88},
        {"link_gbps": None},
    ],
)
def test_a_12_gb_card_keeps_the_prompt_switches_off_where_untimed(tmp_path, linux, case):
    for sm in (86, 120):
        assert _switches_12_gb(tmp_path, **{"cuda_sm": sm, **case}) == []


def test_qwen4_iq3_xxs_on_a_12_gb_card_gets_the_prompt_switches(tmp_path, linux):
    short = {"args": [*_from_ram("1536", IQ3_GGUF), *MTP], "gpu_free_mib": (11774,), "env": ROOM}
    long = {
        **short,
        "args": [*short["args"], "-c", "131072"],
        "env": {**LENDS, "LLAMA_KV_LEND_KEEP": "2"},
        "reads": (LAYER, lc._MOE_CACHE_PLACED_MARKER.decode()),
    }
    three = [CHAIN, EXPERTS_AT, LAYER]
    for timed in (short, {**short, "cuda_sm": 86}, long):
        for free in (11521, 11774, 13312):
            assert _switches_12_gb(tmp_path, **{**timed, "gpu_free_mib": (free,)}) == three
        for other in (
            {"args": [*_from_ram("1024", IQ3_GGUF), *timed["args"][len(short["args"]) :]]},
            {"args": [*timed["args"], "--load-mode", "mmap"]},
            {"gpu_free_mib": (11520,)},
            {"gpu_free_mib": (13313,)},
            {"n_gpus": 2},
            {"link_gbps": 7.88},
            {"env": {**timed["env"], "LLAMA_KV_LEND": "20480", "LLAMA_KV_LEND_KEEP": "0"}},
            {"env": {**timed["env"], POOL: "192"}},
        ):
            assert _switches_12_gb(tmp_path, **{**timed, **other}) == [], other


def test_a_12_gb_rtx_50_keeps_the_lookahead_after_the_chat_memory_grew(
    tmp_path, linux, monkeypatch
):
    three, reads = [CHAIN, EXPERTS_AT, LAYER], (LAYER, WHOLE_MAX)
    assert _switches_12_gb(tmp_path, reads = reads) == [*three, WHOLE_MAX]
    assert _switches_12_gb(tmp_path, reads = reads, gpu_free_mib = (11705,)) == [*three, WHOLE_MAX]
    assert _switches_12_gb(tmp_path, reads = reads, cuda_sm = 86) == [*three, WHOLE_MAX]
    assert _switches_12_gb(tmp_path, reads = reads, cuda_sm = 89) == [*three, WHOLE_MAX]
    more = {"cuda_sm": 89, "gpu_free_mib": (11137,)}
    assert _switches_12_gb(tmp_path, reads = reads, **more) == three[:2]
    assert _switches_12_gb(tmp_path, reads = (WHOLE_MAX,)) == three[:2]
    for off, left in (
        ("UNSLOTH_MOE_LAYER_MAJOR_WHOLE_MAX", three),
        ("UNSLOTH_MOE_PROMPT_CHAIN_LAYER", three[:2]),
        ("UNSLOTH_MOE_PROMPT_CHAIN", []),
    ):
        with monkeypatch.context() as m:
            m.setenv(off, "off")
            assert _switches_12_gb(tmp_path, reads = reads) == left, off
    kw = {"arch": "qwen4exp", "cuda_sm": 120, "gpu_free_mib": (10600,), "link_gbps": 15.752}
    libs = {"libllama.so.1.1.1": (CHAIN, EXPERTS_AT, *reads)}
    env = {**LENDS, WHOLE_MAX: "0.3"}
    args = (*_from_ram("1536"), *MTP)
    assert _run(_build(tmp_path, libs), args, env = env, **kw)[1][WHOLE_MAX] == "0.3"


JOIN = "LLAMA_MOE_PROMPT_JOIN"
WIDE_GROUPS = {
    JOIN: "2",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "6144",
    "LLAMA_MOE_PROMPT_LEND": "1",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
    "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "480",
}
ONE_LONG_CHAT = [
    *_from_ram("1536"),
    *("--batch-size", "3072", "-c", "131072", "--parallel", "1"),
    *("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", *MTP),
]


def _wide_groups(
    tmp_path,
    args = ONE_LONG_CHAT,
    *,
    lacks = "",
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {
        "arch": "qwen4exp",
        "cuda_sm": 86,
        "gpu_free_mib": (11905,),
        "link_gbps": 31.5,
        "table_in_ram": True,
        **kw,
    }
    reads = (CHAIN, EXPERTS_AT, LAYER, *WIDE_GROUPS)
    libs = {"libllama.so.1.1.1": tuple(x for x in reads if x != lacks)}
    env = _run(_build(at, libs), args, **{**kw, "env": {**LENDS, **kw.get("env", {})}})[1]
    return {k: v for k, v in env.items() if k in WIDE_GROUPS}


def test_a_12_gb_rtx_30_reads_prompts_in_groups_of_6144_tokens(tmp_path, linux, monkeypatch):
    assert _wide_groups(tmp_path) == WIDE_GROUPS
    monkeypatch.setenv("UNSLOTH_MOE_GROUPS", "off")
    assert _wide_groups(tmp_path) == {}
    monkeypatch.delenv("UNSLOTH_MOE_GROUPS")
    for off in ("0", "off"):
        monkeypatch.setenv("UNSLOTH_MOE_PROMPT_JOIN", off)
        assert _wide_groups(tmp_path) == {}
    monkeypatch.delenv("UNSLOTH_MOE_PROMPT_JOIN")
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _wide_groups(tmp_path) == {}


@pytest.mark.parametrize(
    "case",
    [
        {"lacks": JOIN},
        {"lacks": "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB"},
        {"lacks": LAYER},
        {"cuda_sm": 89},
        {"cuda_sm": 120},
        {"cuda_sm": None},
        {"link_gbps": 15.76},
        {"link_gbps": None},
        {"gpu_free_mib": (15000,)},
        {"table_in_ram": False},
        {"args": [*ONE_LONG_CHAT, "--parallel", "2"]},
        {"args": [*ONE_LONG_CHAT, "--batch-size", "1536"]},
        {"args": [*ONE_LONG_CHAT, "--cache-type-k", "f16", "--cache-type-v", "f16"]},
        {"args": [*ONE_LONG_CHAT, "-c", "32768"]},
    ],
)
def test_no_groups_of_6144_tokens_where_untimed(tmp_path, linux, case):
    assert _wide_groups(tmp_path, **case) == {}


@pytest.mark.parametrize("name", [*WIDE_GROUPS][1:])
def test_a_user_value_keeps_today_s_groups(tmp_path, linux, name):
    assert _wide_groups(tmp_path, env = {name: "7"}) == {name: "7"}


PLAIN_CHAT = [
    *_from_ram("1536"),
    *("--batch-size", "3072", "-c", "32768", "--parallel", "1"),
    *("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--spec-type", "none"),
    *("--fit-target", "1120"),
]


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(lc, "_x86_64_linux_or_windows", lambda: True)


WINDOWS_GROUPS = {
    JOIN: "2",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "6144",
    "LLAMA_MOE_PROMPT_LEND": "0",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
    "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "512",
}


def _plain_windows_groups(
    tmp_path,
    args = PLAIN_CHAT,
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {
        "arch": "qwen4exp",
        "cuda_sm": 120,
        "gpu_free_mib": (11181,),
        "link_gbps": 63.0,
        "table_in_ram": True,
        **kw,
    }
    names = (CHAIN, EXPERTS_AT, LAYER, *WINDOWS_GROUPS)
    libs = {"libllama.so.1.1.1": names, "llama.dll": names}
    env = _run(_build(at, libs), args, **kw)[1]
    return {k: v for k, v in env.items() if k in names}


def test_windows_without_a_drafter_reads_in_groups_of_6144_tokens(tmp_path, windows, monkeypatch):
    whole = {CHAIN: "1", EXPERTS_AT: "1", LAYER: "1", **WINDOWS_GROUPS}
    assert _plain_windows_groups(tmp_path) == whole
    for off in ("CHAIN", "CHAIN_LAYER", "JOIN"):
        with monkeypatch.context() as m:
            m.setenv(f"UNSLOTH_MOE_PROMPT_{off}", "off")
            assert _plain_windows_groups(tmp_path) == {}, off
    monkeypatch.setenv("UNSLOTH_MOE_GROUPS", "off")
    assert _plain_windows_groups(tmp_path) == {}


@pytest.mark.parametrize(
    "case",
    [
        {"cuda_sm": 86},
        {"cuda_sm": 89},
        {"link_gbps": 15.76},
        {"link_gbps": None},
        {"gpu_free_mib": (15000,)},
        {"table_in_ram": False},
        {"args": [*PLAIN_CHAT, "--parallel", "2"]},
        {"args": [*PLAIN_CHAT, "--batch-size", "2048"]},
        {"args": [*PLAIN_CHAT, "--fit-target", "1024"]},
        {"args": PLAIN_CHAT[:-2]},
        {"args": [*PLAIN_CHAT, "--cache-type-k", "f16", "--cache-type-v", "f16"]},
        {"args": [*PLAIN_CHAT, *MTP]},
        {"env": LENDS},
        {"env": {"LLAMA_MOE_PROMPT_LEND": "1"}},
    ],
)
def test_windows_keeps_its_groups_where_untimed(tmp_path, windows, case):
    assert not {JOIN, "LLAMA_MOE_LAYER_MAJOR_BATCH"} & {*_plain_windows_groups(tmp_path, **case)}


def test_windows_never_keeps_the_batch_of_3072_without_the_groups(windows, monkeypatch):
    whole = {JOIN: "2"}
    assert lc._qwen4_windows_batch_alone(["llama-server", *PLAIN_CHAT], {})
    assert not lc._qwen4_windows_batch_alone(["llama-server", *PLAIN_CHAT], whole)
    assert not lc._qwen4_windows_batch_alone(["llama-server", *PLAIN_CHAT, *MTP], {})
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_GROUP_BATCH", "1")
    assert not lc._qwen4_windows_batch_alone(["llama-server", *PLAIN_CHAT], {})


MAPPED = "LLAMA_MOE_PROMPT_CHAIN_MAPPED"
MAPPED_CARDS = (86, 89, 120)
MAPPED_SETS = {CHAIN: "1", MAPPED: "1", EXPERTS_AT: "1", LAYER: "1", WHOLE_MAX: "0.10"}
SMALL_RAM_CHAT = [
    *("-m", Q4_GGUF, *CACHE, "--ubatch-size", "1536", "--batch-size", "3072"),
    *("-c", "65536", "--parallel", "1", *Q8, *MTP),
]


def _mapped_prompts(
    tmp_path,
    args = SMALL_RAM_CHAT,
    *,
    lacks = "",
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {
        "arch": "qwen4exp",
        "cuda_sm": 86,
        "gpu_free_mib": (11905,),
        "link_gbps": 31.5,
        **kw,
        "env": {**LENDS, "LLAMA_KV_LEND": "8192", "LLAMA_KV_LEND_KEEP": "2", **kw.get("env", {})},
    }
    libs = {"libllama.so.1.1.1": tuple(x for x in MAPPED_SETS if x != lacks)}
    env = _run(_build(at, libs), args, **kw)[1]
    return {k: v for k, v in env.items() if k in MAPPED_SETS}


def test_a_12_gb_card_reads_prompts_faster_from_a_mapped_file(tmp_path, linux, monkeypatch):
    for sm in MAPPED_CARDS:
        assert _mapped_prompts(tmp_path, cuda_sm = sm) == MAPPED_SETS
    assert _mapped_prompts(tmp_path, [*SMALL_RAM_CHAT, "--load-mode", "mmap"]) == MAPPED_SETS
    for off in ("0", "off"):
        with monkeypatch.context() as m:
            m.setenv("UNSLOTH_MOE_PROMPT_CHAIN", off)
            assert _mapped_prompts(tmp_path) == {}
    assert _mapped_prompts(tmp_path, env = {MAPPED: "0"}) == {MAPPED: "0"}
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _mapped_prompts(tmp_path) == {}
    monkeypatch.setattr(sys, "platform", "win32")
    assert _mapped_prompts(tmp_path) == {}


@pytest.mark.parametrize(
    "case",
    [
        {"lacks": MAPPED},
        {"cuda_sm": 75},
        {"cuda_sm": None},
        {"link_gbps": 7.88},
        {"link_gbps": None},
        {"gpu_free_mib": (10000,)},
        {"gpu_free_mib": (15900,)},
        {"gpu_free_mib": (11905, 11905), "n_gpus": 2},
        {"env": {"LLAMA_MOE_CACHE_DEVICE": "0"}},
        {"env": {"LLAMA_KV_LEND": "0"}},
        {"env": {POOL: "192"}},
        {"args": [*SMALL_RAM_CHAT, "--mlock"]},
        {"args": [*SMALL_RAM_CHAT, "--load-mode", "dio"]},
        {"args": [*SMALL_RAM_CHAT, "--moe-cache-mib", "0"]},
        {"args": [*SMALL_RAM_CHAT, "--moe-cache-mib", "4096"]},
        {"args": [*SMALL_RAM_CHAT, "--parallel", "2"]},
        {"args": [*SMALL_RAM_CHAT, "--ubatch-size", "1024"]},
        {"args": [*SMALL_RAM_CHAT, "-m", IQ3_GGUF]},
        {"args": SMALL_RAM_CHAT[: -len(MTP)]},
    ],
)
def test_a_mapped_file_keeps_today_s_prompts_where_untimed(tmp_path, linux, case):
    assert _mapped_prompts(tmp_path, **case) == {}


TIMED_GROUPS = [*SMALL_RAM_CHAT, "--spec-draft-n-max", "1", "--fit-target", "512"]


def _mapped_groups(
    tmp_path,
    *args,
    lacks = "",
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    lends = {**LENDS, "LLAMA_KV_LEND": "8192", "LLAMA_KV_LEND_KEEP": "2"}
    kw = {
        **{"arch": "qwen4exp", "cuda_sm": 89, "gpu_free_mib": (11905,), "link_gbps": 15.76},
        **kw,
        "env": {**lends, **kw.get("env", {})},
    }
    libs = {"libllama.so.1.1.1": tuple(x for x in (*MAPPED_SETS, *WIDE_GROUPS) if x != lacks)}
    env = _run(_build(at, libs), [*TIMED_GROUPS, *args], **kw)[1]
    return {k: v for k, v in env.items() if k in WIDE_GROUPS}


def test_a_12_gb_rtx_40_groups_prompts_of_a_mapped_file(tmp_path, linux, monkeypatch):
    assert _mapped_groups(tmp_path) == WIDE_GROUPS
    for name in ("UNSLOTH_MOE_GROUPS", "UNSLOTH_MOE_PROMPT_JOIN", "UNSLOTH_MOE_PROMPT_CHAIN_LAYER"):
        with monkeypatch.context() as m:
            m.setenv(name, "off")
            assert _mapped_groups(tmp_path) == {}, name
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _mapped_groups(tmp_path) == {}


@pytest.mark.parametrize(
    "args, case",
    [
        ([], {"lacks": JOIN}),
        ([], {"lacks": "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB"}),
        ([], {"lacks": LAYER}),
        ([], {"cuda_sm": 86}),
        ([], {"cuda_sm": 120}),  # there a full context left too little memory free
        ([], {"link_gbps": 7.88}),
        ([], {"link_gbps": None}),
        ([], {"gpu_free_mib": (15000,)}),
        ([], {"env": {"LLAMA_KV_LEND": "16384"}}),
        ([], {"env": {POOL: "512"}}),
        (["-c", "131072"], {}),
        (["--batch-size", "1536"], {}),
        (["--spec-draft-n-max", "2"], {}),
        (["--fit-target", "1280"], {}),
        (["--cache-type-k", "f16", "--cache-type-v", "f16"], {}),
        (["--load-mode", "none"], {}),
    ],
)
def test_no_groups_of_a_mapped_file_where_untimed(tmp_path, linux, args, case):
    assert _mapped_groups(tmp_path, *args, **case) == {}


def test_a_12_gb_rtx_40_groups_prompts_of_pinned_experts(tmp_path, linux):
    timed = [*ONE_LONG_CHAT, "--spec-draft-n-max", "1", "--fit-target", "512"]
    rtx_40 = {"cuda_sm": 89, "link_gbps": 15.76}
    assert _wide_groups(tmp_path, timed, **rtx_40) == WIDE_GROUPS
    for more in (["-c", "98304"], ["--fit-target", "1280"], ["--spec-draft-n-max", "2"]):
        assert _wide_groups(tmp_path, [*timed, *more], **rtx_40) == {}, more
    for case in ({"table_in_ram": False}, {"link_gbps": 7.88}, {"cuda_sm": 120}):
        assert _wide_groups(tmp_path, timed, **{**rtx_40, **case}) == {}, case
    assert _wide_groups(tmp_path, timed, **rtx_40, env = {"LLAMA_KV_LEND": "8192"}) == {}


@pytest.mark.parametrize("name", [*WIDE_GROUPS])
def test_a_user_value_keeps_the_groups_of_a_mapped_file(tmp_path, linux, name):
    assert _mapped_groups(tmp_path, env = {name: "7"}) == {name: "7"}


TWO_LONG_CHATS = [
    *_from_ram("2048"),
    *("--fit-target", "1344", "--kv-unified", "-c", "157696", "--parallel", "2", *DFLASH),
]
ALL_THREE = {EXPERTS_AT: "1", LAYER: "1", JOIN: "2"}


def _two_chats(
    tmp_path,
    args = TWO_LONG_CHATS,
    *,
    lacks = (),
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {
        "arch": "qwen4exp",
        "cuda_sm": 86,
        "gpu_free_mib": (24092,),
        "link_gbps": 31.5,
        **kw,
        "env": {
            CHAIN: "1",
            "LLAMA_KV_LEND": "8192",
            "LLAMA_KV_LEND_KEEP": "2",
            **kw.get("env", {}),
        },
    }
    libs = {"libllama.so.1.1.1": tuple(x for x in ALL_THREE if x not in lacks)}
    env = _run(_build(at, libs), args, **kw)[1]
    return {k: v for k, v in env.items() if k in ALL_THREE}


def test_a_24_gb_rtx_30_reads_the_prompts_of_two_chats_with_all_three_switches(
    tmp_path, linux, monkeypatch
):
    assert _two_chats(tmp_path) == ALL_THREE
    assert _two_chats(tmp_path, [*TWO_LONG_CHATS, "--parallel", "1", "-c", "204544"]) == ALL_THREE
    for name, left in ((JOIN, [EXPERTS_AT, LAYER]), (LAYER, [EXPERTS_AT]), (EXPERTS_AT, [])):
        with monkeypatch.context() as m:
            m.setenv(name.replace("LLAMA_", "UNSLOTH_", 1), "0")
            assert [*_two_chats(tmp_path)] == left
    assert _two_chats(tmp_path, lacks = (JOIN,)) == {EXPERTS_AT: "1", LAYER: "1"}
    assert _two_chats(tmp_path, lacks = (LAYER,)) == {}
    assert _two_chats(tmp_path, env = {JOIN: "0"}) == {**ALL_THREE, JOIN: "0"}
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _two_chats(tmp_path) == {}


@pytest.mark.parametrize(
    "case",
    [
        {"cuda_sm": 120},
        {"cuda_sm": None},
        {"link_gbps": 15.76},
        {"link_gbps": None},
        {"gpu_free_mib": (22000,)},
        {"gpu_free_mib": (15900,)},
        {"env": {CHAIN: "0"}},
        {"env": {"LLAMA_KV_LEND": "0"}},
        {"args": [*TWO_LONG_CHATS, "--parallel", "4"]},
        {"args": [*TWO_LONG_CHATS, "--ubatch-size", "1024"]},
        {"args": [*TWO_LONG_CHATS, "-c", "65536"]},
        {"args": [*TWO_LONG_CHATS, "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]},
        {"args": [*TWO_LONG_CHATS, "-m", "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"]},
        {"args": [*TWO_LONG_CHATS[: -len(DFLASH)], *MTP]},
        {"arch": "qwen3moe"},
    ],
)
def test_no_new_prompt_switches_on_24_gb_where_untimed(tmp_path, linux, case):
    assert _two_chats(tmp_path, **case) == {}


def test_a_16_gb_windows_card_reads_prompts_faster_from_a_mapped_file(tmp_path, linux, monkeypatch):
    chat = ["-m", Q4_GGUF, *CACHE, "--ubatch-size", "1024", "--parallel", "2", *MTP]
    timed = {"cuda_sm": 120, "gpu_free_mib": (15411,), "env": {"LLAMA_KV_LEND": "0"}}
    want = {CHAIN: "1", MAPPED: "1", EXPERTS_AT: "1"}
    assert _mapped_prompts(tmp_path, chat, **timed) == {}
    monkeypatch.setattr(sys, "platform", "win32")
    assert _mapped_prompts(tmp_path, chat, **timed) == want
    # A desktop that holds about 1.4 GB.
    assert _mapped_prompts(tmp_path, chat, **{**timed, "gpu_free_mib": (14900,)}) == want
    for case in (
        {"lacks": MAPPED},
        {"gpu_free_mib": (13300,)},
        {"cuda_sm": 89},
        {"cuda_sm": 86},
        {"link_gbps": 7.88},
        {"gpu_free_mib": (11327,)},
        {"gpu_free_mib": (24100,)},
        {"gpu_free_mib": (15411, 15411), "n_gpus": 2},
        {"env": {"LLAMA_KV_LEND": "0", "LLAMA_MOE_CACHE_DEVICE": "0"}},
        {"env": {"LLAMA_KV_LEND": "8192"}},
    ):
        assert _mapped_prompts(tmp_path, chat, **{**timed, **case}) == {}, case
    for args in (
        [*chat, "--parallel", "1"],
        [*chat, "--ubatch-size", "2048"],
        [*chat, "--moe-cache-mib", "4096"],
        [*chat, "--mlock"],
        [*chat, "-m", IQ3_GGUF],
        chat[: -len(MTP)],
    ):
        assert _mapped_prompts(tmp_path, args, **timed) == {}, args
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    assert _mapped_prompts(tmp_path, chat, **timed) == {}


def test_a_12_gb_windows_card_reads_prompts_faster_from_a_mapped_file(tmp_path, linux, monkeypatch):
    chat = ["-m", Q4_GGUF, *CACHE, "--ubatch-size", "1536", "-c", "32768", "--parallel", "1", *Q8]
    timed = {"cuda_sm": 120, "gpu_free_mib": (11327,), "env": {"LLAMA_KV_LEND": "0"}}
    assert _mapped_prompts(tmp_path, chat, **timed) == {}
    monkeypatch.setattr(sys, "platform", "win32")
    assert _mapped_prompts(tmp_path, chat, **timed) == {CHAIN: "1", MAPPED: "1"}
    for case in (
        {"lacks": MAPPED},
        {"cuda_sm": 86},
        {"link_gbps": 7.88},
        {"gpu_free_mib": (9900,)},
        {"gpu_free_mib": (15411,)},
        {"env": {"LLAMA_KV_LEND": "8192"}},
    ):
        assert _mapped_prompts(tmp_path, chat, **{**timed, **case}) == {}, case
    for args in (
        [*chat, "--parallel", "2"],
        [*chat, "--ubatch-size", "1024"],
        [*chat, "-m", IQ3_GGUF],
        [*chat, *MTP],
    ):
        assert _mapped_prompts(tmp_path, args, **timed) == {}, args
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    assert _mapped_prompts(tmp_path, chat, **timed) == {}


def test_a_16_gb_r9700_uploads_a_mapped_file_beside_the_kernels(tmp_path, linux, monkeypatch):
    mapped = ["-m", Q4_GGUF, *CACHE, "--ubatch-size", "1024"]
    reads = (*RADEON_PROMPTS, MAPPED)
    on = {**dict.fromkeys(RADEON_PROMPTS, "1"), MAPPED: "1"}

    def of(
        args = mapped,
        reads = reads,
        **kw,
    ):
        return _radeon_prompts(tmp_path, args, reads, **kw)

    assert of() == on
    assert of(reads = RADEON_PROMPTS) == {}
    for case in (
        {"hip_arch": "gfx1200"},
        {"gpu_free_mib": (11704,)},
        {"gpu_free_mib": (24000,)},
        {"env": {**ROOM_RADEON, MAPPED: "0"}},
        {"env": {POOL: "416", GRAPHS: "416"}},
        {"args": [*mapped, "--mlock"]},
        {"args": [*mapped, "--moe-cache-mib", "4864"]},
        {"args": [*mapped, "-m", IQ3_GGUF]},
    ):
        assert not {CHAIN, LAYER} & of(**case).keys(), case
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_CHAIN", "off")
    assert of() == {}


KEEP = "LLAMA_KV_LEND_KEEP"
GIVES_BACK = {
    KEEP: "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
}
KEEP_READS = (KEEP, KEPT_LOGS[1], "LLAMA_KV_LEND_DRAFT")


def _gives_back(
    tmp_path,
    *,
    ctx = "131072",
    kv = "q8_0",
    reads = KEEP_READS,
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    types = ["--cache-type-k", kv, "--cache-type-v", kv] if kv else []
    args = [*_from_ram("1536"), "-c", ctx, *types, *MTP]
    kw = {"arch": "qwen4exp", "cuda_sm": 120, "gpu_free_mib": (10600,), "link_gbps": 15.752, **kw}
    kw["env"] = {**LENDS, "LLAMA_SHARE_COMPUTE_BUFFERS": "0", **kw.get("env", {})}
    libs = {"libllama.so.1.1.1": (CHAIN, EXPERTS_AT, LAYER, WHOLE_MAX, *reads)}
    env = _run(_build(at, libs), args, **kw)[1]
    return {k: v for k, v in env.items() if k.startswith("LLAMA_KV_LEND_")}


@pytest.mark.parametrize("sm", [86, 120])
@pytest.mark.parametrize("free", [10600, 11705, 12800])
def test_a_12_gb_card_gives_the_expert_cache_its_memory_back(tmp_path, linux, free, sm):
    assert _gives_back(tmp_path, gpu_free_mib = (free,), cuda_sm = sm) == GIVES_BACK
    for ctx in ("65536", "98304"):
        assert _gives_back(tmp_path, gpu_free_mib = (free,), cuda_sm = sm, ctx = ctx) == GIVES_BACK


@pytest.mark.parametrize("free", [10241, 10600, 11136])
def test_a_12_gb_rtx_40_with_a_desktop_gets_the_same_set(tmp_path, linux, free):
    kw = {"cuda_sm": 89, "gpu_free_mib": (free,)}
    reads = (LAYER, WHOLE_MAX)
    want = [CHAIN, EXPERTS_AT, LAYER, WHOLE_MAX]
    assert _switches_12_gb(tmp_path, reads = reads, **kw) == want
    assert _gives_back(tmp_path, **kw) == GIVES_BACK


def test_giving_back_reads_the_chat_memory_type_from_the_environment(tmp_path, linux):
    k, v = "LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V"
    q8 = {k: "q8_0", v: "q8_0"}
    assert _gives_back(tmp_path, kv = None, env = q8) == GIVES_BACK
    assert _gives_back(tmp_path, env = {k: "f16", v: "f16"}) == GIVES_BACK
    for kv, env in ((None, {}), (None, {k: "q8_0"}), (None, {**q8, v: "f16"}), ("f16", q8)):
        assert _gives_back(tmp_path, kv = kv, env = env) == {}, (kv, env)


@pytest.mark.parametrize(
    "case",
    [
        {"ctx": "65280"},
        {"ctx": "131328"},
        {"kv": "f16"},
        {"env": {"LLAMA_SHARE_COMPUTE_BUFFERS": "2"}},
        {"reads": KEEP_READS[:2]},
        {"reads": KEEP_READS[::2]},
        {"gpu_free_mib": (10240,)},
        {"gpu_free_mib": (13313,)},
        {"cuda_sm": 89, "gpu_free_mib": (11137,)},
        {"link_gbps": 7.88},
    ],
)
def test_a_12_gb_card_gives_nothing_back_where_untimed(tmp_path, linux, case):
    for sm in (86, 120):
        assert _gives_back(tmp_path, **{"cuda_sm": sm, **case}) == {}


def test_giving_back_follows_the_user(tmp_path, linux, monkeypatch):
    for mine in ({KEEP: "1"}, {"LLAMA_KV_LEND_STEP": "4096"}):
        assert _gives_back(tmp_path, env = mine) == mine
    for off in (KEEP, CHAIN, LAYER):
        with monkeypatch.context() as m:
            m.setenv(off.replace("LLAMA_", "UNSLOTH_", 1), "off")
            assert _gives_back(tmp_path) == {}, off
    monkeypatch.setattr(sys, "platform", "win32")
    assert _gives_back(tmp_path) == {}


IQ3_RTX_50 = {
    "args": [*_from_ram("1024", IQ3_GGUF), *DFLASH],
    "gpu_free_mib": (15900,),
    "env": {POOL: "256", GRAPHS: "384"},
}


def test_qwen4_iq3_xxs_on_a_16_gb_rtx_50_gets_two_prompt_switches(tmp_path, linux):
    assert _switches_12_gb(tmp_path, **IQ3_RTX_50) == [CHAIN, EXPERTS_AT]


@pytest.mark.parametrize(
    "case",
    [
        {"args": [*_from_ram("1024", IQ3_GGUF), *MTP]},
        {"args": [*_from_ram("2048", IQ3_GGUF), *DFLASH]},
        {"args": [*_from_ram("1024"), *MTP], "env": ROOM_16},
        {"args": [*_from_ram("1024"), *DFLASH]},
        {"args": ["-m", IQ3_GGUF, *CACHE, "--ubatch-size", "1024", *DFLASH]},
        {"env": {POOL: "192", GRAPHS: "384"}},
        {"env": {POOL: "256", GRAPHS: "224"}},
        {"env": {POOL: "256"}},
        {"env": {POOL: "256", GRAPHS: "384", "LLAMA_KV_LEND": "20480"}},
        {"gpu_free_mib": (14336,)},
        {"gpu_free_mib": (17409,)},
        {"gpu_free_mib": (15900, 15900), "n_gpus": 2},
        {"cuda_sm": 86},
        {"link_gbps": 7.88},
        {"link_gbps": None},
    ],
)
def test_a_16_gb_rtx_50_keeps_the_prompt_switches_off_where_untimed(tmp_path, linux, case):
    assert _switches_12_gb(tmp_path, **{**IQ3_RTX_50, **case}) == []


def test_a_12_gb_rtx_50_prompt_switches_one_by_one(tmp_path, linux, monkeypatch):
    for off, left in (
        ("UNSLOTH_MOE_PROMPT_CHAIN", []),
        ("UNSLOTH_MOE_EXPERTS_AT", [CHAIN]),
        ("UNSLOTH_MOE_PROMPT_CHAIN_LAYER", [CHAIN, EXPERTS_AT]),
    ):
        with monkeypatch.context() as m:
            m.setenv(off, "off")
            assert _switches_12_gb(tmp_path) == left, off
    monkeypatch.setattr(sys, "platform", "win32")
    assert _switches_12_gb(tmp_path) == []


def test_prompt_switches_not_on_windows(tmp_path, linux, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert _prompt_switches(tmp_path) == {}


@pytest.mark.parametrize(
    "off, left",
    [("UNSLOTH_MOE_PROMPT_CHAIN", {}), ("UNSLOTH_MOE_EXPERTS_AT", {CHAIN: "1"})],
)
def test_prompt_switches_kill_switches(tmp_path, linux, monkeypatch, off, left):
    monkeypatch.setenv(off, "0")
    assert _prompt_switches(tmp_path) == left


@pytest.mark.parametrize(
    "kw", [{"reads": (CHAIN,)}, {"env": {EXPERTS_AT: "0"}}], ids = ["older llama.cpp", "user value"]
)
def test_the_first_prompt_switch_works_alone(tmp_path, linux, kw):
    assert _prompt_switches(tmp_path, **kw) == {CHAIN: "1"}


def test_prompt_switches_ask_for_the_card_last(tmp_path, linux):
    asked = []
    binary = _build(tmp_path, {"libllama.so.1.1.1": ("LLAMA_MOE_PROMPT_UP_DMA",)})
    for args in (_from_ram("2048"), _from_ram("512")):
        done, _ = _run(
            binary,
            args,
            arch = "qwen4exp",
            cuda_sm = lambda: asked.append(1) or 89,
            gpu_free_mib = (24100,),
        )
        assert not {CHAIN, EXPERTS_AT} & set(done)
    assert asked == []


STEP_CUDA = ("GGML_CUDA_HC_STEP_FUSE", "GGML_CUDA_Q8_1_ONCE", "GGML_CUDA_GET_ROWS_JOIN")
STEP_COPIES = {"LLAMA_RS_PENDING_FIRST", "GGML_CUDA_GET_ROWS_JOIN"}
STEP = {*STEP_CUDA, *STEP_COPIES}
STEP_LIBS = {"libllama.so.1.1.1": ("LLAMA_RS_PENDING_FIRST",), "libggml-cuda.so": STEP_CUDA}
STEP_SWITCH = "UNSLOTH_CUDA_QWEN4_STEP_KERNELS"


def _step(
    binary,
    args = DFLASH,
    env = None,
    sm = 89,
    arch = "qwen4exp",
    free = (24100,),
    **kw,
):
    kw["gpu_free_mib"] = free
    done, env = _run(binary, args, env = env, arch = arch, cuda_sm = sm, **kw)
    assert all(env[name] == "1" for name in done if name in {*STEP, *EXPERTS_CUDA, *LOOKUP})
    return set(done)


def _step_on(monkeypatch):
    for name in STEP:
        monkeypatch.setenv(f"UNSLOTH_{name.split('_', 1)[1]}", "on")


def test_qwen4_step_kernels_on_one_rtx40_only(tmp_path, x86):
    binary = _build(tmp_path, STEP_LIBS)
    assert _step(binary) == _step(binary, [*CACHE, *DFLASH]) == _step(binary, MTP) == STEP
    for sm, want in ((89, STEP), (86, set()), (75, set()), (80, set()), (120, set()), (121, set())):
        assert _step(binary, sm = sm) == _step(binary, sm = lambda sm = sm: sm) == want, sm
    assert _step(binary, sm = None) == set()
    for arch in ("inkling2", "gemma4", "qwen35", "qwen35moe", "nemochonk"):
        assert _step(binary, arch = arch) == set(), arch
    for backend in ("rocm", "vulkan", "metal", "cpu"):
        assert _step(binary, backend = backend) == set(), backend
    assert _step(binary, n_gpus = 2) == set()
    assert _step(binary, [*DFLASH, "-ngl", "0"]) == set()
    assert _step(binary, MTP, sm = 86) == _step(binary, [*CACHE, *DFLASH], sm = 86) == set()
    assert _step(binary, []) == _step(binary, ["--spec-type", "ngram-mod"]) == set()


def test_qwen4_step_kernels_wait_for_a_run_on_windows(tmp_path, x86, monkeypatch):
    libs = {"llama.dll": STEP_LIBS["libllama.so.1.1.1"], "ggml-cuda.dll": STEP_CUDA}
    binary = _build(tmp_path, {**STEP_LIBS, **libs})
    assert _step(binary) == STEP
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _step(binary) == set()


def test_qwen4_step_kernels_switch_and_user_values(tmp_path, x86, monkeypatch):
    binary = _build(tmp_path, STEP_LIBS)
    for name in STEP:
        env = {name: "0"}
        assert _step(binary, env = env) == STEP - (STEP_COPIES if name in STEP_COPIES else {name})
        assert env[name] == "0"
        with monkeypatch.context() as m:
            m.setenv(f"UNSLOTH_{name.split('_', 1)[1]}", "off")
            assert _step(binary) == STEP - (STEP_COPIES if name in STEP_COPIES else {name})
    with monkeypatch.context() as m:
        m.setenv(STEP_SWITCH, "off")
        assert _step(binary) == set()
    _step_on(monkeypatch)
    assert _step(binary, sm = 120) == STEP
    assert _step(binary, sm = 120, arch = "gemma4") == set()


@pytest.mark.parametrize(
    "llama, cuda, want",
    [
        ((), (), set()),
        ((), STEP_CUDA, STEP - STEP_COPIES),
        (("LLAMA_RS_PENDING_FIRST",), STEP_CUDA[:2], STEP - STEP_COPIES),
        (("LLAMA_RS_PENDING_FIRST",), (), set()),
        (("LLAMA_RS_PENDING_FIRST_MAX",), ("GGML_CUDA_HC_STEP_FUSE_LOG",), set()),
    ],
)
def test_qwen4_step_kernels_need_the_installed_library(
    tmp_path, x86, monkeypatch, llama, cuda, want
):
    binary = _build(tmp_path, {"libllama.so.1.1.1": llama, "libggml-cuda.so": cuda})
    assert _step(binary) == want
    _step_on(monkeypatch)
    assert _step(binary) == want


@pytest.mark.parametrize(
    "ids, caps, want",
    [
        ((0,), {0: 89}, True),
        ((1,), {0: 120, 1: 89}, True),
        ((0,), {0: 120, 1: 89}, False),
        (None, {0: 89}, True),
        (None, {0: 89, 1: 86}, False),
        ((0,), {0: 86}, False),
        ((0,), {}, False),
    ],
)
def test_qwen4_step_kernels_read_the_card_of_the_launch(
    tmp_path, x86, monkeypatch, ids, caps, want
):
    binary = _build(tmp_path, STEP_LIBS)
    backend = lc.LlamaCppBackend()
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(lc.LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: dict(caps)))
    monkeypatch.setattr("utils.hardware.nvidia.get_compute_capabilities", lambda: {})
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda b: "cuda")
    backend._detected_gpu_free_mib = (24100,)
    got = backend._pin_opt_in_spawn_env(
        [binary, "-m", "m.gguf", *DFLASH], {}, ids, cpu_only = False, no_gpu = False
    )
    assert STEP <= set(got or {}) if want else not STEP & set(got or {})


LOOKUP = {"LLAMA_MOE_CACHE_IDS_IN_PLACE", "GGML_CUDA_CACHE_ASSIGN_QUICK"}
EXPERTS_CUDA = (
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_MOE_MISS_STREAM",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_CACHE_ASSIGN_QUICK",
)
EXPERTS = {*EXPERTS_CUDA, *LOOKUP}
QSA = (
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "GGML_CUDA_MIXER_STREAM_PAD",
)
EXPERT_LIBS = {
    "libllama.so.1.1.1": ("LLAMA_RS_PENDING_FIRST", "LLAMA_MOE_CACHE_IDS_IN_PLACE"),
    "libggml-cuda.so": (*STEP_CUDA, *EXPERTS_CUDA),
}
CACHED = [*CACHE, *DFLASH]


def test_qwen4_step_experts_on_one_rtx40_with_the_expert_cache(tmp_path, x86, monkeypatch):
    binary = _build(tmp_path, EXPERT_LIBS)
    assert _step(binary, CACHED) == _step(binary, [*CACHE, *MTP]) == STEP | EXPERTS
    assert _step(binary) == STEP
    assert _step(binary, CACHED, sm = 86) == set()
    assert _step(binary, ["--moe-cache-mib", "2048", *DFLASH]) == STEP
    assert _step(binary, CACHED, sm = 120) == _step(binary, CACHED, n_gpus = 2) == set()
    with monkeypatch.context() as m:
        m.setenv(STEP_SWITCH, "off")
        assert _step(binary, CACHED) == set()


def test_qwen4_block_selection_on_one_24gb_rtx40(tmp_path, x86, monkeypatch):
    libs = {**STEP_LIBS, "libggml-cuda.so": (*STEP_CUDA, *QSA)}
    binary, both = _build(tmp_path, libs), {*STEP, *QSA}
    file = ["-m", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "-c", "157184"]
    dflash, q8 = [*file, *DFLASH], ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    for args in (dflash, [*dflash, *CACHE], [*file, *MTP], [*dflash, *q8]):
        assert _step(binary, args) == both, args
    long = [*dflash, "-c", "520960"]
    assert _step(binary, long) == both - {"GGML_CUDA_MIXER_STREAM_PAD"}
    assert _step(binary, [*long, *q8]) == both
    for quant in ("UD-IQ3_XXS", "UD-Q4_K_M", "UD-Q5_K_XL"):
        other = ["-m", f"/m/Qwen4-35B-A3B-{quant}.gguf", *DFLASH]
        assert _step(binary, other) == STEP, quant
    for other in (dict(sm = 86), dict(free = (16000,)), dict(arch = "gemma4"), dict(n_gpus = 2)):
        assert not _step(binary, dflash, **other) & {*QSA}, other
    with monkeypatch.context() as m:
        m.setenv(STEP_SWITCH, "off")
        assert _step(binary, dflash) == set()
        m.delenv(STEP_SWITCH)
        m.setattr(lc, "_is_wsl", lambda: True)
        assert not _step(binary, dflash) & {*QSA}
        m.setattr(lc, "_is_wsl", lambda: False)
        m.setattr(lc.sys, "platform", "win32")
        assert _step(binary, dflash) == set()
    for name in QSA:
        assert _step(binary, dflash, env = {name: "0"}) == both - {name}


def test_qwen4_step_kernels_on_a_24gb_rtx30_that_lends_its_kv_cache(tmp_path, linux, monkeypatch):
    llama = (*EXPERT_LIBS["libllama.so.1.1.1"], LEND, "LLAMA_KV_LEND_REPLY_ROOM", CHAIN, *KEPT_LOGS)
    cuda = (*EXPERT_LIBS["libggml-cuda.so"], *QSA)
    binary = _build(tmp_path, {"libllama.so.1.1.1": llama, "libggml-cuda.so": cuda})
    new = {*STEP, *EXPERTS, *QSA}

    def step(launch = Q4_24, **kw):
        return _step(binary, _qwen4(*launch), **{"sm": 86, "free": (launch[1],), **kw}) & new

    for free, on in ((22528, False), (22529, True), (24126, True), (24576, True), (24577, False)):
        assert step(_but(Q4_24, free = free)) == (new if on else set()), free
    for launch in (
        _but(Q4_24, quant = "Q4_K_M"),
        _but(Q4_24, quant = "IQ3_XXS"),
        _but(Q4_24, ubatch = "1024"),
        _but(Q4_24, ctx = "65536"),
        _but(Q4_24, more = (*Q8, *Q4_24[-1])),
        _but(Q4_24, more = (*MTP, *LOCKED)),
        *(
            _but(Q4_24, more = ("--cache-type-k", k, "--cache-type-v", v, *Q4_24[-1]))
            for k, v in (("f32", "f32"), ("bf16", "bf16"), ("q8_0", "f16"), ("f16", "q8_0"))
        ),
    ):
        assert step(launch) == set(), launch
    typed = _qwen4(*_but(Q4_24, more = ("-ctk", "f16", "-ctv", "f16", *Q4_24[-1])))
    assert _step(binary, typed, sm = 86, free = (24126,)) & new == new
    # A half-used 48 GB card starts without a fit target, so nothing keeps the memory of these kernels free.
    bare = _qwen4(*Q4_24)
    del bare[(at := bare.index("--fit-target")) : at + 2]
    assert _step(binary, bare, sm = 86, free = (24126,)) & new == set()
    assert step(sm = 75) == step(n_gpus = 2) == step(env = {LEND: "0"}) == set()
    assert step(env = {"GGML_CUDA_QSA_STEP_SELECT": "0"}) == new - {"GGML_CUDA_QSA_STEP_SELECT"}
    for switch in (STEP_SWITCH, "UNSLOTH_KV_LEND"):
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            assert step() == set(), switch
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert step() == set()


RTX50 = {
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_MOE_STEP_TAIL",
    *QSA,
    *STEP_COPIES,
}


def test_qwen4_step_kernels_on_rtx50_with_the_whole_model_on_the_card(tmp_path, x86, monkeypatch):
    cuda = (*STEP_CUDA, *EXPERTS_CUDA, *QSA)
    windows = {"llama.dll": EXPERT_LIBS["libllama.so.1.1.1"], "ggml-cuda.dll": cuda}
    binary = _build(tmp_path, {**EXPERT_LIBS, "libggml-cuda.so": cuda, **windows})
    whole = dict(sm = 120, free = (31900,))
    file = ["-m", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]
    fixed = [*file, "--fit", "off", "-c", "261888"]
    mtp, dflash = [*fixed, *MTP], [*fixed, *DFLASH]
    assert _step(binary, mtp, **whole) == _step(binary, dflash, **whole) == RTX50
    for args in (
        [*file, *MTP],
        [*file, "--fit", "on", *MTP],
        [*file, "--fit", "off", *CACHE, *MTP],
        [*file, "--fit", "off"],
        [*mtp, "--n-cpu-moe", "10"],
        [*mtp, "-ot", "exps=CPU"],
    ):
        assert _step(binary, args, **whole) == set(), args
    assert _step(binary, [*mtp, "--n-cpu-moe", "0"], **whole) == RTX50
    for other in (
        dict(sm = 121, free = (31900,)),
        dict(sm = 120, free = (24100,)),
        dict(sm = 120, free = (31900,), arch = "gemma4"),
        dict(sm = 120, free = (31900,), n_gpus = 2),
    ):
        assert _step(binary, mtp, **other) == set(), other
    assert _step(binary, mtp, sm = 89, free = (31900,)) == set()
    pad, long = {"GGML_CUDA_MIXER_STREAM_PAD"}, [*file, "--fit", "off", "-c", "520960", *MTP]
    q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    assert _step(binary, long, **whole) == _step(binary, [*file, "--fit", "off", *MTP], **whole)
    assert _step(binary, long, **whole) == _step(binary, [*long, *q8[:2]], **whole) == RTX50 - pad
    assert _step(binary, [*long, *q8], **whole) == RTX50
    with monkeypatch.context() as m:
        m.setenv(STEP_SWITCH, "off")
        assert _step(binary, mtp, **whole) == set()
        m.delenv(STEP_SWITCH)
        m.setattr(lc, "_is_wsl", lambda: True)
        assert _step(binary, mtp, **whole) == set()
        m.setattr(lc, "_is_wsl", lambda: False)
        m.setattr(lc.sys, "platform", "win32")
        assert _step(binary, mtp, **whole) == RTX50 - pad
        assert _step(binary, [*mtp, *q8[:2]], **whole) == set()
        assert _step(binary, [*mtp, *q8], **whole) == RTX50
        for quant in ("UD-IQ3_XXS", "UD-Q5_K_XL"):
            other = ["-m", f"/m/Qwen4-35B-A3B-{quant}.gguf"]
            assert _step(binary, [*mtp, *q8, *other], **whole) == set(), quant
        assert _step(binary, [*mtp, *q8], sm = 89, free = (24100,)) == set()
    for name in RTX50:
        left = RTX50 - (STEP_COPIES if name in STEP_COPIES else {name})
        assert _step(binary, mtp, env = {name: "0"}, **whole) == left


def test_qwen4_step_kernels_on_rtx50_not_with_some_layers_in_ram(tmp_path, x86):
    binary = _build(tmp_path, {**EXPERT_LIBS, "libggml-cuda.so": (*STEP_CUDA, *EXPERTS_CUDA, *QSA)})
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = "qwen4exp"
    b._detected_gpu_free_mib = (31900,)
    b._mtp_draft_gpu_backend = lambda binary: "cuda"
    b._single_cuda_gpu_sm = lambda idx: 120
    b._n_layers = 41
    for layers, want in (("-1", RTX50), ("42", RTX50), ("20", set())):
        model = ["-m", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "-ngl", layers]
        cmd = [binary, *model, "--fit", "off", "-c", "261888", *MTP]
        env = b._pin_opt_in_spawn_env(cmd, {}, (0,)) or {}
        assert RTX50 & {*env} == want, layers


QWEN4_Q4, QWEN4_IQ3 = "UD-Q4_K_XL", "UD-IQ3_XXS"
QWEN4_FILES = {
    *(QWEN4_Q4, QWEN4_IQ3, "UD-IQ2_M", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_M"),
    *("UD-Q5_K_XL", "UD-Q6_K", "UD-Q8_K_XL"),
}
# Rows using QWEN4_FILES predate per-file timing; a new row lists the files it was timed with.
STEP_FILES = (
    (STEP, {89}, lc._KV_LEND_FREE_MIB_24, QWEN4_FILES),
    ({*QSA}, {89}, lc._KV_LEND_FREE_MIB_24, {QWEN4_Q4}),
    (STEP, {89}, lc._QWEN4_4090_FREE_MIB, {QWEN4_Q4}),
    (STEP, {89}, (11136, 22528), {QWEN4_Q4, QWEN4_IQ3}),
    (STEP, {86}, lc._KV_LEND_FREE_MIB, QWEN4_FILES - {QWEN4_IQ3}),
    ({*STEP, *QSA}, {86}, lc._KV_LEND_FREE_MIB_24, {QWEN4_Q4}),
    ({*STEP, *QSA}, {86}, lc._QWEN4_Q8_24GB_FREE_MIB, {QWEN4_Q4}),
    ({*lc._QWEN4_STEP_EXPERT_KERNELS}, {86, 89}, None, QWEN4_FILES),
    (RTX50, {120}, lc._QWEN4_STEP_RTX50_FREE_MIB, {QWEN4_Q4, QWEN4_IQ3}),
    (RTX50 | {"GGML_CUDA_HC_STEP_FUSE"}, {86}, lc._QWEN4_STEP_48GB_FREE_MIB, {QWEN4_Q4}),
)


def test_each_row_of_the_qwen4_step_kernels_names_its_files(tmp_path, x86):
    cuda = (*STEP_CUDA, *EXPERTS_CUDA, *QSA)
    binary = _build(tmp_path, {**EXPERT_LIBS, "libggml-cuda.so": cuda})
    env = {**dict.fromkeys(lc._PROMPT_ROOM_ENVS, "1024"), "LLAMA_MOE_PROMPT_CHAIN_LAYER": "1"}
    env[LEND] = "8192"
    launches = [["--fit", "off", "-c", "261888", *spec] for spec in (MTP, DFLASH)]
    for ubatch in ("1024", "1536", "2048"):
        launches.append([*CACHED, "--ubatch-size", ubatch, "--load-mode", "none"])
    launches.append([*launches[-1], "-c", "157184", "--fit-target", "1344"])
    q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--parallel", "2", "--fit", "on"]
    launches = [(args, env) for args in launches]
    launches.append(([*launches[-1][0], *q8], {k: v for k, v in env.items() if k != LEND}))
    kernels, found = set().union(*(row[0] for row in STEP_FILES)), []
    for row in lc._PIN_OPT_INS:
        if row.env in kernels and row.cuda_sms:
            files = {
                quant
                for quant in QWEN4_FILES
                for args, given in launches
                if row.when([binary, "-m", f"/m/Qwen4-35B-A3B-{quant}.gguf", *args], given)
            }
            found.append((row.env, {*row.cuda_sms}, row.free_mib, files))
    want = [(name, *rest) for names, *rest in STEP_FILES for name in names]
    order = lambda row: (row[0], sorted(row[1]), row[2] or ())  # noqa: E731
    assert sorted(found, key = order) == sorted(want, key = order)


def test_qwen4_step_experts_stand_on_the_first_four(tmp_path, x86, monkeypatch):
    binary = _build(tmp_path, EXPERT_LIBS)
    for name in STEP:
        left = STEP - (STEP_COPIES if name in STEP_COPIES else {name})
        assert _step(binary, CACHED, env = {name: "0"}) == left
        with monkeypatch.context() as m:
            m.setenv(f"UNSLOTH_{name.split('_', 1)[1]}", "off")
            assert _step(binary, CACHED) == left
    for name in EXPERTS:
        left = STEP | EXPERTS - (LOOKUP if name in LOOKUP else {name})
        env = {name: "0"}
        assert _step(binary, CACHED, env = env) == left
        assert env[name] == "0"
        with monkeypatch.context() as m:
            m.setenv(f"UNSLOTH_{name.split('_', 1)[1]}", "off")
            assert _step(binary, CACHED) == left


@pytest.mark.parametrize(
    "sms, on",
    [
        (["50", "52", "60", "61"], False),
        (["70", "75", "80", "86", "89"], True),
        (["86", "89", "90", "100", "103", "120"], True),
        (None, True),
    ],
)
def test_qwen4_expert_lookup_is_off_with_gpu_code_for_old_cards_only(
    tmp_path, x86, monkeypatch, sms, on
):
    monkeypatch.setattr(
        "utils.llama_cpp_freshness.read_install_marker",
        lambda b: None if sms is None else {"supported_sms": sms},
    )
    binary = _build(tmp_path, EXPERT_LIBS)
    assert _step(binary, CACHED) == (STEP | EXPERTS if on else STEP | EXPERTS - LOOKUP)


def test_qwen4_expert_lookup_needs_both_libraries(tmp_path, x86):
    for i, lib in enumerate(EXPERT_LIBS):
        names = tuple(n for n in EXPERT_LIBS[lib] if n not in LOOKUP)
        (tmp_path / str(i)).mkdir()
        binary = _build(tmp_path / str(i), {**EXPERT_LIBS, lib: names})
        assert _step(binary, CACHED) == STEP | EXPERTS - LOOKUP


@pytest.mark.parametrize(
    "free, args, env, on",
    [
        (15750, _from_ram("1024"), ROOM_16, False),
        (11200, _from_ram("1024"), ROOM, True),
        (11136, _from_ram("1024"), ROOM, False),
        (15750, _from_ram("1024", IQ3_GGUF), ROOM_16_IQ3, True),
        (11700, _from_ram("1536"), ROOM, True),
        (11700, _from_ram("1536", IQ3_GGUF), ROOM, True),
        (15750, _from_ram("1024", IQ3_GGUF), {}, False),
        (12000, _from_ram("2048"), ROOM, False),
        (10600, _from_ram("1536"), ROOM, False),
        (9680, _from_ram("1536"), {POOL: "128", GRAPHS: "288"}, False),
        (7650, _from_ram("1024"), ROOM, False),
        (32100, _from_ram("2048"), {}, False),
    ],
)
def test_qwen4_step_kernels_under_24_gb_need_room(tmp_path, linux, x86, free, args, env, on):
    binary = _build(tmp_path, {**STEP_LIBS, "libggml-cuda.so": (*STEP_CUDA, *EXPERTS_CUDA)})
    for drafter in (MTP, DFLASH):
        got = _step(binary, [*args, *drafter], env = dict(env), free = (free,))
        want = {*STEP, *EXPERTS_CUDA[:3]} if on else set()
        assert got & {*STEP, *EXPERTS_CUDA} == want
        assert not _step(binary, [*args, *drafter], env = dict(env), free = (free,), sm = 86) & STEP


def test_a_12_gb_rtx_30_gets_the_step_kernels_with_the_prompt_switches_only(
    tmp_path, linux, x86, monkeypatch
):
    prompts = (CHAIN, EXPERTS_AT, LAYER)
    libs = {
        "libllama.so.1.1.1": (*EXPERT_LIBS["libllama.so.1.1.1"], *prompts),
        "libggml-cuda.so": EXPERT_LIBS["libggml-cuda.so"],
    }
    binary = _build(tmp_path, libs)
    args = [*_from_ram("1536"), *MTP]
    kw = {"env": LENDS, "sm": 86, "free": (11700,), "link_gbps": 15.752}

    def got(args = args, **more):
        return _step(binary, args, **{**kw, **more, "env": dict(more.get("env") or kw["env"])})

    assert got() == {*prompts, *STEP, *EXPERTS}
    assert got(sm = 120) == {*prompts}
    iq3 = [*_from_ram("1536", IQ3_GGUF), *MTP]
    keeps = {**LENDS, "LLAMA_KV_LEND_KEEP": "2"}
    assert got(iq3, env = ROOM) == {*prompts}
    assert got([*iq3, "-c", "131072"], env = keeps) == {*prompts}
    assert got(env = {**ROOM, LAYER: "1"}) == {*STEP, *EXPERTS}
    for other in (
        {"env": ROOM},
        {"link_gbps": 7.88},
        {"free": (10240,)},
        {"free": (13313,)},
        {"args": [*_from_ram("1024"), *MTP]},
        {"args": [*_from_ram("1536", IQ3_GGUF), *MTP]},
        {"args": [*_from_ram("1536"), *DFLASH]},
    ):
        assert got(**other) == set(), other
    for off, left in (
        (STEP_SWITCH, {*prompts}),
        ("UNSLOTH_MOE_PROMPT_CHAIN_LAYER", {CHAIN, EXPERTS_AT}),
        ("UNSLOTH_MOE_PROMPT_CHAIN", set()),
    ):
        with monkeypatch.context() as m:
            m.setenv(off, "off")
            assert got() == left, off


def test_pictures_share_the_text_buffer_with_the_whole_model_on_rtx50(tmp_path, x86, monkeypatch):
    name = "LLAMA_SHARE_ENCODER_BUFFERS"
    binary = _build(tmp_path, {"libllama.so.1.1.1": (name,), "llama.dll": (name,)})
    q4 = ["-m", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]
    iq3 = ["-m", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"]
    pictures = ["--fit", "off", "--mmproj", "mmproj-F16.gguf"]
    whole = [*q4, *pictures, *MTP]
    others = (
        ("inkling2", ["-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", *pictures]),
        ("qwen35", ["-m", "Qwen3.8-27B-UD-Q4_K_XL.gguf", *pictures, *MTP]),
    )
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)

    def on(args = whole, **kw):
        return name in _step(binary, args, **{"sm": 120, "free": (31837,), **kw})

    assert on() and on(free = (31175,)) and on([*iq3, *pictures, *MTP])
    assert all(on(args, arch = arch) for arch, args in others)
    for args in (
        [*q4, "--fit", "off", *MTP],
        [*q4, "--fit", "on", "--mmproj", "mmproj-F16.gguf", *MTP],
        [*whole, "--no-mmproj-offload"],
        [*whole, *CACHE],
        [*whole, "-m", "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"],
    ):
        assert not on(args), args
    for other in (
        {"sm": 89},
        {"sm": 121},
        {"free": (24100,)},
        {"free": None},
        {"arch": "gemma4"},
        {"n_gpus": 2},
        {"backend": "rocm"},
        {"env": {name: "0"}},
        {"env": {"LLAMA_ARG_MMPROJ_OFFLOAD": "0"}},
    ):
        assert not on(**other), other
    monkeypatch.setenv("UNSLOTH_SHARE_ENCODER_BUFFERS", "0")
    assert not on()
    monkeypatch.delenv("UNSLOTH_SHARE_ENCODER_BUFFERS")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert not on()
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    assert not on()
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert on() and on([*iq3, *pictures, *MTP])
    assert not any(on(args, arch = arch) for arch, args in others)


def test_whole_models_on_rtx50_in_wsl2_plan_with_at_most_the_measured_memory(monkeypatch):
    q4 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

    def most(
        mib,
        model = q4,
        total = 32607,
        sm = 120,
        extra = (),
    ):
        got = lc._wsl_whole_card_plan([(3, mib), *extra], {3: total}, model, lambda _idx: sm)
        assert got is None or got[0] == 3
        return got and got[1]

    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert [most(mib) for mib in (31740, 31760, 31761, 32128)] == [None, None, 31760, 31760]
    assert most(32128, model = q4.replace("Q4_K_XL", "IQ3_XXS")) == 31698
    assert most(32128, model = "Qwen3.8-27B-UD-Q4_K_XL.gguf") == 32018
    assert most(32128, model = "Inkling-2-Mini-UD-Q4_K_XL.gguf") == 32064
    assert most(32128, model = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf") is None
    assert most(32128, sm = 89) is most(32128, sm = None) is None
    assert most(48000, total = 49140) is None
    assert most(32128, extra = ((1, 32128),)) is None
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert most(32128) is None


ONE_PASS = "LLAMA_PROMPT_ONE_PASS_MIN"
ONE_PASS_SETS = {
    "LLAMA_SERVER_CKPT_INCALL": "1",
    "LLAMA_MOE_PROMPT_LEND": "1",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "12288",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
    "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "480",
}
PCIE_3_X8, PCIE_4_X4, PCIE_3_X4, PCIE_3_X16 = 7.88, 7.876, 3.94, 15.76


def _one_pass(
    tmp_path,
    args = None,
    *,
    link = PCIE_3_X8,
    free = 15750,
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    binary = _build(at, {"libllama.so.1.1.1": (ONE_PASS,)})
    args = [*_from_ram("1024"), *MTP] if args is None else args
    kw = {"arch": "qwen4exp", "gpu_free_mib": (free,), "link_gbps": lambda: link, **kw}
    done, env = _run(binary, args, **{"cuda_sm": 120, "table_in_ram": True, **kw})
    assert (ONE_PASS in done) == (env.get(ONE_PASS) == "auto")
    return env if ONE_PASS in done else None


@pytest.mark.parametrize("link", [PCIE_3_X8, PCIE_4_X4, PCIE_3_X4])
def test_long_prompts_in_one_pass_behind_a_slow_link(tmp_path, linux, link):
    env = _one_pass(tmp_path, link = link)
    assert env == {**env, ONE_PASS: "auto", **ONE_PASS_SETS}


@pytest.mark.parametrize(
    "case",
    [
        {"link": PCIE_3_X16},
        {"link": None},
        {"table_in_ram": False},
        {"free": 12000},
        {"free": 24100},
        {"cuda_sm": 89},
        {"cuda_sm": None},
        {"n_gpus": 2},
        {"backend": "rocm"},
        {"arch": "gemma4"},
        {"args": [*_from_ram("1024", IQ3_GGUF), *MTP]},
        {"args": [*_from_ram("2048"), *MTP]},
        {"args": [*_from_ram("1024"), *DFLASH]},
        {"args": _from_ram("1024")},
        {"args": [*_from_ram("1024"), *MTP, "-b", "2048"]},
        {"args": [*_from_ram("1024"), *MTP, "--moe-cache-mib", "6000"]},
        {"args": ["-m", Q4_GGUF, *CACHE, *MTP, "--ubatch-size", "1024"]},
        {"env": {"LLAMA_MOE_LAYER_MAJOR_BATCH": "8192"}},
        {"env": {"LLAMA_ARG_BATCH": "4096"}},
        {"env": {"LLAMA_BATCH_CUTS_BALANCE": "1"}},
        {"env": {ONE_PASS: "9000"}},
    ],
)
def test_no_one_pass_prompts_elsewhere(tmp_path, linux, case):
    assert _one_pass(tmp_path, **case) is None


def test_one_pass_prompts_switch(tmp_path, linux, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_ONE_PASS", "off")
    assert _one_pass(tmp_path) is None
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_ONE_PASS", "on")
    assert _one_pass(tmp_path, link = PCIE_3_X16, table_in_ram = False)[ONE_PASS] == "auto"
    monkeypatch.delenv("UNSLOTH_MOE_PROMPT_ONE_PASS")
    monkeypatch.setenv("UNSLOTH_MOE_GROUPS", "off")
    assert _one_pass(tmp_path) is None


@pytest.mark.parametrize(
    "gib, lazy, once, scanned, on",
    [
        (29.0, None, "1", True, False),
        (37.0, None, "1", True, False),
        (37.3, None, "1", True, True),
        (120.0, None, "1", True, True),
        (120.0, None, "0", True, False),
        (120.0, "on", "1", True, True),
        (29.0, "off", None, True, True),
        (None, None, "1", True, False),
        (120.0, None, "1", False, False),
    ],
)
def test_the_lookup_table_is_in_ram_when_llama_cpp_keeps_it_there(
    tmp_path, linux, monkeypatch, gib, lazy, once, scanned, on
):
    cls, mib = lc.LlamaCppBackend, 1024 * 1024
    named = {"per_layer_token_embd.weight": 10986 * mib, "token_embd.weight": 273 * mib}
    scan = ("qwen4exp", named, 20928 * mib) if scanned else None
    monkeypatch.setattr(cls, "_gguf_tensor_scan", lambda self, path: scan)
    monkeypatch.setattr(cls, "_host_ram_budget_mib", lambda self: gib and int(gib * 1024))
    monkeypatch.setattr(cls, "_single_cuda_gpu_sm", classmethod(lambda c, i: 120))
    monkeypatch.setattr(cls, "_mtp_draft_gpu_backend", lambda self, b: "cuda")
    monkeypatch.setattr(cls, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(cls, "_nvidia_host_links", staticmethod(lambda: {0: PCIE_3_X8}))
    backend = cls.__new__(cls)
    backend._architecture = "qwen4exp"
    backend._detected_gpu_free_mib = (15754,)
    binary = _build(tmp_path, {"libllama.so.1.1.1": (ONE_PASS,)})
    cmd = [str(binary), *_from_ram("1024"), *MTP, *(("--lazy-mode", lazy) if lazy else ())]
    env = {} if once is None else {"LLAMA_LAZY_READ_ONCE": once}
    out = backend._pin_opt_in_spawn_env(cmd, env, (0,)) or {}
    assert (out.get(ONE_PASS) == "auto") is on


@pytest.mark.parametrize("lazy", [None, "off"])
def test_more_ram_for_larger_prompt_groups_is_counted_with_the_lookup_table(monkeypatch, lazy):
    cls, mib = lc.LlamaCppBackend, 1024 * 1024
    named = {"per_layer_token_embd.weight": 10986 * mib}
    monkeypatch.setattr(cls, "_gguf_tensor_scan", lambda self, p: ("qwen4exp", named, 20928 * mib))
    need = 20928 + 10986 + lc._LAZY_READ_ONCE_SPARE_MIB + lc._HOST_RAM_HEADROOM_MIB
    backend = cls.__new__(cls)
    cmd = ["llama-server", "-m", Q4_GGUF, *(("--lazy-mode", lazy) if lazy else ())]
    env = {"LLAMA_LAZY_READ_ONCE": "1"}
    for free, extra, fits in ((need, 0, True), (need + 299, 300, False), (need + 300, 300, True)):
        monkeypatch.setattr(cls, "_host_ram_budget_mib", lambda self: free)
        assert backend._lookup_table_in_ram(cmd, env, extra) is fits
    assert {row.table_ram_extra_mib for row in lc._PIN_OPT_INS if row.table_ram_extra_mib} == {300}


INKLING_16_GB = [
    *("-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--parallel", "2"),
    *("--moe-cache-mib", "auto", "--load-mode", "none", "--ubatch-size", "2048"),
    *("--cache-type-k", "q8_0", "--cache-type-v", "q8_0"),
]
INKLING_GROUPS = {
    ONE_PASS: "12000",
    "LLAMA_MOE_LAYER_MAJOR_LOOP": "1",
    "LLAMA_SERVER_CKPT_INCALL": "1",
    "LLAMA_MOE_PROMPT_LEND": "1",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "4096",
    "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "320",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
}
REPAIRED = "LLAMA_MOE_PROMPT_CHAIN_MOVED"


def _inkling_groups(
    tmp_path,
    args = (),
    *,
    reads = (ONE_PASS, REPAIRED),
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {"arch": "inkling2", "gpu_free_mib": (15754,), "link_gbps": 15.752, "cuda_sm": 120, **kw}
    mine = {"LLAMA_KV_LEND": "20480", **kw.pop("env", {})}
    binary = _build(at, {"libllama.so.1.1.1": reads})
    env = _run(binary, [*INKLING_16_GB, *args], env = dict(mine), **kw)[1]
    return {k: v for k, v in env.items() if k in INKLING_GROUPS and k not in mine}


def test_inkling2_reads_long_prompts_in_groups_on_a_16_gb_rtx_50(tmp_path, linux):
    assert _inkling_groups(tmp_path) == INKLING_GROUPS


@pytest.mark.parametrize(
    "case",
    [
        {"reads": (ONE_PASS,)},
        {"reads": (REPAIRED,)},
        {"env": {"LLAMA_KV_LEND": "0"}},
        {"env": {"LLAMA_MOE_PROMPT_LEND": "0"}},
        {"env": {"LLAMA_ARG_BATCH": "4096"}},
        {"env": {ONE_PASS: "0"}},
        {"args": ["-m", "Inkling-2-Mini-UD-IQ3_XXS.gguf"]},
        {"args": ["--parallel", "1"]},
        {"args": ["--parallel", "4"]},
        {"args": DSPARK},
        {"args": ["--batch-size", "4096"]},
        {"args": ["--ubatch-size", "1024"]},
        {"args": ["--moe-cache-mib", "4096"]},
        {"args": ["--cache-type-k", "f16"]},
        {"args": ["--load-mode", "mmap"]},
        {"gpu_free_mib": (15360,)},
        {"gpu_free_mib": (17409,)},
        {"gpu_free_mib": (15754, 15754), "n_gpus": 2},
        {"cuda_sm": 89},
        {"link_gbps": 7.88},
        {"link_gbps": 31.5},
        {"backend": "rocm"},
        {"arch": "gemma4"},
    ],
)
def test_inkling2_prompt_groups_stay_off_where_untimed(tmp_path, linux, case):
    assert _inkling_groups(tmp_path, **case) == {}


WRITE_SHARE = "LLAMA_SERVER_WRITE_SHARE"


def _write_share(
    tmp_path,
    *,
    server = (WRITE_SHARE,),
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    kw = {"arch": "inkling2", "gpu_free_mib": (15754,), "link_gbps": 15.752, "cuda_sm": 120, **kw}
    env = {"LLAMA_KV_LEND": "20480", **kw.pop("env", {})}
    libs = {"libllama.so.1.1.1": (ONE_PASS, REPAIRED), "libllama-server-impl.so": server}
    args = [*INKLING_16_GB, *kw.pop("args", ())]
    return _run(_build(at, libs), args, env = env, **kw)[1].get(WRITE_SHARE)


def test_a_chat_keeps_writing_beside_inkling2_prompt_groups(tmp_path, linux, monkeypatch):
    assert _write_share(tmp_path) == "5"
    assert _write_share(tmp_path, env = {WRITE_SHARE: "0"}) == "0"
    for case in (
        {"server": ()},
        {"args": ["--parallel", "1"]},
        {"args": ["-m", "Inkling-2-Mini-UD-IQ3_XXS.gguf"]},
        {"env": {"LLAMA_MOE_LAYER_MAJOR_LOOP": "0"}},
        {"cuda_sm": 89},
        {"link_gbps": 7.88},
        {"gpu_free_mib": (15360,)},
        {"arch": "qwen4exp"},
        {"backend": "rocm"},
    ):
        assert _write_share(tmp_path, **case) is None, case
    for name in ("UNSLOTH_SERVER_WRITE_SHARE", "UNSLOTH_MOE_GROUPS"):
        with monkeypatch.context() as m:
            m.setenv(name, "off")
            assert _write_share(tmp_path) is None, name
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_ONE_PASS", "on")
    assert _write_share(tmp_path) == "5"
    for link in (7.88, 31.5, None):
        assert _write_share(tmp_path, link_gbps = link) is None, link


@pytest.mark.parametrize(
    "arch, model, other",
    [
        ("gemma4", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf"),
        (
            "qwen4exp",
            "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        ),
    ],
)
def test_a_chat_keeps_writing_beside_long_prompts(tmp_path, linux, monkeypatch, arch, model, other):
    binary = _build(tmp_path, {"libllama-server-impl.so": (WRITE_SHARE,)})
    args = ["-m", model, "--parallel", "2", "--fit", "on", *MTP, *CACHE]
    card = {"arch": arch, "gpu_free_mib": (15849,), "link_gbps": 15.752, "cuda_sm": 120}

    def share(extra = (), **kw):
        return _run(binary, [*args, *extra], **{**card, **kw})[1].get(WRITE_SHARE)

    assert share() == "5"
    assert share(env = {WRITE_SHARE: "0"}) == "0"
    for extra in (
        ["--parallel", "1"],
        ["--parallel", "4"],
        ["-m", other],
        ["--moe-cache-mib", "0"],
        ["--spec-type", "none"],
        ["--spec-draft-n-max", "3"],
    ):
        assert share(extra) is None, extra
    for case in (
        {"arch": "qwen35moe"},
        {"backend": "rocm"},
        {"cuda_sm": 89},
        {"cuda_sm": None},
        {"gpu_free_mib": (11900,)},
    ):
        assert share(**case) is None, case
    # However the launch got its prompt groups: only the switch of the share itself lifts the link limits.
    for switch in ("UNSLOTH_MOE_PROMPT_ONE_PASS", "UNSLOTH_MOE_GROUPS", None):
        with monkeypatch.context() as m:
            if switch:
                m.setenv(switch, "on")
            for link in (7.88, 31.5, None):
                assert share(link_gbps = link) is None, (switch, link)
    monkeypatch.setenv("UNSLOTH_SERVER_WRITE_SHARE", "off")
    assert share() is None


@pytest.mark.parametrize(
    "arch, model, other, ram_gb",
    [
        ("gemma4", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf", 32),
        (
            "qwen4exp",
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            48,
        ),
    ],
)
def test_a_chat_keeps_writing_beside_long_prompts_on_a_t4(
    tmp_path, linux, monkeypatch, arch, model, other, ram_gb
):
    binary = _build(tmp_path, {"libllama-server-impl.so": (WRITE_SHARE,)})
    args = ["-m", model, "--parallel", "2", "--fit", "on", *MTP, *CACHE]
    card = {"arch": arch, "gpu_free_mib": (14913,), "link_gbps": 15.754, "cuda_sm": 75}
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: ram[0])
    )
    ram = [52214]

    def share(extra = (), **kw):
        return _run(binary, [*args, *extra], **{**card, **kw})[1].get(WRITE_SHARE)

    assert share() == "5"
    assert share(env = {WRITE_SHARE: "0"}) == "0"
    for extra in (
        ["--parallel", "1"],
        ["--parallel", "4"],
        ["-m", other],
        ["--moe-cache-mib", "0"],
        ["--spec-type", "none"],
    ):
        assert share(extra) is None, extra
    for case in (
        {"backend": "rocm"},
        {"cuda_sm": 86},
        {"cuda_sm": None},
        {"gpu_free_mib": (14000,)},
        {"gpu_free_mib": (15900,)},
        {"link_gbps": 7.88},
        {"link_gbps": 31.5},
        {"link_gbps": None},
    ):
        assert share(**case) is None, case
    for ram[0] in ((ram_gb - 16) * 1024, None):
        assert share() is None, ram
    ram[0] = ram_gb * 1024 - 700
    assert share() == "5"
    with monkeypatch.context() as m:
        m.setattr(lc, "_is_wsl", lambda: True)
        assert share() is None
    monkeypatch.setenv("UNSLOTH_SERVER_WRITE_SHARE", "off")
    assert share() is None


def test_inkling2_prompt_groups_have_a_switch(tmp_path, linux, monkeypatch):
    for name in ("UNSLOTH_MOE_PROMPT_ONE_PASS", "UNSLOTH_MOE_GROUPS"):
        with monkeypatch.context() as m:
            m.setenv(name, "off")
            assert _inkling_groups(tmp_path) == {}, name
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MOE_PROMPT_ONE_PASS", "on")
        assert _inkling_groups(tmp_path, link_gbps = 31.5) == INKLING_GROUPS
    with monkeypatch.context() as m:
        m.setattr(lc, "_is_wsl", lambda: True)
        assert _inkling_groups(tmp_path) == {}
    monkeypatch.setattr(sys, "platform", "win32")
    assert _inkling_groups(tmp_path) == {}


MISS, PROMOTE = "LLAMA_MOE_CPU_MISS", "LLAMA_MOE_CPU_POOL_PROMOTE"


def _cpu_misses(
    tmp_path,
    monkeypatch,
    args = None,
    *,
    cores = 8,
    logical = 16,
    allowed = None,
    libs = None,
    **kw,
):
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    binary = _build(at, libs or {"libllama.so.1.1.1": (MISS,)})
    monkeypatch.setattr(lc, "_moe_cpu_miss_physical_cores", lambda: cores)
    monkeypatch.setattr(lc.os, "cpu_count", lambda: logical)
    # Windows has no sched_getaffinity.
    monkeypatch.setattr(lc.os, "sched_getaffinity", lambda pid: range(logical), raising = False)
    monkeypatch.setattr(lc, "_restricted_cpu_count", lambda mask, n: allowed)
    args = [*_from_ram("1024"), *MTP] if args is None else args
    kw = {
        "arch": "qwen4exp",
        "gpu_free_mib": (15750,),
        "link_gbps": PCIE_3_X8,
        "cuda_sm": 120,
        **kw,
    }
    done, env = _run(binary, args, **kw)
    if MISS not in done:
        return None
    return env[MISS], env[PROMOTE]


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"cuda_sm": 89},
        {"cores": 16, "logical": 32},
        {"link_gbps": PCIE_4_X4},
        {"cuda_sm": 89, "link_gbps": PCIE_3_X16, "cores": 14, "logical": 28},
    ],
)
def test_the_cpu_computes_missing_experts_behind_a_slow_link(tmp_path, linux, monkeypatch, case):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    assert _cpu_misses(tmp_path, monkeypatch, **case) == ("1", "4")


@pytest.mark.parametrize(
    "case",
    [
        {"link_gbps": PCIE_3_X16},
        {"cuda_sm": 89, "link_gbps": PCIE_3_X16, "cores": 12, "logical": 24},
        {"cuda_sm": 89, "link_gbps": 31.5, "cores": 16, "logical": 32},
        {"link_gbps": None},
        {"cores": 4, "logical": 8},
        {"cores": 6, "logical": 12},
        {"cores": None},
        {"cores": 8, "logical": 8},
        {"allowed": 7},
        {"gpu_free_mib": (12000,)},
        {"gpu_free_mib": (24100,)},
        {"cuda_sm": 86},
        {"n_gpus": 2},
        {"backend": "rocm"},
        {"args": [*_from_ram("1024", IQ3_GGUF), *MTP]},
        {"args": [*_from_ram("1024"), *DFLASH]},
        {"args": [*_from_ram("1024"), *MTP, "--threads", "12"]},
        {"args": [*_from_ram("1024"), *MTP, "--moe-cache-cpu-share", "0.5"]},
        {"args": [*_from_ram("1024"), *MTP, "--moe-cache-cpu-share", "0"]},
        {"env": {"LLAMA_ARG_MOE_CACHE_CPU_SHARE": "0.5"}},
        {"env": {MISS: "0"}},
        {"env": {PROMOTE: "2"}},
    ],
)
def test_no_cpu_misses_elsewhere(tmp_path, linux, monkeypatch, case):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    assert _cpu_misses(tmp_path, monkeypatch, **case) is None


def test_cpu_misses_switch(tmp_path, linux, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setenv("UNSLOTH_MOE_CPU_MISS", "off")
    assert _cpu_misses(tmp_path, monkeypatch) is None
    monkeypatch.delenv("UNSLOTH_MOE_CPU_MISS")
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_CPU_SHARE", "off")
    assert _cpu_misses(tmp_path, monkeypatch) is None
    monkeypatch.delenv("UNSLOTH_MOE_CACHE_CPU_SHARE")
    monkeypatch.setenv("UNSLOTH_MOE_CPU_MISS", "on")
    assert _cpu_misses(tmp_path, monkeypatch, backend = "rocm") is None


MISS_POOL, MISS_WORKERS = "LLAMA_MOE_CPU_POOL", "LLAMA_MOE_CPU_POOL_THREADS"


def _miss_workers(
    tmp_path,
    monkeypatch,
    *,
    cores = 16,
    fast = None,
    allowed = None,
    lends = True,
    args = (),
    **kw,
):
    monkeypatch.setattr(lc, "_halved_p_cores", lambda: fast)
    monkeypatch.setattr(lc, "_qwen4_16gb_lends", lambda cmd, env: lends)
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    binary = _build(at, kw.pop("libs", {"libllama.so.1.1.1": (MISS, MISS_POOL, MISS_WORKERS)}))
    monkeypatch.setattr(lc, "_moe_cpu_miss_physical_cores", lambda: cores)
    monkeypatch.setattr(lc.os, "cpu_count", lambda: 2 * cores)
    monkeypatch.setattr(lc.os, "sched_getaffinity", lambda pid: range(2 * cores), raising = False)
    monkeypatch.setattr(lc, "_restricted_cpu_count", lambda mask, n: allowed)
    kw = {
        "arch": "qwen4exp",
        "gpu_free_mib": (15750,),
        "link_gbps": PCIE_3_X8,
        "cuda_sm": 120,
        **kw,
    }
    kw["env"] = {MISS: "1", **kw.get("env", {})}  # set by another row or by hand
    _, env = _run(binary, [*_from_ram("1024"), *MTP, *args], **kw)
    return env.get(MISS), env.get(MISS_POOL), env.get(MISS_WORKERS)


@pytest.mark.parametrize("cores", [12, 16, 64])
def test_cpu_misses_get_their_own_workers(tmp_path, linux, x86, monkeypatch, cores):
    assert _miss_workers(tmp_path, monkeypatch, cores = cores) == ("1", "1", "8")


@pytest.mark.parametrize(
    "case, kept",
    [
        ({"fast": 8}, None),  # fast and slow cores
        ({"lends": False}, None),
        ({"cuda_sm": 89}, None),
        ({"libs": {"libllama.so.1.1.1": (MISS, PROMOTE)}}, None),
        ({"libs": {"libllama.so.1.1.1": (MISS, MISS_POOL)}}, None),
        ({"env": {MISS_POOL: "0"}}, "0"),
        ({"env": {MISS_WORKERS: "4"}}, None),
        ({"env": {"LLAMA_ARG_THREADS": "16"}}, None),
        ({"args": ("--threads", "16")}, None),
        ({"allowed": 12}, None),
        ({"cores": 10}, None),
        ({"link_gbps": PCIE_3_X16}, None),
        ({"link_gbps": None}, None),
        ({"gpu_free_mib": (12000,)}, None),
        ({"gpu_free_mib": (24100,)}, None),
        ({"n_gpus": 2}, None),
    ],
)
def test_cpu_misses_keep_the_threads_of_the_chat_elsewhere(
    tmp_path, linux, x86, monkeypatch, case, kept
):
    miss, pool, _ = _miss_workers(tmp_path, monkeypatch, **case)
    assert (miss, pool) == ("1", kept)


def test_miss_workers_need_cpu_misses_and_have_a_switch(tmp_path, linux, x86, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(lc, "_is_wsl", lambda: True)
        assert _miss_workers(tmp_path, monkeypatch)[1:] == (None, None)
    assert _miss_workers(tmp_path, monkeypatch, env = {MISS: "0"})[1:] == (None, None)
    for value in ("off", "0"):
        monkeypatch.setenv("UNSLOTH_MOE_CPU_POOL", value)
        assert _miss_workers(tmp_path, monkeypatch) == ("1", None, None)


PCIE_4_X8, PCIE_5_X8 = 15.75, 31.5


def _cpu_misses_12_gb(
    tmp_path,
    monkeypatch,
    args = (*_from_ram("1536"), *MTP),
    **kw,
):
    kw = {"cores": 6, "logical": 12, "cuda_sm": 86, "gpu_free_mib": (11700,), **kw}
    kw = {"link_gbps": PCIE_3_X16, **kw, "env": {**LENDS, **kw.get("env", {})}}
    llama = (MISS, CHAIN, EXPERTS_AT, LAYER, *EXPERT_LIBS["libllama.so.1.1.1"])
    libs = {"libllama.so.1.1.1": llama, "libggml-cuda.so": EXPERT_LIBS["libggml-cuda.so"]}
    return _cpu_misses(tmp_path, monkeypatch, args, libs = libs, **kw)


def test_the_cpu_computes_missing_experts_of_a_12_gb_rtx_30(tmp_path, linux, x86, monkeypatch):
    for case in ({}, {"cores": 8, "logical": 16}, {"gpu_free_mib": (10600,)}):
        assert _cpu_misses_12_gb(tmp_path, monkeypatch, **case) == ("1", "4"), case


@pytest.mark.parametrize(
    "case",
    [
        {"link_gbps": PCIE_3_X8},
        {"link_gbps": 31.5},
        {"link_gbps": None},
        {"cores": 4, "logical": 8},
        {"cores": 6, "logical": 6},
        {"allowed": 5},
        {"cuda_sm": 89},
        {"cuda_sm": 120},
        {"gpu_free_mib": (10240,)},
        {"gpu_free_mib": (13313,)},
        {"env": {LAYER: "0"}},
        {"env": {"GGML_CUDA_HC_STEP_FUSE": "0"}},
        {"env": {MISS: "0"}},
        {"env": {PROMOTE: "2"}},
        {"env": {"LLAMA_ARG_THREADS": "4"}},
        {"args": [*_from_ram("1536"), *MTP, "--threads", "4"]},
    ],
)
def test_no_cpu_misses_on_other_12_gb_launches(tmp_path, linux, x86, monkeypatch, case):
    assert _cpu_misses_12_gb(tmp_path, monkeypatch, **case) is None


def test_cpu_misses_of_a_12_gb_rtx_30_have_a_switch(tmp_path, linux, x86, monkeypatch):
    for name in ("UNSLOTH_MOE_CPU_MISS", "UNSLOTH_MOE_CACHE_CPU_SHARE", "UNSLOTH_MOE_PROMPT_CHAIN"):
        with monkeypatch.context() as m:
            m.setenv(name, "off")
            assert _cpu_misses_12_gb(tmp_path, m) is None, name


def test_experts_of_a_mapped_file_are_uploaded_not_computed(tmp_path, linux, x86, monkeypatch):
    """A 32 GB PC: with the CPU switch llama.cpp leaves these experts unpinned."""
    lends = {"LLAMA_KV_LEND": "8192", "LLAMA_KV_LEND_KEEP": "2"}
    libs = {"libllama.so.1.1.1": (MISS, *MAPPED_SETS, *EXPERT_LIBS["libllama.so.1.1.1"])}
    libs["libggml-cuda.so"] = EXPERT_LIBS["libggml-cuda.so"]
    card = {"cuda_sm": 86, "gpu_free_mib": (11700,), "link_gbps": PCIE_3_X16}

    def computed(
        cores,
        vnni,
        mode = (),
    ):
        monkeypatch.setattr(lc, "_cpu_free_for_moe_misses", lambda least: least <= cores)
        monkeypatch.setattr(lc, "_cpu_has_avx512_vnni", lambda: vnni)
        (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
        args, env = [*SMALL_RAM_CHAT, *mode], {**LENDS, **lends}
        _run(_build(at, libs), args, env, arch = "qwen4exp", **card)
        assert env.get(LAYER) == env.get("GGML_CUDA_CACHE_ASSIGN_QUICK") == "1", mode
        assert (MISS in env) == (PROMOTE in env)
        return MISS in env

    for mode in ((), ("--load-mode", "mmap")):
        assert not computed(6, False, mode), mode
    assert not computed(12, False)
    assert not computed(8, True)
    # Writing on a fast processor is quicker with it.
    assert computed(12, True) and computed(16, True, ("--load-mode", "mmap"))


LEND_16 = [
    *MTP,
    "-c",
    "65536",
    "--fit",
    "on",
    "--fit-target",
    "608",
    "--parallel",
    "2",
    "--kv-unified",
]
LEND_16_ENV = {
    "LLAMA_KV_LEND": "8192",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    MISS: "1",
    PROMOTE: "4",
    "LLAMA_MOE_CPU_LIMIT": "0",
}
LEND_16_PROMPTS = {"LLAMA_MOE_PROMPT_CHAIN": "1", "LLAMA_MOE_EXPERTS_AT": "1"}
DRAFTER_ON_GPU = [
    "-ot",
    r"blk\.40\.ffn_(up|down|gate_up|gate)_(ch|)exps=CUDA0",
    "--cpu-moe",
]


def _lend_16(
    tmp_path,
    monkeypatch,
    args = None,
    *,
    cores = 6,
    logical = 12,
    allowed = None,
    marks = (),
    **kw,
):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_moe_cpu_miss_physical_cores", lambda: cores)
    monkeypatch.setattr(lc.os, "cpu_count", lambda: logical)
    monkeypatch.setattr(lc.os, "sched_getaffinity", lambda pid: range(logical), raising = False)
    monkeypatch.setattr(lc, "_restricted_cpu_count", lambda mask, n: allowed)
    names = {
        *LEND_16_ENV,
        *LEND_16_PROMPTS,
        lc._KV_LEND_FREE_KEEP_MARKER.decode(),
        lc._KV_LEND_KEEP_MARKER.decode(),
        lc._MOE_CACHE_PLACED_MARKER.decode(),
    } - set(marks)
    (at := tmp_path / str(len([*tmp_path.iterdir()]))).mkdir()
    binary = _build(at, {"libllama.so.1.1.1": tuple(sorted(names))})
    kw = {
        "arch": "qwen4exp",
        "gpu_free_mib": (15750,),
        "link_gbps": PCIE_4_X8,
        "cuda_sm": 120,
        "env": dict(ROOM_16),
        **kw,
    }
    given = dict(kw["env"])
    args = [*_from_ram("1024"), *LEND_16] if args is None else args
    _, env = _run(binary, args, **kw)
    cmd = [binary, "-m", "m.gguf", *args]
    argv = lc._qwen4_16gb_lend_argv(cmd, env, kw["arch"])
    return {k: v for k, v in env.items() if k not in given}, argv and argv[3:]


def test_a_16gb_rtx50_lends_its_chat_memory(tmp_path, linux, monkeypatch):
    env, argv = _lend_16(tmp_path, monkeypatch)
    assert env == {**LEND_16_ENV, **LEND_16_PROMPTS}
    want = [*_from_ram("1024"), *LEND_16, *DRAFTER_ON_GPU]
    want[want.index("auto")] = "16384"
    want[want.index("608")] = "736"
    assert argv == want


LEND_16_FAST_ENV = {
    k: v for k, v in LEND_16_ENV.items() if k not in (MISS, PROMOTE, "LLAMA_MOE_CPU_LIMIT")
}


@pytest.mark.parametrize(
    "case",
    [
        {"link_gbps": 63.0},
        {"link_gbps": PCIE_5_X8},
        {"gpu_free_mib": (14500,)},
        {"cores": 4, "logical": 8},
        {"allowed": 5},
        {"marks": [MISS, "LLAMA_MOE_CPU_LIMIT"]},
        {"args": [*_from_ram("1024"), *LEND_16, *Q8]},
    ],
)
def test_behind_a_fast_link_the_card_keeps_all_experts(tmp_path, linux, monkeypatch, case):
    env, argv = _lend_16(tmp_path, monkeypatch, **{"link_gbps": 63.0, **case})
    assert env == {**LEND_16_FAST_ENV, **LEND_16_PROMPTS}
    want = [*case.get("args", (*_from_ram("1024"), *LEND_16)), *DRAFTER_ON_GPU]
    want[want.index("auto")] = "16384"
    want[want.index("608")] = "736"
    assert argv == want


@pytest.mark.parametrize(
    "case",
    [
        {"cuda_sm": 89},
        {"gpu_free_mib": (14300,)},
        {"gpu_free_mib": (14500,), "args": [*_from_ram("1024"), *LEND_16, *Q8]},
        {"n_gpus": 2},
        {"env": {**ROOM_16, "LLAMA_KV_LEND": "0"}},
        {"env": {**ROOM_16, MISS: "0"}},
        {"env": {**ROOM_16, POOL: "192"}},
        {"env": {**ROOM_16, GRAPHS: "0"}},
        {"env": {**ROOM_16, "LLAMA_MOE_PROMPT_CHAIN": "0"}},
        {"args": [*_from_ram("1024"), *LEND_16, "--parallel", "3"]},
        {"marks": ["LLAMA_KV_LEND_REPLY_ROOM"]},
        {"marks": [lc._MOE_CACHE_PLACED_MARKER.decode()]},
        {"args": [*_from_ram("1024", IQ3_GGUF), *LEND_16]},
        {"args": [*_from_ram("2048"), *LEND_16]},
        {"args": [*_from_ram("1024"), *LEND_16, "--moe-cache-mib", "9000"]},
    ],
)
def test_other_launches_behind_a_fast_link_stay(tmp_path, linux, monkeypatch, case):
    env, argv = _lend_16(tmp_path, monkeypatch, **{"link_gbps": 63.0, **case})
    assert "LLAMA_KV_LEND_KEEP" not in env and argv is None


@pytest.mark.parametrize(
    "kv,more,grows",
    [
        ((), {}, True),
        (Q8, {"parked": 2100}, True),
        ((), {"parked": 3700}, False),
        (Q8, {"parked": 2000}, False),
        ((), {"parked": 0, "chats": "1"}, True),
        ((), {"ram": 56000}, False),
        ((), {"free": 15300}, False),
        ((), {"link": PCIE_4_X8}, False),
        ([x.replace("q8_0", "q5_1") for x in Q8], {}, False),
    ],
)
def test_the_longer_context_needs_ram_for_a_waiting_chat(
    tmp_path, linux, monkeypatch, kv, more, grows
):
    now = {"parked": 5584, "chats": "2", "ram": 56400, "free": 15850, "link": 63.0, **more}
    args = [*_from_ram("1024"), *LEND_16, *kv]
    env, _ = _lend_16(tmp_path, monkeypatch, args, link_gbps = now["link"])
    chats = ["--parallel", now["chats"], "--preempt-ram", str(now["parked"])]
    cmd, env = ["llama-server", "-m", "m.gguf", *args, *chats], {**ROOM_16, **env}
    fits = functools.partial(
        lc._qwen4_16gb_may_grow, free_mib = (now["free"],), available_mib = now["ram"]
    )
    assert fits(cmd, env) is grows
    assert not fits([*cmd, "-c", "131072"], env) and not fits(cmd, ROOM_16)
    monkeypatch.setenv("UNSLOTH_QWEN4_LONG_CONTEXT", "0")
    assert not fits(cmd, env)


@pytest.mark.parametrize(
    "switch",
    [
        "UNSLOTH_QWEN4_16GB_LEND",
        "UNSLOTH_KV_LEND",
        "UNSLOTH_MOE_PROMPT_CHAIN",
        "UNSLOTH_MOE_EXPERTS_AT",
    ],
)
def test_the_fast_link_lending_can_be_turned_off(tmp_path, linux, monkeypatch, switch):
    monkeypatch.setenv(switch, "off")
    assert _lend_16(tmp_path, monkeypatch, link_gbps = 63.0) == ({}, None)


@pytest.mark.parametrize(
    "case",
    [
        {"link_gbps": PCIE_3_X8},
        {"link_gbps": None},
        {"cores": 4, "logical": 8},
        {"cores": 6, "logical": 6},
        {"cores": None},
        {"allowed": 5},
        {"gpu_free_mib": (14336,)},
        {"gpu_free_mib": (24100,)},
        {"cuda_sm": 89},
        {"n_gpus": 2},
        {"backend": "rocm"},
        {"env": {**ROOM_16, "LLAMA_KV_LEND": "0"}},
        {"env": {**ROOM_16, PROMOTE: "2"}},
        {"env": {**ROOM_16, "LLAMA_KV_LEND_STEP": "4096"}},
        {"env": {**ROOM_16, "LLAMA_MOE_CPU_LIMIT": "8"}},
        {"args": [*_from_ram("1024"), *(a for a in LEND_16 if a not in ("--fit-target", "608"))]},
        {"args": [*_from_ram("1024", IQ3_GGUF), *LEND_16]},
        {"args": [*_from_ram("2048"), *LEND_16]},
        {"args": [*_from_ram("1024"), *LEND_16, "-c", "98304"]},
        {"args": [*_from_ram("1024"), *LEND_16, "--cache-type-k", "q8_0"]},
        {"args": [*_from_ram("1024"), *LEND_16, "--threads", "4"]},
        {"args": [*_from_ram("1024"), *LEND_16, "--n-cpu-moe", "4"]},
        {"args": [*_from_ram("1024"), *LEND_16, "--moe-cache-mib", "9000"]},
        {"args": [*_from_ram("1024"), *(a for a in LEND_16 if a != "--kv-unified")]},
        {"marks": ["LLAMA_KV_LEND_REPLY_ROOM"]},
        {"marks": [MISS]},
    ],
)
def test_other_launches_do_not_lend_like_a_16gb_rtx50(tmp_path, linux, monkeypatch, case):
    env, argv = _lend_16(tmp_path, monkeypatch, **case)
    assert MISS not in env and argv is None


def _room_16(
    tmp_path,
    monkeypatch,
    *kv,
    link = PCIE_4_X8,
    sm = 120,
):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    (at := tmp_path / f"room{len([*tmp_path.iterdir()])}").mkdir()
    binary, args, free = _build(at, GRAPH_LIBS), [*_qwen4(*Q4_16), *kv], (Q4_16[1],)
    card = {"arch": "qwen4exp", "gpu_free_mib": free, "link_gbps": link, "cuda_sm": sm}
    env = _run(binary, args, env = dict(PARTIAL), **card)[1]
    out = lc._prompt_free_floor_argv([binary, *args], env, "qwen4exp", free) or args
    return env.get(POOL), env.get(GRAPHS), out[out.index("--fit-target") + 1]


FLASHNEXT = "/m/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf"
FLASHNEXT_LIBS = {
    **GRAPH_LIBS,
    "libllama.so.1.1.1": (POOL, "LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT"),
}
RTX5090 = {"sm": 120, "free": 32110, "ctx": "204800", "target": "978"}
RTX5080 = {
    "sm": 120,
    "free": 15841,
    "ctx": "177920",
    "target": "512",
    "more": (*Q8, *LOCKED, "--kv-unified"),
}
FLASHNEXT_24 = {
    POOL: "288",
    GRAPHS: "224",
    "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "304",
    "LLAMA_MOE_LAYER_MAJOR_LEND_RETRY": "1",
    "LLAMA_MOE_PROMPT_CHAIN": "1",
    "LLAMA_MOE_EXPERTS_AT": "1",
}

FLASHNEXT_3090 = {**FLASHNEXT_24, "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "336"}
FLASHNEXT_24_LENDS = {
    "LLAMA_KV_LEND": "20480",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
}
FLASHNEXT_24_ONE_PASS = {
    "LLAMA_PROMPT_ONE_PASS_MIN": "6144",
    "LLAMA_SERVER_CKPT_INCALL": "1",
    "LLAMA_MOE_PROMPT_LEND": "1",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "16384",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
    "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "576",
    "LLAMA_MTP_HROWS_LEND": "1",
}
SHARED_GROUP = "LLAMA_SERVER_PROMPT_GROUP_SHARED"
FLASHNEXT_SHARED_ONE_PASS = {
    **FLASHNEXT_24_ONE_PASS,
    "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "704",
    SHARED_GROUP: "4096",
}
FLASHNEXT_LEND_LIBS = {
    **GRAPH_LIBS,
    "libllama.so.1.1.1": (
        *FLASHNEXT_LIBS["libllama.so.1.1.1"],
        "LLAMA_KV_LEND",
        "LLAMA_KV_LEND_REPLY_ROOM",
        "LLAMA_PROMPT_ONE_PASS_MIN",
        "LLAMA_MTP_HROWS_LEND",
        SHARED_GROUP,
        lc._KV_LEND_FREE_KEEP_MARKER.decode(),
        lc._KV_LEND_KEEP_MARKER.decode(),
        lc._PROMPT_LEND_REPAIRED_MARKER.decode(),
    ),
}


def _flashnext_24(
    tmp_path,
    monkeypatch,
    free = 24131,
    ctx = "152832",
    target = "736",
    more = (*Q8, *MTP, *LOCKED),
    model = FLASHNEXT,
    sm = 89,
    env = None,
    libs = FLASHNEXT_LIBS,
    link = 31.5,
):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    binary = _build(tmp_path, libs)
    launch = ["-c", ctx, "--ubatch-size", "2048", "--fit", "on", "--fit-target", target]
    args = ["-m", model, *launch, *CACHE, *more]
    card = {"arch": "qwen4exp", "gpu_free_mib": (free,), "cuda_sm": sm, "link_gbps": link}
    env = _run(binary, args, env = dict(env or {}), **card)[1]
    cmd = [binary, *args]
    out = lc._prompt_free_floor_argv(cmd, env, "qwen4exp", (free,), sm = lambda: sm) or args
    return env, out[out.index("--fit-target") + 1]


@pytest.mark.parametrize("sm,want", [(89, (FLASHNEXT_24, "864")), (86, (FLASHNEXT_3090, "928"))])
@pytest.mark.parametrize(
    "case",
    [
        {},
        {"target": "737"},
        {"free": 23736, "ctx": "128512", "more": (*MTP, *LOCKED)},
        {"free": 22000, "ctx": "108544", "more": (*MTP, *LOCKED)},
    ],
)
def test_flashnext_keeps_room_for_long_prompts_on_24_gb(
    tmp_path, linux, monkeypatch, case, sm, want
):
    assert _flashnext_24(tmp_path, monkeypatch, sm = sm, **case) == want


@pytest.mark.parametrize(
    "case",
    [
        {"sm": 75},
        {"sm": 120},
        {"free": 21500},
        {"sm": 86, "free": 21500},
        {"free": 32000},
        {"target": "1024"},
        {"ctx": "32768"},
        {"more": (*Q8, *LOCKED)},
        {"more": (*Q8, *MTP)},
        {"model": FLASHNEXT.replace("IQ1_S", "Q4_K_XL")},
        {"env": {"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "128"}},
        {"env": {"LLAMA_MOE_PROMPT_CHAIN": "0"}},
        {**RTX5090, "sm": 89},
        {**RTX5090, "free": 29000},
        {**RTX5090, "ctx": "262144"},
        {**RTX5090, "target": "2048"},
        {**RTX5090, "more": (*MTP, *LOCKED)},
    ],
)
def test_other_flashnext_launches_stay(tmp_path, linux, monkeypatch, case):
    env, target = _flashnext_24(tmp_path, monkeypatch, **case)
    assert env == case.get("env", {}) and target == case.get("target", "736")


@pytest.mark.parametrize("card", [RTX5080, {**RTX5080, "sm": 89, "free": 15600, "ctx": "163840"}])
@pytest.mark.parametrize("old", [False, True])
def test_flashnext_lends_chat_memory_on_16_gb(tmp_path, linux, monkeypatch, card, old):
    want = {**FLASHNEXT_24, **FLASHNEXT_24_LENDS}
    if old:
        marks = [m for m in FLASHNEXT_LEND_LIBS["libllama.so.1.1.1"] if m != SHARED_GROUP]
        monkeypatch.setitem(FLASHNEXT_LEND_LIBS, "libllama.so.1.1.1", marks)
    else:
        want |= {**FLASHNEXT_24_ONE_PASS, SHARED_GROUP: "4096"}
    target = "672" if card["sm"] == 120 else "800"
    assert _flashnext_lends(tmp_path, monkeypatch, **card) == (want, target)


@pytest.mark.parametrize(
    "sm,want",
    [
        (89, ({**FLASHNEXT_24, **FLASHNEXT_24_LENDS, **FLASHNEXT_24_ONE_PASS}, "864")),
        (86, ({**FLASHNEXT_3090, **FLASHNEXT_24_LENDS}, "928")),
    ],
)
def test_flashnext_with_an_older_llama_cpp(tmp_path, linux, monkeypatch, sm, want):
    marks = [m for m in FLASHNEXT_LEND_LIBS["libllama.so.1.1.1"] if m != SHARED_GROUP]
    monkeypatch.setitem(FLASHNEXT_LEND_LIBS, "libllama.so.1.1.1", marks)
    assert _flashnext_lends(tmp_path, monkeypatch, sm = sm) == want


FLASHNEXT_ROOM = {*FLASHNEXT_24, *FLASHNEXT_24_LENDS, *FLASHNEXT_24_ONE_PASS} - {POOL, GRAPHS}


@pytest.mark.parametrize("card", [{"target": "736"}, RTX5090, RTX5080])
def test_a_pool_set_by_hand_keeps_the_flashnext_fit_target(tmp_path, linux, monkeypatch, card):
    monkeypatch.setenv(POOL, "288")
    env = {POOL: "288"}
    assert _flashnext_lends(tmp_path, monkeypatch, env = env, **card) == (env, card["target"])


@pytest.mark.parametrize("sm, target", [(75, "864"), (86, "928"), (89, "864")])
def test_the_flashnext_room_turned_on_by_hand_reaches_every_24_gb_card(
    tmp_path, linux, monkeypatch, sm, target
):
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_FREE_FLOOR", "on")
    env, got = _flashnext_lends(tmp_path, monkeypatch, sm = sm)
    assert (env[POOL], got) == ("288", target)


@pytest.mark.parametrize("name", [*FLASHNEXT_24, *FLASHNEXT_24_LENDS, *FLASHNEXT_SHARED_ONE_PASS])
@pytest.mark.parametrize("value", ["same", "0"])
@pytest.mark.parametrize("card", [{"sm": 86}, {**RTX5080, "sm": 89}])
def test_a_flashnext_value_set_by_hand_keeps_the_launch(
    tmp_path, linux, monkeypatch, name, value, card
):
    auto = {**FLASHNEXT_3090, **FLASHNEXT_24_LENDS, **FLASHNEXT_SHARED_ONE_PASS}
    typed = {name: auto[name] if value == "same" else value}
    monkeypatch.setenv(name, typed[name])
    env, target = _flashnext_lends(tmp_path, monkeypatch, env = typed, **card)
    assert env[name] == typed[name] and target == card.get("target", "736")
    # LLAMA_MOE_PROMPT_CHAIN brings LLAMA_MOE_EXPERTS_AT with it on every card.
    assert not (FLASHNEXT_ROOM - {"LLAMA_MOE_EXPERTS_AT", name}) & set(env)


@pytest.mark.parametrize(
    "case",
    [
        {"sm": 86},
        {"free": 17500},
        {"ctx": "131072"},
        {"target": "1024"},
        {"more": LOCKED},
        {"more": (*Q8, *MTP, *LOCKED)},
    ],
)
def test_other_flashnext_launches_on_16_gb_stay(tmp_path, linux, monkeypatch, case):
    env, target = _flashnext_lends(tmp_path, monkeypatch, **{**RTX5080, **case})
    assert not FLASHNEXT_ROOM & set(env) and target == case.get("target", "512")


@pytest.mark.parametrize("card", [{"target": "736"}, RTX5090, RTX5080])
def test_flashnext_stays_under_wsl(tmp_path, linux, monkeypatch, card):
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    env, target = _flashnext_lends(tmp_path, monkeypatch, **card)
    assert target == card["target"]
    assert not FLASHNEXT_ROOM & set(env)


@pytest.mark.parametrize(
    "switch",
    ["UNSLOTH_MOE_PROMPT_FREE_FLOOR", "UNSLOTH_MOE_PROMPT_CHAIN", "UNSLOTH_MOE_EXPERTS_AT"],
)
def test_the_room_of_flashnext_on_24_gb_can_be_turned_off(tmp_path, linux, monkeypatch, switch):
    monkeypatch.setenv(switch, "off")
    assert _flashnext_24(tmp_path, monkeypatch) == ({}, "736")


def _flashnext_lends(
    tmp_path,
    monkeypatch,
    more = (*Q8, *MTP, *LOCKED, "--kv-unified"),
    **kw,
):
    return _flashnext_24(tmp_path, monkeypatch, more = more, libs = FLASHNEXT_LEND_LIBS, **kw)


@pytest.mark.parametrize(
    "card,room,one_pass,target",
    [
        ({"free": 24131}, FLASHNEXT_24, FLASHNEXT_SHARED_ONE_PASS, "864"),
        ({"free": 22000, "ctx": "108544"}, FLASHNEXT_24, FLASHNEXT_SHARED_ONE_PASS, "864"),
        ({"sm": 86}, FLASHNEXT_3090, FLASHNEXT_SHARED_ONE_PASS, "928"),
        (RTX5090, FLASHNEXT_24, FLASHNEXT_24_ONE_PASS, "1074"),
        (
            {**RTX5090, "free": 30200, "ctx": "192000"},
            FLASHNEXT_24,
            FLASHNEXT_24_ONE_PASS,
            "1074",
        ),
    ],
)
def test_flashnext_lends_chat_memory(tmp_path, linux, monkeypatch, card, room, one_pass, target):
    want = {**room, **FLASHNEXT_24_LENDS, **one_pass}
    assert _flashnext_lends(tmp_path, monkeypatch, **card) == (want, target)


@pytest.mark.parametrize(
    "case,lends",
    [
        ({"link": 12.0}, False),
        ({"link": None}, False),
        ({"more": (*Q8, *MTP, *LOCKED)}, False),
        ({"env": {"LLAMA_KV_LEND": "0"}}, False),
        ({"env": {"LLAMA_KV_LEND_KEEP": "1"}}, False),
        ({"more": (*Q8, *MTP, *LOCKED, "--kv-unified", "-b", "8192")}, True),
        ({"env": {"LLAMA_MOE_LAYER_MAJOR_BATCH": "8192"}}, True),
    ],
)
def test_other_flashnext_launches_keep_the_small_room(tmp_path, linux, monkeypatch, case, lends):
    env, target = _flashnext_lends(tmp_path, monkeypatch, **case)
    want = {**FLASHNEXT_24, **(FLASHNEXT_24_LENDS if lends else {}), **case.get("env", {})}
    assert (env, target) == (want, "864")


@pytest.mark.parametrize(
    "switch,left",
    [
        ("UNSLOTH_KV_LEND", FLASHNEXT_24),
        ("UNSLOTH_MOE_PROMPT_ONE_PASS", {**FLASHNEXT_24, **FLASHNEXT_24_LENDS}),
        ("UNSLOTH_MOE_PROMPT_FREE_FLOOR", {}),
    ],
)
def test_lending_of_flashnext_can_be_turned_off(tmp_path, linux, monkeypatch, switch, left):
    monkeypatch.setenv(switch, "off")
    assert _flashnext_lends(tmp_path, monkeypatch)[0] == left


Q5 = [x.replace("q8_0", "q5_1") for x in Q8]


@pytest.mark.parametrize("kv", [Q8, Q5])
def test_8_and_5_bit_kv_lend_like_auto(tmp_path, linux, monkeypatch, kv):
    env, argv = _lend_16(tmp_path, monkeypatch, [*_from_ram("1024"), *LEND_16, *kv])
    assert env == {**LEND_16_ENV, **LEND_16_PROMPTS} and argv[-3:] == DRAFTER_ON_GPU
    assert _room_16(tmp_path, monkeypatch, *kv) == ("288", "224", "608")
    assert _room_16(tmp_path, monkeypatch, *kv, link = PCIE_5_X8) == ("288", "224", "608")


def test_a_16_gb_rtx_40_gets_the_larger_room_with_8_bit_kv(tmp_path, linux, monkeypatch):
    assert _room_16(tmp_path, monkeypatch, *Q8, sm = 89) == ("288", "224", "608")


@pytest.mark.parametrize(
    "case",
    [
        {"sm": 86},
        {"sm": 89, "kv": ("q5_1", "q5_1")},
        {"kv": ("q8_0", "f16")},
        {"kv": ("q5_1", "q8_0")},
        {"kv": ("q4_0", "q4_0")},
        {"kv": ("bf16", "bf16")},
        {"off": True},
    ],
)
def test_other_kv_types_and_cards_keep_their_room(tmp_path, linux, monkeypatch, case):
    k, v = case.get("kv", ("q8_0", "q8_0"))
    card = {name: case[name] for name in ("sm",) if name in case}
    if "off" in case:
        monkeypatch.setenv("UNSLOTH_QWEN4_16GB_LEND", "off")
    typed = ["--cache-type-k", k, "--cache-type-v", v]
    assert _room_16(tmp_path, monkeypatch, *typed, **card) == ("192", None, "512")
    # With f16 every 16 GB card has the larger room.
    assert _room_16(tmp_path, monkeypatch, **card) == ("288", "224", "608")


@pytest.mark.parametrize(
    "switch", ["UNSLOTH_QWEN4_16GB_LEND", "UNSLOTH_KV_LEND", "UNSLOTH_MOE_CPU_MISS"]
)
def test_the_16gb_rtx50_lending_can_be_turned_off(tmp_path, linux, monkeypatch, switch):
    monkeypatch.setenv(switch, "off")
    assert _lend_16(tmp_path, monkeypatch) == ({}, None)


def test_a_user_who_turns_cpu_misses_off_in_the_env_keeps_the_old_launch(
    tmp_path, linux, monkeypatch
):
    assert _lend_16(tmp_path, monkeypatch, env = {**ROOM_16, MISS: "0"}) == ({}, None)


@pytest.mark.parametrize(
    "card",
    [
        {"backend": "rocm", "cuda_sm": None, "link_gbps": None},
        {"cuda_sm": 89},
        {"gpu_free_mib": (11500,)},
    ],
)
def test_lending_turned_on_by_hand_brings_cpu_misses_only_to_the_measured_card(
    tmp_path, linux, monkeypatch, card
):
    monkeypatch.setenv("UNSLOTH_KV_LEND", "on")
    env, argv = _lend_16(tmp_path, monkeypatch, **card)
    assert env["LLAMA_KV_LEND"] == "20480" and MISS not in env and argv is None
    env, argv = _lend_16(tmp_path, monkeypatch, link_gbps = 63.0)
    assert env == {**LEND_16_FAST_ENV, **LEND_16_PROMPTS} and argv[-3:] == DRAFTER_ON_GPU
    env, argv = _lend_16(tmp_path, monkeypatch)
    assert env == {**LEND_16_ENV, **LEND_16_PROMPTS} and argv[-3:] == DRAFTER_ON_GPU


@pytest.mark.parametrize("target", [None, "700"])
def test_the_16gb_rtx50_launch_is_rewritten_once(tmp_path, linux, monkeypatch, target):
    cls = lc.LlamaCppBackend
    monkeypatch.setattr(cls, "_mtp_draft_gpu_backend", lambda self, b: "cuda")
    backend = cls.__new__(cls)
    backend._architecture = "qwen4exp"
    backend._detected_gpu_free_mib, backend._detected_gpu_total_mib = (15750,), (16311,)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    cmd = ["llama-server", *_from_ram("1024"), *LEND_16]
    env = {**ROOM_16, **LEND_16_ENV}
    user = None if target is None else ["--fit-target", target]
    out = backend._cache_fit_target_spawn_argv(cmd, env, (0,), user)
    assert (out[-3:] == DRAFTER_ON_GPU) is (target is None)
    assert backend._cache_fit_target_spawn_argv(out, env, (0,), user) == out


IDLE_CHATS = ["--parallel", "4", "--kv-unified", "--cache-ram", "18333", "--no-cache-idle-slots"]


def test_inkling_on_a_32gb_rtx_50_in_windows_skips_the_cells_of_idle_chats(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr(lc.platform, "machine", lambda: "AMD64")
    (tmp_path / "llama.dll").write_bytes(b"x\0LLAMA_KV_RANGE\0")
    binary = _build(tmp_path, {})

    def run(
        args = IDLE_CHATS,
        arch = "inkling2_loop",
        sm = 120,
        free = 31000,
        **kw,
    ):
        done, env = _run(binary, args, arch = arch, cuda_sm = sm, gpu_free_mib = [free], **kw)
        return "LLAMA_KV_RANGE" in done, env.get("LLAMA_KV_RANGE")

    assert run() == (True, "1")
    assert run(["--parallel", "2", "--kv-unified", "--cache-ram", "0"]) == (True, "1")
    for args in (
        ["--parallel", "1", *IDLE_CHATS[2:]],
        [a for a in IDLE_CHATS if a != "--kv-unified"],
        IDLE_CHATS[:-1],
        [*IDLE_CHATS, *CACHE],
        [*IDLE_CHATS, "-ngl", "0"],
    ):
        assert run(args) == (False, None), args
    for arch in ("gemma4", "qwen4exp", "qwen35", "nemochonk"):
        assert run(arch = arch) == (False, None), arch
    for backend in ("rocm", "vulkan", "cpu"):
        assert run(backend = backend) == (False, None), backend
    for other in ({"sm": 89}, {"sm": None}, {"free": 22000}, {"free": 120000}, {"n_gpus": 2}):
        assert run(**other) == (False, None), other
    assert run(env = {"LLAMA_KV_RANGE": "0"}) == (False, "0")
    monkeypatch.setenv("UNSLOTH_INKLING_KV_RANGE", "off")
    assert run() == (False, None)
    monkeypatch.delenv("UNSLOTH_INKLING_KV_RANGE")
    monkeypatch.setattr(lc.platform, "machine", lambda: "ARM64")
    assert run() == (False, None)
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert run() == (False, None)


def test_attention_skips_idle_chats_on_an_rtx_5090_in_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr(lc.platform, "machine", lambda: "AMD64")
    skip, cells = "GGML_CUDA_SKIP_IDLE_CELLS", "LLAMA_KV_RANGE"
    launch = [*IDLE_CHATS, "--ubatch-size", "1024", "--spec-type", "draft-dspark"]

    def build(name, *cuda):
        path = tmp_path / name
        path.mkdir()
        (path / "llama.dll").write_bytes(b"x\0%s\0" % cells.encode())
        (path / "ggml-cuda.dll").write_bytes(b"x\0%s\0" % b"\0".join(n.encode() for n in cuda))
        return _build(path, {})

    binary = build("new", skip)

    def run(
        *more,
        lib = binary,
        **kw,
    ):
        card = {
            "arch": "inkling2_loop",
            "cuda_sm": 120,
            "cuda_name": "NVIDIA GeForce RTX 5090",
            "gpu_free_mib": [31692],
        }
        return _run(lib, [*launch, *more], **{**card, **kw})[1].get(skip)

    assert run() == run("--spec-draft-n-max", "2") == "1"
    for more in (
        ["--parallel", "1"],
        ["--ubatch-size", "512"],
        ["--spec-type", "ngram-mod"],
        ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        ["--cache-idle-slots"],
        ["-ngl", "0"],
        CACHE,
    ):
        assert run(*more) is None, more
    for other in (
        {"cuda_name": "NVIDIA GeForce RTX 5090 Laptop GPU"},
        {"cuda_name": "NVIDIA GeForce RTX 5080"},
        {"cuda_name": None},
        {"cuda_sm": 89},
        {"gpu_free_mib": [22600]},
        {"gpu_free_mib": None},
        {"n_gpus": 2},
        {"arch": "nemochonk"},
        {"backend": "unified"},
    ):
        assert run(**other) is None, other
    assert run(lib = build("old", "GGML_CUDA_SKIP_IDLE_CELLS_MAX")) is None
    assert run(env = {skip: "0"}) == "0"
    for switch in ("UNSLOTH_CUDA_SKIP_IDLE_CELLS", "UNSLOTH_INKLING_KV_RANGE"):
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            assert run() is None, switch
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert run() is None


def test_inkling_on_a_24gb_card_in_windows_skips_the_cells_of_idle_chats(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr(lc.platform, "machine", lambda: "AMD64")
    names = ("LLAMA_KV_RANGE", "LLAMA_INKLING_BANDED_CAUSAL_SEQS")
    (tmp_path / "llama.dll").write_bytes(b"".join(b"x\0%s\0" % n.encode() for n in names))
    binary = _build(tmp_path, {})

    def run(
        *more,
        sm = 120,
        free = 22621,
        **kw,
    ):
        _, env = _run(
            binary,
            [*IDLE_CHATS, *more],
            arch = "inkling2_loop",
            cuda_sm = sm,
            gpu_free_mib = [free],
            **kw,
        )
        assert names[1] not in env  # slower prompts at micro-batch 512
        return env.get(names[0])

    assert run() == run(sm = 86) == run(free = 22529) == run(free = 25600) == run(free = 25601) == "1"
    assert run(sm = 86, free = 25601) is None
    assert run(free = 22528) is run(sm = 89) is run(n_gpus = 2) is None
    for kv in ("q8_0", "f16"):
        assert run("--cache-type-k", kv, "--cache-type-v", kv) is None
        assert run(env = {"LLAMA_ARG_CACHE_TYPE_K": kv}) is None
    assert run(*CACHE) is None
    assert run(env = {names[0]: "0"}) == "0"
    monkeypatch.setenv("UNSLOTH_INKLING_KV_RANGE", "off")
    assert run() is None


def test_inkling_on_an_rtx_spark_in_windows_skips_the_cells_of_idle_chats(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr(lc.platform, "machine", lambda: "ARM64")
    (tmp_path / "llama.dll").write_bytes(b"x\0LLAMA_KV_RANGE\0")
    binary = _build(tmp_path, {})
    spark = ["--parallel", "2", "--kv-unified", "--cache-ram", "0"]

    def run(
        args = spark,
        arch = "inkling2_loop",
        backend = "unified",
        **kw,
    ):
        done, env = _run(binary, args, arch = arch, backend = backend, **kw)
        return "LLAMA_KV_RANGE" in done, env.get("LLAMA_KV_RANGE")

    # The free memory of the shared pool and the compute capability do not matter.
    for kw in ({}, {"gpu_free_mib": [62000]}, {"gpu_free_mib": [112000], "cuda_sm": 121}):
        assert run(**kw) == (True, "1"), kw
    for args in (["--parallel", "1", *spark[2:]], ["--parallel", "2", "--cache-ram", "0"]):
        assert run(args) == (False, None), args
    for arch in ("gemma4", "qwen4exp", "qwen35", "nemochonk"):
        assert run(arch = arch) == (False, None), arch
    for backend in ("rocm", "vulkan", "cpu"):
        assert run(backend = backend) == (False, None), backend
    assert run(env = {"LLAMA_KV_RANGE": "0"}) == (False, "0")
    monkeypatch.setenv("UNSLOTH_INKLING_KV_RANGE", "off")
    assert run() == (False, None)
    monkeypatch.delenv("UNSLOTH_INKLING_KV_RANGE")
    # A Strix Halo PC is "unified" too, and DGX Spark runs Linux: neither was measured.
    monkeypatch.setattr(lc.platform, "machine", lambda: "AMD64")
    assert run() == (False, None)
    monkeypatch.setattr(lc.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert run() == (False, None)


def test_a_projector_in_ram_encodes_on_the_gpu(tmp_path, monkeypatch):
    env, gpu, cpu = "LLAMA_MMPROJ_VISIT", "--mmproj-offload", "--no-mmproj-offload"
    binary = _build(tmp_path, {"libmtmd.so.0": (env,)})
    on = ([env], {env: "1"})
    for arch in ("qwen4exp", "gemma4", "muse-glimmer"):
        assert _run(binary, [*PICTURES, cpu], arch = arch) == on
    assert _run(binary, [*PICTURES, gpu, cpu]) == on
    assert _run(binary, [*PICTURES, cpu], backend = "rocm", hip_arch = "gfx1201") == on
    by_env = {"LLAMA_ARG_MMPROJ": PICTURES[1], "LLAMA_ARG_NO_MMPROJ_OFFLOAD": ""}
    assert _run(binary, [], env = dict(by_env)) == ([env], {**by_env, env: "1"})
    for args in (PICTURES, [*PICTURES, cpu, gpu], [cpu], []):
        assert _run(binary, args) == ([], {})
    assert _run(binary, [*PICTURES, cpu], n_gpus = 2) == ([], {})
    for backend in ("vulkan", "metal", "cpu"):
        assert _run(binary, [*PICTURES, cpu], backend = backend) == ([], {})
    assert _run(binary, [*PICTURES, cpu], env = {env: "0"}) == ([], {env: "0"})
    monkeypatch.setenv("UNSLOTH_MMPROJ_VISIT", "off")
    assert _run(binary, [*PICTURES, cpu]) == ([], {})
    monkeypatch.delenv("UNSLOTH_MMPROJ_VISIT")
    (tmp_path / "old").mkdir()
    assert _run(_build(tmp_path / "old", {"libmtmd.so.0": ()}), [*PICTURES, cpu]) == ([], {})
    monkeypatch.setattr(sys, "platform", "win32")
    (tmp_path / "win").mkdir()
    assert _run(_build(tmp_path / "win", {"mtmd.dll": (env,)}), [*PICTURES, cpu]) == on


def test_a_picture_of_muse_glimmer_may_leave_320_mib_free(tmp_path, linux, monkeypatch):
    visit, keep = "LLAMA_MMPROJ_VISIT", "LLAMA_MMPROJ_VISIT_FREE_MIB"
    binary = _build(tmp_path, {"libmtmd.so.0": (visit, keep)})
    args = [*PICTURES, "--no-mmproj-offload"]
    card = dict(arch = "muse-glimmer", cuda_sm = 86)
    assert _run(binary, args, **card) == ([visit, keep], {visit: "1", keep: "320"})
    assert _run(binary, args, env = {keep: "700"}, **card) == ([visit], {visit: "1", keep: "700"})
    assert _run(binary, args, env = {visit: "0"}, **card) == ([], {visit: "0"})
    assert _run(binary, PICTURES, **card) == ([], {})
    alone = ([visit], {visit: "1"})
    for other in (
        dict(arch = "qwen35"),
        dict(arch = "gemma4"),
        dict(cuda_sm = 75),
        dict(cuda_sm = 89),
        dict(cuda_sm = 120),
        dict(cuda_sm = None),
        dict(backend = "rocm", hip_arch = "gfx1201", cuda_sm = None),
    ):
        assert _run(binary, args, **{**card, **other}) == alone, other
    monkeypatch.setenv("UNSLOTH_MMPROJ_VISIT_FREE_MIB", "off")
    assert _run(binary, args, **card) == alone
    monkeypatch.delenv("UNSLOTH_MMPROJ_VISIT_FREE_MIB")
    with monkeypatch.context() as wsl:
        wsl.setattr(lc, "_is_wsl", lambda: True)
        assert _run(binary, args, **card) == alone
    monkeypatch.setattr(sys, "platform", "win32")
    (tmp_path / "win").mkdir()
    windows = _build(tmp_path / "win", {"mtmd.dll": (visit, keep)})
    assert _run(windows, args, **card) == alone


def test_early_uploads_stay_on_beside_the_pictures_of_muse_glimmer(tmp_path, linux, monkeypatch):
    binary = _build(tmp_path, HEADROOM_LIBS)
    tight = [*PICTURES, "--no-mmproj-offload", "--fit", "on", "--fit-target", "512"]
    card = dict(arch = "muse-glimmer", cuda_sm = 86)

    def value(
        args = tight,
        env = None,
        **kw,
    ):
        return _run(binary, args, env = env, **{**card, **kw})[1].get(HEADROOM)

    assert value() == "384"
    assert value([*tight, "--spec-type", "ngram-mod"]) == "384"
    assert value([*tight, "--spec-type", "ngram-mod,draft-dflash"]) is None
    assert value([*tight, "--spec-type", "draft-dflash", "--spec-type", "ngram-mod"]) is None
    assert value([*PICTURES, "--no-mmproj-offload", "--fit", "on", "--fit-target", "1024"]) is None
    assert value([*PICTURES, "--fit", "on", "--fit-target", "512"]) is None
    assert value(env = {HEADROOM: "300"}) == "300"
    for other in (
        dict(arch = "gemma4"),
        dict(cuda_sm = 75),
        dict(cuda_sm = 89),
        dict(cuda_sm = None),
        dict(backend = "rocm", hip_arch = "gfx1201", cuda_sm = None),
    ):
        assert value(**other) is None, other
    monkeypatch.setenv("UNSLOTH_QWEN38_PREFETCH_HEADROOM", "off")
    assert value() is None


@pytest.mark.parametrize("gpu_backend", ["cuda", "rocm"])
def test_two_cards_on_auto_leave_the_projector_to_the_processor(
    tmp_path, linux, monkeypatch, gpu_backend
):
    env = "LLAMA_MMPROJ_VISIT"
    monkeypatch.setattr(lc.LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, b: gpu_backend)
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "gemma4"
    cmd = [_build(tmp_path, {"libmtmd.so.0": (env,)}), *PICTURES, "--no-mmproj-offload"]

    def value(
        detected,
        ids = None,
        **base,
    ):
        backend._detected_gpu_count = detected
        out = backend._pin_opt_in_spawn_env(cmd, base, ids, cpu_only = False)
        return (base if out is None else out).get(env)

    assert value(2) is None
    assert value(2, (0, 1)) is None
    assert value(1) == value(2, (0,)) == "1"
    assert value(2, **{env: "1"}) == "1"
    monkeypatch.setenv("UNSLOTH_MMPROJ_VISIT", "on")
    assert value(2) == "1"


COPY_DRAFTS = "LLAMA_DFLASH2_P_CUM"
Q4_K_XL = ["-m", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]
DFLASH3 = ["--spec-type", "draft-dflash", "--spec-draft-n-max", "3", *Q4_K_XL]
DFLASH3 += [*CACHE, "--load-mode", "none"]
RTX3090 = {"arch": "qwen4exp", "gpu_free_mib": [24126], "cuda_sm": 86}


def _copy_drafts_build(tmp_path):
    return _build(tmp_path, {"libllama-common.so.1.2.0": (COPY_DRAFTS,)})


@pytest.mark.parametrize("sm, free", [(86, 24126), (89, 24100)])
def test_long_drafts_while_the_drafter_is_sure(tmp_path, linux, sm, free):
    on = ([COPY_DRAFTS], {COPY_DRAFTS: lc._DFLASH_COPY_DRAFTS})
    card = {**RTX3090, "cuda_sm": sm, "gpu_free_mib": [free]}
    assert _run(_copy_drafts_build(tmp_path), DFLASH3, **card) == on


@pytest.mark.parametrize(
    "args, change",
    [
        (DFLASH3, {"cuda_sm": 120}),
        (DFLASH3, {"cuda_sm": 75}),
        (DFLASH3, {"cuda_sm": None}),
        (DFLASH3, {"gpu_free_mib": [11800]}),
        (DFLASH3, {"gpu_free_mib": [15800]}),
        (DFLASH3, {"gpu_free_mib": None}),
        (DFLASH3, {"n_gpus": 2}),
        (DFLASH3, {"arch": "qwen35moe"}),
        (DFLASH3, {"backend": "rocm"}),
        (DFLASH3, {"backend": "vulkan"}),
        ([*DFLASH3[:6], *DFLASH3[-2:]], {}),
        ([*DFLASH3, "-m", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"], {}),
        (DFLASH3[:-2], {}),
        ([*DFLASH3[:-1], "mmap"], {}),
        ([*DFLASH3[:3], "2", *DFLASH3[4:]], {}),
        ([*DFLASH3, "--spec-draft-adaptive"], {}),
        (["--spec-type", "ngram-mod,draft-dflash", *DFLASH3[2:]], {}),
        ([*MTP[:3], "3", *DFLASH3[4:]], {}),
    ],
)
def test_every_other_launch_keeps_its_draft_count(tmp_path, linux, args, change):
    assert _run(_copy_drafts_build(tmp_path), args, **{**RTX3090, **change}) == ([], {})


@pytest.mark.parametrize("size, on", [("5", False), ("8", False), ("9", True)])
@pytest.mark.parametrize("flag", ["--ubatch-size", "-ub", "--batch-size"])
def test_a_micro_batch_too_small_for_seven_drafts_keeps_three(tmp_path, linux, flag, size, on):
    args = [*DFLASH3, flag, size]
    done, env = _run(_copy_drafts_build(tmp_path), args, **RTX3090)
    assert (done == [COPY_DRAFTS]) is on
    ubatch = lc._launched_batch_sizes(args, env, None, causal = False)[1]
    assert ubatch >= lc._rs_keep_tail_batch_floor(
        ["llama-server", *lc._dflash_copy_drafts_argv(args, env)]
    )


PROMPT_CHAIN = ("LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT", "LLAMA_MOE_PROMPT_IDS_ONCE")
Q4_K_M_24 = [*DFLASH3, "-m", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "--parallel", "2"]
Q4_K_M_24 += ["--ubatch-size", "2048", "-c", "147456"]


def test_q4_k_m_reads_prompts_with_the_chain_on_an_rtx4090(tmp_path, linux, monkeypatch):
    n = iter(range(99))

    def chain(
        extra = (),
        env = None,
        without = None,
        **change,
    ):
        placed = lc._MOE_CACHE_PLACED_MARKER.decode()
        (at := tmp_path / str(next(n))).mkdir()
        libs = {
            "libllama.so.1.1.1": [x for x in (*PROMPT_CHAIN, placed) if x != without],
            "libllama-common.so.1.2.0": [x for x in (COPY_DRAFTS,) if x != without],
            "libggml-cuda.so": [x for x in ("GGML_CUDA_HC_STEP_FUSE",) if x != without],
        }
        card = {"arch": "qwen4exp", "gpu_free_mib": [23200], "cuda_sm": 89, "link_gbps": 31.504}
        card["cuda_name"] = "NVIDIA GeForce RTX 4090"
        _, env = _run(
            _build(at, libs),
            [*Q4_K_M_24, *extra],
            env = env,
            **{**card, "table_in_ram": True, **change},
        )
        return tuple(env.get(name) for name in PROMPT_CHAIN)

    on, no = ("1", "1", "1"), (None, None, None)
    assert chain() == chain(["-c", "190208"]) == on
    for extra in (
        ["-m", "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"],
        ["-m", "Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf"],
        ["--parallel", "1"],
        ["--parallel", "4"],
        ["--ubatch-size", "1536"],
        ["-c", "65536"],
        ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        ["--moe-cache-mib", "0"],
        ["--load-mode", "mmap"],
    ):
        assert chain(extra) == no, extra
    for change in (
        {"cuda_sm": 86},
        {"gpu_free_mib": [21800]},
        {"n_gpus": 2},
        {"link_gbps": 15.752},
        {"link_gbps": None},
        {"table_in_ram": False},
        {"cuda_name": "NVIDIA GeForce RTX 4090 D"},
        {"cuda_name": "NVIDIA RTX 4500 Ada Generation"},
        {"cuda_name": None},
    ):
        assert chain(**change) == no, change
    asked = []

    def name():
        asked.append(1)
        return "NVIDIA GeForce RTX 4090"

    assert chain(cuda_name = name) == on and asked == [1]
    assert chain(["--parallel", "4"], cuda_name = name) == no and asked == [1]
    for name in (COPY_DRAFTS, "GGML_CUDA_HC_STEP_FUSE", *PROMPT_CHAIN):
        assert chain(without = name) == no, name
    assert chain(env = {"LLAMA_MOE_PROMPT_CHAIN": "0"}) == ("0", None, None)
    for name in (*PROMPT_CHAIN, COPY_DRAFTS):
        with monkeypatch.context() as m:
            switch = name.replace("LLAMA_", "UNSLOTH_", 1)
            if name == COPY_DRAFTS:
                switch = "UNSLOTH_DFLASH_COPY_DRAFTS"
            m.setenv(switch, "off")
            assert chain() == no, switch
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert chain() == no


def test_windows_keeps_three_drafts(tmp_path, linux, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert _run(_copy_drafts_build(tmp_path), DFLASH3, **RTX3090) == ([], {})


def test_copy_drafts_switch_and_older_builds(tmp_path, linux, monkeypatch):
    binary = _copy_drafts_build(tmp_path)
    assert _run(binary, DFLASH3, env = {COPY_DRAFTS: "0"}, **RTX3090) == ([], {COPY_DRAFTS: "0"})
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_DFLASH_DRAFT_N_MAX", "3")
        assert _run(binary, DFLASH3, **RTX3090) == ([], {})
    monkeypatch.setenv("UNSLOTH_DFLASH_COPY_DRAFTS", "off")
    assert _run(binary, DFLASH3, **RTX3090) == ([], {})
    monkeypatch.delenv("UNSLOTH_DFLASH_COPY_DRAFTS")
    (tmp_path / "old").mkdir()
    old = _build(tmp_path / "old", {"libllama-common.so.1.2.0": ("LLAMA_DFLASH2_P_CUM_MANY",)})
    assert _run(old, DFLASH3, **RTX3090) == ([], {})


@pytest.mark.parametrize(
    "asked, user_args, on",
    [(None, (), True), (3, (), False), (None, ("--spec-draft-n-max", "3"), False)],
)
def test_the_launch_allows_the_longest_draft_of_the_rule(
    tmp_path, linux, monkeypatch, asked, user_args, on
):
    b = object.__new__(lc.LlamaCppBackend)
    b._architecture, b._spec_draft_n_max, b._detected_gpu_free_mib = "qwen4exp", asked, (24126,)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, binary = None: "cuda"
    )
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: {0: 86, 1: 120})
    )
    monkeypatch.setattr(b, "_is_qwen4_model", lambda path = None: path != "flash-next.gguf")
    args = [*DFLASH3[:4], *DFLASH3[6:]]
    cmd = [_copy_drafts_build(tmp_path), *Q4_K_XL, *args]

    def launch(cmd, card):
        env = b._pin_opt_in_spawn_env(
            cmd, {}, (card,), cpu_only = False, no_gpu = False, user_args = user_args
        )
        out = lc._dflash_copy_drafts_argv(cmd, env or {})
        return (env or {}).get(COPY_DRAFTS), out

    rule, out = launch(cmd, 0)
    assert (rule == lc._DFLASH_COPY_DRAFTS) is on
    assert out == ([*cmd[:-5], "7", *args[4:]] if on else cmd)
    # A restart of the same command keeps the rule: 7 drafts without it lose.
    assert launch(out, 0) == (rule, out)
    assert launch(cmd, 1) == (None, cmd)
    flash_next = [cmd[0], "-m", "flash-next.gguf", *args]
    assert launch(flash_next, 0) == (None, flash_next)


def test_a_rule_of_the_user_keeps_the_draft_count(monkeypatch):
    cmd = ["llama-server", *DFLASH3]
    env = {COPY_DRAFTS: lc._DFLASH_COPY_DRAFTS}
    monkeypatch.delenv(COPY_DRAFTS, raising = False)
    assert "7" in lc._dflash_copy_drafts_argv(cmd, env)
    monkeypatch.setenv(COPY_DRAFTS, lc._DFLASH_COPY_DRAFTS)
    assert lc._dflash_copy_drafts_argv(cmd, env) == cmd


IQ4_XS = 23


def test_experts_partly_iq4_xs_get_the_prompt_chain_on_a_16_gb_rtx_50(tmp_path, linux, monkeypatch):
    b = object.__new__(lc.LlamaCppBackend)
    b._architecture = "qwen4exp"
    b._model_identifier = "unsloth/Qwen4-35B-A3B-GGUF"
    b._gguf_general_name = "Qwen4-35B-A3B"
    b._mtp_draft_gpu_backend = lambda binary: "cuda"
    b._GPU_IDS_ARE_PCI_INDICES = True
    libs = {
        "libllama.so.1.1.1": (POOL, CHAIN, EXPERTS_AT, lc._MOE_CACHE_PLACED_MARKER.decode()),
        "libggml-cuda.so.1.2.0": (GRAPHS,),
    }
    binary = _build(tmp_path, libs)
    # A build with only the longer name must not count as one with the chain.
    (tmp_path / "part").mkdir()
    part = {**libs, "libllama.so.1.1.1": (POOL, CHAIN + "_LAYER", *libs["libllama.so.1.1.1"][2:])}
    without = _build(tmp_path / "part", part)
    args = _qwen4(*_but(Q4_16, quant = "Q4_K_M"))
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)

    def check(on, **case):
        gib, types = case.get("gib", 19.28), case.get("types", {IQ4_XS, Q4_K, Q5_K, Q6_K})
        b._detected_gpu_free_mib = (case.get("free", 15000),)
        b._detected_gpu_total_mib = (case.get("total", 16311),)
        b._detected_gpu_count = case.get("cards", 1)
        b._single_cuda_gpu_sm = lambda gpu: case.get("sm", 120)
        b._nvidia_host_links = lambda: {0: case.get("link", 15.752)}
        b._lookup_table_in_ram = lambda cmd, env, extra_mib = 0: case.get("table", True)
        b._gguf_tensor_scan = lambda model: (None, {}, int(gib * (1 << 30)))
        b._as_auto_fit_target = case.get("typed")
        monkeypatch.setattr(lc, "_gguf_weight_types", lambda model: (frozenset(types), frozenset()))
        user = case.get("user", ())
        cmd = [binary, *args, "--kv-unified", "--parallel", case.get("slots", "2")]
        cmd = [case.get("binary", binary), *cmd[1:], *case.get("more", ())]
        base = dict(PARTIAL, **case.get("env", {}))
        env = b._pin_opt_in_spawn_env(cmd, base, (0,), user_args = user) or base
        out = b._cache_fit_target_spawn_argv(cmd, env, (0,), user)
        room = not {"typed", "user", "off"} & set(case)
        want = {**(ROOM_16 if room else {}), **({CHAIN: "1", EXPERTS_AT: "1"} if on else {})}
        assert {k: v for k, v in env.items() if k not in base} == want, case
        assert out[out.index("--fit-target") + 1] == ("608" if room else "512"), case

    check(True)
    check(True, free = 14849)
    check(True, free = 15360)
    check(True, gib = 18.52)
    for case in (
        {"free": 14848},
        {"gib": 17.52},
        {"gib": 21.2},
        {"types": {Q4_K, Q5_K, Q6_K}},
        {"types": {IQ4_XS, Q4_K, 21}},
        {"total": 12288},
        {"cards": 2},
        {"sm": 89},
        {"link": 7.876},
        {"link": 31.5},
        {"table": False},
        {"slots": "1"},
        {"slots": "4"},
        {"typed": 512},
        {"user": ("--fit-target", "512")},
        {"env": {EXPERTS_AT: "0"}},
        {"more": ("--no-kv-unified",)},
        {"more": ("-no-kvu",)},
        {"more": ("--no-kv-offload",)},
        {"more": ("-nkvo",)},
        {"binary": without},
    ):
        check(False, **case)
    for switch in (
        lc._QWEN4_SPILL_CHAIN_SWITCH,
        lc._PROMPT_FREE_FLOOR_SWITCH,
        "UNSLOTH_MOE_PROMPT_CHAIN",
        "UNSLOTH_MOE_EXPERTS_AT",
    ):
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            check(False, **({"off": 1} if switch == lc._PROMPT_FREE_FLOOR_SWITCH else {}))
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    check(False, off = 1)


SPARSE = "GGML_METAL_FA_SPARSE_TENSOR"
METAL = [
    SPARSE,
    "GGML_METAL_CONV_ROWS",
    "GGML_METAL_GDN_BLOCKS",
    "GGML_METAL_MM_ID_SUB",
    "GGML_METAL_MM_ID_MAP_CHUNKS",
]
METAL_SWITCHES = [row.switch for row in lc._PIN_OPT_INS if row.env in METAL]
METAL_LIB = {"libggml-metal.0.dylib": tuple(METAL)}
METAL_ON = (METAL, dict.fromkeys(METAL, "1"))


def _mac(
    monkeypatch,
    chip = "Apple M5 Max",
    macos = "26.2",
):
    values = {"machdep.cpu.brand_string": chip, "kern.osproductversion": macos}
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc, "_apple_sysctl", lambda name, as_str = False: values.get(name))


@pytest.mark.parametrize(
    "chip, macos, on",
    [
        ("Apple M5", "26.2", True),
        ("Apple M5 Pro", "26.2.1", True),
        ("Apple M5 Max", "26.10", True),
        ("Apple M5 Max", "27", True),
        ("Apple M5 Max", "26.1", False),
        ("Apple M5 Max", "26", False),
        ("Apple M5 Max", "15.7.2", False),
        ("Apple M5 Max", None, False),
        ("Apple M4 Max", "26.2", False),
        ("Apple M50", "26.2", False),
        (None, "26.2", False),
    ],
)
def test_metal_prompt_kernels_need_an_m5_and_macos_26_2(tmp_path, monkeypatch, chip, macos, on):
    _mac(monkeypatch, chip, macos)
    server = _build(tmp_path, METAL_LIB)
    want = METAL_ON if on else ([], {})
    assert _run(server, MTP, arch = "qwen4exp", backend = "metal", n_gpus = None) == want
    for switch in METAL_SWITCHES:
        monkeypatch.setenv(switch, "on")
    assert _run(server, MTP, arch = "qwen4exp", backend = "metal", n_gpus = None) == want


@pytest.mark.skipif(sys.platform != "darwin", reason = "reads the real Mac")
def test_the_real_mac_reports_its_own_chip_and_macos_version():
    def shown(*cmd):
        return subprocess.run(cmd, capture_output = True, text = True, check = True).stdout.strip()

    assert lc._apple_sysctl("kern.osproductversion", as_str = True) == shown(
        "/usr/bin/sw_vers", "-productVersion"
    )
    chip = shown("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    assert lc._apple_sysctl("machdep.cpu.brand_string", as_str = True) == chip


def test_metal_prompt_kernels_are_only_set_for_a_build_that_reads_them(tmp_path, monkeypatch):
    _mac(monkeypatch)

    def run(name, libs, **kw):
        (at := tmp_path / name).mkdir(exist_ok = True)
        kw = {"arch": "qwen4exp", "backend": "metal", "n_gpus": None, **kw}
        return _run(_build(at, libs), MTP, **kw)

    assert run("new", METAL_LIB) == METAL_ON
    assert run("attention", {"libggml-metal.0.dylib": (SPARSE,)}) == ([SPARSE], {SPARSE: "1"})
    assert run("old", {"libggml-metal.0.dylib": (f"({SPARSE})\n",)}) == ([], {})
    assert run("none", {}) == ([], {})
    for value in ("0", "1", "-1"):
        env = dict.fromkeys(METAL, value)
        assert run("new", METAL_LIB, env = dict(env)) == ([], env)
    for arch in ("qwen35", "gemma4", "inkling2", "nemochonk"):
        assert run("new", METAL_LIB, arch = arch) == ([], {}), arch
    for backend in ("cpu", "unknown"):
        assert run("new", METAL_LIB, backend = backend) == ([], {}), backend
    with monkeypatch.context() as m:
        m.setattr(lc.sys, "platform", "linux")
        assert run("new", METAL_LIB) == ([], {})
    for i, switch in enumerate(METAL_SWITCHES, 1):
        monkeypatch.setenv(switch, "off")
        assert run("new", METAL_LIB) == (METAL[i:], dict.fromkeys(METAL[i:], "1"))


@pytest.mark.parametrize(
    "model, qwen4",
    [
        ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", True),
        ("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", False),
    ],
)
def test_metal_prompt_kernels_of_a_mac_launch_leave_out_flash_next(
    tmp_path, monkeypatch, model, qwen4
):
    _mac(monkeypatch)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._detected_gpu_count = 0  # Apple GPUs are not counted
    cmd = [_build(tmp_path, METAL_LIB), "-m", model, *MTP]

    def value(env = {}, ids = None):
        got = backend._pin_opt_in_spawn_env(cmd, env, ids) or env
        (one,) = {got.get(kernel) for kernel in METAL}
        return one

    assert value() == ("1" if qwen4 else None)
    assert value(ids = ()) is None
    assert value(dict.fromkeys(METAL, "0")) == "0"
    for switch in METAL_SWITCHES:
        monkeypatch.setenv(switch, "on")
    assert value() == "1"
    for switch in METAL_SWITCHES:
        monkeypatch.setenv(switch, "off")
    assert value() is None


RUNS = "GGML_METAL_FA_SPARSE_TENSOR_RUNS"
F16_INPUTS = "GGML_METAL_MM_F16_ACT"
METAL_WRITING = {
    "GGML_METAL_FUSION_WIDE": "UNSLOTH_METAL_STEP_KERNELS",
    "GGML_METAL_TOP_K_BLOCKS": "UNSLOTH_METAL_TOP_K_BLOCKS",
    "LLAMA_MTP_CHAIN": "UNSLOTH_MTP_CHAIN",
}
METAL_NEXT = {
    RUNS: "UNSLOTH_METAL_ATTENTION_RUNS",
    "LLAMA_QSA_BIT_MASK": "UNSLOTH_QSA_BIT_MASK",
    "GGML_METAL_MMA_ROWS_MORE": "UNSLOTH_METAL_SHORT_STEPS",
    **METAL_WRITING,
}
METAL_PAIRS = {
    "LLAMA_QSA_BIT_MASK": "LLAMA_QSA_PROMPT_RANGE",
    "GGML_METAL_FUSION_WIDE": "GGML_METAL_GDN_REPLAY",
    "GGML_METAL_TOP_K_BLOCKS": "GGML_METAL_FILL_FLAT",
}
METAL_NEXT_LIBS = {
    "libggml-metal.0.dylib": (*METAL, *(n for n in METAL_NEXT if "METAL" in n), F16_INPUTS),
    "libllama.0.dylib": ("LLAMA_QSA_BIT_MASK", "LLAMA_QSA_PROMPT_RANGE"),
    "libllama-common.0.dylib": ("LLAMA_MTP_CHAIN",),
}


def _metal_next(*without):
    names = [name for name in (*METAL, *METAL_NEXT) if name not in without]
    pairs = [METAL_PAIRS[name] for name in names if name in METAL_PAIRS]
    return sorted(names), dict.fromkeys((*names, *pairs), "1")


def _mac_run(
    server,
    args = MTP,
    **kw,
):
    kw = {"arch": "qwen4exp", "backend": "metal", "n_gpus": None, **kw}
    done, env = _run(server, args, **kw)
    return sorted(done), env


def test_the_next_metal_kernels_of_qwen4_on_an_m5(tmp_path, monkeypatch):
    _mac(monkeypatch)
    server = _build(tmp_path, METAL_NEXT_LIBS)
    assert _mac_run(server) == _metal_next()
    # The writing kernels were measured with the MTP drafter.
    assert _mac_run(server, []) == _metal_next(*METAL_WRITING)
    for name, switch in METAL_NEXT.items():
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            gone = (RUNS, "LLAMA_QSA_BIT_MASK") if name == RUNS else (name,)
            assert _mac_run(server) == _metal_next(*gone), switch
        done, env = _mac_run(server, env = {name: "0"})
        assert name not in done and env[name] == "0", name
        assert ("LLAMA_QSA_BIT_MASK" in done) == (name not in (RUNS, "LLAMA_QSA_BIT_MASK"))
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_METAL_SPARSE_ATTENTION", "off")
        assert _mac_run(server) == _metal_next(SPARSE, RUNS, "LLAMA_QSA_BIT_MASK")
    for arch in ("gemma4", "inkling2", "nemochonk", "qwen35moe"):
        assert _mac_run(server, arch = arch) == ([], {}), arch
    for chip, macos in (("Apple M4 Max", "27.0"), ("Apple M5 Max", "26.1")):
        _mac(monkeypatch, chip, macos)
        assert _mac_run(server) == ([], {})
        assert _mac_run(server, [], arch = "qwen35") == ([], {})


def test_the_bit_mask_waits_for_the_metal_kernel_that_reads_it(tmp_path, monkeypatch):
    """libllama had the mask for ROCm before Metal could read it."""
    _mac(monkeypatch)
    libs = {**METAL_NEXT_LIBS, "libggml-metal.0.dylib": tuple(METAL)}
    names = sorted([*METAL, "LLAMA_MTP_CHAIN"])
    assert _mac_run(_build(tmp_path, libs)) == (names, dict.fromkeys(names, "1"))


@pytest.mark.parametrize(
    "args, on",
    [
        ([], True),
        (["--ubatch-size", "512"], True),
        (["-b", "2048", "-ub", "2048"], False),
    ],
)
def test_metal_f16_inputs_are_for_dense_qwen35_at_512_tokens(tmp_path, monkeypatch, args, on):
    _mac(monkeypatch)
    server = _build(tmp_path, METAL_NEXT_LIBS)
    want = ([F16_INPUTS], {F16_INPUTS: "1"}) if on else ([], {})
    assert _mac_run(server, [*MTP, *args], arch = "qwen35") == want
    monkeypatch.setenv("UNSLOTH_METAL_F16_INPUTS", "off")
    assert _mac_run(server, [*MTP, *args], arch = "qwen35") == ([], {})


def test_the_next_metal_kernels_leave_out_flash_next(tmp_path, monkeypatch):
    _mac(monkeypatch)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._detected_gpu_count = 0
    server = _build(tmp_path, METAL_NEXT_LIBS)
    names = _metal_next()[1]
    for model, on in (
        ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", True),
        ("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", False),
    ):
        got = backend._pin_opt_in_spawn_env([server, "-m", model, *MTP], {}, None) or {}
        assert {n for n in names if got.get(n) == "1"} == (set(names) if on else set()), model


METAL_LATER = {
    "GGML_METAL_MM_ID_NAX": "UNSLOTH_METAL_EXPERT_UNITS",
    "GGML_METAL_HC_BRANCH": "UNSLOTH_METAL_HYPER_CONNECTIONS",
    "GGML_METAL_QSA_SCORES": "UNSLOTH_METAL_CELL_SEARCH",
}
METAL_ROWS = ("GGML_METAL_MV_FEW_ROWS", "GGML_METAL_SITU", "GGML_METAL_OUT_PROD")
METAL_LATER_LIBS = {
    **METAL_NEXT_LIBS,
    "libggml-metal.0.dylib": (
        *METAL_NEXT_LIBS["libggml-metal.0.dylib"],
        *METAL_LATER,
        *METAL_ROWS,
        "GGML_METAL_MM_ID_NAX_FP4",
        "GGML_METAL_MV_LANES",
    ),
}


def test_the_later_metal_kernels_of_qwen4_on_an_m5(tmp_path, monkeypatch):
    _mac(monkeypatch)
    server = _build(tmp_path, METAL_LATER_LIBS)
    names, env = _metal_next()
    assert _mac_run(server) == (
        sorted([*names, *METAL_LATER]),
        {**env, **dict.fromkeys(METAL_LATER, "1")},
    )
    for name, switch in METAL_LATER.items():
        with monkeypatch.context() as m:
            m.setenv(switch, "off")
            assert _mac_run(server)[0] == sorted({*names, *METAL_LATER} - {name}), switch
    # The release before reads the expert switch, but is slower with it on short prompts.
    libs = dict(METAL_NEXT_LIBS)
    libs["libggml-metal.0.dylib"] += ("GGML_METAL_MM_ID_NAX",)
    (tmp_path / "before").mkdir()
    assert _mac_run(_build(tmp_path / "before", libs)) == _metal_next()
    _mac(monkeypatch, "Apple M4 Max", "27.0")
    assert _mac_run(server) == ([], {})


@pytest.mark.parametrize("args", [MTP, []])
def test_the_metal_kernels_of_inkling_mini(tmp_path, monkeypatch, args):
    """GGML_METAL_MV_LANES and GGML_METAL_MV_FEW_ROWS stay off: Inkling's replies moved further with them than allowed."""
    _mac(monkeypatch)
    server = _build(tmp_path, METAL_LATER_LIBS)
    experts = ("GGML_METAL_MM_ID_NAX", "GGML_METAL_MM_ID_NAX_FP4", "GGML_METAL_MM_ID_MAP_CHUNKS")
    joined = ("GGML_METAL_SITU", "GGML_METAL_OUT_PROD")
    want = (["GGML_METAL_MM_ID_NAX", "GGML_METAL_SITU"], dict.fromkeys((*experts, *joined), "1"))
    assert _mac_run(server, args, arch = "inkling2_loop") == want
    for arch in ("inkling2", "nemochonk"):
        assert _mac_run(server, args, arch = arch) == ([], {}), arch
    (tmp_path / "before").mkdir()
    before = _build(tmp_path / "before", METAL_NEXT_LIBS)
    assert _mac_run(before, args, arch = "inkling2_loop") == ([], {})
    monkeypatch.setenv("UNSLOTH_METAL_EXPERT_UNITS", "off")
    want = (["GGML_METAL_SITU"], dict.fromkeys(joined, "1"))
    assert _mac_run(server, args, arch = "inkling2_loop") == want
    monkeypatch.setenv("UNSLOTH_METAL_JOINED_KERNELS", "off")
    assert _mac_run(server, args, arch = "inkling2_loop") == ([], {})


@pytest.mark.parametrize("arch", ["gemma4", "qwen4exp", "nemochonk", "qwen35"])
def test_saved_chats_give_way_on_every_mac(tmp_path, monkeypatch, arch):
    guard = "LLAMA_SERVER_RAM_GUARD_MAC"
    server = _build(tmp_path, {"libllama-server-impl.dylib": (guard,)})
    _mac(monkeypatch, "Apple M1", "14.0")
    on = ([guard], {guard: "1"})
    assert _run(server, [], arch = arch, backend = "metal", n_gpus = None) == on
    kept = _run(server, [], {guard: "0"}, arch = arch, backend = "metal", n_gpus = None)
    assert kept == ([], {guard: "0"})
    assert _run(server, [], arch = arch, backend = "cpu", n_gpus = None) == ([], {})
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MAC_SAVED_CHATS_GIVE_WAY", "off")
        assert _run(server, [], arch = arch, backend = "metal", n_gpus = None) == ([], {})
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert _run(server, [], arch = arch, backend = "metal", n_gpus = None) == ([], {})
