# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Plan-only Studio GGUF launches; each cell forks from a per-group process to isolate patches."""

from __future__ import annotations

import dataclasses
import argparse
import fnmatch
import gc
import functools
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
import pickle
import re
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(TESTS)
FIXTURES = os.path.join(TESTS, "fixtures", "launch_plan")
GOLDEN = os.path.join(FIXTURES, "golden.txt")
RELEASE = os.path.join(FIXTURES, "release.json")
MIB = 1 << 20
GIB = 1 << 30


MODELS = (
    "qwen4_35b_a3b_iq3xxs",
    "qwen4_35b_a3b_q4kxl",
    "gemma4_26b_a4b_q4kxl",
    "qwen36_35b_a3b_q4kxl",
    "inkling2_mini_q4kxl",
    "qwen38_27b_q4kxl",
)
VRAM_GB = (6, 8, 10, 12, 16, 24, 32)
RAM_GB = (16, 32, 64)

CUDA_CARDS = {
    4: ("NVIDIA GeForce GTX 970", "5.2"),
    6: ("NVIDIA GeForce RTX 2060", "7.5"),
    8: ("NVIDIA GeForce RTX 3070", "8.6"),
    10: ("NVIDIA GeForce RTX 3080", "8.6"),
    12: ("NVIDIA GeForce RTX 3060", "8.6"),
    16: ("NVIDIA GeForce RTX 4060 Ti", "8.9"),
    23: ("NVIDIA L4", "8.9"),
    24: ("NVIDIA GeForce RTX 4090", "8.9"),
    32: ("NVIDIA GeForce RTX 5090", "12.0"),
    40: ("NVIDIA A100-PCIE-40GB", "8.0"),
    48: ("NVIDIA RTX 6000 Ada Generation", "8.9"),
    96: ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "12.0"),
    110: ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", "12.1"),
}
CARD_SPEEDS = {
    "NVIDIA GeForce GTX 1660": (192, 39),
    "NVIDIA GeForce RTX 3060": (360, 50),
    "NVIDIA GeForce RTX 3070": (448, 79),
    "NVIDIA GeForce RTX 3080 Ti": (912, 133),
    "NVIDIA GeForce RTX 3090": (936, 139),
    "NVIDIA GeForce RTX 4060 Ti": (288, 86),
    "NVIDIA GeForce RTX 4070 Ti SUPER": (672, 172),
    "NVIDIA GeForce RTX 4080": (717, 191),
    "NVIDIA GeForce RTX 4090": (1008, 323),
    "NVIDIA GeForce RTX 5060 Ti": (448, 93),
    "NVIDIA GeForce RTX 5070 Ti": (896, 172),
    "NVIDIA GeForce RTX 5090": (1792, 410),
}
AMD_CARDS = {
    6: "AMD Radeon RX 5600 XT",
    8: "AMD Radeon RX 7600",
    10: "AMD Radeon RX 6700",
    12: "AMD Radeon RX 7700 XT",
    16: "AMD Radeon RX 9070 XT",
    24: "AMD Radeon RX 7900 XTX",
    32: "AMD Radeon AI PRO R9700",
    48: "AMD Radeon PRO W7900",
}

GROUPS = ("cuda-linux", "cuda-win", "rocm-linux", "rocm-win", "vulkan-linux", "cpu-linux")

# "i22854" is the #22854 reporter's Model settings, which exposed the MTP rollback assert.
PROFILES = {
    "auto": {},
    "cpu_build_4g": {"total_mib": 4096, "free_mib": 2886, "avail_mib": 4096},
    "cpu_build_64g": {"total_mib": 4096, "free_mib": 2886},
    # #24637: Windows ROCm MTP reserve off; lending is off too, as it has its own reserve.
    "rocm_win_reserve_off": {
        "env": {"UNSLOTH_WINDOWS_ROCM_CACHE_MTP_RESERVE": "0", "UNSLOTH_KV_LEND": "off"}
    },
    "ink_once": {"avail_mib": 21400},
    "ink_once_off": {"avail_mib": 21400, "env": {"UNSLOTH_INKLING_MAPPED_ONCE": "0"}},
    "ink_once_user": {"avail_mib": 21400, "env": {"LLAMA_MOE_CACHE_DIRECT_IO": "1"}},
    "ink_once_18g": {"avail_mib": 18400},
    "g26_ctx": {"env": {"UNSLOTH_GEMMA_RESIDENT_DRAFT_CTX": "1"}},
    "pin_oi_lib": {"pin_oi_lib": True},
    "pin_oi_lib_ot": {"pin_oi_lib": True, "extra_args": ["-ot", "exps=CPU"]},
    "pin_oi_lib_off": {
        "pin_oi_lib": True,
        "env": {
            "UNSLOTH_GRAMMAR_INDEX": "off",
            "UNSLOTH_GEMMA_FA_SERIAL_KV": "off",
            "UNSLOTH_KV_LEND": "off",
        },
    },
    "pin_oi_lib_fp4_off": {"pin_oi_lib": True, "env": {"UNSLOTH_CPU_FP4_ROWS4": "off"}},
    # Reads every pin opt-in but has no row marker bytes for later fixes.
    "pin_oi_lib_nomark": {"pin_oi_lib": True, "pin_oi_no_markers": True},
    "pin_oi_lib_no_keep": {"pin_oi_lib": True, "pin_oi_no_keep": True},
    "pin_oi_lib_loop_fix": {"pin_oi_lib": True, "pin_oi_loop_fix": True},
    "pin_oi_lib_loop_off": {
        "pin_oi_lib": True,
        "env": {"UNSLOTH_INKLING_CACHE_REFILL_GUARD": "off"},
    },
    "pin_oi_lib_mmqm_off": {"pin_oi_lib": True, "env": {"UNSLOTH_MMQ_FEW_MULTI": "0"}},
    "pin_oi_lib_nospec": {"pin_oi_lib": True, "spec": "off"},
    "g26_ctx_off": {"env": {"UNSLOTH_GEMMA_RESIDENT_DRAFT_CTX": "0"}},
    "g26_ctx_user": {"extra_args": ["--spec-draft-n-ubatch", "256"]},
    "i22854": {"ctx": 131968, "kv": "q4_0", "n_batch": 1},
    "c112k": {"ctx": 114688},
    "c32k_txt": {"ctx": 32768, "n_parallel": 1, "disable_vision": True},
    "c32k_txt_off": {"ctx": 32768, "n_parallel": 1, "disable_vision": True, "spec": "off"},
    "c32k_txt_c2": {"ctx": 32768, "n_parallel": 1, "disable_vision": True, "avail_mib": 22600},
    "c32k_txt_off_c2": {
        "ctx": 32768,
        "n_parallel": 1,
        "disable_vision": True,
        "spec": "off",
        "avail_mib": 22600,
    },
    "c112k_kvr": {"ctx": 114688, "help_extra": "kv_resident"},
    "c80k": {"ctx": 81920, "n_parallel": 1, "hybrid_keep_lib": True},
    "c80k_old": {"ctx": 81920, "n_parallel": 1},
    "c80k_off": {
        "ctx": 81920,
        "n_parallel": 1,
        "hybrid_keep_lib": True,
        "env": {"UNSLOTH_SERVER_CACHE_HYBRID_KEEP": "off"},
    },
    "c80k_user_cache": {
        "ctx": 81920,
        "n_parallel": 1,
        "hybrid_keep_lib": True,
        "extra_args": ["--cache-ram", "900"],
    },
    "c80k_user_ckpt": {
        "ctx": 81920,
        "n_parallel": 1,
        "hybrid_keep_lib": True,
        "extra_args": ["--ctx-checkpoints", "26"],
    },
    "c80k_np2": {"ctx": 81920, "n_parallel": 2, "hybrid_keep_lib": True},
    "c80k_user_np2": {
        "ctx": 81920,
        "n_parallel": 1,
        "hybrid_keep_lib": True,
        "extra_args": ["--parallel", "2"],
    },
    "txt16_kvr": {
        "cpus": 16,
        "phys": 16,
        "disable_vision": True,
        "help_extra": "kv_resident",
        "kvr_lib": True,
        "qsa_rows": True,
    },
    "txt16_kvr_pw_off": {
        "cpus": 16,
        "phys": 16,
        "disable_vision": True,
        "help_extra": "kv_resident",
        "kvr_lib": True,
        "qsa_rows": True,
        "env": {"UNSLOTH_QWEN4_PLAIN_WINDOW": "0"},
    },
    "lmr": {"lm_reserve_lib": True},
    "fn_groups_off": {"lm_reserve_lib": True, "env": {"UNSLOTH_FLASHNEXT_PROMPT_GROUPS": "0"}},
    # r14.2 parks without resident-window pins; r15 adds --kv-resident-seqs and the libllama pins.
    "kvpre_r142": {"preempt_lib": True},
    "kvpre_r142_on": {"preempt_lib": True, "env": {"UNSLOTH_LLAMA_SERVER_PREEMPT": "1"}},
    "kvpre_r15": {"preempt_lib": True, "kvres_lib": True},
    "kvpre_r15_pins": {"preempt_lib": True, "kvres_lib": True, "pin_oi_lib": True},
    "kvpre_rowfix": {"preempt_lib": True, "kvres_lib": True, "rowfix_lib": True},
    "kvpre_rowfix_on": {
        "preempt_lib": True,
        "kvres_lib": True,
        "rowfix_lib": True,
        "env": {"UNSLOTH_LLAMA_SERVER_PREEMPT": "1"},
    },
    "kvpre_r15_off": {
        "preempt_lib": True,
        "kvres_lib": True,
        "env": {"UNSLOTH_LLAMA_SERVER_PREEMPT": "0"},
    },
    "kvpre_r15_kill": {"preempt_lib": True, "kvres_lib": True, "env": {"LLAMA_KVU_RESIDENT": "0"}},
    "kvpre_r15_recompute": {
        "preempt_lib": True,
        "kvres_lib": True,
        "env": {"LLAMA_ARG_PREEMPT_RECOMPUTE": "1"},
    },
    "kvpre_r15_user2": {
        "preempt_lib": True,
        "kvres_lib": True,
        "extra_args": ["--kv-resident-seqs", "2"],
    },
    "kvpre_r15_user1": {
        "preempt_lib": True,
        "kvres_lib": True,
        "extra_args": ["--kv-resident-seqs", "1"],
    },
    "kvpre_r15_ram": {
        "preempt_lib": True,
        "kvres_lib": True,
        "extra_args": ["--preempt-ram", "4096"],
    },
    "kvpre_r15_ram_rec": {
        "preempt_lib": True,
        "kvres_lib": True,
        "extra_args": ["--preempt-ram=1916", "--preempt_recompute"],
        "env": {"LLAMA_ARG_PREEMPT_RECOMPUTE": "1"},
    },
    # An underscore alias the server reads as --kv-resident-seqs 0.
    "kvpre_r15_u0": {
        "preempt_lib": True,
        "kvres_lib": True,
        "extra_args": ["--kv_resident_seqs", "0"],
    },
    "kvpre_r15_auto": {
        "preempt_lib": True,
        "kvres_lib": True,
        "env": {"UNSLOTH_KV_RESIDENT_SEQS": "auto"},
    },
    "kvpre_r15_opt1": {
        "preempt_lib": True,
        "kvres_lib": True,
        "env": {"UNSLOTH_KV_RESIDENT_SEQS": "1"},
    },
    "lmr_off": {"lm_reserve_lib": True, "env": {"UNSLOTH_QWEN4_24G_LM_RESERVE": "0"}},
    # "layer-major reserve auto v2" sizes the reserve itself, so the 24 GB 448 stands down.
    "lmr_auto": {"lm_reserve_lib": True, "lm_reserve_auto_lib": True},
    "hip_auto_lib": {"hip_auto_lib": True},
    "hip_auto_lib_off": {"hip_auto_lib": True, "env": {"UNSLOTH_GEMMA_HIP_AUTO": "0"}},
    "hip_auto_lib_txt": {"hip_auto_lib": True, "disable_vision": True},
    "hip_auto_pin_oi": {"hip_auto_lib": True, "pin_oi_lib": True},
    "hip_cpu_miss_lib": {"pin_oi_lib": True, "hip_cpu_miss_lib": True, "rocm_torch": "gfx1201"},
    "hip_cpu_miss_lib_on_nofix": {
        "pin_oi_lib": True,
        "hip_cpu_miss_lib": "nofix",
        "rocm_torch": "gfx1201",
        "env": {"UNSLOTH_MOE_CPU_MISS": "1"},
    },
    "hip_cpu_miss_lib_on": {
        "pin_oi_lib": True,
        "hip_cpu_miss_lib": True,
        "rocm_torch": "gfx1201",
        "env": {"UNSLOTH_MOE_CPU_MISS": "1"},
    },
    "hip_sync_q07": {"host_sync_lib": "hip", "cpu_quota": 0.7},
    "hip_sync_q4": {"host_sync_lib": "hip", "cpu_quota": 4.0},
    "hip_sync_uncapped": {"host_sync_lib": "hip"},
    "hip_sync_oldlib": {"cpu_quota": 0.7},
    "cuda_sync_q05": {"host_sync_lib": "cuda", "cpu_quota": 0.5},
    "cuda_sync_q07": {"host_sync_lib": "cuda", "cpu_quota": 0.7},
    "cuda_sync_uncapped": {"host_sync_lib": "cuda"},
    "cuda_sync_oldlib": {"cpu_quota": 0.5},
    "x8c64": {"width": 8, "cpus": 128, "phys": 64},
    "x8c48": {"width": 8, "cpus": 48, "phys": 24},
    "x8c48_txt": {"width": 8, "cpus": 48, "phys": 24, "disable_vision": True},
    "x8": {"width": 8},
    "x4": {"width": 4, "prebuilt": True},
    "x4_kv_f16": {"width": 4, "prebuilt": True, "kv": "f16"},
    "x4_cudastep_off": {"width": 4, "prebuilt": True, "env": {"UNSLOTH_QWEN4_KV_CUDA_STEP": "off"}},
    "x4_used182": {"width": 4, "prebuilt": True, "vram_used_mib": 182},
    "x4_used256": {"width": 4, "prebuilt": True, "vram_used_mib": 256},
    "x4_used512": {"width": 4, "prebuilt": True, "vram_used_mib": 512},
    "x4_np4_used1792": {"width": 4, "prebuilt": True, "n_parallel": 4, "vram_used_mib": 1792},
    "x8_share_off": {"width": 8, "env": {"UNSLOTH_MOE_CACHE_CPU_SHARE": "off"}},
    "txt32": {"cpus": 32, "phys": 16, "disable_vision": True},
    "txt32_pair_off": {
        "cpus": 32,
        "phys": 16,
        "disable_vision": True,
        "env": {"UNSLOTH_GEMMA_PREFILL_PAIR": "0"},
    },
    "txt32_mtp_cache_off": {
        "cpus": 32,
        "phys": 16,
        "disable_vision": True,
        "env": {"UNSLOTH_GEMMA_SPILL_MTP_CACHE": "0"},
    },
    "txt32_mmap": {"cpus": 32, "phys": 16, "disable_vision": True, "load_mode": "mmap"},
    "rows_txt16": {"cpus": 16, "phys": 16, "disable_vision": True, "qsa_rows": True},
    "bigub": {"bigub_lib": True},
    "bigub_rows": {"bigub_lib": True, "qsa_rows": True},
    "bigub_off": {
        "bigub_lib": True,
        "env": {"UNSLOTH_QWEN4_QSA_COMPACT": "off", "UNSLOTH_INKLING_CAUSAL_SEQS": "off"},
    },
    # r15 has banded kernels; r14.2 leaves the compute buffer empty between prompts.
    "ink_r15": {"ink_banded_lib": "r15", "disable_vision": True},
    "ink_r142": {"ink_banded_lib": "r142", "disable_vision": True},
    "lazyrd": {"lazyrd_lib": True},
    "lazyrd_off": {"lazyrd_lib": True, "env": {"UNSLOTH_LOOKUP_TABLE_READ_AHEAD": "off"}},
    "rows_txt16_f11931": {
        "cpus": 16,
        "phys": 16,
        "disable_vision": True,
        "qsa_rows": True,
        "free_mib": 11931,
    },
    "rows_txt16_ub_off": {
        "cpus": 16,
        "phys": 16,
        "disable_vision": True,
        "qsa_rows": True,
        "env": {"UNSLOTH_QWEN4_10GB_UBATCH": "0"},
    },
    # On an iGPU the Vulkan "VRAM" is the GTT pool shared with the CPU.
    "igpu": {"igpu": True},
    # The iGPU reports BIOS carve-out + shared RAM (MiB); ram_mib is what Windows sees.
    "strix_win": {
        "igpu": True,
        "card": "AMD Radeon(TM) 8060S Graphics",
        "total_mib": 114507,
        "free_mib": 108777,
        "ram_mib": 32406,
        "avail_mib": 24576,
        "wddm": {
            "own": 98304,
            "shared_total": 16203,
            "Dedicated Usage": 1500,
            "Shared Usage": 300,
        },
    },
    "radeon_commit": {
        "ctx": 524288,
        "total_mib": 8176,
        "free_mib": 8026,
        "ram_mib": 65143,
        "avail_mib": 20153,
        "commit_mib": (24000, 68990),
        "pagefile_growth": 0,
        "wddm": {
            "own": 8176,
            "Dedicated Usage": 3100,
            "Shared Usage": 0,
            "Total Committed": 3100,
        },
    },
    "commit_none": {
        "load_mode": "none",
        "total_mib": 8176,
        "free_mib": 8026,
        "ram_mib": 65143,
        "avail_mib": 49007,
        "commit_mib": (20000, 65143),
        "pagefile_growth": 0,
        "wddm": {
            "own": 8176,
            "Dedicated Usage": 3100,
            "Shared Usage": 0,
            "Total Committed": 3100,
        },
    },
    "xtx_filled": {
        "total_mib": 24560,
        "free_mib": 24410,
        "ram_mib": 65143,
        "avail_mib": 20153,
        "wddm": {
            "own": 24560,
            "Dedicated Usage": 24253,
            "Shared Usage": 0,
            "Total Committed": 24253,
        },
    },
    # CUDA reports carve-out + shared RAM, nvidia-smi the carve-out only; GPU bytes use Windows commit.
    "spark_win": {
        "integrated": True,
        "total_mib": 112350,
        "free_mib": 112150,
        "smi_total_mib": 64000,
        "smi_free_mib": 62982,
        "ram_mib": 65516,
        "avail_mib": 55355,
        "commit_mib": (55156, 74733),
        "cpus": 20,
        "phys": 20,
        "prebuilt": True,
        "release_tag": "b13171-mix-036ab38",
        "hide": ("mmproj-*",),
        "nemochonk_rollback_lib": True,
        # unslothai/llama.cpp#489: the fitter caps an unmapped integrated GPU's free at available RAM.
        "uma_cap_lib": True,
    },
    # One shared pool: CUDA and MemAvailable read the same RAM.
    "gb10_linux": {
        "integrated": True,
        "cuda_card": ("NVIDIA GB10", "12.1"),
        "total_mib": 122572,
        "free_mib": 117000,
        "ram_mib": 122572,
        "avail_mib": 115000,
        "cpus": 20,
        "phys": 20,
        "prebuilt": True,
        "release_tag": "b13171-mix-036ab38",
        "nemochonk_rollback_lib": True,
        "uma_cap_lib": True,
    },
    "w1_off": {"env": {"UNSLOTH_INKLING_HIP_W1": "0"}},
    "mainline_off": {"env": {"UNSLOTH_INKLING_DSPARK_MAINLINE": "0"}},
    "np3": {"n_parallel": 3},
    "no_mainline": {"hide": ("dspark-Inkling-2-Mini-Q8_0.gguf",)},
    "no_old": {"hide": ("dspark-Inkling-2-Mini-Q8_0_Old.gguf",)},
    "rx7900xt": {"card": "AMD Radeon RX 7900 XT"},
    # This prebuilt's NemoChonk MTP crashes, so Auto launches without a drafter.
    "r14": {"prebuilt": True, "release_tag": "b13171-mix-8dc11a8"},
    # r14.1 carries unslothai/llama.cpp 38eddb31: Auto keeps NemoChonk MTP.
    "r141": {"prebuilt": True, "release_tag": "b13171-mix-38eddb3"},
    # On one 16 GB card Auto drops the NemoChonk drafter and must match "r142_off".
    "r142": {"prebuilt": True, "release_tag": "b13171-mix-036ab38", "nemochonk_rollback_lib": True},
    "r142_off": {
        "prebuilt": True,
        "release_tag": "b13171-mix-036ab38",
        "nemochonk_rollback_lib": True,
        "spec": "off",
    },
    "r142_keep": {
        "prebuilt": True,
        "release_tag": "b13171-mix-036ab38",
        "nemochonk_rollback_lib": True,
        "env": {"UNSLOTH_SPILL_MTP_CACHE_ALL": "0"},
    },
    "nemo_shared": {
        "prebuilt": True,
        "release_tag": "b13171-mix-036ab38",
        "nemochonk_rollback_lib": True,
        "hip_auto_lib": True,
        "pin_oi_lib": True,
    },
    # Prices the projector at the Auto drafter's context floor; "0" is the stock plan.
    "mmfloor": {"env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "1"}},
    "mmfloor_q8": {"env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "q8"}},
    "mmfloor_off": {"env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "0"}},
    "dflash": {"spec": "dflash"},
    "dflash_mmoff": {"spec": "dflash", "env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "0"}},
    "mtp_q8proj": {
        "spec": "mtp",
        "free_mib": 22016,
        "hide": ("mmproj-BF16.gguf",),
        "q8_mmproj": True,
    },
    "dflash_chain_tight": {
        "spec": "dflash",
        "env": {"UNSLOTH_DFLASH_NGRAM_CHAIN": "1"},
        "free_mib": 24864,
        "hide": (
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        ),
    },
    "mmfloor_noq8": {
        "hide": ("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    },
    # image_cap_lib fakes a build with the lower default picture cap.
    "px_lib": {"image_cap_lib": True},
    "px_lib_off": {"image_cap_lib": True, "env": {"UNSLOTH_IMAGE_DETAIL": "0"}},
    "px_lib_user": {"image_cap_lib": True, "extra_args": ("--image-max-tokens", "1500")},
    "px_lib_txt": {"image_cap_lib": True, "disable_vision": True},
    "mmsib_off": {"env": {"UNSLOTH_MMPROJ_SMALL_SIBLING": "0"}},
    "mmsib_noq4": {"hide": ("mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",)},
    "mmfloor_user": {"extra_args": ("--mmproj", "{dir}/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")},
    "x4_used512_mmoff": {
        "width": 4,
        "prebuilt": True,
        "vram_used_mib": 512,
        "env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "0"},
    },
    "i24171": {
        "card": "Intel(R) Arc(TM) Pro B70 Graphics",
        "ctx": 180224,
        "kv": "f16",
        "n_parallel": 2,
        "multi_seq_dense_lib": True,
        "free_mib": 28200,
    },
}
for _uma in ("spark_win", "strix_win"):
    PROFILES[f"{_uma}_lazyrd"] = {**PROFILES[_uma], "lazyrd_lib": True}
# Kill switch: margin drops the commit gap the capping fitter already subtracts.
PROFILES["spark_win_mmap_off"] = {
    **PROFILES["spark_win"],
    "env": {"UNSLOTH_WINDOWS_IGPU_SPILL_MMAP": "0"},
}
_FIT_DRAFT = {"fit_draft_lib": True}
PROFILES["fit_draft"] = _FIT_DRAFT
PROFILES["fit_draft_off"] = {**_FIT_DRAFT, "env": {"UNSLOTH_DFLASH_SPILL_CHAIN": "0"}}
PROFILES["fit_draft_nochain"] = {**_FIT_DRAFT, "env": {"UNSLOTH_DFLASH_NGRAM_CHAIN": "0"}}
PROFILES["fit_draft_dflash"] = {**_FIT_DRAFT, "spec": "dflash"}
PROFILES["fit_draft_nospec"] = {**_FIT_DRAFT, "spec": "off"}
PROFILES["fit_draft_user_spec"] = {**_FIT_DRAFT, "extra_args": ("--spec-type", "ngram-mod")}
PROFILES["fit_draft_user_batch"] = {**_FIT_DRAFT, "extra_args": ("--batch-size", "1024")}
PROFILES["fit_draft_user_headroom"] = {
    **_FIT_DRAFT,
    "env": {"GGML_SCHED_PREFETCH_HEADROOM_MIB": "700"},
}
PROFILES["fit_draft_user_ngl"] = {**_FIT_DRAFT, "extra_args": ("--gpu-layers", "20")}
PROFILES["fit_draft_rtx5070"] = {
    **_FIT_DRAFT,
    "cuda_card": ("NVIDIA GeForce RTX 5070", "12.0"),
    "free_mib": 11865,
    "total_mib": 12227,
}
PROFILES["fit_draft_t4"] = {
    **_FIT_DRAFT,
    "cuda_card": ("Tesla T4", "7.5"),
    "free_mib": 14900,
    "total_mib": 15360,
}
PROFILES["fit_draft_few_cores"] = {**_FIT_DRAFT, "cpus": 8, "phys": 4}
PROFILES["fit_draft_user_threads"] = {**_FIT_DRAFT, "extra_args": ("--threads", "4")}
PROFILES["fit_draft_auto_on_few_cores"] = {
    **PROFILES["fit_draft_few_cores"],
    "env": {"UNSLOTH_AUTO_DFLASH": "1"},
}
PROFILES["fit_draft_auto_on_off"] = {
    **PROFILES["fit_draft_few_cores"],
    "env": {"UNSLOTH_AUTO_DFLASH": "1", "UNSLOTH_DFLASH_SPILL_CHAIN": "0"},
}
PROFILES["fit_draft_16gb_busy"] = {
    **_FIT_DRAFT,
    "cuda_card": ("NVIDIA GeForce RTX 4080", "8.9"),
    "free_mib": 13800,
    "total_mib": 16376,
}
PROFILES["fit_draft_8gb_desktop"] = {**_FIT_DRAFT, "free_mib": 7000}
PROFILES["fit_draft_two_cards"] = {
    **_FIT_DRAFT,
    "second_gpu": "NVIDIA GeForce RTX 3060|12288|12020|8.6",
}
_NO_AUTO_DFLASH = {"env": {"UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER": "0"}}
PROFILES["spark_win_off"] = {**PROFILES["spark_win"], **_NO_AUTO_DFLASH}
PROFILES["gb10_linux_off"] = {**PROFILES["gb10_linux"], **_NO_AUTO_DFLASH}
# Made-up sizes, not measured: all RAM is visible and a desktop holds part of it.
for _gb, _win_free, _linux_free in ((16, 9000, 12000), (32, 24000, 27500), (48, 39000, 43000)):
    _pool = _gb * 1024 - 700
    _small = {
        **PROFILES["gb10_linux"],
        "total_mib": _pool,
        "ram_mib": _pool,
        "free_mib": _linux_free,
        "avail_mib": _linux_free,
    }
    PROFILES[f"spark_linux_{_gb}g"] = _small
    PROFILES[f"spark_win_{_gb}g"] = {
        **{k: v for k, v in _small.items() if k != "cuda_card"},
        "free_mib": _win_free,
        "avail_mib": _win_free,
        "commit_mib": (_win_free + 1500, _pool + 4096),
        "hide": ("mmproj-*",),
    }
    for _os in ("win", "linux"):
        PROFILES[f"spark_{_os}_{_gb}g_off"] = {
            **PROFILES[f"spark_{_os}_{_gb}g"],
            **_NO_AUTO_DFLASH,
        }
for _os, _frees in (("win", (34500, 35500)), ("linux", (38000, 40500))):
    for _free in _frees:
        for _off in ("", "_off"):
            _busy = {**PROFILES[f"spark_{_os}_48g{_off}"], "free_mib": _free, "avail_mib": _free}
            if _os == "win":
                _busy["commit_mib"] = (_free + 1500, _busy["total_mib"] + 4096)
            PROFILES[f"spark_{_os}_48g_{_free}{_off}"] = _busy
PROFILES["gb10_px"] = {**PROFILES["gb10_linux"], "image_cap_lib": True}
PROFILES["gb10_px_off"] = {**PROFILES["gb10_px"], "env": {"UNSLOTH_IMAGE_DETAIL": "0"}}
PROFILES["i24171_off"] = {
    **PROFILES["i24171"],
    "env": {"UNSLOTH_INKLING2_VULKAN_CHUNKED_FIT": "off"},
}
PROFILES.update({f"vk_kv_{k.split('_')[0]}": {"kv": k} for k in ("f16", "q8_0", "q4_0")})
PROFILES["gfx1151_vk"] = {
    "igpu": True,
    "card": "AMD Radeon(TM) 8060S Graphics",
    "total_mib": 102912,
    "free_mib": 101656,
    "ram_mib": 127897,
    "avail_mib": 120000,
    "multi_seq_dense_lib": True,
}
PROFILES["gfx1151_vk_off"] = {
    **PROFILES["gfx1151_vk"],
    "env": {"UNSLOTH_INKLING2_VULKAN_CHUNK_COPIES": "off"},
}
# --list-devices as the AMD CI runner prints it; with no ROCm torch Auto plans blind (#22093).
PROFILES["gfx1151_hip"] = {
    "card": "AMD Radeon(TM) 8060S Graphics",
    "total_mib": 100575,
    "free_mib": 100418,
    "ram_mib": 130000,
    "avail_mib": 115836,
    "hc_lib": True,
}
PROFILES["gfx1151_hip_off"] = {**PROFILES["gfx1151_hip"], "env": {"UNSLOTH_HIP_LISTED_ARCH": "0"}}
PROFILES["gfx1151_torch"] = {
    **PROFILES["gfx1151_hip"],
    "rocm_torch": "gfx1151",
    "apu_pool_mib": (100418, 100575),
}
for _n in ("gfx1151_hip", "gfx1151_torch"):
    PROFILES[_n + "_pk"] = {**PROFILES[_n], "prompt_kernel_lib": True}
PROFILES["gfx1151_torch_pk_off"] = {
    **PROFILES["gfx1151_torch_pk"],
    "env": {"UNSLOTH_HIP_PROMPT_KERNELS": "0"},
}
PROFILES["gfx1151_release"] = {k: v for k, v in PROFILES["gfx1151_torch"].items() if k != "hc_lib"}
# Built-in graphics that nobody measured, with ROCm PyTorch and as --list-devices alone names them.
_SHARED_RAM = {"ram_mib": 64000, "avail_mib": 56000, "total_mib": 16384, "free_mib": 16000}
PROFILES["radeon890m_torch"] = {
    **_SHARED_RAM,
    "card": "AMD Radeon(TM) 890M Graphics",
    "rocm_torch": "gfx1150",
    "apu_pool_mib": (16000, 16384),
}
PROFILES["radeon890m_hip"] = {**_SHARED_RAM, "card": "AMD Radeon(TM) 890M Graphics"}
PROFILES["radeon780m_torch"] = {
    **_SHARED_RAM,
    "card": "AMD Radeon 780M Graphics",
    "rocm_torch": "gfx1103",  # older ROCm takes it for a card
}
PROFILES["radeon780m_hip"] = {**_SHARED_RAM, "card": "AMD Radeon 780M Graphics"}
PROFILES["radeon780m_hip_bare_name"] = {**_SHARED_RAM, "card": "AMD Radeon(TM) Graphics"}
PROFILES["gfx1151_torch_span"] = {**PROFILES["gfx1151_torch"], "ckpt_span_lib": True}
PROFILES["gfx1151_torch_span_off"] = {
    **PROFILES["gfx1151_torch_span"],
    "env": {"UNSLOTH_SERVER_CKPT_MIN_SPAN": "off"},
}
for _n in ("gfx1151_hip", "gfx1151_torch", "gfx1151_vk"):
    PROFILES[_n + "_pin_oi"] = {**PROFILES[_n], "pin_oi_lib": True}
PROFILES["ckpt_span"] = {"ckpt_span_lib": True}
PROFILES["ckpt_span_off"] = {"ckpt_span_lib": True, "env": {"UNSLOTH_SERVER_CKPT_MIN_SPAN": "off"}}
# _fa128 builds also have the ROCm prompt kernels for the banded reserve (_HIP_FA_128_BANDED_ENV).
for _gb, _pool, _ram, _avail in ((128, 100575, 130000, 115836), (64, 48000, 64200, 57000)):
    PROFILES[f"gfx1151_ink_{_gb}"] = {
        "card": "AMD Radeon(TM) 8060S Graphics",
        "total_mib": _pool,
        "free_mib": _pool - 157,
        "ram_mib": _ram,
        "avail_mib": _avail,
        "rocm_torch": "gfx1151",
        "apu_pool_mib": (_pool - 157, _pool),
        "large_apu": True,
        "ink_banded_lib": "r15",
        "disable_vision": True,
    }
PROFILES["r9700_ink"] = {"rocm_torch": "gfx1201", "ink_banded_lib": "r15", "disable_vision": True}
for _n in ("gfx1151_ink_128", "gfx1151_ink_64", "r9700_ink"):
    PROFILES[f"{_n}_fa128"] = {**PROFILES[_n], "hip_fa_128_lib": True}
PROFILES["r9700_hip"] = {"hc_lib": True}
PROFILES["r9700_hip_torch"] = {"hc_lib": True, "rocm_torch": "gfx1201"}
PROFILES["r9700_hip_igpu"] = {"hc_lib": True, "second_gpu": "AMD Radeon Graphics|15340|15336"}
# ROCm torch sees the iGPU (gfx1036) as an APU; it must plan as the card alone.
_TORCH_IGPU = {**PROFILES["r9700_hip_igpu"], "rocm_torch": "gfx1201", "rocm_igpu": "gfx1036"}
PROFILES["r9700_hip_torch_igpu"] = _TORCH_IGPU
PROFILES["pin_oi_lib_torch_igpu"] = {**PROFILES["pin_oi_lib"], **_TORCH_IGPU}
PROFILES["vk_igpu_first"] = {"vk_igpu": (0, "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", 15824)}
PROFILES["vk_igpu_last"] = {"vk_igpu": (1, "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", 21205)}
for _free in (11905, 11962, 12050):
    for _slots in (1, 2):
        PROFILES[f"near_empty_f{_free}" + ("_np2" if _slots == 2 else "")] = {
            "total_mib": 12288,
            "free_mib": _free,
            "n_parallel": _slots,
            "width": 16,
        }
PROFILES["vk_nvidia"] = {"card": "NVIDIA GeForce RTX 5090", "free_mib": 31419, "total_mib": 32187}
PROFILES["vk_nvidia_64k"] = {
    **PROFILES["vk_nvidia"],
    "ctx": 65536,
    "n_parallel": 1,
    "disable_vision": True,
}
PROFILES["r9700_hip_mask"] = {"hc_lib": True, "env": {"HIP_VISIBLE_DEVICES": "0"}}
for _n in (
    "r9700_hip",
    "r9700_hip_torch",
    "r9700_hip_igpu",
    "r9700_hip_mask",
    "r9700_hip_torch_igpu",
):
    PROFILES[_n + "_pk"] = {**PROFILES[_n], "prompt_kernel_lib": True}
PROFILES["rx9060_hip_pk"] = {
    "card": "AMD Radeon RX 9060 XT",
    "hc_lib": True,
    "rocm_torch": "gfx1200",
    "prompt_kernel_lib": True,
}
PROFILES["r9700_hip_pk_off"] = {
    **PROFILES["r9700_hip_pk"],
    "env": {"UNSLOTH_HIP_PROMPT_KERNELS": "0"},
}
_POD_9700X = {"hc_lib": True, "ram_mib": 30680, "avail_mib": 28596}
PROFILES["r9700x_hip"] = dict(_POD_9700X)
PROFILES["r9700x_hip_igpu"] = {**_POD_9700X, "second_gpu": "AMD Radeon Graphics|15340|15336"}
PROFILES["r9700x_hip_mask"] = {**_POD_9700X, "env": {"HIP_VISIBLE_DEVICES": "0"}}

_RTX3090 = {
    "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"),
    "free_mib": 24123,
    "total_mib": 24576,
}
PROFILES["muse_3090"] = _RTX3090
PROFILES["rtx3090"] = {**_RTX3090, "free_mib": 24092}
PROFILES["rtx3090_np1"] = {**PROFILES["rtx3090"], "n_parallel": 1}
PROFILES["muse_3090_text"] = {**_RTX3090, "extra_args": ("--no-mmproj-auto",)}
PROFILES["muse_3090_off"] = {**_RTX3090, "env": {"UNSLOTH_MUSE_DFLASH_TREE": "off"}}

_IDLE_CARDS = {
    "gtx1660": "NVIDIA GeForce GTX 1660|6144|6000|7.5",
    "rtx3060": "NVIDIA GeForce RTX 3060|12288|12020|8.6",
    "rtx3090": "NVIDIA GeForce RTX 3090|24576|24250|8.6",
    "rtx4060ti": "NVIDIA GeForce RTX 4060 Ti|16380|16100|8.9",
    "rtx5060ti": "NVIDIA GeForce RTX 5060 Ti|16311|16000|12.0",
    "rtx5070ti": "NVIDIA GeForce RTX 5070 Ti|16303|16000|12.0",
}
_DESKTOP_CARDS = {
    "rtx3080ti": ("NVIDIA GeForce RTX 3080 Ti", "8.6", 11300, 12288),
    "rtx4070tis": ("NVIDIA GeForce RTX 4070 Ti SUPER", "8.9", 15300, 16376),
    "rtx4080": ("NVIDIA GeForce RTX 4080", "8.9", 15300, 16376),
    "rtx5070ti": ("NVIDIA GeForce RTX 5070 Ti", "12.0", 15300, 16303),
    "rtx4090": ("NVIDIA GeForce RTX 4090", "8.9", 23851, 24564),
}
TWO_CARDS = [
    (vram, first, second)
    for vram, first, seconds in (
        (12, "rtx3080ti", ("rtx3060",)),
        (16, "rtx4070tis", ("rtx3060",)),
        (16, "rtx4080", ("rtx4060ti",)),
        (16, "rtx5070ti", ("rtx5060ti", "rtx5070ti")),
        (24, "rtx4090", ("gtx1660", "rtx3060", "rtx3090")),
    )
    for second in ("", *seconds)
]
TWO_CARD_MODELS = (
    *MODELS,
    "muse_glimmer_q4kxl",
    "nemochonk_95b_a7b_q4kxl",
    "gemma4_12b_q4kxl",
    "gemma4_e4b_q4kxl",
    "qwen35_9b_q4kxl",
)
for _vram, _first, _second in TWO_CARDS:
    _name, _cc, _free, _total = _DESKTOP_CARDS[_first]
    PROFILES["+".join(filter(None, (_first, _second)))] = {
        "cuda_card": (_name, _cc),
        "free_mib": _free,
        "total_mib": _total,
        **({"second_gpu": _IDLE_CARDS[_second]} if _second else {}),
    }
PROFILES["rtx3080ti_few_cores"] = {**PROFILES["rtx3080ti"], "cpus": 8, "phys": 4}
PROFILES["rtx3070_few_cores"] = {
    "cuda_card": ("NVIDIA GeForce RTX 3070", "8.6"),
    "free_mib": 7700,
    "total_mib": 8192,
    "cpus": 8,
    "phys": 4,
}

HELP_EXTRA = {
    "kv_resident": (
        "--kv-resident N                         resident KV window: keep only the N most recently written KV cells\n"
        "                                        per sequence of the sparse-attention layers in device memory\n"
        "                                        (default: 0, the whole cache in device memory)\n"
        "                                        (env: LLAMA_ARG_KV_RESIDENT)\n"
    ),
}


def _ram_avail_gb(ram_gb):
    return {16: 11.5, 24: 19.5, 32: 27.5, 64: 57.0, 128: 120.0, 256: 240.0}[ram_gb]


def cell_avail_gb(cell):
    avail = cell.get("avail_gb")
    return _ram_avail_gb(cell["ram_gb"]) if avail is None else avail


def two_card_cells(groups = ("cuda-linux", "cuda-win")):
    for group in groups:
        for vram, first, second in TWO_CARDS:
            if second or group == "cuda-linux":
                for model in TWO_CARD_MODELS:
                    yield group, model, vram, "+".join(filter(None, (first, second)))


def cells(full = None):
    if full is None:
        full = os.environ.get("LAUNCH_PLAN_FULL") == "1"
    out = []

    def add(
        group,
        model,
        vram,
        gen,
        ram,
        profile = "auto",
        avail = None,
    ):
        label = profile if avail is None else f"avail{avail:02d}"
        cid = f"{group}|{model}|v{vram:02d}|g{gen}|r{ram:02d}|{label}"
        cell = dict(
            id = cid, group = group, model = model, vram_gb = vram, gen = gen, ram_gb = ram, profile = profile
        )
        if avail is not None:
            cell["avail_gb"] = avail
        out.append(cell)

    for model in MODELS:
        for group in GROUPS:
            cuda = group.startswith("cuda")
            if group == "cpu-linux":
                for ram in RAM_GB:
                    add(group, model, 0, 0, ram)
                continue
            for vram in VRAM_GB:
                for gen in (3, 4) if cuda else (4,):
                    for ram in RAM_GB:
                        if not full:
                            if group == "vulkan-linux" and ram != 32:
                                continue
                            if gen == 3 and ram != 32:
                                continue
                            if gen == 3 and group == "cuda-win" and vram not in (8, 12, 16):
                                continue
                            if (
                                ram != 32
                                and vram not in (12, 16, 24)
                                and not (group == "cuda-linux" and vram == 8)
                            ):
                                continue
                        add(group, model, vram, gen, ram)
    for group in GROUPS:
        if group == "cpu-linux":
            continue
        for vram in (8, 12, 16, 24):
            add(group, "qwen4_35b_a3b_iq3xxs", vram, 4, 32, "i22854")
        if group.startswith("cuda"):
            add(group, "qwen4_35b_a3b_iq3xxs", 12, 3, 32, "i22854")
    for group in ("cuda-linux", "cuda-win"):
        for gen in (3, 4):
            add(group, "gemma4_26b_a4b_q4kxl", 12, gen, 64, "txt32")
            add(group, "gemma4_26b_a4b_q4kxl", 10, gen, 64, "txt32")
    for vram, profile in (
        (12, "pin_oi_lib"),
        (12, "pin_oi_lib_ot"),
        (12, "pin_oi_lib_off"),
        (24, "pin_oi_lib"),
    ):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", vram, 4, 64, profile)
    for ram, profile in (
        (16, "pin_oi_lib"),
        (32, "pin_oi_lib"),
        (64, "pin_oi_lib"),
        (64, "pin_oi_lib_no_keep"),
        (64, "pin_oi_lib_nomark"),
        (64, "pin_oi_lib_off"),
    ):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", 8, 4, ram, profile)
    for profile in ("pin_oi_lib", "pin_oi_lib_no_keep", "pin_oi_lib_off"):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", 10, 4, 32, profile)
    add("cuda-win", "gemma4_26b_a4b_q4kxl", 10, 4, 32, "pin_oi_lib")
    add("cuda-linux", "qwen35_9b_q4kxl", 8, 4, 64, "pin_oi_lib")
    add("rocm-linux", "gemma4_26b_a4b_q4kxl", 16, 4, 64, "pin_oi_lib")
    for vram in (24, 32):
        add("rocm-linux", "qwen38_27b_q4kxl", vram, 4, 64, "pin_oi_lib")
    for group in ("rocm-linux", "cuda-linux"):
        for profile in ("pin_oi_lib", "pin_oi_lib_nomark"):
            add(group, "qwen4_35b_a3b_q4kxl", 16, 4, 64, profile)
    for profile in ("hip_cpu_miss_lib", "hip_cpu_miss_lib_on_nofix", "hip_cpu_miss_lib_on"):
        add("rocm-linux", "qwen4_35b_a3b_q4kxl", 16, 4, 64, profile)
    add("rocm-linux", "qwen4_35b_a3b_iq3xxs", 16, 4, 64, "hip_cpu_miss_lib")
    for profile in ("pin_oi_lib", "pin_oi_lib_no_keep"):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", 16, 4, 64, profile)
    add("cuda-linux", "inkling2_mini_q4kxl_dspark", 24, 4, 32, "pin_oi_lib")
    for profile in ("pin_oi_lib", "pin_oi_lib_fp4_off"):
        add("cpu-linux", "inkling2_mini_q4kxl", 0, 0, 32, profile)
    for profile in ("pin_oi_lib", "pin_oi_lib_loop_fix", "pin_oi_lib_loop_off"):
        add("cuda-linux", "inkling2_mini_iq2xxs", 8, 4, 32, profile)
    for group, vram in (("cuda-win", 8), ("rocm-linux", 8), ("cuda-linux", 24)):
        add(group, "inkling2_mini_iq2xxs", vram, 4, 32, "pin_oi_lib")
    add("cuda-linux", "inkling2_mini_q4kxl", 8, 4, 32, "pin_oi_lib")
    for ram in (16, 32):
        add("cpu-linux", "gemma4_26b_a4b_q4kxl", 0, 0, ram, "pin_oi_lib")
    add("cpu-linux", "qwen4_35b_a3b_q4kxl", 0, 0, 64, "pin_oi_lib")
    for vram, profile in (
        (12, "pin_oi_lib_ot"),
        (12, "pin_oi_lib"),
        (16, "pin_oi_lib"),
        (24, "pin_oi_lib"),
    ):
        add("cuda-linux", "inkling2_mini_q4kxl", vram, 4, 64, profile)
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 4, 64, "pin_oi_lib")
    for profile in ("pin_oi_lib", "pin_oi_lib_nomark"):
        for model in ("qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs"):
            add("cuda-linux", model, 12, 4, 64, profile)
    add("cuda-linux", "nemochonk_95b_a7b_q4kxl", 16, 4, 64, "pin_oi_lib")
    for profile in ("pin_oi_lib", "pin_oi_lib_nomark", "pin_oi_lib_off"):
        add("cuda-linux", "nemochonk_95b_a7b_q4kxl", 24, 4, 128, profile)
    for group, ram in (("cuda-win", 64), ("cuda-win", 128), ("cuda-linux", 64)):
        add(group, "nemochonk_95b_a7b_q4kxl", 32, 4, ram, "nemo_shared")
    add("cuda-linux", "nemochonk_95b_a7b_q4kxl", 32, 4, 128)
    add("cuda-linux", "nemochonk_95b_a7b_q4kxl", 24, 4, 128, "rtx3090")
    for profile in ("pin_oi_lib_nomark", "pin_oi_lib_no_keep"):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", 12, 4, 64, profile)
    for group in ("cuda-linux", "cuda-win"):
        add(group, "muse_glimmer_q4kxl", 32, 4, 64, "pin_oi_lib")
    for profile in ("pin_oi_lib_mmqm_off", "pin_oi_lib_nospec"):
        add("cuda-linux", "muse_glimmer_q4kxl", 32, 4, 64, profile)
    add("cuda-linux", "muse_glimmer_q4kxl", 24, 4, 64, "pin_oi_lib")
    for profile in ("muse_3090", "muse_3090_text", "muse_3090_off"):
        add("cuda-linux", "muse_glimmer_q4kxl", 24, 4, 64, profile)
    add("cuda-win", "muse_glimmer_q4kxl", 24, 4, 64, "muse_3090")
    add("cuda-linux", "qwen38_27b_q4kxl", 16, 4, 64, "pin_oi_lib")
    for profile in ("g26_ctx_off", "g26_ctx_user", "c112k"):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", 24, 4, 32, profile)
    for group in ("cuda-win", "rocm-linux", "rocm-win"):
        add(group, "gemma4_26b_a4b_q4kxl", 24, 4, 32, "g26_ctx")
    add("cuda-linux", "gemma4_26b_a4b_q4kxl", 12, 4, 64, "txt32_pair_off")
    add("cuda-linux", "gemma4_26b_a4b_q4kxl", 10, 4, 64, "txt32_mtp_cache_off")
    add("cuda-linux", "gemma4_26b_a4b_q4kxl", 10, 4, 64, "txt32_mmap")
    add("cuda-linux", "gemma4_26b_a4b_q4kxl", 10, 4, 16, "txt32")
    for model in ("gemma4_26b_a4b_q4kxl", "qwen38_27b_q4kxl"):
        for profile in (
            "kvpre_r142",
            "kvpre_r142_on",
            "kvpre_r15",
            "kvpre_r15_off",
            "kvpre_r15_kill",
            "kvpre_r15_recompute",
            "kvpre_r15_user2",
            "kvpre_r15_ram",
            "kvpre_r15_ram_rec",
            "kvpre_r15_u0",
            "kvpre_r15_auto",
            "kvpre_r15_opt1",
        ):
            add("cuda-linux", model, 16, 4, 64, profile)
        # Host RAM that parks before the plan but not after the prompt cache is reserved.
        add("cuda-linux", model, 16, 4, 16, "kvpre_r15")
    for group, model, vram in (
        ("cuda-linux", "gemma4_26b_a4b_q4kxl", 24),
        ("cuda-win", "gemma4_26b_a4b_q4kxl", 16),
        ("cuda-linux", "inkling2_mini_q4kxl", 16),
    ):
        for profile in ("kvpre_r15", "kvpre_r15_opt1"):
            add(group, model, vram, 4, 64, profile)
    add("cuda-linux", "gemma4_26b_a4b_q4kxl", 16, 4, 64, "kvpre_r15_pins")
    for profile in ("kvpre_rowfix", "kvpre_rowfix_on"):
        add("cuda-linux", "inkling2_mini_q4kxl", 16, 4, 64, profile)
    for profile in ("kvpre_r15", "kvpre_r15_ram", "kvpre_rowfix", "kvpre_rowfix_on"):
        add("cuda-linux", "qwen36_35b_a3b_q4kxl", 24, 4, 64, profile)
    for profile in ("kvpre_r15", "kvpre_r15_ram"):
        add("cuda-win", "muse_glimmer_q4kxl", 24, 4, 64, profile)
    add("cuda-linux", "muse_glimmer_q4kxl", 24, 4, 32, "kvpre_r142_on")
    add("cuda-linux", "muse_glimmer_q4kxl", 24, 4, 16, "auto")
    for model, vram, ram in (("gemma4_26b_a4b_q4kxl", 16, 32), ("muse_glimmer_q4kxl", 24, 16)):
        for profile in (
            "kvpre_r142_on",
            "kvpre_r15",
            "kvpre_r15_opt1",
            "kvpre_r15_user1",
            "kvpre_r15_ram",
        ):
            add("cuda-linux", model, vram, 4, ram, profile)
    for group in ("cuda-linux", "cuda-win"):
        for model in ("qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl", "inkling2_mini_q4kxl"):
            for gen in (3, 4):
                add(group, model, 8, gen, 64, "x8c64")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 8, 3, 256, "x8c64")
    for model in ("qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl", "inkling2_mini_q4kxl"):
        add("cuda-linux", model, 8, 4, 64, "x8")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 8, 4, 64, "x8_share_off")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 3, 32, "x4")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 3, 32, "x4_kv_f16")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 3, 32, "x4_cudastep_off")
    for used in (182, 256, 512):
        add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 3, 32, f"x4_used{used}")
    for model in ("qwen4_35b_a3b_q8kxl", "qwen4_35b_a3b_q8kxl_v35"):
        add("cuda-linux", model, 40, 3, 64, "x4_np4_used1792")
    for model in ("qwen4_35b_a3b_iq3xxs_v35", "qwen4_35b_a3b_q4kxl_v35"):
        for group in ("cuda-linux", "cuda-win", "rocm-linux", "vulkan-linux"):
            for vram in (8, 10, 12, 16, 24, 32):
                add(group, model, vram, 4, 64)
        for name in (model, model.removesuffix("_v35")):
            for group in ("cuda-linux", "cuda-win"):
                for free in (11905, 11962, 12050):
                    for slots in ("", "_np2"):
                        add(group, name, 12, 3, 64, f"near_empty_f{free}{slots}")
    for model in ("inkling2_mini_q4kxl", "qwen4_35b_a3b_iq3xxs"):
        for vram in (16, 24):
            add("vulkan-linux", model, vram, 4, 32, "igpu")
    for model in ("qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl"):
        for gen in (3, 4):
            add("cuda-linux", model, 6, gen, 128, "x8c48")
    add("cuda-linux", "qwen4_35b_a3b_iq3xxs", 6, 3, 128, "x8c48_txt")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 12, 3, 64, "c112k")
    for group in ("cuda-linux", "cuda-win", "rocm-linux"):
        add(group, "qwen4_35b_a3b_q4kxl", 12, 3 if group.startswith("cuda") else 4, 64, "c112k_kvr")
    for model in ("qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl"):
        add("cuda-linux", model, 10, 3, 64, "c112k_kvr")
        add("cuda-linux", model, 16, 4, 64, "c112k_kvr")
    add("cuda-linux", "qwen4_35b_a3b_iq3xxs", 12, 3, 64, "c112k_kvr")
    for gen in (3, 4):
        add("cuda-linux", "qwen4_35b_a3b_q4kxl", 10, gen, 64, "rows_txt16")
        add("cuda-linux", "qwen4_35b_a3b_q4kxl", 12, gen, 64, "rows_txt16_f11931")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 10, 3, 64, "rows_txt16_ub_off")
    add("cuda-linux", "qwen4_35b_a3b_iq3xxs", 10, 3, 64, "rows_txt16")
    for group in ("cuda-linux", "cuda-win", "rocm-linux"):
        for model in ("qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs", "inkling2_mini_q4kxl"):
            for vram in (24, 32):
                for profile in ("bigub", "bigub_rows", "bigub_off"):
                    add(group, model, vram, 4, 32, profile)
    # The table stays on disk at 32 GB RAM; at 128 GB it is in RAM and the switch changes nothing.
    for group in ("cuda-linux", "cuda-win", "rocm-linux", "vulkan-linux"):
        for model in ("qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl"):
            for ram in (32, 128):
                add(group, model, 16, 4, ram, "lazyrd")
            add(group, model, 16, 4, 32, "lazyrd_off")
    add("cuda-win", "qwen4_35b_a3b_q4kxl", 110, 4, 64, "spark_win_lazyrd")
    add("vulkan-win", "qwen4_35b_a3b_q4kxl", 112, 4, 32, "strix_win_lazyrd")
    for model in ("qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl"):
        for vram in (8, 10):
            for ram in (64, 128):
                add("cuda-linux", model, vram, 3, ram, "txt16_kvr")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 10, 3, 128, "txt16_kvr_pw_off")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 12, 3, 128, "txt16_kvr")
    for group in ("cuda-linux", "cuda-win"):
        for ram in (16, 32):
            add(group, "qwen4_35b_a3b_q4kxl", 24, 4, ram, "lmr")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 4, 32, "lmr_off")
    add("cuda-linux", "qwen4_35b_a3b_q4kxl", 24, 4, 32, "lmr_auto")
    add("cuda-linux", "qwen4_35b_a3b_iq3xxs", 24, 4, 32, "lmr")
    for vram in (12, 16):
        add("cuda-linux", "qwen4_35b_a3b_q4kxl", vram, 4, 32, "lmr")
    for vram in (12, 16, 24):
        for ram in (32, 64):
            add("rocm-linux", "gemma4_26b_a4b_q4kxl", vram, 4, ram, "hip_auto_lib")
    add("rocm-linux", "gemma4_26b_a4b_q4kxl", 16, 4, 64, "hip_auto_lib_off")
    add("rocm-linux", "gemma4_26b_a4b_q4kxl", 16, 4, 64, "hip_auto_lib_txt")
    add("rocm-linux", "gemma4_26b_a4b_q4kxl", 16, 4, 64, "hip_auto_pin_oi")
    for group in ("rocm-win", "vulkan-linux", "cuda-linux"):
        add(group, "gemma4_26b_a4b_q4kxl", 16, 4, 64, "hip_auto_lib")
    for profile in ("lmr", "fn_groups_off"):
        add("cuda-linux", "qwen38_flash_next_q4kxl", 32, 4, 256, profile)
    add("cuda-linux", "qwen38_flash_next_q4kxl", 24, 4, 256, "lmr")
    for vram in (24, 32):
        add("cuda-linux", "qwen38_flash_next_q4kxl", vram, 4, 256)
    ink_ds = "inkling2_mini_q4kxl_dspark"
    for ram in (32, 64):
        add("rocm-linux", ink_ds, 24, 4, ram)
    for profile in ("w1_off", "np3", "no_mainline", "no_old", "rx7900xt"):
        add("rocm-linux", ink_ds, 24, 4, 32, profile)
    for group in ("rocm-win", "vulkan-linux", "cuda-linux", "cuda-win"):
        add(group, ink_ds, 24, 4, 32)
    for group in ("rocm-linux", "cuda-linux"):
        add(group, ink_ds, 24, 4, 32, "mainline_off")
    # The Inkling slot keys must not trade serving slots for a little more context.
    for group in ("cuda-linux", "cuda-win"):
        for vram in (24, 32):
            add(group, ink_ds, vram, 4, 32, "bigub_rows")
    for model in ("muse_glimmer_q4kxl", "nemochonk_95b_a7b_q4kxl"):
        for group in ("cuda-linux", "cuda-win"):
            for vram in (8, 12, 16, 24, 32, 48, 96):
                for ram in (32, 64, 128) if vram == 24 else (64,):
                    add(group, model, vram, 4, ram)
    for vram in (12, 16, 24):
        add("cuda-linux", "nemochonk_95b_a7b_q4kxl", vram, 4, 64, "r14")
        add("cuda-linux", "nemochonk_95b_a7b_q4kxl", vram, 4, 64, "r141")
        for profile in ("r142", "r142_off", "r142_keep"):
            add("cuda-linux", "nemochonk_95b_a7b_q4kxl", vram, 4, 64, profile)
    for group in ("cuda-linux", "cuda-win"):
        for vram in (24, 32):
            for profile in ("mmfloor", "mmfloor_q8", "mmfloor_off", "mmfloor_noq8", "mmfloor_user"):
                add(group, "muse_glimmer_q4kxl", vram, 4, 64, profile)
    for group in ("rocm-linux", "rocm-win"):
        for vram in (16, 24, 32, 48):
            add(group, "muse_glimmer_q4kxl", vram, 4, 64)
        add(group, "muse_glimmer_q4kxl", 24, 4, 64, "mmfloor_off")
    for vram in (24, 32):
        for profile in ("dflash", "dflash_mmoff"):
            add("cuda-linux", "muse_glimmer_q4kxl", vram, 4, 64, profile)
    add("cuda-linux", "muse_glimmer_q4kxl", 32, 4, 64, "dflash_chain_tight")
    # Spilled Muse Glimmer: ngram-mod plus DFlash2 up to 15 GB, nothing new from 16 GB.
    for group in ("cuda-linux", "cuda-win"):
        for vram in (8, 12, 16):
            add(group, "muse_glimmer_q4kxl", vram, 4, 64, "fit_draft")
    add("cuda-linux", "muse_glimmer_q4kxl", 12, 4, 64, "fit_draft_off")
    add("cuda-linux", "muse_glimmer_q4kxl", 12, 4, 64, "rtx3080ti_few_cores")
    add("cuda-linux", "muse_glimmer_q4kxl", 8, 4, 64, "rtx3070_few_cores")
    add("cuda-linux", "gemma4_26b_a4b_q4kxl", 24, 4, 64, "mtp_q8proj")
    for gen, profile in ((4, "rtx3090"), (4, "rtx3090_np1"), (3, "rtx3090")):
        add("cuda-linux", "qwen4_35b_a3b_q4kxl_v35", 24, gen, 64, profile)
    for vram in (12, 16, 24, 32, 48):
        for profile in ("px_lib", "px_lib_off", "px_lib_user", "px_lib_txt"):
            add("cuda-linux", "muse_glimmer_q4kxl", vram, 4, 64, profile)
    add("cuda-linux", "qwen38_27b_q4kxl", 32, 4, 64, "px_lib")
    for profile in ("gb10_px", "gb10_px_off"):
        add("cuda-linux", "muse_glimmer_q4kxl", 110, 4, 128, profile)
    for vram in (16, 24, 32, 48):
        add("vulkan-linux", "muse_glimmer_q4kxl", vram, 4, 64)
    for vram, profile in ((16, "vk_igpu_last"), (24, "vk_igpu_last"), (32, "vk_igpu_first")):
        add("vulkan-linux", "muse_glimmer_q4kxl", vram, 4, 64, profile)
    add("vulkan-win", "muse_glimmer_q4kxl", 32, 4, 64, "vk_igpu_first")
    # No Q8_0 projector: it moves to CPU so DSpark stays; kill switch keeps it on GPU, dropping DSpark.
    for group in ("cuda-linux", "cuda-win"):
        for profile in ("x4_used512", "x4_used512_mmoff"):
            add(group, ink_ds, 24, 4, 64, profile)
    # The stock plan keeps MTP by dropping to one slot, so the projector stays on GPU.
    for profile in ("x4_used512", "x4_used512_mmoff"):
        add("cuda-linux", "gemma4_26b_a4b_q4kxl", 23, 4, 64, profile)
    for profile in ("i24171", "i24171_off"):
        add("vulkan-linux", "inkling2_mini_q4kxl", 32, 4, 64, profile)
    for model, vram in (
        ("qwen4_35b_a3b_q4kxl", 8),
        ("qwen4_35b_a3b_q4kxl", 24),
        ("inkling2_mini_q4kxl", 24),
        ("inkling2_mini_q4kxl", 32),
        ("gemma4_26b_a4b_q4kxl", 12),
        ("qwen36_35b_a3b_q4kxl", 8),
    ):
        for profile in ("vk_kv_f16", "vk_kv_q8", "vk_kv_q4"):
            add("vulkan-linux", model, vram, 4, 64, profile)
    for group in ("cuda-linux", "cuda-win"):
        for vram in (16, 24):
            add(group, "qwen4_35b_a3b_q4kxl", vram, 4, 24)
    # Host RAM is 5 GiB above the available figure (#23584, #24548).
    for group in ("cuda-linux", "cuda-win", "rocm-linux", "rocm-win"):
        for model in ("qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs", "gemma4_26b_a4b_q4kxl"):
            for vram in (12, 16, 24):
                for avail in range(13, 31):
                    add(group, model, vram, 4, avail + 5, avail = avail)
    for group, avails in (
        ("rocm-linux", (33, 34, 36, 38, 40)),
        ("rocm-win", (33, 34, 36, 37, 38, 40)),
    ):
        for avail in avails:
            add(group, "qwen4_35b_a3b_q4kxl", 16, 4, 48, avail = avail)
    add("rocm-win", "qwen4_35b_a3b_q4kxl", 16, 4, 64, "rocm_win_reserve_off")
    # A pin in the RAM share with no room for its expert cache takes the memory-mapped one.
    for group in ("rocm-linux", "rocm-win"):
        add(group, "qwen4_35b_a3b_q4kxl", 24, 4, 64, avail = 30)
        add(group, "gemma4_26b_a4b_q4kxl", 16, 4, 64, avail = 25)
    for group in ("cuda-linux", "cuda-win", "rocm-linux"):
        for profile in ("ink_once", "ink_once_off", "ink_once_user", "ink_once_18g"):
            add(group, "inkling2_mini_q4kxl", 8, 4, 24, profile)
    for vram in (8, 10, 12):
        add("cuda-linux", "inkling2_mini_q4kxl", vram, 4, 64, "ink_r15")
    add("cuda-win", "inkling2_mini_q4kxl", 8, 4, 64, "ink_r15")
    add("cuda-linux", "inkling2_mini_q4kxl", 8, 4, 64, "ink_r142")
    for group in ("cuda-linux", "cuda-win"):
        for profile in ("c32k_txt", "c32k_txt_off", "c32k_txt_c2", "c32k_txt_off_c2"):
            add(group, "qwen4_35b_a3b_q4kxl", 24, 4, 32, profile)
    # The NVIDIA Vulkan driver takes ~3 GB more after a few prompts, so a full card drops coopmat2.
    for model in ("qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl", "inkling2_mini_q4kxl"):
        add("vulkan-win", model, 32, 4, 64, "vk_nvidia")
    add("vulkan-win", "qwen4_35b_a3b_q4kxl", 32, 4, 64, "vk_nvidia_64k")
    add("vulkan-win", "qwen4_35b_a3b_q4kxl", 112, 4, 32, "strix_win")
    add("rocm-win", "qwen4_35b_a3b_q4kxl", 24, 4, 64, "xtx_filled")
    for group in ("rocm-win", "vulkan-win"):
        add(group, "qwen38_27b_q4kxl", 8, 4, 64, "radeon_commit")
        add(group, "qwen4_35b_a3b_q4kxl", 8, 4, 64, "commit_none")
    add("rocm-win", "nemochonk_95b_a7b_q4kxl", 8, 4, 64, "commit_none")
    for model in (
        "nemochonk_95b_a7b_q4kxl",
        "qwen4_35b_a3b_q4kxl",
        "gemma4_26b_a4b_q4kxl",
        "inkling2_mini_q4kxl",
        "inkling2_mini_q4kxl_dspark",
        "muse_glimmer_q4kxl",
        "qwen36_35b_a3b_q4kxl",
    ):
        add("cuda-win", model, 110, 4, 64, "spark_win")
    add("cuda-win", "nemochonk_95b_a7b_q4kxl", 110, 4, 64, "spark_win_mmap_off")
    for model in ("nemochonk_95b_a7b_q4kxl", "qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl"):
        add("cuda-linux", model, 110, 4, 128, "gb10_linux")
    add("cuda-win", "muse_glimmer_q4kxl", 110, 4, 64, "spark_win_off")
    for profile in ("gb10_linux", "gb10_linux_off"):
        add("cuda-linux", "muse_glimmer_q4kxl", 110, 4, 128, profile)
    add("cuda-win", "muse_glimmer_q4kxl", 32, 4, 32, "spark_win_32g")
    add("cuda-linux", "muse_glimmer_q4kxl", 32, 4, 32, "spark_linux_32g")
    for group in ("vulkan-linux", "vulkan-win"):
        for profile in ("gfx1151_vk", "gfx1151_vk_off"):
            add(group, "inkling2_mini_q4kxl_dspark", 100, 4, 64, profile)
        for model in ("qwen4_35b_a3b_q4kxl", "nemochonk_95b_a7b_q4kxl", "muse_glimmer_q4kxl"):
            add(group, model, 100, 4, 64, "gfx1151_vk")
    for model in ("qwen4_35b_a3b_q4kxl", "nemochonk_95b_a7b_q4kxl"):
        for profile in ("gfx1151_hip", "gfx1151_hip_off"):
            add("rocm-win", model, 100, 4, 128, profile)
    for group in ("rocm-linux", "rocm-win"):
        for profile in ("gfx1151_hip_pk", "gfx1151_torch", "gfx1151_torch_pk"):
            add(group, "qwen4_35b_a3b_q4kxl", 100, 4, 128, profile)
    for profile in ("gfx1151_hip", "gfx1151_torch_pk_off"):
        add("rocm-linux", "qwen4_35b_a3b_q4kxl", 100, 4, 128, profile)
    add("rocm-linux", "gemma4_26b_a4b_q4kxl", 100, 4, 128, "gfx1151_torch_pk")
    for profile in ("gfx1151_hip_pin_oi", "gfx1151_torch_pin_oi"):
        add("rocm-linux", "gemma4_26b_a4b_q4kxl", 100, 4, 128, profile)
    for model in ("qwen38_27b_q4kxl", "qwen4_35b_a3b_q4kxl"):
        for group in ("rocm-linux", "rocm-win"):
            add(group, model, 100, 4, 128, "gfx1151_torch_pin_oi")
    for group in ("vulkan-linux", "vulkan-win"):
        add(group, "inkling2_mini_q4kxl_dspark", 100, 4, 64, "gfx1151_vk_pin_oi")
    for profile in ("gfx1151_torch", "gfx1151_torch_pk", "gfx1151_torch_pk_off"):
        add("rocm-linux", "qwen36_35b_a3b_q4kxl", 100, 4, 128, profile)
    for profile in ("gfx1151_torch", "gfx1151_torch_pk"):
        add("rocm-win", "qwen36_35b_a3b_q4kxl", 100, 4, 128, profile)
    for model in (
        "inkling2_mini_q4kxl",
        "qwen35_9b_q4kxl",
        "qwen38_27b_q4kxl",
        "qwen4_35b_a3b_q4kxl",
        "gemma4_26b_a4b_q4kxl",
    ):
        add("rocm-linux", model, 100, 4, 128, "gfx1151_torch_span")
    add("rocm-linux", "qwen38_27b_q4kxl", 100, 4, 128, "gfx1151_torch_span_off")
    add("rocm-win", "qwen38_27b_q4kxl", 100, 4, 128, "gfx1151_torch_span")
    # Set in the first row only: 24 GB holds the whole model, the others are negative controls.
    for vram in (16, 24):
        add("cuda-linux", "inkling2_mini_q4kxl", vram, 4, 64, "ckpt_span")
    add("cuda-linux", "inkling2_mini_q4kxl", 16, 4, 64, "ckpt_span_off")
    add("cuda-win", "inkling2_mini_q4kxl", 16, 4, 64, "ckpt_span")
    add("cuda-linux", "qwen35_9b_q4kxl", 16, 4, 64, "ckpt_span")
    for profile in ("gfx1151_hip", "gfx1151_hip_off", "gfx1151_torch"):
        add("rocm-win", "muse_glimmer_q4kxl", 100, 4, 128, profile)
    add("rocm-linux", "muse_glimmer_q4kxl", 100, 4, 128, "gfx1151_hip")
    add("rocm-linux", "muse_glimmer_q4kxl", 100, 4, 128, "gfx1151_torch")
    for group in ("rocm-linux", "rocm-win"):
        for profile in ("r9700_hip", "r9700_hip_torch", "r9700_hip_igpu", "r9700_hip_mask"):
            add(group, "qwen4_35b_a3b_q4kxl", 32, 4, 64, profile)
            add(group, "qwen4_35b_a3b_q4kxl", 32, 4, 64, profile + "_pk")
        add(group, "qwen4_35b_a3b_q4kxl", 32, 4, 64, "r9700_hip_pk_off")
        add(group, "qwen4_35b_a3b_iq3xxs", 32, 4, 64, "r9700_hip_pk")
        for vram in (16, 24):
            add(group, "qwen4_35b_a3b_q4kxl", vram, 4, 64, "r9700_hip_torch_pk")
            add(group, "qwen4_35b_a3b_iq3xxs", vram, 4, 64, "r9700_hip_torch_pk")
        add(group, "gemma4_26b_a4b_q4kxl", 32, 4, 64, "r9700_hip_pk")
        for model in ("qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl"):
            add(group, model, 16, 3, 32, "rx9060_hip_pk")
    add("rocm-linux", "qwen4_35b_a3b_q4kxl", 32, 4, 64, "r9700_hip_torch_igpu_pk")
    for model in ("qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl"):
        add("rocm-linux", model, 32, 4, 64, "r9700_hip_torch_igpu")
        add("rocm-linux", model, 16, 4, 64, "pin_oi_lib_torch_igpu")
    for profile in ("r9700x_hip", "r9700x_hip_igpu", "r9700x_hip_mask"):
        add("rocm-linux", "qwen4_35b_a3b_q4kxl", 12, 4, 32, profile)
    for group in ("cuda-linux-cpubuild", "cuda-win-static"):
        for model in ("gemma4_26b_a4b_q4kxl", "qwen4_35b_a3b_iq3xxs"):
            add(group, model, 4, 3, 16, "cpu_build_4g")
            add(group, model, 4, 3, 64, "cpu_build_64g")
    for model in ("gemma4_26b_a4b_q4kxl", "qwen4_35b_a3b_iq3xxs"):
        add("cpu-linux", model, 0, 0, 16, "cpu_build_4g")
    for group in ("cuda-linux", "cuda-win"):
        for vram in (16, 24):
            add(group, "qwen36_35b_a3b_mtp_q4kxl", vram, 4, 32)
    for group in ("cuda-linux", "cuda-win", "rocm-linux", "vulkan-linux"):
        for vram in (6, 8, 12):
            add(group, "qwen35_2b_mtp_q4kxl", vram, 4, 32)
    add("vulkan-linux", "qwen35_2b_mtp_q4kxl", 32, 4, 32, "vk_nvidia")
    add("cpu-linux", "qwen35_2b_mtp_q4kxl", 0, 0, 32)
    add("rocm-linux", "qwen35_2b_mtp_q4kxl", 100, 4, 128, "gfx1151_release")
    for profile in ("radeon890m_torch", "radeon890m_hip", "radeon780m_torch", "radeon780m_hip"):
        add("rocm-linux", "qwen35_2b_mtp_q4kxl", 16, 4, 64, profile)
    add("rocm-linux", "qwen35_2b_mtp_q4kxl", 16, 4, 64, "radeon780m_hip_bare_name")
    for group, model, vram, profile in two_card_cells():
        add(group, model, vram, 4, 64, profile)
    pat = os.environ.get("LAUNCH_PLAN_FILTER")
    if pat:
        out = [c for c in out if re.search(pat, c["id"])]
    return out


def load_manifest():
    with open(os.path.join(FIXTURES, "manifest.json"), encoding = "utf-8") as f:
        return json.load(f)


def _root(rel):
    return rel.split("/")[0]


def roots_of(cells):
    models = load_manifest()["models"]
    return {_root(models[cell["model"]]["weights"][0]) for cell in cells}


def materialize(dest, cells = None):
    manifest = load_manifest()
    sys.path.insert(0, TESTS)
    from _sparse_file import extend_sparse  # noqa: E402

    roots = {_root(rel) for rel in manifest["files"]}
    if cells is not None:
        roots = {r for r in roots_of(cells) if not os.path.exists(os.path.join(dest, r))}
        if not roots:
            return manifest
    tar = _headers()
    for member in tar.getmembers():
        rel = member.name
        if _root(rel) not in roots:
            continue
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok = True)
        with open(path, "wb") as f:
            f.write(tar.extractfile(member).read())
            extend_sparse(f, manifest["files"][rel]["size"])
    return manifest


@functools.cache
def _headers():
    """Unnamed temp file: 195 MB is too much to hold in memory."""
    data = tempfile.TemporaryFile()
    with gzip.open(os.path.join(FIXTURES, "headers.tar.gz")) as gz:
        shutil.copyfileobj(gz, data, 1 << 20)
    data.seek(0)
    return tarfile.open(fileobj = data)


def _parse_header(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_lp_make_fixtures", os.path.join(FIXTURES, "make_fixtures.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(path, "rb") as f:
        buf = f.read(64 << 20)
    return mod._parse(buf, tensors = True)


# (block, bytes) of ggml types a released gguf package may not know yet: Q2_0.
_NEW_QUANT_SIZES = {42: (64, 18)}


def model_facts(models_dir, key):
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    manifest = load_manifest()
    weights = manifest["models"][key]["weights"]
    total = sum(manifest["files"][w]["size"] for w in weights)
    experts, recurrent, arch = 0, False, None
    sizes = {}
    for w in weights:
        _v, _n, kvs, tensors, _align = _parse_header(os.path.join(models_dir, w))
        for k, _t, v in kvs:
            if k == "general.architecture":
                arch = arch or v
            if ".ssm." in k or k.endswith(".full_attention_interval"):
                recurrent = True
        for name, dims, ttype in tensors:
            block, size = (
                _NEW_QUANT_SIZES.get(ttype) or GGML_QUANT_SIZES[GGMLQuantizationType(ttype)]
            )
            n = 1
            for d in dims:
                n *= d
            sizes[name] = n // block * size
            if "_exps" in name:
                experts += sizes[name]
    from core.inference.lookup_tables import LAZY_READ_TENSORS

    table = sum(v for k, v in sizes.items() if k in LAZY_READ_TENSORS.get(arch or "", ()))
    return {
        "weight_bytes": total,
        "expert_bytes": experts,
        "table_bytes": table,
        "recurrent": recurrent,
        "arch": arch,
    }


_FAKE_SERVER = r"""#!{python} -IS
import os, sys
D = os.path.dirname(os.path.abspath(__file__))


def answer(a, env, say, complain):
    if any(x in ("-h", "--help", "--usage") for x in a):
        with open(os.path.join(D, "help.txt"), encoding = "utf-8") as f:
            say(f.read() + env.get("FAKE_HELP_EXTRA", ""))
        return 0
    if "--version" in a:
        complain("version: {build} (00000000)\nbuilt with a fake toolchain\n")
        return 0
    if "--list-devices" in a:
        say("Available devices:\n")
        g = env.get("FAKE_GPU", "")
        if g and "{kind}":
            n, t, f = g.split("|")[:3]
            say("  {kind}0: %s (%s MiB, %s MiB free)\n" % (n, t, f))
            g2 = env.get("FAKE_GPU2", "")
            if g2:
                say("  {kind}1: %s (%s MiB, %s MiB free)\n" % tuple(g2.split("|")[:3]))
        return 0
    complain("fake llama-server: plan-only, refusing to run\n")
    return 1


if __name__ == "__main__":
    sys.exit(answer(sys.argv[1:], os.environ, sys.stdout.write, sys.stderr.write))
"""

_FAKE_SMI = r'''#!{python} -IS
"""Fake nvidia-smi: FAKE_GPU = name|total|free|cc|driver|cuda|gen|width_max|width_cur."""
import os, sys


def answer(args, env, say, complain):
    def print(line):
        say(line + "\n")

    g = env.get("FAKE_GPU", "")
    if not g or env.get("FAKE_VENDOR") != "cuda":
        complain("NVIDIA-SMI has failed\n")
        return 9
    name, total, free, cc, drv, cuda, gen, wmax, wcur = g.split("|")
    total, free = int(total), int(free)
    fmt = next((x.split("=", 1)[1] for x in args if x.startswith("--format=")), None)
    if fmt is None and "--format" in args:
        fmt = args[args.index("--format") + 1]
    fmt = (fmt or "csv").split(",")
    nounits, noheader = "nounits" in fmt, "noheader" in fmt
    V = {{"index": "0", "name": name, "memory.total": total, "memory.free": free, "memory.used": total - free,
         "memory.reserved": 0, "compute_cap": cc, "driver_version": drv,
         "uuid": "GPU-f4ce0000-0000-0000-0000-000000000000", "pci.bus_id": "00000000:01:00.0",
         "utilization.gpu": 0, "utilization.memory": 0, "temperature.gpu": 32, "clocks.max.sm": 2500,
         "clocks.sm": 210, "mig.mode.current": "[N/A]", "power.draw": 20.0, "power.limit": 300, "count": 1,
         "persistence_mode": "Enabled", "pstate": "P8", "display_active": "Disabled", "gpu_name": name,
         "pcie.link.gen.max": gen, "pcie.link.width.max": wmax, "pcie.link.gen.current": "1",
         "pcie.link.width.current": wcur, "pcie.link.gen.gpumax": gen, "pcie.link.gen.hostmax": gen,
         "addressing_mode": "[N/A]"}}
    UNIT = {{"memory.total": " MiB", "memory.free": " MiB", "memory.used": " MiB", "memory.reserved": " MiB",
            "utilization.gpu": " %", "utilization.memory": " %", "clocks.max.sm": " MHz", "clocks.sm": " MHz",
            "power.draw": " W", "power.limit": " W"}}
    # FAKE_GPU2 = name|total|free: a second CUDA card, otherwise like the first.
    ROWS2 = []
    if env.get("FAKE_GPU2"):
        n2, t2, f2 = env["FAKE_GPU2"].split("|")[:3]
        cc2 = (env["FAKE_GPU2"].split("|") + [cc] * 4)[3] or cc
        V["count"] = 2
        ROWS2.append({{**V, "index": "1", "name": n2, "gpu_name": n2, "memory.total": int(t2), "memory.free": int(f2),
                      "memory.used": int(t2) - int(f2), "compute_cap": cc2, "uuid": "GPU-f4ce0000-0000-0000-0000-000000000001",
                      "pci.bus_id": "00000000:02:00.0"}})
    q = next((x for x in args if x.startswith("--query-gpu=")), None)
    if q:
        fields = q.split("=", 1)[1].split(",")
        if not noheader:
            print(", ".join(fields))
        print(", ".join(str(V.get(f.strip(), "[N/A]")) + ("" if nounits else UNIT.get(f.strip(), "")) for f in fields))
        for i, row in enumerate(ROWS2, 1):
            print(", ".join(str(row.get(f.strip(), "[N/A]")) + ("" if nounits else UNIT.get(f.strip(), "")) for f in fields))
    elif any(x.startswith(("--query-compute-apps", "--query-accounted-apps")) for x in args):
        if not noheader:
            print(next(x for x in args if x.startswith("--query-")).split("=", 1)[1])
    elif "-L" in args or "--list-gpus" in args:
        print("GPU 0: %s (UUID: %s)" % (name, V["uuid"]))
        for row in ROWS2:
            print("GPU 1: %s (UUID: %s)" % (row["name"], row["uuid"]))
    elif args and args[0] not in ("-q", "--query"):
        return 0
    else:
        print("| NVIDIA-SMI %s    Driver Version: %s    CUDA Version: %s     |" % (drv, drv, cuda))
    return 0


if __name__ == "__main__":
    sys.exit(answer(sys.argv[1:], os.environ, sys.stdout.write, sys.stderr.write))
'''

_MISSING = "#!/bin/sh\necho 'not found' >&2\nexit 127\n"

# Marker strings the planner reads as build features; the rest are stubs.
_LLAMA_LIB = (
    b"x\0LLAMA_MOE_CACHE_PROMPT_REUSE\0LLAMA_DFLASH2_HC_MEAN\0LLAMA_MOE_CACHE_PREFER_IN_GRAPH\0"
)
_COMMON_LIB = b"x\0common_fit_draft_target\0"
_LIBS = {
    "base": {
        "libggml-base.so": b"x\0",
        "libggml-cpu.so": b"x\0",
        "libllama.so": _LLAMA_LIB,
        "libllama-common.so.0": _COMMON_LIB,
        "llama.dll": _LLAMA_LIB,
        "llama-common.dll": _COMMON_LIB,
    },
    "cuda": {
        "libggml-cuda.so": b"x\0Cuda compilation tools, release 13.0, V13.0.88\0GGML_CUDA_MMQ_PREC\0",
        "ggml-cuda.dll": b"x\0Cuda compilation tools, release 13.0, V13.0.88\0GGML_CUDA_MMQ_PREC\0",
    },
    "rocm": {"libggml-hip.so": b"x\0HIP\0", "ggml-hip.dll": b"x\0HIP\0"},
    "vulkan": {"libggml-vulkan.so": b"x\0", "ggml-vulkan.dll": b"x\0"},
    "cpu": {},
}
_LIST_KIND = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan", "cpu": ""}


def load_release():
    """LAUNCH_PLAN_RELEASE names another release file; 1 is the stored one."""
    path = os.environ.get("LAUNCH_PLAN_RELEASE")
    path = RELEASE if path in (None, "", "0", "1") else path
    if path not in _RELEASES:
        with open(path, encoding = "utf-8") as f:
            _RELEASES[path] = json.load(f)
    return _RELEASES[path]


_RELEASES = {}
# Keys that fake a build keep stub libs; "lib_names" only adds names to the published release.
_BUILD_PROFILE = re.compile(
    r"\w+_lib|pin_oi_\w+|prebuilt|release_tag|help_extra|qsa_rows|no_lazy_mode"
)


def plans_release(cell):
    return (
        os.environ.get("LAUNCH_PLAN_RELEASE", "0") not in ("", "0")
        and cell["group"] in load_release()["systems"]
        and not any(map(_BUILD_PROFILE.fullmatch, PROFILES[cell["profile"]]))
    )


def _write_server(path, fake, needed):
    with open(path + ".py", "w") as f:
        f.write(fake)
    with open(path, "wb") as f:
        f.write(
            b"#!/bin/sh\n"
            + f'exec "{sys.executable}" -IS "$(dirname "$0")/llama-server.py" "$@"\n'.encode()
            + b"# NEEDED \0"
            + b"\0".join(n.encode() for n in needed)
            + b"\0\n"
        )
    os.chmod(path, 0o755)


def make_release_tools(bindir, system):
    release = load_release()
    files = release["systems"][system]["files"]
    names = {f: [] for f in files}
    for group in release["strings"]:
        for where in group["in"]:
            if where.startswith(system + "/"):
                names[where[len(system) + 1 :]] += group["has"]
    shutil.rmtree(bindir, ignore_errors = True)
    os.makedirs(bindir)
    for name, link in files.items():
        if link:
            os.symlink(link, os.path.join(bindir, name))
        elif not name.startswith("llama-server"):
            with open(os.path.join(bindir, name), "wb") as f:
                f.write(
                    b"x\0"
                    + b"".join(
                        n[7:].encode("utf-16-le") + b"\0\0"
                        if n.startswith("utf-16 ")
                        else n.encode() + b"\0"
                        for n in names[name]
                    )
                )
    with open(os.path.join(bindir, "help.txt"), "w", encoding = "utf-8") as f:
        f.write("\n".join(release["help"]) + "\n")
    fake = _FAKE_SERVER.format(
        python = sys.executable, build = release["build"], kind = _LIST_KIND[system.split("-")[0]]
    )
    server = next(f for f in files if f.startswith("llama-server"))
    _write_server(os.path.join(bindir, "llama-server"), fake, sorted(names[server]))


def _amd_gfx(name):
    from utils.hardware.hardware import _GPU_NAME_GFX_TABLE
    return next((gfx for card, gfx in _GPU_NAME_GFX_TABLE if re.search(card, name, re.I)), None)


def release_marker(cell):
    release = load_release()
    vendor, spec, *_ = fake_gpu(cell)
    name, _, _, cc = spec.split("|")[:4]
    mark = {
        "tag": release["tag"].split("-mix-")[0],
        "release_tag": release["tag"],
        "binary_repo": "unslothai/llama.cpp",
        "binary_release_tag": release["tag"],
        "published_repo": "unslothai/llama.cpp",
        "source_commit": release["commit"],
        "backend": vendor,
    }
    for package in release["systems"][cell["group"]]["packages"]:
        if vendor == "cuda":
            fits = package.get("coverage_class") == ("newer" if float(cc) >= 9 else "older")
        else:
            fits = _amd_gfx(name) in package.get("mapped_targets", ())
        if fits:
            mark.update(package)
            if vendor == "rocm":
                mark["rocm_gfx"] = _amd_gfx(name)
    return mark


def make_tools(
    dest,
    vendor,
    build = "",
):
    libs = "cpu" if build else vendor
    bindir, smidir = os.path.join(dest, "bin"), os.path.join(dest, "smi")
    os.makedirs(bindir, exist_ok = True)
    os.makedirs(smidir, exist_ok = True)
    with gzip.open(os.path.join(FIXTURES, "llama_server_help.txt.gz"), "rt", encoding = "utf-8") as f:
        help_text = f.read()
    with open(os.path.join(bindir, "help.txt"), "w", encoding = "utf-8") as f:
        f.write(help_text)
    for lib, raw in {**_LIBS["base"], **_LIBS[libs]}.items():
        if build == "static" and "ggml" in lib:
            continue
        path = os.path.join(bindir, lib)
        # Writing through a LAUNCH_PLAN_REAL_LIBS symlink would overwrite the release's file.
        if os.path.islink(path):
            os.remove(path)
        with open(path, "wb") as f:
            f.write(raw)
    server = os.path.join(bindir, "llama-server")
    fake = _FAKE_SERVER.format(
        python = sys.executable,
        build = load_manifest().get("build", "13146"),
        kind = _LIST_KIND[libs],
    )
    real = os.environ.get("LAUNCH_PLAN_REAL_LIBS")
    if real:
        for name in sorted(os.listdir(real)):
            if name.startswith(("libllama", "libggml", "libmtmd")) and ".so" in name:
                dst = os.path.join(bindir, name)
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(os.path.join(os.path.realpath(real), name), dst)
        needed = subprocess.run(
            ["readelf", "-d", os.path.join(real, "llama-server")],
            capture_output = True,
            text = True,
            check = True,
        ).stdout
        names = [
            line.split("[", 1)[1].split("]", 1)[0]
            for line in needed.splitlines()
            if "(NEEDED)" in line
        ]
        _write_server(server, fake, names)
    else:
        with open(server, "w") as f:
            f.write(fake)
    os.chmod(server, 0o755)
    smi = os.path.join(smidir, "nvidia-smi")
    with open(smi, "w") as f:
        f.write(_FAKE_SMI.format(python = sys.executable))
    os.chmod(smi, 0o755)
    for tool in ("amd-smi", "rocm-smi", "rocminfo", "vulkaninfo", "xpu-smi", "sycl-ls"):
        p = os.path.join(smidir, tool)
        with open(p, "w") as f:
            f.write(_MISSING)
        os.chmod(p, 0o755)
    return server, smidir


def fake_gpu(cell):
    vendor = cell["group"].split("-")[0]
    S = cell["vram_gb"]
    if vendor == "cpu" or not S:
        return vendor, None, 0, 0
    total = PROFILES[cell["profile"]].get("total_mib", S * 1024 - S * 5)
    free = S * 1024 - 512 - round((S - 6) * 307 / 26)
    free = PROFILES[cell["profile"]].get("free_mib", free)
    width = PROFILES[cell["profile"]].get("width", 16)
    if vendor == "cuda":
        name, cc = PROFILES[cell["profile"]].get("cuda_card") or CUDA_CARDS[S]
        # nvidia-smi on an integrated part reports only its carve-out, CUDA the whole pool.
        smi_total = PROFILES[cell["profile"]].get("smi_total_mib", total)
        smi_free = PROFILES[cell["profile"]].get("smi_free_mib", free)
        spec = "%s|%d|%d|%s|595.99|13.2|%d|16|%d" % (
            name,
            smi_total,
            smi_free,
            cc,
            cell["gen"],
            width,
        )
    else:
        name = PROFILES[cell["profile"]].get("card") or AMD_CARDS[S]
        spec = "%s|%d|%d|0.0|0|0|%d|16|16" % (name, total, free, cell["gen"])
    return vendor, spec, total, free


def _scrub_env():
    for k in [
        k
        for k in os.environ
        if k.startswith(
            (
                "LLAMA_ARG_",
                "LLAMA_",
                "UNSLOTH_",
                "HF_",
                "HUGGING",
                "GGML_",
                "CUDA_",
                "HIP_",
                "ROCR_",
                "GPU_DEVICE",
            )
        )
    ]:
        os.environ.pop(k)


def _set_home(home):
    os.makedirs(home, exist_ok = True)
    os.environ["UNSLOTH_HOME"] = home
    os.environ["UNSLOTH_STUDIO_HOME"] = os.path.join(home, "studio")


def _set_tools(group, workdir):
    vendor, _os, *build = group.split("-")
    server, smidir = make_tools(os.path.join(workdir, "tools"), vendor, *build)
    global _TOOL_ROOT
    _TOOL_ROOT = os.path.realpath(os.path.join(workdir, "tools"))
    shutil.rmtree(os.path.join(_TOOL_ROOT, "outputs"), ignore_errors = True)
    if (
        os.environ.get("LAUNCH_PLAN_RELEASE", "0") not in ("", "0")
        and group in load_release()["systems"]
    ):
        make_release_tools(os.path.join(_TOOL_ROOT, "release"), group)
    os.environ.update(
        {
            "LLAMA_SERVER_PATH": server,
            "FAKE_VENDOR": vendor,
            "PATH": smidir + os.pathsep + "/usr/bin" + os.pathsep + "/bin",
        }
    )
    if vendor == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def _log_to(workdir):
    import logging
    logging.basicConfig(
        level = os.environ.get("LAUNCH_PLAN_LOG_LEVEL", "WARNING"),
        stream = open(os.path.join(workdir, "studio.log"), "w"),
        force = True,
    )
    if os.environ.get("LAUNCH_PLAN_LOG_LEVEL") == "INFO":
        from core.inference import llama_cpp as L
        _std = logging.getLogger("studio")
        L.logger.info = lambda msg, *a, **k: _std.info(str(msg) % a if a else str(msg))


def run_group(group, group_cells, models_dir, workdir, jobs):
    # Set after the scrub below, so it survives.
    extra_env = json.loads(os.environ.get("LAUNCH_PLAN_ENV") or "{}")
    _scrub_env()
    os.environ.update(extra_env)
    _set_home(os.path.join(workdir, "home"))
    _set_tools(group, workdir)
    studio = _import_studio(os.path.join(workdir, "home", "hf"))
    _log_to(workdir)
    _prime_headers(studio, models_dir, _files_of(group_cells))
    _pretend_system(group)
    _warm(group_cells, models_dir, workdir, studio)
    return _run_cells(group_cells, models_dir, workdir, jobs, studio)


def _pretend_system(group):
    """Fake the group's PC on a Mac: a chip query there opens Metal, and macOS ends any fork that does."""
    if sys.platform == "darwin":
        import platform

        platform.system = lambda: "Linux"
        platform.machine = lambda: "x86_64"
        sys.platform = "linux"
        os.sched_getaffinity = lambda _pid: set(range(os.cpu_count()))  # macOS has none
    if group.split("-")[1] == "win":
        sys.platform = "win32"


def _import_studio(hf_home):
    os.environ.update(
        {
            "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
            "UNSLOTH_NVIDIA_LIBRARY_PROBE": "0",
            "HF_HOME": hf_home,
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
        }
    )
    sys.modules["pynvml"] = None
    try:
        import torch
    except ImportError:
        torch = None
    import psutil

    if sys.path[0] != BACKEND:
        sys.path.insert(0, BACKEND)
    import utils.cuda_driver_prime as cdp

    cdp.prime_cuda_driver = lambda *a, **k: None
    from utils import host_memory as HM
    from core.inference import llama_cpp as L

    from core.inference import cpu_quota as CQ
    from utils.hardware import nvidia as NV
    from routes import inference as RI
    from models.inference import LoadRequest
    from utils.models.model_config import ModelConfig
    import filelock, huggingface_hub, gguf  # noqa: F401, E401 -- import as Linux before the platform patch

    try:
        import huggingface_hub.file_download, huggingface_hub.utils  # noqa: F401, E401
    except Exception:  # noqa: BLE001
        pass
    return (
        torch,
        psutil,
        HM,
        L,
        CQ,
        NV,
        RI,
        LoadRequest,
        ModelConfig,
        L.LlamaCppBackend,
    )


def _files_of(cells):
    roots = roots_of(cells)
    return [rel for rel in load_manifest()["files"] if _root(rel) in roots]


def _prime_headers(studio, models_dir, files):
    L, B = studio[3], studio[-1]
    # Parse fixture headers here: the audio.cpp probe memoises per file and forks inherit it.
    from core.inference import audio_cpp_models

    from utils.models import gguf_metadata
    from utils.native_parts import gguf_constants

    gguf_constants()
    studio[7](model_path = "model")
    # Fixtures are never rewritten, so freshly unpacked ones can be remembered.
    gguf_metadata._WALK_MEMO_SETTLE_NS = -(1 << 62)
    for rel in files:
        audio_cpp_models.read_local_header(os.path.join(models_dir, rel))
        gguf_metadata.read_gguf_general_metadata(os.path.join(models_dir, rel))
    logged = dict(L._GGUF_METADATA_LOGGED)
    probe = B(manages_processes = False)
    for rel in files:
        if rel.endswith(".gguf"):
            try:
                probe._read_gguf_metadata(os.path.join(models_dir, rel))
                probe._effective_chat_template(None)
            except Exception:  # noqa: BLE001
                pass
    L._GGUF_METADATA_LOGGED.clear()
    L._GGUF_METADATA_LOGGED.update(logged)


def _warm(group_cells, models_dir, workdir, studio):
    if len(group_cells) > 1 and os.environ.get("LAUNCH_PLAN_NO_WARM") != "1":
        names_file = os.path.join(workdir, "lazy_modules.json")
        before = set(sys.modules)
        pid = os.fork()
        if pid == 0:
            try:
                _run_cell(group_cells[0], models_dir, None, *studio)
            except BaseException:  # noqa: BLE001
                pass
            finally:
                with open(names_file, "w") as f:
                    json.dump(sorted(set(sys.modules) - before), f)
                os._exit(0)
        os.waitpid(pid, 0)
        import importlib

        try:
            with open(names_file) as f:
                lazy = json.load(f)
        except (OSError, ValueError):
            lazy = []
        for name in lazy:
            try:
                importlib.import_module(name)
            except BaseException:  # noqa: BLE001
                pass


def _fork_cell(cell, models_dir, out, studio):
    os.makedirs(os.path.dirname(out), exist_ok = True)
    pid = os.fork()
    if pid:
        return pid
    code = 0
    try:
        args = (cell, models_dir, out, *studio)
        from utils import binary_scan as _bs

        _bs.map_counts.clear()
        if os.environ.get("LAUNCH_PLAN_PROFILE"):
            import cProfile

            prof = cProfile.Profile()
            row = prof.runcall(_run_cell, *args)
            prof.dump_stats(out + ".prof")
        else:
            row = _run_cell(*args)
        row["scan_maps"] = dict(_bs.map_counts)
        with open(out, "w") as f:
            json.dump(row, f)
        _hand_over_patterns(out)
    except BaseException as e:  # noqa: BLE001
        import traceback
        with open(out, "w") as f:
            json.dump(
                {
                    "id": cell["id"],
                    "error": repr(e)[:800],
                    "tb": traceback.format_exc()[-3000:],
                },
                f,
            )
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def _hand_over_patterns(out):
    from utils.binary_scan import _plans

    new = [key[1:] for key in getattr(re, "_cache", ()) if key not in _KNOWN_PATTERNS]
    plans = [key for key in _plans if key not in _KNOWN_PATTERNS]
    if new or plans:
        with open(out + ".re", "wb") as f:
            pickle.dump((new, plans), f)


def _take_patterns(out):
    try:
        with open(out + ".re", "rb") as f:
            new, plans = pickle.load(f)
    except OSError:
        return
    from utils import binary_scan

    for pattern, flags in new:
        re.compile(pattern, flags)
    for kind, pattern, flags in plans:
        binary_scan._plan(kind, re.compile(pattern, flags))
    _KNOWN_PATTERNS.update(getattr(re, "_cache", ()), binary_scan._plans)


_KNOWN_PATTERNS = set()


def _cell_out(workdir, cell):
    return os.path.join(workdir, "cells", cell["id"].replace("|", "_") + ".json")


def _cell_row(
    workdir,
    cell,
    status = None,
    models = ("", ""),
):
    """models: the folder in the row, and the one to name instead."""
    try:
        with open(_cell_out(workdir, cell)) as f:
            text = f.read()
        return json.loads(text.replace(json.dumps(models[0])[1:-1], json.dumps(models[1])[1:-1]))
    except Exception as e:  # noqa: BLE001
        return {"id": cell["id"], "error": f"child died: {e!r} status={status}"}


def _progress(cell, t_start):
    if os.environ.get("LAUNCH_PLAN_PROGRESS"):
        print(f"{time.time() - t_start:6.1f}s {cell['id']}", file = sys.stderr, flush = True)


def _run_cells(group_cells, models_dir, workdir, jobs, studio):
    results = {}
    running = {}
    queue = list(group_cells)
    while queue or running:
        while queue and len(running) < jobs:
            cell = queue.pop(0)
            running[_fork_cell(cell, models_dir, _cell_out(workdir, cell), studio)] = (
                cell,
                time.time(),
            )
        pid, status = os.wait()
        cell, t_start = running.pop(pid)
        _progress(cell, t_start)
        results[cell["id"]] = _cell_row(workdir, cell, status)
    return results


class _EnvReads:
    """Names Studio reads from os.environ at import; a run changing one needs its own import."""

    def __enter__(self):
        import tqdm  # noqa: F401 -- reads every variable to find TQDM_*

        self.names = names = set()
        self.cls = cls = type(os.environ)
        self.real = real = cls.__getitem__

        def read(env, name):
            names.add(name)
            return real(env, name)

        cls.__getitem__ = read
        return names

    def __exit__(self, *exc):
        self.cls.__getitem__ = self.real


def _paths_under(home, modules):
    import pathlib

    out = []
    for module in modules:
        names = getattr(module, "__dict__", None)
        for name, value in list(names.items()) if isinstance(names, dict) else ():
            if isinstance(value, (str, pathlib.PurePath)):
                text = str(value)
                if text == home or text.startswith(home + os.sep):
                    out.append((names, name, value))
    return out


def _fork(fn, *args):
    pid = os.fork()
    if pid:
        return pid
    code = 1
    try:
        fn(*args)
        code = 0
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def _reap(pids, what):
    bad = [pid for pid in pids if os.waitpid(pid, 0)[1]]
    if bad:
        raise RuntimeError(f"{len(bad)} of {len(pids)} {what} failed")


# Module globals that are paths under the home. Finding them writes to every page of Studio, so once.
_HELD, _LOOKED_AT = [], set()


def _hold_paths(home):
    fresh = [(name, m) for name, m in list(sys.modules.items()) if name not in _LOOKED_AT]
    _LOOKED_AT.update(name for name, _ in fresh)
    _HELD.extend((names, name) for names, name, _ in _paths_under(home, [m for _, m in fresh]))


def _move_paths(old, new):
    _hold_paths(old)
    for names, name in _HELD:
        value = names.get(name)
        if str(value) == old or str(value).startswith(old + os.sep):
            names[name] = type(value)(new + str(value)[len(old) :])


def _move_home(old, new):
    _move_paths(old, new)
    _set_home(new)


def _lane(run, lane, models_dir, tokens, queue, studio):
    _move_home(os.path.join(run["workdir"], "home"), os.path.join(run["workdir"], f"home{lane}"))
    from storage import studio_db
    from utils import binary_scan

    studio_db.get_connection().close()
    re._MAXCACHE = 1 << 14  # so no inherited pattern is evicted
    _KNOWN_PATTERNS.update(getattr(re, "_cache", ()))
    _KNOWN_PATTERNS.update(binary_scan._plans)
    while True:
        token = os.read(tokens[0], 1)
        try:
            item = os.read(queue, 4)
            if not item:
                return
            cell = run["cells"][int.from_bytes(item, "little")]
            t_start = time.time()
            _, status = os.waitpid(
                _fork_cell(cell, models_dir, _cell_out(run["workdir"], cell), studio), 0
            )
            _progress(cell, t_start)
            _take_patterns(_cell_out(run["workdir"], cell))
            if not os.path.exists(_cell_out(run["workdir"], cell)):
                with open(_cell_out(run["workdir"], cell), "w") as f:
                    json.dump({"id": cell["id"], "error": f"child died: status={status}"}, f)
        finally:
            os.write(tokens[1], token)


def _serve_run(run, base_home, models_dir, jobs, tokens, studio):
    workdir, todo = run["workdir"], run["cells"]
    token = os.read(tokens[0], 1)
    try:
        for name in _HARNESS_ENV:
            os.environ.pop(name, None)
        os.environ.update({**run["harness_env"], **run["env"]})
        _move_home(base_home, os.path.join(workdir, "home"))
        _set_tools(run["group"], workdir)
        _log_to(workdir)
        _pretend_system(run["group"])
        _warm(todo, models_dir, workdir, studio)
        queue, fill = os.pipe()

        def start(lane):
            os.close(fill)
            _lane(run, lane, models_dir, tokens, queue, studio)

        pids = [_fork(start, lane) for lane in range(min(jobs, len(todo)))]
        os.close(queue)
    finally:
        os.write(tokens[1], token)
    for i in range(len(todo)):
        os.write(fill, i.to_bytes(4, "little"))
    os.close(fill)
    _reap(pids, "lanes")


def _import_for(env, root):
    _scrub_env()
    environ = dict(os.environ)
    os.environ.update(env)
    _set_home(os.path.join(root, "home"))
    with _EnvReads() as at_import:
        studio = _import_studio(os.path.join(root, "hf"))
    for name in env:
        os.environ.pop(name)
        if name in environ:
            os.environ[name] = environ[name]
    _hold_paths(root)
    return studio, at_import


_PRIMED = set()


def _own_models(spec, root, studio):
    """Models of the server itself: unpacked and read by the first plan that needs them."""
    models_dir = os.path.join(root, "models")
    cells = [cell for run in spec["runs"] for cell in run["cells"]]
    materialize(models_dir, cells)
    files = [rel for rel in _files_of(cells) if rel not in _PRIMED]
    if files:
        _prime_headers(studio, models_dir, files)
        _PRIMED.update(files)
        _hold_paths(root)
        # Collections in the forks then skip all of this and copy no page of it.
        gc.collect()
        gc.freeze()


def _plan(spec, root, env, at_import, studio):
    """Plan in a fork of the server, and note the runs left out: their environment must be set at import."""
    workdir, jobs = spec["workdir"], spec["jobs"]
    models_dir = spec["models"] or os.path.join(root, "models")
    PROFILES.update(spec["profiles"])
    base_home = os.path.join(workdir, "home")
    _move_paths(root, workdir)
    _set_home(base_home)
    os.environ["HF_HOME"] = os.path.join(workdir, "hf")
    runs = [
        run
        for run in spec["runs"]
        if all(run["env"].get(name) == env.get(name) for name in at_import & {*run["env"], *env})
    ]
    if runs and spec["models"]:
        _prime_headers(
            studio, models_dir, _files_of([cell for run in runs for cell in run["cells"]])
        )
    tokens = os.pipe()
    os.write(tokens[1], b"." * jobs)
    _reap(
        [
            _fork(_serve_run, run, base_home, models_dir, jobs, tokens, studio)
            for run in sorted(runs, key = lambda run: -len(run["cells"]))
        ],
        "launch plan runs",
    )
    with open(spec["left"], "w") as f:
        json.dump([run["name"] for run in spec["runs"] if run not in runs], f)


_IDLE_S = float(os.environ.get("LAUNCH_PLAN_IDLE_S") or 120)


def _readable(file, seconds):
    """poll(), as select() refuses file numbers from 1024."""
    poll = select.poll()
    poll.register(file, select.POLLIN)
    return bool(poll.poll(seconds * 1000))


def _logged_plan(log, *args):
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    _plan(*args)


def serve(root):
    """Import Studio once, then plan each spec named on stdin in a fork of its own."""
    # Not a child of the test process: tests look at those. Ends with its stdin.
    if os.fork():
        os._exit(0)
    asked, answers = os.dup(0), os.dup(1)
    log = os.open(os.path.join(root, "log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(log, 1)
    os.dup2(log, 2)
    state = None
    with open(asked, encoding = "utf-8") as requests:
        while _readable(requests, _IDLE_S):
            line = requests.readline()
            if not line:
                break
            with open(json.loads(line), encoding = "utf-8") as f:
                spec = json.load(f)
            if state is None:
                env = spec["runs"][0]["env"]
                studio, at_import = _import_for(env, root)
                state = root, env, at_import, studio
            if not spec["models"]:
                _own_models(spec, root, studio)
            pid = _fork(_logged_plan, spec["log"], spec, *state)
            os.write(answers, b"failed\n" if os.waitpid(pid, 0)[1] else b"done\n")
        else:
            os.write(answers, b"idle\n")
    # After an error the asking process reads the log, then removes the folder.
    shutil.rmtree(root, ignore_errors = True)


class _Server:
    """One imported Studio for all plans of this process whose environment is the same."""

    current = None

    def __init__(self, key):
        self.key = key
        self.root = os.path.realpath(tempfile.mkdtemp(prefix = "launch_plan_server_"))
        self.process = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--serve", self.root],
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            env = key[1],
            start_new_session = True,
        )
        self.process.wait()

    @staticmethod
    def environment():
        # Each run carries these itself.
        own = {"PYTEST_CURRENT_TEST", "LAUNCH_PLAN_ENV", "LAUNCH_PLAN_FILTER", *_HARNESS_ENV}
        return os.getcwd(), {k: v for k, v in os.environ.items() if k not in own}

    @classmethod
    def get(cls):
        key = cls.environment()
        if cls.current is not None and cls.current.key != key:
            cls.current.close()
        if cls.current is None:
            cls.current = cls(key)
        return cls.current

    def close(self, kill = False):
        if _Server.current is self:
            _Server.current = None
        if kill:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            shutil.rmtree(self.root, ignore_errors = True)
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except OSError:
                pass

    def ask(self, spec, timeout):
        """The answer, or "idle" where the server had ended before it read the question."""
        try:
            self.process.stdin.write(json.dumps(spec).encode() + b"\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            return "idle"
        if not _readable(self.process.stdout, timeout):
            raise subprocess.TimeoutExpired(self.process.args, timeout)
        return self.process.stdout.readline().decode().strip()

    @property
    def models(self):
        return os.path.join(self.root, "models")


def _tail(path):
    try:
        with open(path, encoding = "utf-8", errors = "replace") as f:
            return f.read()[-6000:]
    except OSError:
        return ""


def _ask_server(spec, log, timeout):
    server = None
    try:
        while True:
            server = _Server.get()
            answer = server.ask(spec, timeout)
            if answer != "idle":
                break
            server.close()
        if answer != "done":
            raise RuntimeError(
                "launch plans failed:\n" + _tail(os.path.join(server.root, "log")) + _tail(log)
            )
        return server
    except BaseException:
        # Its state is unknown now, and a fork of it may still plan.
        if server is not None:
            server.close(kill = True)
        raise


def _library_load_key(args, pa, kw):
    if pa or not isinstance(args, (list, tuple)) or str(args[0]) != sys.executable:
        return None
    if not any("ctypes.CDLL(sys.argv[1], os.RTLD_NOW)" in str(a) for a in args):
        return None
    library = str(args[-1])
    if not library.startswith(_TOOL_ROOT + os.sep) or kw.get("env") is None:
        return None
    st = os.stat(library)
    file = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    loader = sorted((k, v) for k, v in kw["env"].items() if k.startswith(("LD_", "GLIBC_")))
    rest = sorted((k, v) for k, v in kw.items() if k != "env")
    return repr(([str(a) for a in args], file, loader, rest))


@functools.lru_cache(maxsize = None)
def _fake_tool(exe):
    """answer() of a Python fake, which spares each plan several interpreter starts; None for a shell one."""
    path = exe + ".py" if os.path.exists(exe + ".py") else exe
    with open(path, "rb") as f:
        source = f.read()
    if not source.startswith(b"#!" + sys.executable.encode()):
        return None
    scope = {"__name__": "fake_tool", "__file__": path}
    exec(compile(source, path, "exec"), scope)
    return scope["answer"]


def _answer_here(exe, args, env, kw):
    import subprocess as sp

    caught = kw.get("capture_output") or (
        kw.get("stdout") == sp.PIPE and kw.get("stderr") == sp.PIPE
    )
    known = {"capture_output", "stdout", "stderr", "text", "encoding", "errors", "timeout", "check"}
    if not caught or not known.issuperset(kw):
        return None
    answer = _fake_tool(exe)
    if answer is None:
        return None
    out, err = [], []
    code = answer([str(a) for a in args[1:]], env, out.append, err.append)
    out, err = "".join(out), "".join(err)
    if not (kw.get("text") or kw.get("encoding") or kw.get("errors")):
        out, err = out.encode(), err.encode()
    if code and kw.get("check"):
        raise sp.CalledProcessError(code, args, out, err)
    return sp.CompletedProcess(args, code, out, err)


def _fake_tool_run(real_run, args, pa, kw):
    """Fake-tool output depends only on argv, kwargs and FAKE_* variables, so memoising is safe."""
    import subprocess as sp

    env = kw.get("env")
    env = os.environ if env is None else env
    key = _library_load_key(args, pa, kw)
    if key is None and isinstance(args, (list, tuple)) and args and not pa:
        exe = str(args[0])
        if os.sep not in exe:
            # Manual PATH lookup: shutil.which follows the spoofed sys.platform.
            dirs = str(env.get("PATH") or "").split(os.pathsep)
            hits = [os.path.join(d, exe) for d in dirs if d]
            exe = next((p for p in hits if os.path.isfile(p) and os.access(p, os.X_OK)), "")
        exe = os.path.realpath(exe) if exe else ""
        rest = {k: v for k, v in kw.items() if k != "env"}
        fakes = sorted((k, v) for k, v in env.items() if k.startswith("FAKE_"))
        if exe.startswith(_TOOL_ROOT + os.sep) and all(
            v is None or isinstance(v, (str, bytes, int, float, bool)) for v in rest.values()
        ):
            done = _answer_here(exe, args, env, rest)
            if done is not None:
                return done
            key = repr((exe, [str(a) for a in args], sorted(rest.items()), fakes))
    if key is None:
        return real_run(args, *pa, **kw)
    path = os.path.join(_TOOL_ROOT, "outputs", hashlib.sha256(key.encode()).hexdigest())
    try:
        with open(path, "rb") as f:
            k, rc, so, se = pickle.load(f)
        if k == key:
            return sp.CompletedProcess(args, rc, so, se)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError):
        pass
    r = real_run(args, *pa, **kw)
    os.makedirs(os.path.dirname(path), exist_ok = True)
    tmp = "%s.%d.%d" % (path, os.getpid(), threading.get_ident())
    with open(tmp, "wb") as f:
        pickle.dump((key, r.returncode, r.stdout, r.stderr), f)
    os.replace(tmp, path)
    return r


_TOOL_ROOT = ""


def _layout_memo(real):
    from core.inference.offload_layout import split_shard_paths
    def layout(
        path,
        *,
        all_shards = False,
        files = None,
    ):
        read = list(files) if files else (split_shard_paths(path) or [path])
        try:
            stats = [os.stat(p) for p in read]
        except OSError:
            return real(path, all_shards = all_shards, files = files)
        ids = [(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) for st in stats]
        key = repr((path, all_shards, files, ids))
        memo = os.path.join(
            _TOOL_ROOT, "outputs", "layout_" + hashlib.sha256(key.encode()).hexdigest()
        )
        try:
            with open(memo, "rb") as f:
                return pickle.load(f)
        except OSError:
            pass
        out = real(path, all_shards = all_shards, files = files)
        os.makedirs(os.path.dirname(memo), exist_ok = True)
        with open(f"{memo}.{os.getpid()}", "wb") as f:
            pickle.dump(out, f)
        os.replace(f.name, memo)
        return out

    return layout


def _hide_sidecars(
    cell,
    models_dir,
    out,
    profiles = None,
):
    """Hard-link before headers are read: header memos key on ctime."""
    prof = {**PROFILES, **(profiles or {})}[cell["profile"]]
    hide = prof["hide"]
    rel = load_manifest()["models"][cell["model"]]["weights"][0]
    root = rel.split("/")[0]
    src = os.path.join(models_dir, root)
    dst = os.path.join(
        os.path.dirname(out or models_dir), "hide_" + cell["id"].replace("|", "_"), root
    )

    def _hidden(name):
        return any(fnmatch.fnmatchcase(name, pat) for pat in hide)

    stem = re.sub(r"(-00001-of-\d+)?\.gguf$", "", rel.rsplit("/", 1)[1])

    def _renamed(name):
        own = prof.get("rename")
        return own + name[len(stem) :] if own and name.startswith(stem) else name

    for here, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if not _hidden(d)]
        target = os.path.join(dst, os.path.relpath(here, src))
        os.makedirs(target, exist_ok = True)
        for name in files:
            as_name = _renamed(name)
            if not _hidden(name) and not os.path.exists(os.path.join(target, as_name)):
                os.link(os.path.join(here, name), os.path.join(target, as_name))
    for more in prof.get("more_files", ()):  # of another model of the same runs
        target = os.path.join(dst, os.path.basename(more))
        if not os.path.exists(target):
            os.link(os.path.join(models_dir, more), target)
    q8 = os.path.join(dst, "mmproj-Q8_0.gguf")
    if prof.get("q8_mmproj") and not os.path.exists(q8):
        from _sparse_file import extend_sparse
        with open(q8, "wb") as f:
            extend_sparse(f, 640 * MIB)
    return os.path.join(os.path.dirname(dst), os.path.dirname(rel), _renamed(os.path.basename(rel)))


def _torch_device():
    from utils.hardware import get_device
    return get_device().value


def _run_cell(cell, models_dir, out, torch, psutil, HM, L, CQ, NV, RI, LoadRequest, ModelConfig, B):
    import collections
    import inspect
    import subprocess as sp

    vendor, spec, total, free = fake_gpu(cell)
    if PROFILES[cell["profile"]].get("no_card"):
        vendor, spec, total, free = "cpu", None, 0, 0
    if plans_release(cell):
        os.environ["LLAMA_SERVER_PATH"] = os.path.join(_TOOL_ROOT, "release", "llama-server")
    held = PROFILES[cell["profile"]].get("vram_used_mib", 0)
    if held:
        free -= held
        if spec:
            parts = spec.split("|")
            parts[2] = str(int(parts[2]) - held)
            spec = "|".join(parts)
    if spec:
        os.environ["FAKE_GPU"] = spec
    else:
        os.environ.pop("FAKE_GPU", None)
    if PROFILES[cell["profile"]].get("second_gpu"):
        os.environ["FAKE_GPU2"] = PROFILES[cell["profile"]]["second_gpu"]
    else:
        os.environ.pop("FAKE_GPU2", None)
    cpus = PROFILES[cell["profile"]].get("cpus", 16)
    phys = PROFILES[cell["profile"]].get("phys", 8)
    ram = int(PROFILES[cell["profile"]].get("ram_mib", cell["ram_gb"] * 1024)) * MIB
    avail = int(PROFILES[cell["profile"]].get("avail_mib", cell_avail_gb(cell) * 1024)) * MIB
    other_cache = PROFILES[cell["profile"]].get("other_cache_mib")
    if other_cache:
        L.LlamaCppBackend._other_sized_cache_mib = lambda self: other_cache
    if PROFILES[cell["profile"]].get("other_server"):
        L.LlamaCppBackend._other_servers_running = lambda self: True

    if torch is not None:
        if vendor == "cuda":
            name, cc = PROFILES[cell["profile"]].get("cuda_card") or CUDA_CARDS[cell["vram_gb"]]
            major, minor = map(int, cc.split("."))

            _g2 = (PROFILES[cell["profile"]].get("second_gpu") or "").split("|")

            class _Props:
                def __init__(s, i = 0):
                    if i:
                        s.name, s.total_memory = _g2[0], int(_g2[1]) * MIB
                        s.major, s.minor = map(int, _g2[3].split("."))
                        s.multi_processor_count, s.is_integrated = 40, False
                        s.uuid = "f4ce0000-0000-0000-0000-000000000001"
                        return
                    s.name, s.total_memory, s.major, s.minor = name, total * MIB, major, minor
                    s.multi_processor_count = 48
                    s.is_integrated = bool(PROFILES[cell["profile"]].get("integrated"))
                    s.uuid = "f4ce0000-0000-0000-0000-000000000000"

            fakes = dict(
                is_available = lambda: True,
                device_count = lambda: 2 if len(_g2) > 1 else 1,
                mem_get_info = lambda *x, **k: (int(_g2[2]) * MIB, int(_g2[1]) * MIB)
                if x and x[0]
                else (free * MIB, total * MIB),
                get_device_properties = lambda *x, **k: _Props(
                    int(getattr(x[0], "index", x[0]) or 0) if x else 0
                ),
                get_device_name = lambda *x, **k: name,
                get_device_capability = lambda *x, **k: (lambda p: (p.major, p.minor))(
                    _Props(int(x[0] or 0) if x else 0)
                ),
                init = lambda: None,
                is_initialized = lambda: False,
                synchronize = lambda *x, **k: None,
                empty_cache = lambda: None,
                current_device = lambda: 0,
                memory_allocated = lambda *x, **k: 0,
                memory_reserved = lambda *x, **k: 0,
            )
        else:
            fakes = dict(is_available = lambda: False, device_count = lambda: 0)
        for fn, v in fakes.items():
            setattr(torch.cuda, fn, v)
        if PROFILES[cell["profile"]].get("torch_xpu"):
            import types

            import utils.hardware.hardware as xpu_hw

            props = types.SimpleNamespace(
                name = "Intel(R) Arc(TM) Graphics", total_memory = total * MIB, device_id = 0x7D55
            )
            torch.xpu = types.SimpleNamespace(
                is_available = lambda: True,
                device_count = lambda: 1,
                current_device = lambda: 0,
                get_device_properties = lambda *x, **k: props,
                get_device_name = lambda *x, **k: props.name,
                mem_get_info = lambda *x, **k: (free * MIB, total * MIB),
                memory_allocated = lambda *x, **k: 0,
                memory_reserved = lambda *x, **k: 0,
                is_initialized = lambda: False,
                is_bf16_supported = lambda *x, **k: True,
                empty_cache = lambda: None,
            )
            xpu_hw.DEVICE = xpu_hw.DeviceType.XPU

    vm = collections.namedtuple(
        "svmem", "total available percent used free active inactive buffers cached shared slab"
    )
    psutil.virtual_memory = lambda: vm(
        ram, avail, 100.0 * (1 - avail / ram), ram - avail, avail, 0, 0, 0, 0, 0, 0
    )
    # "phys" counts the fast cores; "cores" all of them, where some are slower.
    cores_all = PROFILES[cell["profile"]].get("cores", phys)
    psutil.cpu_count = lambda logical = True: cpus if logical else cores_all
    os.cpu_count = lambda: cpus
    if hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda *_: set(range(cpus))
    for fn, val in (
        ("cgroup_memory_budgets", []),
        ("cgroup_headroom_mib", None),
        ("cgroup_limit_mib", None),
        ("system_available_mib", avail // MIB),
        ("system_total_mib", ram // MIB),
    ):
        if hasattr(HM, fn):
            setattr(HM, fn, (lambda v: (lambda *x, **k: v))(val))
    commit = PROFILES[cell["profile"]].get("commit_mib")
    if commit:
        # (available, limit) MiB of Windows commit.
        HM.windows_commit_mib = lambda *x, **k: tuple(commit)
        L._windows_host_commit_headroom_mib = lambda *x, **k: commit[0]
        if PROFILES[cell["profile"]].get("commit_unread_in_cut"):
            L._windows_host_commit_headroom_mib = lambda *x, **k: (
                None if getattr(L._commit_cut(), "mib", 0) else commit[0]
            )
    if "commit_over_mib" in PROFILES[cell["profile"]]:
        L._WINDOWS_COMMIT_CLEARLY_OVER_MIB = PROFILES[cell["profile"]]["commit_over_mib"]
    NV._nvidia_smi_executable = lambda: "nvidia-smi"
    if "link_reads_fail" in PROFILES[cell["profile"]]:
        # Link queries, counted from 1, that nvidia-smi does not answer.
        query, reads = NV.query_rows, itertools.count(1)
        failing = PROFILES[cell["profile"]]["link_reads_fail"]
        NV.query_rows = lambda fields, *x, **k: (
            None if "pcie.link" in fields and next(reads) in failing else query(fields, *x, **k)
        )
    if PROFILES[cell["profile"]].get("wsl"):
        L._is_wsl = lambda: True
    if vendor == "cuda":
        integrated = bool(PROFILES[cell["profile"]].get("integrated"))
        NV._query_cuda_device_info = lambda *x, **k: [
            (
                "00000000:01:00.0",
                integrated,
                total * MIB,
                (PROFILES[cell["profile"]].get("cuda_card") or CUDA_CARDS[cell["vram_gb"]])[0],
            )
        ]
        _cuda_free = PROFILES[cell["profile"]].get("cuda_free_mib", free)
        NV.get_cuda_free_mib = lambda *x, **k: [_cuda_free]
        NV.lone_cuda_sm_count = lambda: PROFILES[cell["profile"]].get("cuda_sm_count")
        if "cuda_free_mib" in PROFILES[cell["profile"]]:
            NV.get_mig_gpu_indices_or_none = lambda *x, **k: set()
        if PROFILES[cell["profile"]].get("second_gpu"):
            _h2 = PROFILES[cell["profile"]]["second_gpu"].split("|")
            _r1 = NV._query_cuda_device_info()
            NV._query_cuda_device_info = lambda *x, **k: _r1 + [
                ("00000000:02:00.0", False, int(_h2[1]) * MIB, _h2[0])
            ]
            _cuda_free2 = PROFILES[cell["profile"]].get("cuda_free2_mib", int(_h2[2]))
            NV.get_cuda_free_mib = lambda *x, **k: [_cuda_free, _cuda_free2]
            NV.get_cuda_card_speeds = lambda *x, **k: {
                i: CARD_SPEEDS[n] for i, n in enumerate((_r1[0][3], _h2[0])) if n in CARD_SPEEDS
            }
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            # A profile with its own mask keeps Studio's readers: a mask they cannot read hides every card.
            if "CUDA_VISIBLE_DEVICES" not in PROFILES[cell["profile"]].get("env", {}):
                B._active_gpu_visibility_mask = staticmethod(lambda: None)
                B._visible_devices_mask = staticmethod(lambda *_: None)
    else:
        NV._query_cuda_device_info = lambda *x, **k: []
        NV.get_cuda_free_mib = lambda *x, **k: []
    if vendor == "vulkan":
        rows = [
            dict(
                index = 0,
                free_mib = free,
                is_igpu = bool(PROFILES[cell["profile"]].get("igpu")),
                total_mib = total,
                name = PROFILES[cell["profile"]].get("card", "AMD Radeon 780M Graphics")
                if PROFILES[cell["profile"]].get("igpu")
                else PROFILES[cell["profile"]].get("card", AMD_CARDS[cell["vram_gb"]]),
                type_known = True,
                pci_id = "",
            )
        ]
        if PROFILES[cell["profile"]].get("vk_igpu"):
            _at, _name, _free = PROFILES[cell["profile"]]["vk_igpu"]
            rows.insert(
                _at, dict(rows[0], is_igpu = True, name = _name, free_mib = _free, total_mib = _free)
            )
            rows = [dict(row, index = i) for i, row in enumerate(rows)]
        B._run_vulkan_probe = staticmethod(lambda *x, **k: [dict(r) for r in rows])
        if PROFILES[cell["profile"]].get("first_start_fails"):

            def _probe_through_memo(binary = None):
                found = L._load_probe_memo_get("vulkan", binary)
                if found is None:
                    now_free = int(os.environ["FAKE_GPU"].split("|")[2])
                    found = [dict(r, free_mib = now_free) for r in rows]
                    L._load_probe_memo_put("vulkan", binary, found)
                return found

            B._run_vulkan_probe = staticmethod(_probe_through_memo)
    else:
        B._run_vulkan_probe = staticmethod(lambda *x, **k: [])

    growth = PROFILES[cell["profile"]].get("pagefile_growth")
    if growth is not None:
        held = PROFILES[cell["profile"]].get("pagefile_held", 0)
        below = PROFILES[cell["profile"]].get("pagefile_below", 0)
        L._windows_pagefile_state = lambda: L._WindowsPagefile(
            "system" if growth else "none",
            growth,
            False,
            held,
            "C:",
            below,
            PROFILES[cell["profile"]].get("pagefile_lock_held", 0),
            PROFILES[cell["profile"]].get("pagefile_lock_below", 0),
        )
    build = PROFILES[cell["profile"]].get("windows_build")
    if build is not None:
        L._windows_build = lambda: build
    wddm = PROFILES[cell["profile"]].get("wddm")
    if wddm:
        import utils.hardware.hardware as hw

        luid = 0x14D00
        record = {
            "name": "AMD Radeon",
            "dedicated_memory_bytes": wddm["own"] * MIB,
            "shared_memory_bytes": wddm.get("shared_total", 0) * MIB,
        }
        hw._windows_amd_adapter_records_by_luid = (
            lambda vendor_id_filter = 0x1002, *, distinguish_failure = False: (
                {luid: record} if vendor_id_filter == 0x1002 else {}
            )
        )
        hw._rocm_windows_perf_counter_vram_by_adapter = lambda counter = "Dedicated Usage": [
            (f"luid_0x00000000_0x{luid:08X}_phys_0", float(wddm[counter] * MIB))
        ]
        hw._windows_modified_ram_bytes = lambda: wddm.get("modified", 0) * MIB
        if "pagefile_growth" in wddm:
            L._windows_pagefile_state = lambda: L._WindowsPagefile(
                "system", wddm["pagefile_growth"]
            )
        hw._rocm_windows_adapter_memory_bytes = lambda _luid, names = (
            "Dedicated Usage",
            "Shared Usage",
        ): (sum(wddm[n] for n in names) * MIB)

    real_run = sp.run

    def guarded_run(args, *pa, **kw):
        # Child python probes for CUDA / HIP would see the real host, not the fake card.
        if (
            isinstance(args, (list, tuple))
            and args
            and str(args[0]) == sys.executable
            and "-c" in args
        ):
            code = str(args[list(args).index("-c") + 1])
            if any(t in code for t in ("cuda", "nvml", "torch", "hip")):
                return sp.CompletedProcess(
                    args, 1, "" if kw.get("text") or kw.get("encoding") else b"", ""
                )
        return _fake_tool_run(real_run, args, pa, kw)

    sp.run = guarded_run
    from core.inference import offload_layout as OL

    OL.layout_from_gguf = _layout_memo(OL.layout_from_gguf)
    halves = PROFILES[cell["profile"]].get("halves")

    def cores(
        *_x,
        halved = True,
        **_k,
    ):
        return halves if halves and halved else phys

    L._linux_math_core_count = cores
    if hasattr(L, "_halved_p_cores"):
        L._halved_p_cores.__defaults__ = (cores,)
    # The cells are x86 PCs without AMX, whatever machine plans them.
    L._cpu_repack_types = lambda env = None: L._REPACK_TYPES_X86
    CQ._cgroup_cpu_limit = lambda *x, **k: None
    L._cpu_quota = lambda *x, **k: None
    if hasattr(B, "_get_gpu_memory_nvml"):
        B._get_gpu_memory_nvml = staticmethod(lambda *x, **k: [])
    B._kill_orphaned_servers = staticmethod(lambda *x, **k: 0)
    B._wait_for_health = lambda self, *x, **k: True
    B._record_server_pid = classmethod(lambda cls, *x: None)
    B._clear_server_pid = classmethod(lambda cls, *x: None)

    caught = {}
    base_env = dict(os.environ)
    # LAUNCH_PLAN_TEXTONLY_RETRY: 1 forces the text-only retry; "nodraft" also fails its drafter.
    nodraft_mode = os.environ.get("LAUNCH_PLAN_TEXTONLY_RETRY") == "nodraft"
    retry_mode = nodraft_mode or os.environ.get("LAUNCH_PLAN_TEXTONLY_RETRY") == "1"
    in_start = []
    first_start = [True] if PROFILES[cell["profile"]].get("first_start_fails") else []
    if PROFILES[cell["profile"]].get("first_start_exits"):
        first_start = [True]

    class _PlanOnly(sp.Popen):
        def __init__(self, args, *pa, **kw):
            if (
                isinstance(args, (list, tuple))
                and args
                and str(args[0]).endswith("llama-server")
                and ("-m" in args or "--model" in args)
            ):
                env = kw.get("env") or {}
                pre = "retry_" if retry_mode and "argv" in caught else ""
                if pre and nodraft_mode and "retry_argv" in caught:
                    pre = "nodraft_"
                caught[pre + "argv"] = [str(x) for x in args]
                caught[pre + "env_added"] = {k: v for k, v in env.items() if base_env.get(k) != v}
                caught[pre + "env_removed"] = sorted(k for k in base_env if k not in env)
                if pre:
                    caught["retry_via_start"] = bool(in_start)
                fail = None
                if not pre and retry_mode and "--mmproj" in args:
                    fail = "clip: unknown projector type"
                elif pre == "retry_" and nodraft_mode:
                    fail = "loading draft model\\nfailed to create llama_context"
                if fail:
                    kw = {k: v for k, v in kw.items() if k != "cwd"}
                    super().__init__(
                        [sys.executable, "-c", f"print('{fail}'); raise SystemExit(1)"],
                        *pa,
                        **kw,
                    )
                    return
                says = PROFILES[cell["profile"]].get("first_start_prints")
                if says and "first_argv" not in caught:
                    caught["first_argv"] = caught["argv"]
                    kw = {k: v for k, v in kw.items() if k != "cwd"}
                    super().__init__(
                        [sys.executable, "-c", f"print({says!r}); raise SystemExit(1)"], *pa, **kw
                    )
                    return
                if first_start and first_start.pop():
                    kw = {k: v for k, v in kw.items() if k != "cwd"}
                    super().__init__([sys.executable, "-c", "raise SystemExit(1)"], *pa, **kw)
                    return
                _prof = PROFILES[cell["profile"]]
                if _prof.get("server_runs") or _prof.get("gpu_oom_restarts"):
                    kw = {k: v for k, v in kw.items() if k != "cwd"}
                    log = _prof.get("server_log", "")
                    super().__init__(
                        [
                            sys.executable,
                            "-c",
                            f"import time; print({log!r}, flush=True); time.sleep(60)",
                        ],
                        *pa,
                        **kw,
                    )
                    return
                raise SystemExit(0)
            super().__init__(args, *pa, **kw)

    sp.Popen = _PlanOnly
    L.subprocess.Popen = _PlanOnly
    server_log = PROFILES[cell["profile"]].get("server_log")
    if server_log:

        def _log_was_read(self, *x, **k):
            last = server_log.splitlines()[-1]
            deadline = time.monotonic() + 30
            while not any(last in line for line in list(self._stdout_lines)):
                assert time.monotonic() < deadline, "the server log never arrived"
                time.sleep(0.01)
            return True

        B._wait_for_health = _log_was_read
    if PROFILES[cell["profile"]].get("first_start_prints"):

        def _first_start_ends(self, *x, **k):
            self._process.wait(30)
            self._stdout_thread.join(30)
            return False

        B._wait_for_health = _first_start_ends
    if PROFILES[cell["profile"]].get("first_start_exits"):

        def _server_ended(self, *x, **k):
            self._process.wait(30)
            return False

        B._wait_for_health = _server_ended
    elif first_start:

        def _start_failed(self, *x, **k):
            self._kill_process()
            self._auto_tensor_launch_key = ("server", "model", None, None)
            os.environ.update(PROFILES[cell["profile"]].get("after_failed_env", {}))
            raise RuntimeError("the first start failed")

        B._wait_for_health = _start_failed
    if retry_mode:
        _start = B._start_llama_process

        def _start_flagged(self, *pa, **kw):
            in_start.append(1)
            try:
                return _start(self, *pa, **kw)
            finally:
                in_start.pop()

        def _first_launch_fails(self, *x, **k):
            if ("nodraft_argv" if nodraft_mode else "retry_argv") in caught:
                return True
            p = getattr(self, "_process", None)
            if p is not None:
                p.wait(10)
            t = getattr(self, "_stdout_thread", None)
            if t is not None:
                t.join(5)
            return False

        B._start_llama_process = _start_flagged
        B._wait_for_health = _first_launch_fails

    manifest = load_manifest()
    model_path = os.path.join(models_dir, manifest["models"][cell["model"]]["weights"][0])
    prof = PROFILES[cell["profile"]]
    if prof.get("hide"):
        model_path = _hide_sidecars(cell, models_dir, out)
    os.environ.update(prof.get("env", {}))
    for name, value in prof.get("constants", {}).items():
        setattr(L, name, value)
    if prof.get("prebuilt"):
        # Managed CUDA prebuilt with #501 (q8_0 KV decodes near f16).
        import utils.llama_cpp_freshness as _fresh
        _fresh.read_install_marker = lambda _binary = None: {
            "binary_repo": "unslothai/llama.cpp",
            "binary_release_tag": prof.get("release_tag", "b13171-mix-b01aa90"),
            "backend": "cuda",
            "supported_sms": [75, 80, 86, 89, 90, 100, 120],
        }
    if plans_release(cell):
        import utils.llama_cpp_freshness as _fresh

        # The release switches on CPU type, so fake one fixed PC.
        L._linux_x86_cpu_vendor = lambda *a, **k: "AuthenticAMD"
        L._cpu_has_avx512_vnni = lambda: True
        L._cpu_has_amx = lambda: False
        _marker = release_marker(cell)
        _fresh.read_install_marker = lambda _binary = None: dict(_marker)
        if _marker.get("rocm_gfx"):
            B._rocm_arch_by_physical_id = staticmethod(lambda: {0: _marker["rocm_gfx"]})
    if prof.get("help_extra"):
        os.environ["FAKE_HELP_EXTRA"] = HELP_EXTRA[prof["help_extra"]]
    if prof.get("qsa_rows"):
        L._llama_lib_has_qsa_kv_rows = lambda *a, **k: True
        B._installed_llama_cuda_sms = staticmethod(lambda *a, **k: frozenset({75, 80, 86, 89}))
    if prof.get("bigub_lib"):
        _bigub_reads = L._lib_reads_env
        _bigub_names = frozenset(
            {
                "LLAMA_QSA_COMPACT_ALLFIT",
                "LLAMA_INKLING_BANDED_CAUSAL_SEQS",
                "GGML_CUDA_MOE_REDUCE_INPLACE",
                *prof.get("bigub_extra", ()),
            }
        )
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _bigub_names or _bigub_reads(
            d, g, name, *a, **k
        )
        L._llama_lib_has_multi_seq_dense = lambda *a, **k: True
        L._llama_lib_has_banded_pos = lambda *a, **k: True
    if prof.get("lib_names"):
        _names_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: name in prof["lib_names"] or _names_reads(
            d, g, name, *a, **k
        )
        _names_has = L._lib_has_bytes
        L._lib_has_bytes = lambda d, g, mark, *a, **k: (
            mark.decode(errors = "replace") in prof["lib_names"] or _names_has(d, g, mark, *a, **k)
        )
    if prof.get("lib_without"):
        _reads_all = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: (
            name not in prof["lib_without"] and _reads_all(d, g, name, *a, **k)
        )
    if prof.get("ink_banded_lib"):
        _ink_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: (
            name in ("LLAMA_INKLING_BANDED_CAUSAL", "LLAMA_INKLING_ROCM_DENSE_NMIN")
            or _ink_reads(d, g, name, *a, **k)
        )
        for _probe in (
            "_gpu_lib_has_banded_quant_kv",
            "_llama_lib_has_multi_seq_dense",
            "_llama_lib_has_banded_pos",
        ):
            setattr(L, _probe, lambda *a, **k: True)
        L._moe_cache_borrows_compute = lambda *a, **k: prof["ink_banded_lib"] == "r15"
        B._installed_llama_cuda_sms = staticmethod(lambda *a, **k: frozenset({75, 80, 86, 89, 120}))
    if prof.get("lazyrd_lib"):
        _lazyrd_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: name in (
            "LLAMA_LAZY_LOOKAHEAD",
            "LLAMA_LAZY_READ_ONCE",
        ) or _lazyrd_reads(d, g, name, *a, **k)
    if prof.get("pin_oi_lib"):
        _oi_reads = L._lib_reads_env
        _oi_names = frozenset(row.env for row in L._PIN_OPT_INS) | {
            L._LM_GROW_FLOOR_ENV,
            L._CUDA_GRAPH_RESERVE_ENV,
        }
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _oi_names or _oi_reads(
            d, g, name, *a, **k
        )
        if hasattr(L, "_lib_has_bytes"):
            _oi_has = L._lib_has_bytes
            _oi_marks = (
                frozenset()
                if prof.get("pin_oi_no_markers")
                else frozenset(m for row in L._PIN_OPT_INS for m in getattr(row, "markers", ()))
            )
            if prof.get("pin_oi_no_keep"):
                _oi_marks -= {getattr(L, "_KV_LEND_KEEP_MARKER", None)}
            if prof.get("pin_oi_loop_fix"):
                _oi_marks |= {m for row in L._PIN_OPT_INS for m in getattr(row, "absent", ())}
            L._lib_has_bytes = lambda d, g, m, *a, **k: m in _oi_marks or _oi_has(d, g, m, *a, **k)
        L._linux_x86_cpu_vendor = lambda *a, **k: "AuthenticAMD"
        L._x86_64_linux_or_windows = lambda: True
        L._cpu_has_avx512_vnni = lambda: True
    if prof.get("keep_resident"):
        import utils.model_memory_settings as _memory
        _memory.get_keep_resident = lambda: True
    if prof.get("no_ram_reserve"):
        import utils.model_memory_settings as _memory
        _memory.get_no_ram_reserve = lambda: True
    if prof.get("hybrid_keep_lib") and hasattr(L, "_HYBRID_KEEP_ENV"):
        _hk_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: name == L._HYBRID_KEEP_ENV or _hk_reads(
            d, g, name, *a, **k
        )
    from core.inference import page_read_ahead

    page_read_ahead._drive_is_fast = lambda _path: not prof.get("hard_disk")
    if prof.get("no_lazy_mode"):
        _lz_caps = B.probe_server_capabilities
        B.probe_server_capabilities = staticmethod(
            lambda *a, **k: {**_lz_caps(*a, **k), "supports_lazy_mode": False}
        )
    if prof.get("cpu_quota"):
        L._cpu_quota = lambda *a, **k: prof["cpu_quota"]
    if prof.get("host_sync_lib"):
        L._is_wsl = lambda: False
        _hs_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: (
            (
                name == "GGML_CUDA_HOST_SYNC"
                and tuple(g) == L._GGML_GPU_LIB_GLOBS[prof["host_sync_lib"]]
            )
            or _hs_reads(d, g, name, *a, **k)
        )
    if prof.get("oom_headroom_mib"):
        B._gpu_oom_headroom_mib = lambda *x, **k: prof["oom_headroom_mib"]
    if prof.get("kvr_lib"):
        _reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: name == "GGML_CUDA_KV_RESIDENT" or _reads(
            d, g, name, *a, **k
        )
    try:
        from core.inference import llama_server_preempt as _kvpre
    except ImportError:
        _kvpre = None
    # LAUNCH_PLAN_KVRES_STUB=1: every server has the kvu-r15/final3 resident-window contract.
    _kvres_stub = prof.get("kvres_lib") or os.environ.get("LAUNCH_PLAN_KVRES_STUB") == "1"
    if (prof.get("preempt_lib") or _kvres_stub) and _kvpre is not None:
        _kvpre_stub = set(_kvpre.PREEMPT_RAM_MARKERS)
        if _kvres_stub:
            _kvpre_stub |= {
                *_kvpre.KV_RESIDENT_COMMON_MARKERS,
                *_kvpre.KV_RESIDENT_SERVER_MARKERS,
                *_kvpre.KV_RESIDENT_LIB_MARKERS,
            }
        if prof.get("rowfix_lib"):
            _kvpre_stub |= set(_kvpre.HYBRID_RESTORE_MARKERS)
        _kvpre_all = L._files_have_all
        L._files_have_all = lambda paths, m: set(m) <= _kvpre_stub or _kvpre_all(paths, m)
    # LAUNCH_PLAN_FIT_LADDER=1: llama.cpp's fit sizes the drafter, so --fit-target gets no reserve.
    if os.environ.get("LAUNCH_PLAN_FIT_LADDER") == "1":
        _ladder_real = L._fitter_has_marker
        L._fitter_has_marker = lambda b, m: m == L._FIT_LADDER_MARKERS or _ladder_real(b, m)
    # LAUNCH_PLAN_PREEMPT_FLIP=1: host RAM falls below the parking reserve after the first price.
    if os.environ.get("LAUNCH_PLAN_PREEMPT_FLIP") == "1" and hasattr(B, "_preempt_ram_for_launch"):
        _flip_real, _flip_calls = B._preempt_ram_for_launch, []

        def _flip(self, *a, **k):
            _flip_calls.append(1)
            return _flip_real(self, *a, **k) if len(_flip_calls) == 1 else 0

        B._preempt_ram_for_launch = _flip
    if prof.get("lm_reserve_lib"):
        _lm_reads = L._lib_reads_env
        _lm_names = frozenset(
            {
                "LLAMA_MTP_DRAFT_HEAD_VIEW",
                "LLAMA_MOE_LAYER_MAJOR_PARTIAL",
                "LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB",
                "LLAMA_MOE_LAYER_MAJOR_UNION",
                "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
                "LLAMA_MOE_LAYER_MAJOR_BATCH",
            }
        )
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _lm_names or _lm_reads(
            d, g, name, *a, **k
        )
    if prof.get("hip_auto_lib"):
        _ha_reads = L._lib_reads_env
        _ha_names = frozenset(
            {
                "GGML_ALLOC_CHECK_CHUNKS",
                "LLAMA_SHARE_COMPUTE_BUFFERS",
                "LLAMA_LM_HOST_FAST",
                "LLAMA_MOE_LAYER_MAJOR_GROW_MIB",
                "LLAMA_MOE_LAYER_MAJOR_UNION",
                "LLAMA_MOE_LAYER_MAJOR_BATCH",
            }
        )
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _ha_names or _ha_reads(
            d, g, name, *a, **k
        )
        _ha_marker = L._fitter_has_marker
        L._fitter_has_marker = lambda b, m: m == (
            b"draft shares compute buffers with target",
        ) or _ha_marker(b, m)
    if prof.get("hip_cpu_miss_lib") and hasattr(L, "_ROCM_CPU_MISS_LLAMA_STRINGS"):
        _cm_reads = L._lib_reads_env
        _cm_names = frozenset(L._ROCM_CPU_MISS_LLAMA_STRINGS) | frozenset(
            L._ROCM_CPU_MISS_HIP_STRINGS
        )
        if prof["hip_cpu_miss_lib"] == "nofix":
            _cm_names -= {"LLAMA_MOE_CPU_MISS_DEV_SHARE"}
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _cm_names or _cm_reads(
            d, g, name, *a, **k
        )
    if prof.get("hc_lib"):
        _hc_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: name in (
            "GGML_HIP_HC_PROMPT_FUSE",
            "GGML_CUDA_MOE_REDUCE_COL_GRID",
        ) or _hc_reads(d, g, name, *a, **k)
    if prof.get("ckpt_span_lib"):
        _span_reads = L._lib_reads_env
        L._lib_reads_env = lambda d, g, name, *a, **k: (
            name == "LLAMA_SERVER_CKPT_MIN_SPAN" or _span_reads(d, g, name, *a, **k)
        )
    if prof.get("prompt_kernel_lib") and hasattr(L, "_HIP_QWEN4_PROMPT_KERNELS"):
        _pk_reads = L._lib_reads_env
        _pk_names = frozenset(
            {
                *L._HIP_QWEN4_PROMPT_KERNELS,
                "GGML_HIP_PROMPT_GFX11",
                "GGML_HIP_HC_UPMIX",
                L._HIP_FA_256_GROUP_ENV,
                *(("GGML_HIP_FA_256_Q8",) if prof.get("q8_group_lib") else ()),
                "GGML_HIP_FA_512_GROUP",
                "LLAMA_SWA_KV_MAX",
                L._QSA_BIT_MASK_ENV,
                L._QSA_COMPACT_ALLFIT_ENV,
            }
        )
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _pk_names or _pk_reads(
            d, g, name, *a, **k
        )
    if prof.get("hip_fa_128_lib") and hasattr(L, "_HIP_FA_128_BANDED_ENV"):
        _fa_reads, _fa_has = L._lib_reads_env, L._lib_has_bytes
        _fa_names = (
            L._HIP_FA_128_BANDED_ENV,
            L._HIP_MOE_FFN_SITU_ENV,
            L._HIP_PROMPT_GFX11_ENV,
            L._HIP_MM_F32_ENV,
            L._INKLING2_CAUSAL_SEQS_ENV,
        )
        L._lib_reads_env = lambda d, g, name, *a, **k: name in _fa_names or _fa_reads(
            d, g, name, *a, **k
        )
        L._lib_has_bytes = lambda d, g, m, *a, **k: m == L._LLAMA_ROCM_BANDED_MARKER or _fa_has(
            d, g, m, *a, **k
        )
    if hasattr(B, "_amd_host_link_gbps"):
        B._amd_host_link_gbps = staticmethod(lambda *_a, **_k: prof.get("amd_link_gbps", 31.504))
    if prof.get("rocm_torch"):
        B._rocm_arch_by_physical_id = staticmethod(lambda: {0: prof["rocm_torch"]})
    if prof.get("rocm_answered"):
        B._rocm_classification_answered = staticmethod(lambda: True)
    if prof.get("chat_only"):
        B._rocm_arch_by_physical_id = staticmethod(lambda: {})
    if prof.get("rocm_igpu"):
        B._rocm_arch_by_physical_id = staticmethod(
            lambda: {0: prof["rocm_torch"], 1: prof["rocm_igpu"]}
        )
        B._rocm_unified_memory_gpu_ids = staticmethod(lambda: {1})
        # As installed by Studio, the package has code for the card, not the iGPU.
        B._installed_llama_gfx_archs = staticmethod(
            lambda binary = None: frozenset({"gfx1200", "gfx1201"})
        )
    if prof.get("fit_draft_lib"):
        L._fit_measures_borrowed_drafts = lambda _path: True
    if prof.get("image_cap_lib") and hasattr(L, "_build_caps_image_tokens"):
        L._build_caps_image_tokens = lambda *_a, **_k: True
    if prof.get("apu_pool_mib"):
        B._get_gpu_memory_torch = staticmethod(lambda *x, **k: [(0, *prof["apu_pool_mib"])])
        B._rocm_unified_memory_gpu_ids = staticmethod(lambda: {0})
        if prof.get("large_apu"):
            B._rocm_large_apu_gpu_ids = staticmethod(lambda: {0})
    if prof.get("uma_cap_lib") and hasattr(L, "_fitter_caps_unified_free"):
        L._fitter_caps_unified_free = lambda *a, **k: True
    if prof.get("nemochonk_rollback_lib"):
        L._llama_lib_has_nemochonk_rollback = lambda *a, **k: True
        L._llama_lib_has_nemochonk_mtp_fix = lambda *a, **k: True
    if prof.get("multi_seq_dense_lib"):
        L._llama_lib_has_multi_seq_dense = lambda *a, **k: True
    if prof.get("lm_reserve_auto_lib"):
        L._llama_lib_sizes_lm_reserve = lambda *a, **k: True
    _find = B._find_llama_server_binary
    _found = []

    def _find_memo(*, include_denied = False):
        asked = (include_denied, sys.platform, os.environ._data)
        for key, answer in _found:
            if key == asked:
                return answer
        key = (include_denied, sys.platform, dict(os.environ._data))
        _found.insert(0, (key, _find(include_denied = include_denied)))
        return _found[0][1]

    B._find_llama_server_binary = staticmethod(_find_memo)
    req_kw = dict(model_path = model_path, max_seq_length = prof.get("ctx", 0))
    if "kv" in prof:
        req_kw["cache_type_kv"] = prof["kv"]
    if "n_batch" in prof:
        req_kw["n_batch"] = prof["n_batch"]
    if "cache_ram" in prof:
        req_kw["cache_ram"] = prof["cache_ram"]
    if "n_ubatch" in prof:
        req_kw["n_ubatch"] = prof["n_ubatch"]
    if "n_parallel" in prof:
        req_kw["n_parallel"] = prof["n_parallel"]
    if "load_mode" in prof:
        req_kw["load_mode"] = prof["load_mode"]
    if prof.get("disable_vision"):
        req_kw["disable_vision"] = True
    if "spec" in prof:
        req_kw["speculative_type"] = prof["spec"]
    if "depth" in prof:
        req_kw["spec_draft_n_max"] = prof["depth"]
    if "open_chat_tokens" in prof:
        req_kw["open_chat_tokens"] = prof["open_chat_tokens"]
    request = LoadRequest(**req_kw)
    cfg_kw = dict(model_id = model_path, hf_token = None, owner_session = True, require_llama_server = True)
    csig = inspect.signature(ModelConfig.from_identifier).parameters
    config = ModelConfig.from_identifier(**{k: v for k, v in cfg_kw.items() if k in csig})

    class _Placement:
        requested_gpu_ids = prof.get("gpu_ids")
        resolved_gpu_ids = prof.get("gpu_ids")
        gpu_ids_are_vulkan_ordinals = False
        diffusion_kind = False

    npar = RI._resolve_parallel_slots(request, None)
    if request.n_parallel is None:
        npar = prof.get("server_slots", 4)  # mirrors run.py _PARALLEL_DEFAULT_PLAIN
    sig = inspect.signature(RI._resolve_gguf_load_intent).parameters
    kw = dict(
        native_grant_backed = False,
        chat_template_override = None,
        extra_args = (
            [a.replace("{dir}", os.path.dirname(model_path)) for a in prof["extra_args"]]
            if prof.get("extra_args")
            else None
        ),
        placement = _Placement(),
        n_parallel = npar,
    )
    intent = RI._resolve_gguf_load_intent(
        config, request, **{k: v for k, v in kw.items() if k in sig}
    )
    if prof.get("from_hub"):
        # A model picked by its Hub name: the load finds the files, the request names none of them.
        found = intent
        for name, path in {
            "_verified_cached_gguf": found.gguf_path,
            "_download_mmproj": found.mmproj_path,
            "_download_mtp": found.mtp_draft_path,
            "_download_dspark": found.dspark_draft_path,
            "_download_dflash": found.dflash_draft_path,
            "_download_companion_gguf": None,
        }.items():
            setattr(B, name, lambda self, *x, _path = path, **k: _path)
        intent = dataclasses.replace(
            intent,
            hf_repo = "org/model",
            gguf_path = None,
            mmproj_path = None,
            mtp_draft_path = None,
            dspark_draft_path = None,
            dflash_draft_path = None,
        )
    fetches = []
    _wants = B._auto_dflash_only_drafter_resident

    def _record(self, *x, **k):
        fetches.append(_wants(self, *x, **k))
        return fetches[-1]

    B._auto_dflash_only_drafter_resident = _record
    if prof.get("dflash_unasked"):
        B._dflash_fits_beside_ctx = lambda self, *x, **k: True
    backend = B()
    waits = []
    if "last_stop_s" in prof:
        backend._last_kill_monotonic = time.monotonic() - prof["last_stop_s"]
        _wait, _begin, _passes = B._wait_for_vram_settle, B._begin_load_warnings, []
        # A busy machine may need longer than Studio's few seconds between two passes or readings.
        L._VRAM_SETTLED_FOR_S = B._VRAM_SETTLE_WINDOW_S = 600.0

        def _waited(**kw):
            waits.append(len(_passes))
            return _wait(**{"max_wait": 600.0, **kw})

        def _next_pass(self):
            _passes.append(1)
            if len(_passes) == 2:
                os.environ.update(prof.get("second_pass_env", {}))
            return _begin(self)

        B._wait_for_vram_settle, B._begin_load_warnings = staticmethod(_waited), _next_pass
    err, restarts = None, []
    try:
        backend.load_model(intent)
        first = dict(caught)
        # Each time the server runs out of GPU memory and Studio starts it again.
        for _ in range(prof.get("gpu_oom_restarts", 0)):
            backend._process.kill()
            backend._process.wait()
            backend._healthy = False
            backend._note_gpu_oom_strike(intent, backend._process)
            with L._automatic_recovery_load():
                backend.load_model(intent)
            restarts.append((caught["argv"], caught["env_added"]))
        caught.update(first)
    except SystemExit:
        pass
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:600]
    started = None
    if prof.get("server_runs") or restarts:
        started = dict(
            reused = backend.adopt_load_intent_if_matched(intent),
            requested_n_ctx = backend.requested_n_ctx,
            cache_type_kv = backend.cache_type_kv,
            effective_cache_type_kv = backend.effective_cache_type_kv,
            cache_type_kv_auto_stepped = backend.cache_type_kv_auto_stepped,
            context_length = backend.context_length,
            max_context_length = backend.max_context_length,
            warning = backend.last_load_warning,
        )
        backend.unload_model()
    return dict(
        id = cell["id"],
        started = started,
        vram_waits = waits,
        cell = cell,
        argv = caught.get("argv"),
        restarts = restarts,
        env_added = caught.get("env_added"),
        torch_device = _torch_device(),
        env_removed = caught.get("env_removed"),
        droppable_load_mode = list(backend._fit_load_mode_flags),
        first_argv = caught.get("first_argv"),
        retry_argv = caught.get("retry_argv"),
        retry_env_added = caught.get("retry_env_added"),
        retry_via_start = caught.get("retry_via_start"),
        nodraft_argv = caught.get("nodraft_argv"),
        dflash_fetched = any(fetches),
        error = err,
        warning = getattr(backend, "last_load_warning", None),
        requested_spec_mode = getattr(backend, "_requested_spec_mode", None),
        spec_fallback_reason = getattr(backend, "_spec_fallback_reason", None),
        spec_mtp_dropped_for_cache = getattr(backend, "_spec_mtp_dropped_for_cache", None),
    )


_DROP = {"--alias", "--api-key-file", "--slot-save-path", "--port", "--video-ffmpeg-dir", "--host"}
_ENV_KEEP_PREFIX = ("LLAMA_", "GGML_", "UNSLOTH_LLAMA", "CUDA_", "HIP_", "ROCR_", "HSA_")


def normalize(argv, models_dir):
    out, i, a = [], 0, list(argv[1:])
    while i < len(a):
        t = a[i]
        if t in _DROP:
            i += 2
            continue
        if models_dir and models_dir in t:
            t = "@MODELS@" + t.split(models_dir, 1)[1].replace(os.sep, "/")
        elif "unsloth_chat_template_" in t:
            t = "@TEMPLATE@"
        out.append(t)
        i += 1
    return out


def flag(a, *names):
    """Last occurrence wins, as in llama.cpp; True for a bare flag."""
    hit = None
    for i, t in enumerate(a):
        if t in names:
            hit = a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("--") else True
    return hit


# ngram-mod match/min/max that a bare --spec-default turns on (llama.cpp common/arg.cpp).
SPEC_DEFAULT_NGRAM_MOD = {"match": "24", "min": "48", "max": "64"}


def spec_summary(a):
    st = flag(a, "--spec-type")
    kinds = [] if st in (None, "none") else st.replace("draft-", "").split(",")
    default = "--spec-default" in a
    ngram = default or "ngram-mod" in kinds
    kinds = [k for k in kinds if k != "ngram-mod"]
    out = []
    if ngram:
        absent = SPEC_DEFAULT_NGRAM_MOD if default else {}
        knobs = (
            str(flag(a, f"--spec-ngram-mod-n-{k}") or absent.get(k, "-"))
            for k in ("match", "min", "max")
        )
        out.append("ngram-mod:" + "/".join(knobs) + ("+default" if default else ""))
    if kinds:
        out.append(
            ",".join(kinds)
            + ":%s" % (flag(a, "--spec-draft-n-max") or "dflt")
            + ("+md" if flag(a, "-md", "--model-draft") else "")
        )
    return ",".join(out) or "none"


def summary(row, models_dir = None):
    if not row.get("argv"):
        return "NO LAUNCH " + (row.get("error") or "")[:120].replace("\n", " ")
    a = normalize(row["argv"], models_dir)
    spec = spec_summary(a)
    mmproj = flag(a, "--mmproj")
    parts = [
        "c=%s" % flag(a, "-c", "--ctx-size"),
        "np=%s" % flag(a, "--parallel", "-np"),
        "b=%s" % (flag(a, "-b", "--batch-size") or "-"),
        "ub=%s" % (flag(a, "-ub", "--ubatch-size") or "-"),
        "kv=%s/%s"
        % (flag(a, "--cache-type-k", "-ctk") or "-", flag(a, "--cache-type-v", "-ctv") or "-"),
        "fa=%s" % (flag(a, "--flash-attn", "-fa") or "-"),
        "spec=%s" % spec,
        "fit=%s" % (flag(a, "--fit") or "-"),
        "ft=%s" % (flag(a, "--fit-target") or "-"),
        "ngl=%s" % (flag(a, "-ngl", "--n-gpu-layers", "--gpu-layers") or "-"),
        "ncmoe=%s" % (flag(a, "--n-cpu-moe", "-ncmoe") or "-"),
        "moe=%s" % (flag(a, "--moe-cache-mib") or "-"),
        "share=%s" % (flag(a, "--moe-cache-cpu-share") or "-"),
        "cram=%s" % (flag(a, "--cache-ram") or "-"),
        "ckpt=%s" % (flag(a, "--ctx-checkpoints") or "-"),
        "load=%s" % (flag(a, "--load-mode") or "-"),
        "mmproj=%s" % (os.path.basename(mmproj) if isinstance(mmproj, str) else "-"),
    ]
    if "--no-repack" in a:
        parts.append("repack=off")
    if flag(a, "--image-max-tokens"):
        parts.append("img=%s" % flag(a, "--image-max-tokens"))
    if flag(a, "--kv-resident"):
        parts.append("kvr=%s" % flag(a, "--kv-resident"))
    if "--no-cache-idle-slots" in a:
        parts.append("idle=card")
    if spec.startswith("dspark") and isinstance(flag(a, "-md", "--model-draft"), str):
        parts.append("md=%s" % os.path.basename(flag(a, "-md", "--model-draft")))
    if flag(a, "-otd", "--override-tensor-draft", "--spec-draft-override-tensor"):
        parts.append(
            "otd=%s td=%s tbd=%s"
            % (
                flag(a, "-otd", "--override-tensor-draft", "--spec-draft-override-tensor"),
                flag(a, "-td", "--threads-draft", "--spec-draft-threads") or "-",
                flag(a, "-tbd", "--threads-batch-draft", "--spec-draft-threads-batch") or "-",
            )
        )
    env = {
        k: re.sub(
            r"^.*[\\/]home\d*[\\/](?=studio[\\/])", "@HOME@/", str(v)
        )  # the folder of this run
        for k, v in (row.get("env_added") or {}).items()
        if k.startswith(_ENV_KEEP_PREFIX) and k not in ("LD_LIBRARY_PATH",)
    }
    if env:
        parts.append("env=" + ",".join(f"{k}={v}" for k, v in sorted(env.items())))
    return " ".join(parts)


def golden_lines(results, models_dir = None):
    return ["%s  %s" % (cid, summary(results[cid], models_dir)) for cid in sorted(results)]


_HARNESS_ENV = (
    "LAUNCH_PLAN_TEXTONLY_RETRY",
    "LAUNCH_PLAN_KVRES_STUB",
    "LAUNCH_PLAN_PREEMPT_FLIP",
    "LAUNCH_PLAN_FIT_LADDER",
    "LAUNCH_PLAN_LOG_LEVEL",
    "LAUNCH_PLAN_RELEASE",
)


def needs_fork():
    if not hasattr(os, "fork"):
        import pytest
        pytest.skip(reason = "the launch-plan harness needs os.fork, which Windows does not have")


def needs_torch_for_shared_memory(profiles):
    """Studio asks PyTorch which NVIDIA chips share the PC's memory: without it these plan as ordinary cards."""
    # Run as a program (test_launch_plan_guard.py) it plans every cell: there a skip is a crash.
    if __name__ == "__main__" or importlib.util.find_spec("torch") is not None:
        return
    if any(p.get("integrated") for p in profiles):
        import pytest
        pytest.skip(reason = "launch plans of an NVIDIA chip with shared memory need PyTorch")


def run_plans(
    runs,
    models_dir,
    workdir,
    jobs,
    profiles = None,
    timeout = 1800,
):
    """Without a models_dir on disk the server plans its own models; the rows name models_dir either way."""
    needs_fork()
    every = {**PROFILES, **(profiles or {})}
    needs_torch_for_shared_memory(every[c["profile"]] for cs, *_ in runs for c in cs)
    hides = {c["id"] for cs, *_ in runs for c in cs if every[c["profile"]].get("hide")}
    # Hiding files links the others, which outdates what a process remembers of their headers.
    if hides and not os.path.isdir(models_dir):
        materialize(models_dir, [cell for cs, *_ in runs for cell in cs])
    private = os.path.isdir(models_dir)
    todo, parts = [], []
    for i, (run_cells, env, harness_env) in enumerate(runs):
        by_group = {}
        for cell in run_cells:
            by_group.setdefault(cell["group"], []).append(cell)
        parts.append([])
        for group, cs in by_group.items():
            name = group if len(runs) == 1 else f"{i}.{group}"
            run = dict(
                name = name,
                group = group,
                cells = cs,
                env = dict(env),
                harness_env = {k: harness_env[k] for k in _HARNESS_ENV if k in harness_env},
                workdir = os.path.join(workdir, name),
            )
            shutil.rmtree(os.path.join(run["workdir"], "cells"), ignore_errors = True)
            os.makedirs(run["workdir"], exist_ok = True)
            for cell in cs:
                if cell["id"] in hides:
                    _hide_sidecars(cell, models_dir, _cell_out(run["workdir"], cell), profiles)
            parts[-1].append(run)
            todo.append(run)
    served = {}
    while todo:
        spec = os.path.join(workdir, "runs.json")
        with open(spec, "w") as f:
            json.dump(
                dict(
                    runs = todo,
                    models = models_dir if private else None,
                    workdir = workdir,
                    jobs = jobs,
                    profiles = profiles or {},
                    left = spec + ".left",
                    log = spec + ".log",
                ),
                f,
            )
        server = _ask_server(spec, spec + ".log", timeout)
        with open(spec + ".left") as f:
            left = json.load(f)
        served.update({run["name"]: server.models for run in todo if run["name"] not in left})
        if len(left) == len(todo):
            # Studio was imported for another run's environment.
            server.close()
        todo = [run for run in todo if run["name"] in left]
    return [
        {
            cell["id"]: _cell_row(run["workdir"], cell, models = (served[run["name"]], models_dir))
            for run in part
            for cell in run["cells"]
        }
        for part in parts
    ]


def cell_from_id(cid):
    group, model, vram, gen, ram, profile = cid.split("|")
    return dict(
        id = cid,
        group = group,
        model = model,
        vram_gb = int(vram[1:]),
        gen = int(gen[1:]),
        ram_gb = int(ram[1:]),
        profile = profile,
    )


def usable_cpus(lo = 2, hi = 8):
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or lo
    return max(lo, min(hi, cpus))


def plan_variants(
    workdir,
    variants,
    profiles = None,
):
    workdir = str(workdir)
    models_dir = os.path.join(workdir, "models")
    runs = [
        ([cell_from_id(c) if isinstance(c, str) else c for c in cids], env, dict(*harness_env))
        for cids, env, *harness_env in variants
    ]
    own = re.compile(re.escape(workdir) + r"/(?!models/)[^/]+(/home)?[0-9]*")
    out = []
    for results in run_plans(runs, models_dir, workdir, usable_cpus(), profiles):
        out.append({})
        for cid, row in results.items():
            for key in ("env_added", "retry_env_added"):
                row[key] = {k: own.sub(r"<RUN>\1", str(v)) for k, v in (row.get(key) or {}).items()}
            assert row.get("argv"), (cid, row.get("error"), row.get("tb"))
            out[-1][cid] = (row, summary(row, models_dir), normalize(row["argv"], models_dir))
    return out


def run_matrix(
    jobs = None,
    only = None,
    workdir = None,
):
    jobs = jobs or max(1, os.cpu_count() or 1)
    own = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix = "launch_plan_")
    try:
        models_dir = os.path.join(workdir, "models")
        todo = [c for c in cells() if not only or only in c["id"]]
        env = json.loads(os.environ.get("LAUNCH_PLAN_ENV") or "{}")
        results = run_plans([(todo, env, os.environ)], models_dir, workdir, jobs)[0] if todo else {}
        return {"models_dir": models_dir, "results": results}
    finally:
        if own:
            shutil.rmtree(workdir, ignore_errors = True)


def run(args, env = None):
    """main() for a test: the same files and rows, planned by the Studio this process has imported."""
    kept = dict(os.environ)
    try:
        if env is not None:
            _set_environ(env)
        if "--group" not in args:
            return main(args)
        a = _parser().parse_args(args)
        with open(a.cells) as f:
            cs = json.load(f)
        extra_env = json.loads(os.environ.get("LAUNCH_PLAN_ENV") or "{}")
        rows = run_plans([(cs, extra_env, os.environ)], a.models, a.workdir, a.j or 1)[0]
        with open(os.path.join(a.workdir, "results.json"), "w") as f:
            json.dump(rows, f)
        return 0
    finally:
        _set_environ(kept)


def _set_environ(env):
    for name in os.environ.keys() - env.keys():
        del os.environ[name]
    os.environ.update(env)


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--regen", action = "store_true")
    ap.add_argument(
        "--release",
        action = "store_true",
        help = "plan with release.json, as golden.txt is (--regen always does); without it the libraries are stubs",
    )
    ap.add_argument("-j", type = int, default = None)
    ap.add_argument("--only")
    ap.add_argument("--group")
    ap.add_argument("--serve", help = "answer run_plans from this folder until stdin closes")
    ap.add_argument("--cells")
    ap.add_argument("--models")
    ap.add_argument("--workdir")
    ap.add_argument(
        "--root",
        help = "keep the unpacked fixtures and per-cell files here (default: a temp dir, removed)",
    )
    return ap


def main(args = None):
    a = _parser().parse_args(args)
    if a.serve:
        serve(a.serve)
        return 0
    if a.group:
        with open(a.cells) as f:
            cs = json.load(f)
        res = run_group(a.group, cs, a.models, a.workdir, a.j or 1)
        with open(os.path.join(a.workdir, "results.json"), "w") as f:
            json.dump(res, f)
        return 0
    if (a.release or a.regen) and not os.environ.get("LAUNCH_PLAN_REAL_LIBS"):
        # golden.txt must come from the stored release; --release keeps an env-chosen file.
        if a.regen or os.environ.get("LAUNCH_PLAN_RELEASE", "0") in ("", "0"):
            os.environ["LAUNCH_PLAN_RELEASE"] = "1"
    t0 = time.time()
    if a.root:
        os.makedirs(a.root, exist_ok = True)
    data = run_matrix(a.j, a.only, a.root)
    res = data["results"]
    for r in res.values():
        r["summary"] = summary(r, data["models_dir"])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(data, f, indent = 1)
    if a.regen:
        if a.only:
            raise SystemExit("--regen covers the whole matrix; drop --only")
        with open(GOLDEN, "w", encoding = "utf-8") as f:
            f.write(
                "# Studio launch plans per hardware cell. Regenerate: python studio/backend/tests/_launch_plan_harness.py --regen\n"
            )
            f.write("\n".join(golden_lines(res, data["models_dir"])) + "\n")
    bad = [cid for cid, r in res.items() if not r.get("argv")]
    print(f"{len(res)} cells in {time.time() - t0:.1f}s, {len(bad)} without a launch", flush = True)
    for cid in bad[:20]:
        print("  NO LAUNCH", cid, (res[cid].get("error") or "")[:300])
    return 0


if __name__ == "__main__":
    sys.exit(main())
