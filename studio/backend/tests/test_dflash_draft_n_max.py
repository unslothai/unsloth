# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter_launch_flags import _backend as _flags_backend  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _dflash_gguf(path: Path, block_size = 8) -> str:
    """A header-only GGUF v3 with general.architecture = dflash and, unless None, dflash.block_size."""
    kvs = [_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("dflash")]
    if block_size is not None:
        kvs.append(_gguf_str("dflash.block_size") + struct.pack("<II", 4, block_size))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return str(path)


def _depth(flags):
    return int(flags[flags.index("--spec-draft-n-max") + 1])


def _dflash_flags(
    monkeypatch,
    tmp_path,
    *,
    backend_kind,
    spilled = False,
    split = False,
    spec_draft_n_max = None,
    block_size = 8,
    amd_apu = False,
    adaptive = True,
    extra_args = None,
    n_parallel = 1,
):
    backend = _flags_backend(monkeypatch)
    caps = dict(backend.probe_server_capabilities("/fake/llama-server"))
    caps["supports_spec_draft_adaptive"] = adaptive
    monkeypatch.setattr(
        lc.LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls, binary = None: caps)
    )
    backend._architecture = "qwen4exp"
    backend._model_identifier = "org/qwen4-test-gguf"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: amd_apu)
    drafter = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf", block_size)
    flags = backend._build_speculative_flags(
        speculative_type = "dflash",
        spec_draft_n_max = spec_draft_n_max,
        extra_args = extra_args,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dflash_draft_path = drafter,
        spilled = spilled,
        split_across_gpus = split,
        n_parallel = n_parallel,
    )
    return backend, flags


def test_the_measured_depths():
    assert lc._DFLASH_DRAFT_N_MAX_RESIDENT_QWEN4 == {"cuda": 5, "unified": 5, "apu": 3, "metal": 5}
    # Other DFlash targets keep the earlier table: only Qwen4 was measured at 5.
    assert lc._DFLASH_DRAFT_N_MAX_RESIDENT == {"cuda": 3, "unified": 5, "apu": 3}
    assert lc._DFLASH_DRAFT_N_MAX_SPILLED == 3
    assert lc._DFLASH_DRAFT_N_MAX_SPLIT == 3
    assert lc._DFLASH_DRAFT_N_MAX_FALLBACK == 3
    assert lc._DFLASH_ADAPTIVE_BACKENDS == {"cuda"}
    assert lc._DFLASH_DRAFT_N_MAX_FIXED_QWEN4_CUDA == 3


@pytest.mark.parametrize(
    "backend_kind, amd_apu, spilled, expected",
    [
        ("cuda", False, False, 5),
        ("cuda", False, True, 3),
        ("unified", False, False, 5),
        ("unified", True, False, 3),
        ("unified", True, True, 3),
        ("vulkan", True, False, 3),
        ("rocm", False, False, 3),
        ("vulkan", False, False, 3),
        ("metal", False, False, 5),
        ("metal", False, True, 3),
        ("sycl", False, False, 3),
        ("rocm", False, True, 3),
    ],
)
def test_the_launch_drafts_the_class_depth(
    monkeypatch, tmp_path, backend_kind, amd_apu, spilled, expected
):
    backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = backend_kind, spilled = spilled, amd_apu = amd_apu
    )
    assert "draft-dflash" in flags
    assert _depth(flags) == expected
    assert backend._speculative_type == "draft-dflash"


@pytest.mark.parametrize("block_size, expected", [(4, 3), (2, 1), (8, 5), (16, 5), (None, 5)])
def test_the_depth_is_clamped_to_the_block(tmp_path, block_size, expected):
    drafter = _dflash_gguf(tmp_path / "dflash-x-Q8_0.gguf", block_size)
    assert (
        lc._dflash_default_draft_n_max(drafter, backend = "unified", spilled = False, qwen4 = True)
        == expected
    )


def test_the_clamp_reaches_the_launch(monkeypatch, tmp_path):
    _backend, flags = _dflash_flags(monkeypatch, tmp_path, backend_kind = "unified", block_size = 4)
    assert _depth(flags) == 3


def test_an_unreadable_drafter_keeps_the_class_depth(tmp_path):
    bad = tmp_path / "dflash-x-Q8_0.gguf"
    bad.write_bytes(b"not a gguf")
    assert lc._dflash_block_size(str(bad)) is None
    assert (
        lc._dflash_default_draft_n_max(
            str(bad), backend = "cuda", spilled = False, qwen4 = True, adaptive = True
        )
        == 5
    )
    assert lc._dflash_default_draft_n_max(str(bad), backend = "cuda", spilled = False, qwen4 = True) == 3
    assert lc._dflash_default_draft_n_max(str(bad), backend = "rocm", spilled = False, qwen4 = True) == 3
    assert lc._dflash_default_draft_n_max(None, backend = "unified", spilled = False, qwen4 = True) == 5


@pytest.mark.parametrize(
    "backend_kind, spilled, split, expected",
    [
        ("cuda", False, False, 5),
        ("cuda", True, False, 3),
        ("cuda", False, True, 3),
        ("cuda", True, True, 3),
        ("unified", False, True, 3),
        ("rocm", False, False, 3),
    ],
)
def test_resident_cuda_drafts_5_but_spills_and_splits_keep_3(
    monkeypatch, tmp_path, backend_kind, spilled, split, expected
):
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    _backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = backend_kind, spilled = spilled, split = split
    )
    assert _depth(flags) == expected


@pytest.mark.parametrize("spilled", [False, True])
def test_the_env_replaces_the_class_depth(monkeypatch, tmp_path, spilled):
    monkeypatch.setenv(lc._DFLASH_DRAFT_N_MAX_ENV, "4")
    _backend, flags = _dflash_flags(monkeypatch, tmp_path, backend_kind = "cuda", spilled = spilled)
    assert _depth(flags) == 4
    assert "--spec-draft-adaptive" not in flags


@pytest.mark.parametrize("raw", ["", "0", "-2", "five", "  "])
def test_a_bad_env_keeps_the_class_depth(monkeypatch, tmp_path, raw):
    monkeypatch.setenv(lc._DFLASH_DRAFT_N_MAX_ENV, raw)
    _backend, flags = _dflash_flags(monkeypatch, tmp_path, backend_kind = "cuda")
    assert _depth(flags) == 5
    assert flags.count("--spec-draft-adaptive") == 1


def test_a_user_depth_beats_the_env(monkeypatch, tmp_path):
    monkeypatch.setenv(lc._DFLASH_DRAFT_N_MAX_ENV, "4")
    _backend, flags = _dflash_flags(monkeypatch, tmp_path, backend_kind = "cuda", spec_draft_n_max = 2)
    assert _depth(flags) == 2
    assert "--spec-draft-adaptive" not in flags


def test_an_extras_depth_is_the_last_word_at_launch(monkeypatch, tmp_path):
    """llama.cpp takes the last --spec-draft-n-max: an extras depth lands after the resident default."""
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "dflash")
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "cuda")
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: False)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, spec_draft_n_max = None, **kw: 1024
    cmd = h.placement._launch(
        backend,
        gguf,
        speculative_type = "dflash",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
        model_identifier = "org/qwen4-test-gguf",
        extra_args = ["--spec-draft-n-max", "2"],
    )["cmd"]
    depths = [cmd[i + 1] for i, f in enumerate(cmd) if f == "--spec-draft-n-max"]
    assert depths and depths[-1] == "2"


def test_the_block_size_is_read_from_the_header(tmp_path):
    assert lc._dflash_block_size(_dflash_gguf(tmp_path / "dflash-x-Q8_0.gguf", 8)) == 8


@pytest.mark.parametrize(
    "backend_kind, amd_apu",
    [("cuda", False), ("unified", False), ("unified", True), ("vulkan", True), ("metal", False)],
)
def test_a_user_depth_wins(monkeypatch, tmp_path, backend_kind, amd_apu):
    _backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = backend_kind, spec_draft_n_max = 7, amd_apu = amd_apu
    )
    assert _depth(flags) == 7


@pytest.mark.parametrize(
    "kind, amd_apu, vulkan, expected",
    [
        ("unified", True, (), "apu"),
        ("unified", False, (), "unified"),
        ("rocm", True, (), "rocm"),
        ("vulkan", True, (), "vulkan"),
        ("vulkan", False, (("AMD Radeon RX 9070 XT", False),), "amd-vulkan"),
        ("vulkan", True, (("AMD Radeon(TM) 8060S Graphics", True),), "amd-vulkan"),
        ("vulkan", False, (("NVIDIA GeForce RTX 5090", False),), "vulkan"),
        ("vulkan", False, (("Intel(R) Arc(TM) B580", False),), "vulkan"),
        ("vulkan", False, (("AMD Radeon RX 9070 XT", False), ("Intel(R) Arc", False)), "vulkan"),
    ],
)
def test_the_dflash_backend_names_the_amd_gpus(monkeypatch, kind, amd_apu, vulkan, expected):
    backend = _flags_backend(monkeypatch)
    rows = [
        {"index": i, "name": name, "is_igpu": igpu, "type_known": True}
        for i, (name, igpu) in enumerate(vulkan)
    ]
    monkeypatch.setattr(lc.LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda _b = None: rows))
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: kind)
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: amd_apu)
    assert backend._dflash_draft_gpu_backend("/fake/llama-server") == expected
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") == kind


def test_an_amd_apu_keeps_the_old_qwen4_mtp_depth(monkeypatch):
    """#22210's deeper new-head depth is for discrete CUDA / ROCm only; "unified" and "vulkan" keep 2."""
    assert "unified" not in lc._QWEN4_NEW_HEAD_DEEPER_BACKENDS
    assert "vulkan" not in lc._QWEN4_NEW_HEAD_DEEPER_BACKENDS
    backend = _flags_backend(monkeypatch)
    backend._nextn_predict_layers = 1
    monkeypatch.setattr(lc, "_qwen4_mtp_head_updated", lambda path: True)
    for kind, deeper in (("unified", False), ("vulkan", False), ("rocm", True), ("cuda", True)):
        monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None, k = kind: k)
        assert (
            backend._qwen4_new_mtp_head(
                ["org/Qwen4-35B-A3B-GGUF"],
                "/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
                binary = "/fake/llama-server",
            )
            is deeper
        )
    assert lc._mtp_default_draft_n_max(True, ["org/Qwen4-35B-A3B-GGUF"], new_head = False) == 2


def test_mtp_loads_keep_the_mtp_rule(monkeypatch):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1  # an embedded MTP head
    called = []
    monkeypatch.setattr(lc, "_dflash_default_draft_n_max", lambda *a, **k: called.append(1) or 99)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "draft-mtp" in flags
    assert _depth(flags) == lc._QWEN4_MTP_DRAFT_N_MAX
    assert not called


def test_a_new_spec_plan_clears_the_gemma_cache_drop_marker(monkeypatch):
    # A stale marker keeps the depth compare on after a switch to Off, relaunching every Apply.
    backend = _flags_backend(monkeypatch)
    backend._spec_mtp_dropped_for_cache = True
    flags = backend._build_speculative_flags(
        speculative_type = "off",
        spec_draft_n_max = 3,
        extra_args = None,
        model_identifier = "org/gemma-4-test-gguf",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert flags == []
    assert backend._spec_mtp_dropped_for_cache is False


def test_cpu_only_keeps_the_mtp_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "cuda")
    flags = backend._build_speculative_flags(
        speculative_type = "dflash",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = False,
        binary = "/fake/llama-server",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
    )
    assert "draft-dflash" in flags
    assert _depth(flags) == lc._QWEN4_MTP_DRAFT_N_MAX


@pytest.mark.parametrize(
    "backend_kind, amd_apu, adaptive, expected",
    [
        ("cuda", False, True, 5),
        ("cuda", False, False, 3),
        ("unified", False, False, 5),
        ("unified", True, False, 3),
    ],
)
def test_the_fit_prices_the_dflash_depth(
    monkeypatch, tmp_path, backend_kind, amd_apu, adaptive, expected
):
    """load_model reserves the drafter at the depth the child drafts, not the MTP rule's 2."""
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "dflash")
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: amd_apu)
    priced = []

    def estimate(
        n_ctx,
        spec_draft_n_max = None,
        **kw,
    ):
        priced.append(spec_draft_n_max)
        return 1024

    backend._estimate_mtp_overhead_bytes = estimate
    backend.probe_server_capabilities = lambda _binary = None: {
        **h.CAPS,
        "supports_spec_draft_adaptive": adaptive,
    }
    cmd = h.placement._launch(
        backend,
        gguf,
        speculative_type = "dflash",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
        model_identifier = "org/qwen4-test-gguf",
    )["cmd"]
    assert "draft-dflash" in cmd
    assert priced and set(priced) == {expected}
    assert _depth(cmd) == expected


@pytest.mark.parametrize(
    "backend, spilled, split, expected",
    [
        ("cuda", False, False, 3),
        ("cuda", True, False, 3),
        ("cuda", False, True, 3),
        ("unified", False, False, 5),
        ("rocm", False, False, 3),
        ("apu", False, False, 3),
    ],
)
def test_other_dflash_targets_keep_the_earlier_depths(
    monkeypatch, backend, spilled, split, expected
):
    """Only Qwen4 was measured at 5: Flash-Next, Gemma and other DFlash drafters keep the pre-change table."""
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    assert (
        lc._dflash_default_draft_n_max(None, backend = backend, spilled = spilled, split = split)
        == expected
    )


def test_the_env_override_is_qwen4_only(monkeypatch):
    monkeypatch.setenv(lc._DFLASH_DRAFT_N_MAX_ENV, "6")
    assert lc._dflash_default_draft_n_max(None, backend = "cuda", spilled = False, qwen4 = True) == 6
    assert lc._dflash_default_draft_n_max(None, backend = "cuda", spilled = False) == 3


def test_a_non_qwen4_launch_drafts_3_on_resident_cuda(monkeypatch, tmp_path):
    monkeypatch.setattr(lc.LlamaCppBackend, "_is_qwen4_model", lambda self, model_path = None: False)
    _backend, flags = _dflash_flags(monkeypatch, tmp_path, backend_kind = "cuda", spilled = False)
    assert _depth(flags) == 3
    assert "--spec-draft-adaptive" not in flags


def test_the_env_depth_is_clamped_to_the_block(monkeypatch, tmp_path):
    """The env replaces the class default, so it gets the same block clamp (block 8 drafts at most 7)."""
    monkeypatch.setenv(lc._DFLASH_DRAFT_N_MAX_ENV, "12")
    drafter = _dflash_gguf(tmp_path / "dflash-x-Q8_0.gguf", 8)
    assert lc._dflash_default_draft_n_max(drafter, backend = "cuda", spilled = False, qwen4 = True) == 7


@pytest.mark.parametrize(
    "backend_kind, spilled, split, adaptive, depth, flagged",
    [
        ("cuda", False, False, True, 5, True),
        ("cuda", False, False, False, 3, False),
        ("cuda", True, False, True, 3, False),
        ("cuda", False, True, True, 3, False),
        ("unified", False, False, True, 5, False),
        ("rocm", False, False, True, 3, False),
    ],
)
def test_resident_cuda_drafts_5_only_adaptively(
    monkeypatch, tmp_path, backend_kind, spilled, split, adaptive, depth, flagged
):
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    _backend, flags = _dflash_flags(
        monkeypatch,
        tmp_path,
        backend_kind = backend_kind,
        spilled = spilled,
        split = split,
        adaptive = adaptive,
    )
    assert _depth(flags) == depth
    assert flags.count("--spec-draft-adaptive") == (1 if flagged else 0)


@pytest.mark.parametrize("n_parallel", [2, 4, -1])
def test_several_chat_slots_draft_a_fixed_depth(monkeypatch, tmp_path, n_parallel):
    """llama-server aborts when chats of one batch draft different depths, and -1 lets llama.cpp open 4 slots."""
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    _backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = "cuda", n_parallel = n_parallel
    )
    assert _depth(flags) == lc._DFLASH_DRAFT_N_MAX_FIXED_QWEN4_CUDA
    assert "--spec-draft-adaptive" not in flags


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")
def test_a_launch_with_dflash_picked_counts_the_slots_it_starts(tmp_path):
    """The RTX 4090 with a whole Qwen4: only the start with one chat slot keeps the adaptive depth."""
    import _launch_plan_harness as H

    cell = "cuda-linux|qwen4_35b_a3b_iq3xxs|v24|g4|r64|"
    adaptive = {"FAKE_HELP_EXTRA": "--spec-draft-adaptive          adaptive draft depth\n"}
    slots = {
        "one": {"n_parallel": 1},
        "four": {"n_parallel": 4},
        "extras_two": {"n_parallel": 1, "extra_args": ["--parallel", "2"]},
        "extras_one": {"n_parallel": 4, "extra_args": ["-np=1"]},
        "env_two": {"n_parallel": 1, "env": {"LLAMA_ARG_N_PARALLEL": "2"}},
    }
    profiles = {
        name: {"spec": "dflash", **row, "env": {**adaptive, **row.get("env", {})}}
        for name, row in slots.items()
    }
    [plans] = H.plan_variants(tmp_path, [([cell + name for name in slots], {})], profiles)
    got = {
        name: (_depth(plans[cell + name][2]), "--spec-draft-adaptive" in plans[cell + name][2])
        for name in slots
    }
    assert got == {
        "one": (5, True),
        "four": (3, False),
        "extras_two": (3, False),
        "extras_one": (5, True),
        "env_two": (5, True),  # Studio's own --parallel 1 beats the environment
    }


def test_extras_that_name_the_flag_are_not_duplicated(monkeypatch, tmp_path):
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    _backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = "cuda", extra_args = ["--spec-draft-adaptive"]
    )
    assert "--spec-draft-adaptive" not in flags


def test_an_extras_depth_keeps_the_draft_fixed(monkeypatch, tmp_path):
    monkeypatch.delenv(lc._DFLASH_DRAFT_N_MAX_ENV, raising = False)
    _backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = "cuda", extra_args = ["--spec-draft-n-max", "4"]
    )
    assert "--spec-draft-adaptive" not in flags


@pytest.mark.parametrize(
    "listed, returncode, expected", [(True, 0, True), (False, 0, False), (True, 1, False)]
)
def test_the_probe_reads_the_adaptive_flag_from_help(
    tmp_path, monkeypatch, listed, returncode, expected
):
    help_text = (
        "usage: llama-server [options]\n\n-m,    --model FNAME                    model path\n"
    )
    if listed:
        help_text += (
            "--spec-draft-adaptive                   DFlash2: choose the draft length per sequence in [2,\n"
            "                                        --spec-draft-n-max] from its recent acceptance (default:\n"
            "                                        disabled)\n"
        )
    binary = tmp_path / "llama-server"
    binary.write_text("")
    completed = subprocess.CompletedProcess(
        args = [str(binary), "--help"], returncode = returncode, stdout = help_text, stderr = ""
    )
    monkeypatch.setattr(lc.subprocess, "run", lambda *a, **k: completed)
    assert (
        lc.LlamaCppBackend.probe_server_capabilities(str(binary))["supports_spec_draft_adaptive"]
        is expected
    )


def _metal_launch(
    monkeypatch,
    tmp_path,
    *,
    spilled = False,
    backend_kind = "metal",
):
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._model_identifier = "org/qwen4-test-gguf"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    return backend._build_speculative_flags(
        speculative_type = "dflash",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = False,
        binary = "/fake/llama-server",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
        spilled = spilled,
    )


def test_metal_drafts_dflash_at_5_without_a_probed_gpu(monkeypatch, tmp_path):
    flags = _metal_launch(monkeypatch, tmp_path)
    assert "draft-dflash" in flags
    assert _depth(flags) == 5
    assert "--spec-draft-adaptive" not in flags


def test_a_spilled_metal_load_keeps_3(monkeypatch, tmp_path):
    assert _depth(_metal_launch(monkeypatch, tmp_path, spilled = True)) == 3


def test_metal_does_not_change_the_mtp_depth(monkeypatch, tmp_path):
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "metal")
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = False,
        binary = "/fake/llama-server",
    )
    if "--spec-draft-n-max" in flags:
        assert _depth(flags) == lc._QWEN4_MTP_DRAFT_N_MAX


@pytest.mark.parametrize("qwen4, expected", [(True, 5), (False, 3)])
def test_a_real_metal_load_launches_the_metal_dflash_depth(tmp_path, monkeypatch, qwen4, expected):
    """Full load_model on Metal with no GPU enumerated."""
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    drafter = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf")
    real_init = h.GgufLoadIntent.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("dflash_draft_path", drafter)
        kwargs.setdefault("speculative_type", "dflash")
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(h.GgufLoadIntent, "__init__", init)
    monkeypatch.setattr(
        h.LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {**h.CAPS, "supports_dflash": True}),
    )
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(h.LlamaCppBackend, "_is_qwen4_model", lambda self, model_path = None: qwen4)
    cmd = h.metal_guard._launch(
        tmp_path,
        monkeypatch,
        n_ctx = 0,
        backend = h.LlamaCppBackend(),
        real_fit = True,
        budget_bytes = 12 * 1024**3,
        wired_bytes = 12 * 1024**3,
        weights_bytes = 4 * 1024**3,
    )["cmd"]
    assert "draft-dflash" in cmd
    assert _depth(cmd) == expected


def test_a_spark_launches_muse_with_seven_only_where_there_is_room(monkeypatch, tmp_path):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "muse-glimmer"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "unified")
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: False)
    monkeypatch.setattr(backend, "_cuda_compute_caps", lambda: {0: 121})
    monkeypatch.setattr(lc, "_arm64_windows_or_linux", lambda: True)
    drafter = _dflash_gguf(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 16)
    for room, depth in ((True, 7), (False, 5)):
        flags = backend._build_speculative_flags(
            speculative_type = "dflash",
            spec_draft_n_max = None,
            extra_args = None,
            model_identifier = "unsloth/Muse-Glimmer-1.5-30B-GGUF",
            model_path = "/m/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            gpus = True,
            binary = "/fake/llama-server",
            dflash_draft_path = drafter,
            room_for_deeper_drafts = room,
        )
        assert _depth(flags) == depth
