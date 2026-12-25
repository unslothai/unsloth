# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where llama.cpp put a model's weights, and load progress that sees weights headed for VRAM."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.llama_cpp import (  # noqa: E402
    LlamaCppBackend,
    _extra_weight_file_bytes,
    _gguf_set_bytes,
    _log_shows_load_stages,
    parse_weight_placement,
)

# Gemma 4 26B A4B Q8_0 on a 24 GB RTX 3090 under --fit on (trimmed from a real llama-server log).
_MOE_SPILL_LOG = """\
0.00.997.437 I common_params_fit_impl: filling dense-only layers back-to-front:
0.01.282.617 I common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3090): 31 layers,   5550 MiB used,  18347 MiB free
0.02.623.039 I common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3090): 31 layers ( 8 overflowing),  22815 MiB used,   1082 MiB free
0.02.623.041 I common_fit_params: successfully fit params to free device memory
0.03.897.106 I load_tensors: offloading output layer to GPU
0.03.897.109 I load_tensors: offloading 29 repeating layers to GPU
0.03.897.109 I load_tensors: offloaded 31/31 layers to GPU
0.03.897.113 I load_tensors:        CUDA0 model buffer size = 20709.15 MiB
0.03.897.113 I load_tensors:    CUDA_Host model buffer size =  5639.40 MiB
0.23.263.171 I llama_kv_cache:      CUDA0 KV buffer size =   160.00 MiB
""".splitlines()


def test_moe_spill_is_read_from_fit_not_from_the_layer_count():
    assert parse_weight_placement(_MOE_SPILL_LOG) == {
        "gpu_mib": 20709.2,
        "host_mib": 5639.4,
        "host_mapped_mib": 0.0,
        "disk_table_mib": 0.0,
        "overflow_layers": 7,
        "all_experts_in_ram": False,
        "expert_cache_mib": None,
    }


def test_dense_model_fully_on_gpu():
    lines = [
        "0.00.365.476 I load_tensors: offloaded 41/41 layers to GPU",
        "0.00.365.484 I load_tensors:        CUDA0 model buffer size =  8161.75 MiB",
        "0.00.365.484 I load_tensors:    CUDA_Host model buffer size =   417.30 MiB",
    ]
    assert parse_weight_placement(lines) == {
        "gpu_mib": 8161.8,
        "host_mib": 417.3,
        "host_mapped_mib": 0.0,
        "disk_table_mib": 0.0,
        "overflow_layers": None,
        "all_experts_in_ram": False,
        "expert_cache_mib": None,
    }


def test_dry_run_and_drafter_blocks_do_not_count():
    lines = [
        # --fit's no-alloc pass logs the same block with nothing allocated.
        "I load_tensors: offloaded 31/31 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size =     0.00 MiB",
        "I load_tensors:    CUDA_Host model buffer size =     0.00 MiB",
        "I load_tensors: offloaded 31/31 layers to GPU",
        "I load_tensors:   CPU_Mapped model buffer size = 13986.81 MiB",
        "I load_tensors:        CUDA0 model buffer size = 13258.54 MiB",
        # A drafter logs its own, smaller block after the main model.
        "I load_tensors: offloaded 3/3 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size =   600.00 MiB",
    ]
    # A drafter can also be DEEPER than its target (Gemma 4 E2B, 35 layers, for 26B A4B, 30): still the main model.
    deeper = lines + [
        "I load_tensors: offloaded 36/36 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size =  2000.00 MiB",
    ]
    assert parse_weight_placement(deeper)["gpu_mib"] == 13258.5
    assert parse_weight_placement(lines) == {
        "gpu_mib": 13258.5,
        "host_mib": 13986.8,
        "host_mapped_mib": 13986.8,
        "disk_table_mib": 0.0,
        "overflow_layers": None,
        "all_experts_in_ram": False,
        "expert_cache_mib": None,
    }


def test_multi_gpu_extra_layer_overflows_to_the_next_gpu_not_ram():
    lines = [
        "I common_params_fit_impl: filling dense-only layers back-to-front:",
        "I common_params_fit_impl: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:",
        # Device 0 took one extra partial layer; it overflows into CUDA1, not into RAM.
        "I common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part, overflow_type)=(20, 1, GATE), id_dense_start=1",
        "I common_params_fit_impl:   - CUDA0 (A): 20 layers ( 1 overflowing),  23000 MiB used,   900 MiB free",
        "I common_params_fit_impl:   - CUDA1 (B): 11 layers ( 4 overflowing),  15000 MiB used,   800 MiB free",
        "I load_tensors: offloaded 31/31 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size = 20000.00 MiB",
        "I load_tensors:        CUDA1 model buffer size = 12000.00 MiB",
        "I load_tensors:          CPU model buffer size =  4000.00 MiB",
    ]
    out = parse_weight_placement(lines)
    # CUDA1's 4 partial slots end at the output layer, which spills nothing.
    assert (out["gpu_mib"], out["host_mib"], out["overflow_layers"]) == (32000.0, 4000.0, 3)


def test_moe_fit_that_stops_after_the_dense_only_fill_has_every_gpu_layer_spilled():
    """The dense-only lines carry no count, but every GPU layer there holds dense weights only."""
    lines = [
        "I common_params_fit_impl: filling dense-only layers back-to-front:",
        "I common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 5060 Ti): 60 layers,  15000 MiB used,    900 MiB free",
        "I load_tensors: offloaded 60/95 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size = 14000.00 MiB",
        "I load_tensors:    CUDA_Host model buffer size = 120000.00 MiB",
    ]
    # One device, so it is also the last: its output layer carries no experts.
    # 60 slots, 59 partial; the last partial slot is the output layer and the first layer stays full.
    assert parse_weight_placement(lines)["overflow_layers"] == 58
    dense = [line.replace("dense-only layers", "dense layers") for line in lines]
    assert parse_weight_placement(dense)["overflow_layers"] == 0, "a dense model's layers are full"


def test_moe_cache_auto_puts_every_expert_in_ram():
    lines = [
        "I common_params_fit_impl: moe cache auto: all routed experts in host RAM, cache 6144 MiB (margin 1024 MiB)",
        "I common_fit_params: successfully fit params to free device memory",
        "I load_tensors: offloaded 31/31 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size =  3900.00 MiB",
        "I load_tensors:    CUDA_Host model buffer size = 22400.00 MiB",
    ]
    out = parse_weight_placement(lines)
    assert out["all_experts_in_ram"] is True
    assert out["expert_cache_mib"] == 6144.0
    assert (
        out["overflow_layers"] is None
    ), "no per-device line on this path; the backend supplies the MoE layer count"


def test_cpu_repack_buffers_count_as_ram_and_remote_buffers_parse():
    lines = [
        "I load_tensors: offloaded 0/49 layers to GPU",
        "I load_tensors:          AMX model buffer size =  9000.00 MiB",
        "I load_tensors:   CPU_Mapped model buffer size =   500.00 MiB",
        "I load_tensors: RPC0[192.168.1.2:50052] model buffer size =  1000.00 MiB",
    ]
    out = parse_weight_placement(lines)
    assert (out["gpu_mib"], out["host_mib"]) == (1000.0, 9500.0)


def test_no_buffer_lines_means_nothing_to_report():
    assert parse_weight_placement(["I srv load_model: loading model"]) is None


def test_a_cpu_only_build_reports_its_ram_placement():
    # llama.cpp prints "offloaded N/M layers" only when the build supports GPU offload.
    lines = [
        "load_tensors:   CPU_Mapped model buffer size = 21000.0 MiB",
        "load_tensors:          CPU model buffer size =     0.6 MiB",
        "llama_context: n_ctx = 4096",
        # A drafter's buffers after other lines are its own block, not the main model's.
        "load_tensors:   CPU_Mapped model buffer size =   500.0 MiB",
    ]
    placement = parse_weight_placement(lines)
    assert placement is not None
    assert (placement["gpu_mib"], placement["host_mib"]) == (0.0, 21000.6)
    assert placement["overflow_layers"] is None


def test_projector_and_drafter_on_the_command_line_count_toward_the_load(tmp_path):
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"x" * 1000)
    drafter = tmp_path / "draft.gguf"
    drafter.write_bytes(b"x" * 300)
    argv = [
        "llama-server",
        "-m",
        "model.gguf",
        "--mmproj",
        str(projector),
        "-md",
        str(drafter),
        "--port",
        "1",
    ]
    assert _extra_weight_file_bytes(argv) == 1300
    assert _extra_weight_file_bytes(None) == 0
    assert (
        _extra_weight_file_bytes(["llama-server", "--mmproj", str(tmp_path / "missing.gguf")]) == 0
    )


def test_a_split_drafter_counts_every_shard(tmp_path):
    # llama-server opens a split drafter's siblings from the named first shard.
    for index in (1, 2, 3):
        (tmp_path / f"Model-Q4_K_M-MTP-{index:05d}-of-00003.gguf").write_bytes(b"x" * 100)
    # The main model's set in the same folder, whose prefix the drafter's starts with, is not the drafter's.
    for index in (1, 2):
        (tmp_path / f"Model-Q4_K_M-{index:05d}-of-00002.gguf").write_bytes(b"x" * 7)
    # Nor is a stale set under the same prefix with another shard count.
    for index in (1, 2, 3, 4):
        (tmp_path / f"Model-Q4_K_M-MTP-{index:05d}-of-00004.gguf").write_bytes(b"x" * 1000)
    argv = ["llama-server", "-md", str(tmp_path / "Model-Q4_K_M-MTP-00001-of-00003.gguf")]
    assert _extra_weight_file_bytes(argv) == 300
    assert _gguf_set_bytes(tmp_path / "Model-Q4_K_M-00001-of-00002.gguf") == 14


def test_companions_picked_by_the_launch_env_count_too(tmp_path):
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"x" * 1000)
    drafter = tmp_path / "draft.gguf"
    drafter.write_bytes(b"x" * 300)
    argv = ["llama-server", "-m", "model.gguf"]
    env = {"LLAMA_ARG_MMPROJ": str(projector), "LLAMA_ARG_SPEC_DRAFT_MODEL": str(drafter)}
    assert _extra_weight_file_bytes(argv, env) == 1300
    # Pre-b8955 drafter spelling.
    assert _extra_weight_file_bytes(argv, {"LLAMA_ARG_MODEL_DRAFT": str(drafter)}) == 300
    # argv overrides the env, as in arg.cpp; a Hugging Face repo is not a local file.
    other = tmp_path / "mmproj-BF16.gguf"
    other.write_bytes(b"x" * 50)
    assert _extra_weight_file_bytes(argv + ["--mmproj", str(other)], env) == 350
    assert _extra_weight_file_bytes(argv, {"LLAMA_ARG_SPEC_DRAFT_HF_REPO": "org/draft"}) == 0


def test_adapters_on_the_command_line_count_toward_the_load(tmp_path, monkeypatch):
    lora = tmp_path / "lora.gguf"
    lora.write_bytes(b"x" * 400)
    (tmp_path / "vector.gguf").write_bytes(b"x" * 20)
    # Relative: upstream splits FNAME:SCALE on every ':', so a drive-lettered path is its own error.
    monkeypatch.chdir(tmp_path)
    argv = ["llama-server", "-m", "model.gguf", "--lora", str(lora)]
    assert _extra_weight_file_bytes(argv + ["--control-vector-scaled", "vector.gguf:0.5"]) == 420


def test_load_progress_sizes_companions_from_the_env_its_process_got(tmp_path, monkeypatch):
    inst = _fake_load(tmp_path, 1000)
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"x" * 1000)
    monkeypatch.setattr(LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: None))
    monkeypatch.setattr(LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: 500))
    inst._process_env = (inst._process, {"LLAMA_ARG_MMPROJ": str(projector)})
    assert inst.load_progress()["bytes_total"] == 2000
    # An env recorded for an earlier process does not describe this one.
    inst._process_env = (object(), {"LLAMA_ARG_MMPROJ": str(projector)})
    assert inst.load_progress()["bytes_total"] == 1000


@pytest.mark.skipif(not Path("/proc").exists(), reason = "live /proc test is Linux-only")
def test_load_progress_follows_bytes_read_when_rss_stays_flat(tmp_path):
    """A server that streams its weights to VRAM reads every byte but keeps little resident:
    progress must follow the reads (it froze at the RSS share before)."""
    weights = tmp_path / "model.gguf"
    weights.write_bytes(os.urandom(64 * 1024 * 1024))
    script = tmp_path / "reader.py"
    script.write_text(
        "import sys, time\n"
        "with open(sys.argv[1], 'rb') as f:\n"
        "    while f.read(1 << 20):\n"
        "        pass\n"
        "print('read', flush=True)\n"
        "time.sleep(10)\n"
    )
    proc = subprocess.Popen([sys.executable, str(script), str(weights)], stdout = subprocess.PIPE)
    try:
        assert proc.stdout.readline().strip() == b"read"
        inst = LlamaCppBackend.__new__(LlamaCppBackend)
        inst._process = proc
        inst._gguf_path = str(weights)
        inst._healthy = False
        rss = LlamaCppBackend._read_rss_bytes(proc.pid)
        assert rss is not None and rss < 64 * 1024 * 1024, "the reader never holds the file"
        out = inst.load_progress()
        assert out is not None
        assert out["bytes_total"] == 64 * 1024 * 1024
        assert out["fraction"] == 1.0, out
    finally:
        proc.kill()
        proc.wait(timeout = 5)


def _fake_load(tmp_path, size):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"\0" * size)
    inst = LlamaCppBackend.__new__(LlamaCppBackend)
    inst._process = type("P", (), {"pid": 4242, "args": []})()
    inst._gguf_path = str(weights)
    inst._healthy = False
    return inst


def test_windows_load_progress_follows_bytes_read_alone(tmp_path, monkeypatch):
    """A Windows working set takes in the buffers llama.cpp allocates before reading a byte (DevLab:
    9.1 of 9.0 GB a second into the load, reads still at 0.01 GB), so only the read counter counts."""
    inst = _fake_load(tmp_path, 1000)
    monkeypatch.setattr(LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: None))
    monkeypatch.setattr(LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: 250))
    assert inst.load_progress()["fraction"] == 0.25


def test_linux_rss_term_leaves_out_the_pinned_weight_buffer():
    """With --load-mode none, CUDA's pinned weights count in VmRSS; only RssFile is paged in."""
    status = "VmRSS:\t6390000 kB\nRssAnon:\t250000 kB\nRssFile:\t150000 kB\nRssShmem:\t5990000 kB\n"
    with patch("builtins.open", side_effect = lambda *a, **kw: io.StringIO(status)):
        assert LlamaCppBackend._read_rss_bytes(4242) == 150000 * 1024
    # A kernel without the split (before 4.5) still gives VmRSS.
    with patch("builtins.open", side_effect = lambda *a, **kw: io.StringIO("VmRSS:\t2048 kB\n")):
        assert LlamaCppBackend._read_rss_bytes(4242) == 2048 * 1024


def test_no_load_signal_reports_no_figure(tmp_path, monkeypatch):
    inst = _fake_load(tmp_path, 1000)
    monkeypatch.setattr(LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: None))
    monkeypatch.setattr(LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: None))
    assert inst.load_progress() is None


def test_fit_probe_reads_are_not_weight_progress(tmp_path, monkeypatch):
    """Header re-reads by --fit probes and shared libraries in RssFile are not weights loaded."""
    inst = _fake_load(tmp_path, 1000)
    counters = {"read": 30, "rss": 200}
    monkeypatch.setattr(
        LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: counters["rss"])
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: counters["read"])
    )
    pid = inst._process.pid
    log = [
        "0.00.244.400 I cmn  common_fit_a: fitting params to device memory ...",
        "0.00.244.417 I common_params_fit_impl: getting device memory data for initial parameters:",
        "0.12.606.382 I common_fit_params: successfully fit params to free device memory",
    ]
    for line in log:
        assert inst._note_load_stage(pid, line) is False
    counters["read"] = 450
    assert inst.load_progress() == {
        "phase": "fit",
        "bytes_loaded": 0,
        "bytes_total": 1000,
        "fraction": 0.0,
    }

    line = "0.12.758.987 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)"
    assert inst._note_load_stage(pid, line) is True
    out = inst.load_progress()
    assert (out["phase"], out["bytes_loaded"]) == ("mmap", 0)
    counters["rss"] = 200 + 600
    assert inst.load_progress()["bytes_loaded"] == 600


def test_load_without_fit_counts_from_the_first_weight_read(tmp_path, monkeypatch):
    inst = _fake_load(tmp_path, 1000)
    counters = {"read": 20, "rss": 200}
    monkeypatch.setattr(
        LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: counters["rss"])
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: counters["read"])
    )
    assert inst.load_progress()["bytes_loaded"] == 200
    inst._note_load_stage(
        inst._process.pid,
        "I load_tensors: loading model tensors, this can take a while... (load_mode = none)",
    )
    # The raw 200 seen before the marker is libraries, not weights: it must not hold the bar up.
    assert inst.load_progress()["bytes_loaded"] == 0
    counters["read"] = 20 + 700  # --load-mode none reads the weights with read()
    out = inst.load_progress()
    assert (out["phase"], out["bytes_loaded"]) == ("mmap", 700)


def test_a_stage_from_an_earlier_process_is_ignored(tmp_path, monkeypatch):
    """Each retry is a new llama-server: a finished one's fit stage or baseline must not apply."""
    inst = _fake_load(tmp_path, 1000)
    monkeypatch.setattr(LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: 300))
    monkeypatch.setattr(LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: 0))
    inst._load_stage = (inst._process.pid + 1, "fit", 0, 0)
    assert inst.load_progress()["phase"] == "mmap"
    inst._load_stage = (inst._process.pid + 1, "weights", 0, 250)
    assert inst.load_progress()["bytes_loaded"] == 300


_PROBE_TENSORS = "0.00.796.864 I load_tensors: loading model tensors, this can take a while... (load_mode = none)"
_REAL_TENSORS = "0.12.758.987 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)"


def _drain(inst, argv, lines, monkeypatch, counters):
    monkeypatch.setattr(
        LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: counters["rss"])
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: counters["read"])
    )
    proc = type("P", (), {})()
    proc.pid, proc.args, proc.returncode = inst._process.pid, argv, None
    proc.stdout = iter(line + "\n" for line in lines)
    proc.poll = lambda: None
    inst._process = proc
    inst._stdout_lines = []
    inst._process_env = (proc, {})
    inst._drain_stdout()


def test_a_probe_weight_line_inside_the_search_is_not_the_load(tmp_path, monkeypatch):
    """At verbosity 5 each probe prints its own weight-load line; only the one after the search counts."""
    inst = _fake_load(tmp_path, 1000)
    counters = {"read": 30, "rss": 200}
    log = [
        "0.00.244.400 I cmn  common_fit_a: fitting params to device memory ...",
        "0.00.244.417 I common_params_fit_impl: getting device memory data for initial parameters:",
        _PROBE_TENSORS,
    ]
    _drain(inst, ["llama-server", "--verbosity", "5"], log, monkeypatch, counters)
    assert inst.load_progress()["phase"] == "fit"
    counters["read"] = 450
    inst._note_load_stage(inst._process.pid, _PROBE_TENSORS)
    inst._note_load_stage(
        inst._process.pid, "I common_fit_params: successfully fit params to free device memory"
    )
    assert inst.load_progress()["phase"] == "fit"
    assert inst._note_load_stage(inst._process.pid, _REAL_TENSORS) is True
    counters["rss"] = 200 + 600
    out = inst.load_progress()
    assert (out["phase"], out["bytes_loaded"]) == ("mmap", 600)


def test_below_trace_verbosity_the_raw_counters_stay(tmp_path, monkeypatch):
    """At verbosity 2 the search's end never prints, so progress stays raw rather than stuck on "fit"."""
    inst = _fake_load(tmp_path, 1000)
    counters = {"read": 450, "rss": 200}
    log = [
        "0.00.500.000 W common_params_fit_impl: --moe-cache-mib auto needs a MoE model on a single GPU, not using a MoE cache",
        "0.12.606.000 W common_fit_params: failed to fit params to free device memory: n_ctx too large",
    ]
    _drain(inst, ["llama-server", "-lv", "2"], log, monkeypatch, counters)
    out = inst.load_progress()
    assert (out["phase"], out["bytes_loaded"]) == ("mmap", 450)


def test_an_older_build_ends_the_search_with_llama_params_fit(tmp_path, monkeypatch):
    """b8864 and earlier run the fitter in libllama: its lines and its end carry llama_params_fit."""
    inst = _fake_load(tmp_path, 1000)
    counters = {"read": 450, "rss": 200}
    log = [
        "0.00.240.000 I common_init_result: fitting params to device memory, for bugs during this step try to reproduce them with -fit off",
        "0.00.240.100 D llama_params_fit_impl: getting device memory data for initial parameters:",
        "0.00.500.000 I llama_params_fit_impl: projected to use 436311 MiB of device memory vs. 69621 MiB of free device memory",
        _PROBE_TENSORS,
        "0.12.606.382 I llama_params_fit: successfully fit params to free device memory",
        "0.12.606.384 I llama_params_fit: fitting params to free memory took 12.36 seconds",
        _REAL_TENSORS,
    ]
    _drain(inst, ["llama-server", "--verbose"], log, monkeypatch, counters)
    counters["rss"] = 200 + 600
    out = inst.load_progress()
    assert (out["phase"], out["bytes_loaded"]) == ("mmap", 600)


def test_a_second_search_for_the_drafter_ignores_its_probes_too(tmp_path, monkeypatch):
    inst = _fake_load(tmp_path, 1000)
    monkeypatch.setattr(LlamaCppBackend, "_read_rss_bytes", staticmethod(lambda pid: 0))
    monkeypatch.setattr(LlamaCppBackend, "_read_load_bytes", staticmethod(lambda pid: 0))
    pid = inst._process.pid
    for line in (
        "I common_params_fit_impl: getting device memory data for initial parameters:",
        "I common_fit_params: successfully fit params to free device memory",
        "I common_params_fit_impl: getting device memory data for initial parameters:",
        _PROBE_TENSORS,
    ):
        assert inst._note_load_stage(pid, line) is False
    assert inst.load_progress()["phase"] == "fit"


@pytest.mark.parametrize(
    "argv, env, shows",
    [
        (["llama-server", "--verbosity", "4"], {}, True),
        (["llama-server", "-lv=5"], {}, True),
        (["llama-server", "-v"], {}, True),
        (["llama-server", "--log_verbosity", "5"], {}, True),
        (["llama-server", "--log_verbosity=5"], {}, True),
        (["llama-server", "--log_verbose"], {}, True),
        (["llama-server", "--verbosity", "4", "--log_disable"], {}, False),
        (["llama-server", "-lv", "3"], {}, False),
        (["llama-server"], {}, False),
        (["llama-server"], {"LLAMA_ARG_LOG_VERBOSITY": "4"}, True),
        # The command line wins over the environment.
        (["llama-server", "-lv", "2"], {"LLAMA_ARG_LOG_VERBOSITY": "4"}, False),
        (["llama-server", "--verbosity", "4", "--log-disable"], {}, False),
        (None, {}, False),
    ],
)
def test_stages_are_tracked_only_when_the_log_shows_them(argv, env, shows):
    assert _log_shows_load_stages(argv, env) is shows


def test_each_os_reads_its_own_load_counter(monkeypatch):
    """Windows: psutil read bytes. macOS: the larger of disk bytes read (a cold memory-mapped Metal
    load) and physical footprint (a copy into Metal or CPU buffers); RSS stays at ~20% of a Metal load."""
    import core.inference.llama_cpp as llama_cpp

    calls = []

    class _Process:
        def __init__(self, pid):
            calls.append(pid)

        def io_counters(self):
            return type("C", (), {"read_bytes": 123})()

    monkeypatch.setitem(sys.modules, "psutil", type("M", (), {"Process": _Process}))
    monkeypatch.setattr(llama_cpp.os.path, "isdir", lambda path: False)
    monkeypatch.setattr(LlamaCppBackend, "_darwin_rusage", staticmethod(lambda pid: (700, 300)))
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    assert LlamaCppBackend._read_load_bytes(7) == 123
    monkeypatch.setattr(llama_cpp.sys, "platform", "darwin")
    assert LlamaCppBackend._read_load_bytes(7) == 700
    monkeypatch.setattr(LlamaCppBackend, "_darwin_rusage", staticmethod(lambda pid: None))
    assert LlamaCppBackend._read_load_bytes(7) is None
    monkeypatch.setattr(llama_cpp.sys, "platform", "freebsd14")
    assert LlamaCppBackend._read_load_bytes(7) is None
    assert calls == [7]


def test_load_progress_follows_a_real_process_on_this_os(tmp_path):
    """No mocks: a child reads a weight file; rchar, read_bytes, or macOS footprint must count it."""
    if not (os.path.isdir("/proc") or sys.platform in ("darwin", "win32")):
        pytest.skip("no load counter on this platform")
    size = 64 * 1024 * 1024
    weights = tmp_path / "model.gguf"
    weights.write_bytes(os.urandom(size))
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\n"
            "data = open(sys.argv[1], 'rb').read()\n"
            "print(len(data), flush = True)\n"
            "time.sleep(60)\n",
            str(weights),
        ],
        stdout = subprocess.PIPE,
        text = True,
    )
    try:
        assert int(child.stdout.readline()) == size
        backend = LlamaCppBackend.__new__(LlamaCppBackend)
        backend._process = type("P", (), {"pid": child.pid, "args": None})()
        backend._gguf_path = str(weights)
        backend._healthy = False
        progress = backend.load_progress()
        assert progress is not None
        assert progress["phase"] == "mmap"
        assert progress["bytes_total"] == size
        assert progress["fraction"] >= 0.99
    finally:
        child.kill()
        child.wait(10)


def test_an_mmap_span_over_gpu_tensors_is_capped_at_the_file_minus_the_gpu_side():
    """With experts spilled under mmap, CPU_Mapped logs the span from the first to the last host tensor,
    which covers the GPU tensors in between: 25 GiB "in RAM" for a 25.3 GiB file with 21 GiB on the GPU."""
    lines = [
        "load_tensors: offloaded 49/49 layers to GPU",
        "load_tensors:        CUDA0 model buffer size = 21504.00 MiB",
        "load_tensors:   CPU_Mapped model buffer size = 25600.00 MiB",
    ]
    model_bytes = 26419 * 1024 * 1024
    out = parse_weight_placement(lines, model_bytes)
    assert out["gpu_mib"] == 21504.0
    assert out["host_mib"] == 26419 - 21504.0
    # Without the file size, and for a buffer that is not a mapping, the logged size stands.
    assert parse_weight_placement(lines)["host_mib"] == 25600.0
    host = [line.replace("CPU_Mapped", "CUDA_Host") for line in lines]
    assert parse_weight_placement(host, model_bytes)["host_mib"] == 25600.0


def test_an_mmap_load_reports_how_much_of_the_ram_side_is_mapped():
    """The layer count reads as a full offload, but most of the weights are a mapping of the file (issue #24609)."""
    lines = [
        "load_tensors: offloading 40 repeating layers to GPU",
        "load_tensors: offloaded 42/42 layers to GPU",
        "load_tensors:        CUDA0 model buffer size =  3075.26 MiB",
        "load_tensors:   CPU_Mapped model buffer size = 20752.42 MiB",
        "llama_kv_cache:      CUDA0 KV buffer size =  6840.00 MiB",
    ]
    out = parse_weight_placement(lines)
    assert (out["gpu_mib"], out["host_mib"], out["host_mapped_mib"]) == (3075.3, 20752.4, 20752.4)


def test_only_the_mapped_buffer_counts_as_mapped_beside_resident_ones():
    lines = [
        "load_tensors: offloaded 20/40 layers to GPU",
        "load_tensors:        CUDA0 model buffer size =  8000.00 MiB",
        "load_tensors:   CPU_REPACK model buffer size =  6000.00 MiB",
        "load_tensors:   CPU_Mapped model buffer size =  1500.00 MiB",
    ]
    out = parse_weight_placement(lines)
    assert (out["host_mib"], out["host_mapped_mib"]) == (7500.0, 1500.0)
    # The file-size cap trims the mapping only: 16000 - 8000 leaves 8000 MiB on the host, 6000 of it resident.
    capped = parse_weight_placement(lines, 16000 * 1024 * 1024)
    assert (capped["host_mib"], capped["host_mapped_mib"]) == (7500.0, 1500.0)
    tighter = parse_weight_placement(lines, 15000 * 1024 * 1024)
    assert (tighter["host_mib"], tighter["host_mapped_mib"]) == (7000.0, 1000.0)


def test_pinned_and_plain_host_buffers_are_not_mapped():
    lines = [
        "load_tensors: offloaded 41/41 layers to GPU",
        "load_tensors:        CUDA0 model buffer size =  8161.75 MiB",
        "load_tensors:    CUDA_Host model buffer size =   417.30 MiB",
        "load_tensors:          CPU model buffer size =   100.00 MiB",
    ]
    assert parse_weight_placement(lines)["host_mapped_mib"] == 0.0


def test_a_lazily_read_table_is_told_apart_from_the_weights_on_the_cpu():
    """DeepSeek-V4.1-Flash-1214 UD-IQ1_S: 103 of the 203 GiB beside the GPU are the Engram table."""
    lines = [
        "I load_tensors: offloaded 41/41 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size =     0.00 MiB",
        "I add: tensor per_layer_token_embd.weight (size = 105471 MiB) lazy read enabled",
        "I load_tensors: offloaded 41/41 layers to GPU",
        "I load_tensors:        CUDA0 model buffer size = 14500.00 MiB",
        "I load_tensors:   CPU_Mapped model buffer size = 102200.00 MiB",
        "I load_tensors:   CPU_Mapped model buffer size = 105471.88 MiB",
        "I add: tensor per_layer_token_embd.weight (size = 5000 MiB) lazy read enabled",
        "I load_tensors: offloaded 4/4 layers to GPU",
        "I load_tensors:   CPU_Mapped model buffer size =  5000.00 MiB",
    ]
    out = parse_weight_placement(lines)
    # The drafter's own table is not the main model's.
    assert (out["host_mib"], out["disk_table_mib"]) == (207671.9, 105471.0)
    # The mapped figure holds the table: the UI takes one out of the other.
    assert out["host_mapped_mib"] == 207671.9
    # The file size caps the host side, and the table with it.
    capped = parse_weight_placement(lines, 64500 * 1024 * 1024)
    assert (capped["host_mib"], capped["disk_table_mib"]) == (50000.0, 50000.0)
    # --lazy-mode off loads the table into RAM and logs no such line.
    resident = [line for line in lines if "lazy read" not in line]
    assert parse_weight_placement(resident)["disk_table_mib"] == 0.0
