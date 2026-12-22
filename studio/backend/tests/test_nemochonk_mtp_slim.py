# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""_nemochonk_mtp_slim_launch: NemoChonk sidecar MTP on one 32 GB CUDA or ROCm card shares the target's compute buffers and
drafts at ubatch 256, so the MoE cache gets the freed VRAM. Default on; UNSLOTH_NEMOCHONK_MTP_SLIM=0 keeps the stock launch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

for _dir in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import core.inference.llama_cpp as lc  # noqa: E402

# Studio main's 32 GB Auto argv for NemoChonk-Nano-95B-A7B UD-Q4_K_XL + mtp Q8_0 (paths shortened)
_CMD = (
    "-m NemoChonk.gguf --parallel 2 --flash-attn on --no-context-shift -c 169728 --ubatch-size 1536 "
    "--cache-ram 10320 --fit on --metrics --kv-unified --fit-target 978 --jinja "
    "--model-draft mtp-NemoChonk.gguf --spec-type draft-mtp --spec-draft-n-max 2 "
    "--spec-draft-sampling probabilistic --load-mode none --no-mmproj-auto --moe-cache-mib auto"
).split()
_5090 = 32607


@pytest.fixture
def build(monkeypatch, tmp_path):
    state = {"lib": b"\x00LLAMA_SHARE_COMPUTE_BUFFERS\x00", "fitter": True}

    def lib_dir(_binary):
        (tmp_path / "libllama.so.1").write_bytes(state["lib"])
        return tmp_path

    monkeypatch.setattr(lc, "_llama_lib_dir", lib_dir)
    monkeypatch.setattr(lc, "_fitter_has_marker", lambda *_a, **_k: state["fitter"])
    return state


def _slim(
    cmd = _CMD,
    env = None,
    total = _5090,
    caps = True,
    switch = None,
):
    return lc._nemochonk_mtp_slim_launch(
        list(cmd),
        dict(env or {}),
        "/fake/llama-server",
        total_mib = total,
        supports_spec_draft_n_ubatch = caps,
        switch_env = switch or {},
    )


def test_default_on_for_the_32gb_plan(build):
    argv, env = _slim(env = {"CUDA_VISIBLE_DEVICES": "0"})
    assert argv == [*_CMD, "--spec-draft-n-ubatch", "256"]
    assert env == {"CUDA_VISIBLE_DEVICES": "0", "LLAMA_SHARE_COMPUTE_BUFFERS": "1"}


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switch(build, value):
    assert _slim(switch = {"UNSLOTH_NEMOCHONK_MTP_SLIM": value}) is None


@pytest.mark.parametrize("total", [16303, 24109, 24564, 41000, 81920])
def test_only_the_measured_vram_band(build, total):
    # 24 GB: shared buffers collapse pp8k there; larger cards were not measured.
    assert _slim(total = total) is None


def test_user_values_win(build):
    assert _slim(env = {"LLAMA_SHARE_COMPUTE_BUFFERS": "0"}) is None
    assert _slim(env = {"LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "512"}) is None
    assert _slim(cmd = [*_CMD, "--spec-draft-n-ubatch", "512"]) is None
    assert _slim(cmd = [*_CMD, "--spec-draft-n-ubatch=512"]) is None
    assert _slim(cmd = [*_CMD, "--moe-cache-mib=8192"]) is None
    assert _slim(env = {"LD_PRELOAD": "x.so"}) is None


def test_inline_plan_values(build):
    cmd = [x for x in _CMD if x not in ("--ubatch-size", "1536")] + ["--ubatch-size=1536"]
    argv, _ = _slim(cmd = cmd)
    assert argv[-2:] == ["--spec-draft-n-ubatch", "256"]


def test_needs_the_build_markers(build):
    assert _slim(caps = False) is None
    build["fitter"] = False
    assert _slim() is None
    build["fitter"] = True
    build["lib"] = b"\x00other\x00"
    assert _slim() is None


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: [x if x != "auto" else "8192" for x in c],  # explicit --moe-cache-mib
        lambda c: [x if x != "draft-mtp" else "ngram-mod" for x in c],
        lambda c: [x if x != "1536" else "256" for x in c],
        lambda c: c[: c.index("--model-draft")] + c[c.index("--model-draft") + 2 :],
    ],
)
def test_plan_shape(build, edit):
    assert _slim(cmd = edit(list(_CMD))) is None


def _capture(root):
    import _launch_plan_harness as h

    sys.path.insert(0, h.BACKEND)
    from core.inference.llama_cpp import LlamaCppBackend

    LlamaCppBackend._find_free_port = staticmethod(lambda: 18432)
    models = root / "models"
    h.materialize(str(models))
    slim = {**h.PROFILES["r142"], "hip_auto_lib": True}
    h.PROFILES["slim"] = slim
    h.PROFILES["slim_off"] = {**slim, "env": {"UNSLOTH_NEMOCHONK_MTP_SLIM": "0"}}
    cells = [
        dict(
            id = f"{vram}-{p}",
            group = "cuda-linux",
            model = "nemochonk_95b_a7b_q4kxl",
            vram_gb = vram,
            ram_gb = 64,
            gen = 4,
            profile = p,
        )
        for vram, p in ((32, "slim"), (24, "slim"), (48, "slim"), (32, "slim_off"), (32, "r142"))
    ]
    (root / "w").mkdir()
    rows = h.run_group("cuda-linux", cells, str(models), str(root / "w"), jobs = 1)
    # Single-GPU ROCm (R9700 32 GB): same gate; 24 GB and the kill switch stay stock.
    rocm = [
        dict(
            id = f"rocm{vram}-{p}",
            group = "rocm-linux",
            model = "nemochonk_95b_a7b_q4kxl",
            vram_gb = vram,
            ram_gb = 128,
            gen = 4,
            profile = p,
        )
        for vram, p in ((32, "slim"), (24, "slim"), (32, "slim_off"))
    ]
    (root / "r").mkdir()
    rows.update(h.run_group("rocm-linux", rocm, str(models), str(root / "r"), jobs = 1))
    (root / "plans.json").write_text(json.dumps(rows), encoding = "utf-8")


if __name__ == "__main__":
    _capture(Path(sys.argv[1]))


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_plan_engages_only_on_32gb(tmp_path):
    # r142 alone lacks the shared-buffer markers; the other cells miss one gate each.
    subprocess.run([sys.executable, __file__, str(tmp_path)], check = True, timeout = 300)
    rows = json.loads((tmp_path / "plans.json").read_text())
    assert len(rows) == 8
    for name, row in rows.items():
        assert not row["error"] and "--model-draft" in row["argv"], (name, row)
        assert "--moe-cache-mib" in row["argv"] or not name.startswith("rocm32"), (
            name,
            row["argv"],
        )
        slim = name in ("32-slim", "rocm32-slim")
        assert ("--spec-draft-n-ubatch" in row["argv"]) is slim, (name, row["argv"])
        assert ((row.get("env_added") or {}).get("LLAMA_SHARE_COMPUTE_BUFFERS") == "1") is slim
