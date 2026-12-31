# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Faster Qwen4 prompts with Vulkan (unslothai/llama.cpp#1085): on for the measured cards and the measured file only."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

SUM, GROUP, SWITCH = "GGML_VK_MOE_SUM", "LLAMA_QSA_PROMPT_GROUP", "UNSLOTH_QWEN4_VK_PROMPTS"
ON = {SUM: "1", GROUP: "2"}
Q4 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
STRIX, STRIX_WINDOWS = "AMD Radeon Graphics (RADV STRIX_HALO)", "AMD Radeon(TM) 8060S Graphics"
R9700 = "AMD Radeon AI PRO R9700 (RADV GFX1201)"
STRIX_ARGS = [
    "--parallel",
    "4",
    "--kv-unified",
    "-ngl",
    "-1",
    "--fit",
    "off",
    "--device",
    "Vulkan0",
]
STRIX_ARGS += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
R9700_ARGS = ["--parallel", "1", "-ngl", "-1", "--fit", "off", "--device", "Vulkan0"]
MTP2 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
VK_PINS = (*lc._VK_QWEN4_FUSION_ENVS, lc._VK_GDN_PENDING_ENV)


def _blob(*names):
    return b"\x7fELF" + b"".join(b"\0" * 32 + n.encode() + b"\0" * 32 for n in names)


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.platform, "machine", lambda: "x86_64")
    for name in (SWITCH, SUM, GROUP, *VK_PINS):
        monkeypatch.delenv(name, raising = False)
    made = []

    def run(
        card, args, system = "linux", model = Q4, env = None, backend = "vulkan",
        vulkan = (SUM, *VK_PINS), llama = (GROUP, *VK_PINS), arch = "qwen4exp",
    ):  # fmt: skip
        """The two switches Studio sets, through the same two steps as a real start."""
        monkeypatch.setattr(lc.sys, "platform", system)
        folder = tmp_path / str(len(made))
        folder.mkdir()
        made.append(folder)
        windows = system == "win32"
        (folder / ("ggml-vulkan.dll" if windows else "libggml-vulkan.so")).write_bytes(
            _blob(*vulkan)
        )
        (folder / ("llama.dll" if windows else "libllama.so")).write_bytes(_blob(*llama))
        binary = folder / "llama-server"
        binary.write_bytes(b"\x7fELF")
        names = [card] if isinstance(card, str) else card
        devices = [
            {
                "index": i,
                "name": n,
                "is_igpu": "R9700" not in n and "RX" not in n,
                "type_known": True,
            }
            for i, n in enumerate(names)
        ]
        cls = lc.LlamaCppBackend
        monkeypatch.setattr(cls, "_mtp_draft_gpu_backend", staticmethod(lambda *a, **k: backend))
        monkeypatch.setattr(cls, "_run_vulkan_probe", staticmethod(lambda *a, **k: devices))
        cmd, env = [str(binary), "-m", model, *args], dict(env or {})
        if not windows:
            env = lc._vk_pin_env(cmd, env, lib_dir = folder, devices = devices) or env
        server = cls()
        server._architecture = arch
        env = server._pin_opt_in_spawn_env(cmd, env, None, cpu_only = False, no_gpu = False) or env
        return {k: v for k, v in env.items() if k in ON}

    return run


@pytest.mark.parametrize(
    "card, args, system",
    [
        (STRIX, STRIX_ARGS, "linux"),
        (STRIX_WINDOWS, STRIX_ARGS, "win32"),
        (R9700, [*R9700_ARGS, *MTP2], "linux"),
    ],
)
def test_the_measured_cards_and_the_measured_file(launch, monkeypatch, card, args, system):
    def run(**kw):
        return launch(card, kw.pop("args", args), system, **kw)

    assert run() == ON
    # Not measured: another file, another model, a part of the model in RAM.
    assert run(model = "Qwen4-35B-A3B-UD-IQ3_XXS.gguf") == {}
    assert run(model = "Qwen4-Flash-Next-UD-Q4_K_XL.gguf") == {}
    assert run(arch = "gemma4") == {}
    assert (
        run(args = [*args[: args.index("--fit")], "--fit", "on", *args[args.index("--fit") + 2 :]])
        == {}
    )
    assert run(args = [*args, "--moe-cache-mib", "9000"]) == {}
    for backend in ("cuda", "rocm", "unified", "cpu", "unknown"):
        assert run(backend = backend) == {}, backend
    # A package without the change.
    assert run(vulkan = VK_PINS, llama = VK_PINS) == {}
    # What the user set stays.
    assert run(env = {GROUP: "8"})[GROUP] == "8"
    assert run(env = {SUM: "0"}) == {SUM: "0"}
    monkeypatch.setenv(SWITCH, "off")
    assert run() == {}


def test_no_other_card_even_when_switched_on(launch, monkeypatch):
    for value in (None, "on"):
        if value:
            monkeypatch.setenv(SWITCH, value)
        for card, args, system in (
            (
                "AMD Radeon RX 9060 XT (RADV GFX1200)",
                R9700_ARGS + MTP2,
                "linux",
            ),  # measured: no gain
            ("AMD Radeon RX 9070 XT (RADV GFX1201)", R9700_ARGS + MTP2, "linux"),
            ("AMD Radeon 780M Graphics (RADV PHOENIX)", STRIX_ARGS, "linux"),
            ("Intel(R) Arc(TM) 140V GPU", STRIX_ARGS, "win32"),
            ("NVIDIA GeForce RTX 4090", STRIX_ARGS, "win32"),
            ([STRIX_WINDOWS, "AMD Radeon RX 9070 XT"], STRIX_ARGS, "win32"),
            # R9700: one chat with MTP on Linux is what was measured.
            ("AMD Radeon AI PRO R9700", R9700_ARGS + MTP2, "win32"),
            (R9700, R9700_ARGS, "linux"),
            (R9700, STRIX_ARGS, "linux"),
        ):
            assert launch(card, args, system) == {}, (card, system, value)
