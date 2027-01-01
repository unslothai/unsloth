# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github" / "scripts" / "kaggle_t4_ci"))

import legs  # noqa: E402

DIRECTIVE = {
    "default": "unsloth/Qwen3-0.6B",
    "latest_compile": "unsloth/gemma-4-E2B-it",
    "vision_fla_compile": "unsloth/Qwen3.5-2B",
    "gptoss": None,  # the leg has its own loader and does not take --model
}


def test_every_directive_leg_exists():
    for name in DIRECTIVE:
        assert name in legs.LEGS, f"{name} is not defined at all"


def test_every_directive_leg_is_pointed_at_the_model_it_was_specified_for():
    for name, model in DIRECTIVE.items():
        if model is None:
            continue
        args = legs.LEGS[name].args
        assert "--model" in args, f"{name} names no model"
        assert (
            args[args.index("--model") + 1] == model
        ), f"{name} trains {args[args.index('--model') + 1]!r}, not {model!r}"


EXPORTING = ("default", "vision_fla_compile")
NOT_EXPORTING = ("latest_compile", "gptoss")


def test_the_cheap_legs_export_a_gguf_and_run_it():
    missing = [n for n in EXPORTING if "--export-gguf" not in legs.LEGS[n].args]
    assert missing == [], f"these legs never export a GGUF: {missing}"


def test_the_expensive_exports_stay_off():
    """A re-added export slows the suite without turning it red."""
    back = [n for n in NOT_EXPORTING if "--export-gguf" in legs.LEGS[n].args]
    assert back == [], (
        f"these legs export again: {back}. They were dropped at 310.8s and "
        f"348.1s for a claim `default` makes in 40.6s; if a checkpoint-specific "
        f"conversion is genuinely in doubt, dispatch with the flag rather than "
        f"putting it back on every PR"
    )


def test_at_least_one_wired_leg_still_exports():
    wired = {name for kernel in legs.KERNELS for name in kernel}
    exporting = [n for n in wired if "--export-gguf" in legs.LEGS[n].args]
    assert exporting, (
        "no leg in the wired set exports a GGUF, so nothing covers the "
        "prebuilt llama.cpp binaries or inference on an exported file"
    )


def test_the_grpo_leg_keeps_the_settings_it_was_measured_with():
    """The leg only runs with the flashinfer uninstall."""
    grpo = legs.LEGS["grpo"]
    args = grpo.args
    assert "--gpu-memory-utilization" in args
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.95"
    assert grpo.env.get("UNSLOTH_VLLM_STANDBY") == "1", "sleep mode"
    assert grpo.uninstall, "the flashinfer uninstall is what makes the leg run at all"


def test_the_grpo_leg_cannot_share_a_card():
    assert legs.LEGS["grpo"].vram_gb >= 13.0


def test_no_directive_leg_is_scheduled_beside_a_co_tenant_it_cannot_fit():
    budget = 13.0
    for name in DIRECTIVE:
        vram = legs.LEGS[name].vram_gb
        assert vram > 0, f"{name} declares no VRAM at all"
        assert vram <= 14.5, f"{name} declares {vram}, which is more than a T4 has"
        if vram > budget / 2:
            assert vram != round(vram), (
                f"{name} declares {vram}, a round number over half the budget, "
                f"which is what every placeholder in this file's history looked "
                f"like. Measure it on one card or say why."
            )


def test_a_wired_leg_never_carries_a_round_placeholder_over_a_gigabyte():
    offenders = []
    for name in legs.KERNELS[0]:
        vram = legs.LEGS[name].vram_gb
        if vram >= 1.0 and vram == round(vram):
            offenders.append(f"{name}={vram}")
    assert offenders == [], (
        f"these WIRED legs schedule against a round whole-gigabyte number, "
        f"which is what every placeholder here has looked like: {offenders}"
    )
