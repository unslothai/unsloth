# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import re
import struct

import pytest
import torch

import core.inference.diffusion as diffusion
import core.inference.diffusion_memory as dm
import core.inference.diffusion_te_prequant as tp
import core.inference.diffusion_transformer_quant as tq
import core.inference.video as v
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.video_families import _FAMILIES

FAMILIES = {f.name: f for f in _FAMILIES}
SPLIT = "Lightricks/LTX-2.5"
DIT = "diffusion_models/ltx-2.5-22b-distilled-transformer-"
SIZES = {
    DIT + "bf16.safetensors": 42.02,
    DIT + "nvfp4.safetensors": 18.72,
    "ltx-2.3-22b-distilled.safetensors": 46.15,
    "ltx-2.3-22b-distilled-fp8.safetensors": 29.53,
    "ltx-2-19b-distilled.safetensors": 43.29,
    "mixed.safetensors": 24.0,
    "float32.safetensors": 92.3,
}


@pytest.fixture
def plan(monkeypatch):
    for name in ("SMALL_HOST", "HOST_RAM_CHECK", "HOST_RAM_LIMIT_MIB"):
        monkeypatch.delenv(f"UNSLOTH_DIFFUSION_{name}", raising = False)
    monkeypatch.setattr(tp, "te_prequant_sources_confirmed", lambda *a, **k: True)
    monkeypatch.setattr(
        diffusion, "_hub_file_size", lambda repo, name, token: int(SIZES.get(name, 0) * 1e9)
    )

    def ask(
        family,
        repo,
        ram_gib,
        filename = None,
        capability = (7, 5),
        **request,
    ):
        target = DiffusionDeviceTarget(
            device = "cuda",
            dtype = torch.bfloat16 if capability >= (8, 0) else torch.float16,
            backend = "cuda",
            vendor = "nvidia",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = True,
            supports_pinned_transfer = True,
        )
        monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: target)
        monkeypatch.setattr(tq, "_capability", lambda *a, **k: capability)
        monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: int(ram_gib * 1024))
        kind = "pipeline" if filename is None else "single_file"
        if str(filename).endswith(".gguf"):
            kind = "gguf"
        try:
            v.assert_video_precision_available(
                FAMILIES[family],
                model_kind = kind,
                checkpoint_repo = repo,
                checkpoint_filename = filename,
                **request,
            )
        except RuntimeError as exc:
            assert "Not enough system RAM" in str(exc), exc
            return str(exc)
        return None

    return ask


@pytest.mark.parametrize("capability", [(7, 5), (7, 0), (6, 1)])
@pytest.mark.parametrize(
    "family, repo, filename, refused, loads",
    [
        ("ltx-2.5", SPLIT, DIT + "bf16.safetensors", (12.7, 31, 63, 94, 126), (157, 188)),
        ("ltx-2.5", SPLIT, DIT + "nvfp4.safetensors", (12.7, 31), (63, 126)),
        (
            "ltx-2",
            "Lightricks/LTX-2.3",
            "ltx-2.3-22b-distilled.safetensors",
            (12.7, 31, 63),
            (94, 126),
        ),
        ("ltx-2", "Lightricks/LTX-2", "ltx-2-19b-distilled.safetensors", (31, 63), (94, 126)),
        ("ltx-2", "Lightricks/LTX-2", None, (31, 63), (94, 126)),
        ("cosmos3-nano", "nvidia/Cosmos3-Nano", None, (15, 31), (63, 126)),
        ("cosmos3-edge", "nvidia/Cosmos3-Edge", None, (12.7,), (15.7, 31)),
    ],
)
def test_a_float32_load_larger_than_the_ram_is_refused_in_the_plan(
    plan, capability, family, repo, filename, refused, loads
):
    for ram in refused:
        assert plan(family, repo, ram, filename, capability), ram
    for ram in loads:
        assert plan(family, repo, ram, filename, capability) is None, ram


@pytest.mark.parametrize(
    "family, repo, filename",
    [
        ("ltx-2", "Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-distilled-fp8.safetensors"),
        ("ltx-2", "someone/ltx-2.3", "mixed.safetensors"),
        ("ltx-2", "someone/ltx-2.3", "float32.safetensors"),
        ("ltx-2.5", "unsloth/LTX-2.5-GGUF", "ltx-2.5-22b-distilled-Q4_K_M.gguf"),
        ("ltx-2", "unsloth/LTX-2.3-GGUF", "ltx-2.3-22b-distilled-Q4_K_M.gguf"),
        ("ltx-2", "someone/my-ltx-2-fp8", None),
        ("cosmos3-nano", "nvidia/Cosmos3-Nano-FP8", None),
        ("wan2.2-ti2v-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", None),
        ("wan2.2-t2v-a14b", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", None),
        ("hunyuanvideo-1.5", FAMILIES["hunyuanvideo-1.5"].base_repo, None),
    ],
)
def test_packed_files_other_repositories_and_16_bit_models_are_not_refused(
    plan, family, repo, filename
):
    assert plan(family, repo, 31, filename) is None


def test_a_file_without_a_known_size_counts_as_16_bit_only_in_a_released_repository(
    plan, monkeypatch
):
    monkeypatch.setattr(diffusion, "_hub_file_size", lambda *a: 0)
    assert plan("ltx-2", "someone/private-ltx-2.3", 31, "mine.safetensors") is None
    assert plan("ltx-2", "Lightricks/LTX-2.3", 31, "ltx-2.3-22b-distilled.safetensors")


def test_a_card_with_bf16_and_the_switch_refuse_nothing(plan, monkeypatch):
    bf16 = DIT + "bf16.safetensors"
    assert plan("ltx-2.5", SPLIT, 31, bf16, (8, 6)) is None
    assert plan("ltx-2", "Lightricks/LTX-2", 31, None, (8, 6)) is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "0")
    assert plan("ltx-2.5", SPLIT, 31, bf16) is None


def test_the_message_names_what_this_computer_can_load(plan):
    bf16 = DIT + "bf16.safetensors"
    fits = plan("ltx-2.5", SPLIT, 63, bf16)
    assert re.search(
        r"Lightricks/LTX-2\.5-Diffusers \(about \d\d GB\) or the GGUF from unsloth/LTX-2\.5-GGUF",
        fits,
    )
    assert "132.4 GB" in fits and "63.0 GB is available" in fits
    for ram, capability in ((31, (7, 5)), (63, (7, 0))):
        short = plan("ltx-2.5", SPLIT, ram, bf16, capability)
        assert "LTX-2.5-Diffusers" not in short and "unsloth/LTX-2.5-GGUF" in short
    assert "GGUF" not in plan("cosmos3-nano", "nvidia/Cosmos3-Nano", 31)


@pytest.mark.parametrize("dtype, refused", [("BF16", True), ("F32", False), ("F8_E4M3", False)])
def test_a_file_on_this_computer_is_judged_by_its_header(plan, tmp_path, dtype, refused):
    width = {"BF16": 2, "F32": 4, "F8_E4M3": 1}[dtype]
    size = 19_000_000_000 * width
    header = json.dumps(
        {
            "model.diffusion_model.w": {
                "dtype": dtype,
                "shape": [19, 10**9],
                "data_offsets": [0, size],
            }
        }
    ).encode()
    (tmp_path / "ltx-2.3-mine.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    message = plan("ltx-2", str(tmp_path), 63, "ltx-2.3-mine.safetensors")
    assert bool(message) is refused
    if refused:
        assert f"about {76 / 1.073741824:.1f} GB" in message


def test_the_int8_encoder_file_stays_mapped_beside_a_packed_denoiser(plan):
    request = dict(
        base_repo = FAMILIES["ltx-2.5"].base_repo, filename = "ltx-2.5-mine-int8.safetensors"
    )
    assert plan("ltx-2.5", "someone/ltx-2.5", 15.5, **request) is None
    assert plan("ltx-2.5", "someone/ltx-2.5", 31, text_encoder_quant = "none", **request)
