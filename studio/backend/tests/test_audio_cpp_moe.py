# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException

import routes.inference as ri
from core.inference import audio_cpp_failures as af
from core.inference import audio_cpp_moe as moe
from core.inference.audio_cpp_backend import _moe_overrides
from core.inference.audio_cpp_models import AudioCppModel, AudioCppVariant, RepoFile
from models.inference import LoadRequest

GIB = 1024**3


@pytest.fixture(autouse = True)
def _cuda_audio_runtime(monkeypatch):
    monkeypatch.setattr(af, "_runtime_backend", lambda: "cuda")


def _write_drama_like_gguf(
    path,
    *,
    layers = 40,
    experts = 8,
) -> tuple[int, int]:
    """A real GGUF laid out like Drama 3: per MoE layer gate, up and down banks, plus dense weights."""
    import gguf

    writer = gguf.GGUFWriter(str(path), "audiocpp")
    expert_bytes = 0
    for layer in range(layers):
        for i, shape in enumerate(((experts, 16, 32), (experts, 32, 16), (experts, 32, 16))):
            data = np.zeros(shape, dtype = np.float16)
            writer.add_tensor(f"_audiocpp.{layer * 3 + i}", data)
            expert_bytes += data.nbytes
    dense = 0
    for name, data in (
        ("dense.embed", np.zeros((64, 64), dtype = np.float16)),
        ("dense.attn", np.zeros((32, 32), dtype = np.float32)),
        # A codec convolution is 3-D too, but not an expert bank.
        ("codec.conv", np.zeros((16, 8, 7), dtype = np.float16)),
    ):
        writer.add_tensor(name, data)
        dense += data.nbytes
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return expert_bytes, dense


def _drama(size_gib = 21.77, local_path = None) -> AudioCppModel:
    file = "drama-3-backbone-4bit-experts-Q4_K_S.gguf"
    variant = AudioCppVariant("q4", (RepoFile(file, int(size_gib * GIB)),), file)
    return AudioCppModel(
        id = "Jmica/Drama-3-GGUF",
        repo_id = "Jmica/Drama-3-GGUF",
        folder = "",
        display_name = "Drama-3-GGUF",
        family = "fish_drama3",
        task = "tts",
        server_task = "tts",
        variant = variant,
        variants = (variant,),
        default_variant = variant.key,
        local_path = local_path,
    )


def test_the_split_reads_the_expert_banks_from_the_gguf(tmp_path):
    path = tmp_path / "drama.gguf"
    expert_bytes, _dense = _write_drama_like_gguf(path)
    split = moe.expert_split("fish_drama3", 21 * GIB, str(path))
    assert split.expert_bytes == expert_bytes and split.layers == 40
    assert split.gpu_bytes(0) == 21 * GIB
    assert split.cpu_bytes(40) == expert_bytes
    assert split.cpu_bytes(10) == expert_bytes // 4


def test_a_gguf_without_the_bank_layout_falls_back_to_the_size_guess(tmp_path):
    path = tmp_path / "other.gguf"
    _write_drama_like_gguf(path, layers = 7)  # 21 banks do not make 40 layers
    split = moe.expert_split("fish_drama3", 21 * GIB, str(path))
    assert split.expert_bytes == 21 * GIB - int(7.0 * GIB)


def test_only_moe_families_get_a_split():
    assert moe.expert_split("neutts", 21 * GIB) is None
    assert moe.expert_split("fish_drama3", 0) is None


def test_drama_3_is_no_longer_sized_as_two_and_a_half_times_its_file():
    # Measured from the published Q4-backbone GGUF: 16.875 GiB of expert banks in 21.766 GiB.
    split = moe.ExpertSplit(int(21.766 * GIB), int(16.875 * GIB), 40)
    assert moe.resident_gb(split, "fish_drama3", 4) == pytest.approx(21.58, abs = 0.01)
    # audio.cpp's Drama 3 docs: 20 CPU expert layers for this file on a 16 GB card.
    assert moe.fewest_cpu_layers(split, "fish_drama3", 15.0) == 20
    # The issue's RTX 4060 Ti, 14.6 GB free.
    assert moe.fewest_cpu_layers(split, "fish_drama3", 14.6) == 21
    assert moe.fewest_cpu_layers(split, "fish_drama3", 40.0) == 0
    assert moe.fewest_cpu_layers(split, "fish_drama3", 3.0) == 40
    # Not on disk: the generic 21.77 * 2.5 + 1.5 = 55.9 GB is gone.
    assert af.estimate_resident_gb(int(21.77 * GIB), "fish_drama3") < 22.0


def test_catalog_rows_show_what_a_load_needs_with_every_expert_layer_on_the_cpu():
    rows = [{"task": "tts", "family": "fish_drama3", "size_bytes": int(21.77 * GIB)}]
    with patch.object(af, "gpu_estimate_applies", lambda _audio_type: True):
        ri._estimate_audio_rows(rows)
    assert rows[0]["estimated_resident_gb"] == pytest.approx(8.5, abs = 0.01)


def _preflight(model, request, *, free_gb):
    import utils.hardware as hardware

    from core.inference import audio_cpp_server as srv

    config = SimpleNamespace(identifier = model.id, audio_type = "audiocpp_tts", audio_cpp = model)
    placement = ri._LoadPlacement(None, None, False, False)
    availability = ri._NativeAudioAvailability({0: free_gb}, {0: 0.0})
    with (
        patch.object(srv, "model_runtime_problem", lambda _model: None),
        patch.object(ri, "_native_audio_cpu_load", lambda *_a: False),
        patch.object(ri, "_native_audio_post_handoff_free_gb", lambda: availability),
        patch("utils.hardware.get_device", return_value = hardware.DeviceType.CUDA),
        patch.object(hardware, "IS_ROCM", False),
        patch("core.inference.native_audio.native_audio_security_targets", return_value = [model.id]),
        patch(
            "utils.hardware.prepare_gpu_selection",
            return_value = ([0], {"selection_mode": "fallback_all"}),
        ),
    ):
        return asyncio.run(ri._preflight_native_audio_placement(config, request, placement))


def test_automatic_keeps_enough_expert_layers_in_cpu_ram_to_fit_the_card():
    # Not downloaded yet: the size guess puts fewer bytes in each layer, so more layers move.
    request = LoadRequest(model_path = "Jmica/Drama-3-GGUF")
    placed = _preflight(_drama(), request, free_gb = 14.6)
    assert placed.resolved_gpu_ids == [0]
    assert placed.native_cpu_expert_layers == 24
    assert placed.native_required_gb <= 14.6


def test_automatic_uses_the_real_split_when_the_file_is_on_disk(tmp_path, monkeypatch):
    path = tmp_path / "drama-3-backbone-4bit-experts-Q4_K_S.gguf"
    _write_drama_like_gguf(path)
    # Stand the tiny file in for the published one: 16.875 of 21.766 GiB in expert banks.
    monkeypatch.setattr(moe, "_expert_bytes_in", lambda *_a: int(16.875 * GIB))
    request = LoadRequest(model_path = "Jmica/Drama-3-GGUF")
    placed = _preflight(_drama(21.766, local_path = str(path)), request, free_gb = 14.6)
    assert placed.native_cpu_expert_layers == 21
    assert placed.native_required_gb == pytest.approx(14.41, abs = 0.01)


def test_a_requested_count_is_kept_and_sized():
    request = LoadRequest(model_path = "Jmica/Drama-3-GGUF", audio_cpu_expert_layers = 40)
    placed = _preflight(_drama(), request, free_gb = 14.6)
    assert placed.native_cpu_expert_layers == 40
    assert placed.native_required_gb == pytest.approx(8.5, abs = 0.01)


def test_a_card_too_small_even_with_every_expert_on_the_cpu_is_refused_plainly():
    request = LoadRequest(model_path = "Jmica/Drama-3-GGUF")
    with pytest.raises(HTTPException) as raised:
        _preflight(_drama(), request, free_gb = 3.4)
    detail = raised.value.detail
    assert detail["code"] == "out_of_memory"
    assert detail["message"].startswith(
        "No single GPU has enough free memory for Drama-3-GGUF, even with all of its expert "
        "layers in CPU RAM. It needs about 8.5 GB"
    )
    assert "offload_options" not in detail


def test_a_requested_count_that_does_not_fit_still_points_at_offload(monkeypatch):
    monkeypatch.setattr(af, "offload_options", lambda model: ["cpu_expert_layers"])
    request = LoadRequest(model_path = "Jmica/Drama-3-GGUF", audio_cpu_expert_layers = 4)
    with pytest.raises(HTTPException) as raised:
        _preflight(_drama(), request, free_gb = 14.6)
    detail = raised.value.detail
    assert "even with all of its expert layers" not in detail["message"]
    assert detail["offload_options"] == ["cpu_expert_layers"]


def test_the_runtime_gets_the_count_as_its_shared_moe_option():
    assert _moe_overrides(_drama(), 21) == {"moe_cpu_expert_layers": "21"}
    assert _moe_overrides(_drama(), None) == {}
    assert _moe_overrides(dataclasses.replace(_drama(), family = "neutts"), 21) == {}
