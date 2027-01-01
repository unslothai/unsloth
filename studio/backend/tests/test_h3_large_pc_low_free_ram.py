# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import platform
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import core.inference.video as v  # noqa: E402
import test_h3_released_host_floor as small_pc  # noqa: E402
from core.inference import diffusion_memory  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from core.inference import video_minimax_h3_residency as residency_mod  # noqa: E402
from core.inference import video_minimax_h3_te as te_mod  # noqa: E402
from test_h3_released_host_floor import (  # noqa: E402,F401
    _linux_nvidia,
    card,
    fake_runtime,
    host,
)
from test_h3_video_carve_out_host_ram import _Admitted, _cuda_torch  # noqa: E402
from test_h3_video_preload_host_ram import GB, _target  # noqa: E402

TOTAL = 50.5
USABLE = {8: 7.6, 12: 11.9, 16: 15.6, 24: 24.4}


@pytest.fixture(autouse = True)
def _own_plan():
    settle = getattr(vmh3, "h3_settle_small_plan", lambda small: None)
    settle(False)
    yield
    settle(False)


class _Weights:
    def __init__(self, *nbytes):
        self._tensors = [
            types.SimpleNamespace(numel = lambda n = n: n, element_size = lambda: 1) for n in nbytes
        ]

    def parameters(self):
        return list(self._tensors)

    def buffers(self):
        return []


def _denoiser():
    whole = _Weights(small_pc.TOP, *[small_pc.BLOCK] * 50)
    whole.transformer_blocks = [_Weights(small_pc.BLOCK) for _ in range(50)]
    return whole


def _load(monkeypatch, usable_gb):
    from core.inference import diffusion_prequant as prequant

    class Residency(small_pc._Residency):
        def __init__(self, *_a, **_k):
            super().__init__(on_card = 0)
            self.blocks = [types.SimpleNamespace(low_cpu_mem_usage = True)] * 50

        def fit(self, *_a, **_k):
            raise v.VideoLoadStopped("far enough")

    with monkeypatch.context() as m:
        _cuda_torch()
        diffusers = sys.modules["diffusers"]
        diffusers.ComponentsManager = small_pc._FakeComponentsManager
        diffusers.ModularPipeline = small_pc._FakeModularPipeline
        diffusers.MiniMaxH3Transformer3DModel = object
        m.setattr(
            small_pc._FakeModularPipe,
            "update_components",
            lambda self, **parts: vars(self).update(parts),
            raising = False,
        )
        for module, name, value in (
            (prequant, "resolve_prequant_source", types.SimpleNamespace(location = "here")),
            (prequant, "load_prequantized_transformer", _denoiser()),
            (prequant, "stream_prequantized_module", "stream_lazy"),
            (v, "video_family_prequant_available", True),
            (v, "_h3_free_device_bytes", int(usable_gb * GB)),
            (v, "_h3_signed_free_device_bytes", int(usable_gb * GB)),
            (v, "_h3_dense_denoiser_resident_bytes", (20 * GB, 36 * GB)),
            (v, "_h3_resident_pin_deferral", None),
            (diffusion_memory, "cuda_reusable_cache_bytes", 0),
            (te_mod, "load_h3_quantized_text_encoder", types.SimpleNamespace()),
            (te_mod, "h3_te_pin_yields", False),
            (te_mod, "stream_h3_text_encoder", "stream"),
            (v.VideoBackend, "_h3_te_quant_scheme", "int8"),
            (v.VideoBackend, "_h3_te_index_source", small_pc.H3.base_repo),
            (residency_mod, "pin_streamed_top_level_group", True),
            (residency_mod, "install_h3_stream_prefetch", 50),
        ):
            fake = lambda *_a, _value = value, **_k: _value  # noqa: E731
            m.setattr(module, name, staticmethod(fake) if module is v.VideoBackend else fake)
        m.setattr(residency_mod, "H3Residency", Residency)
        with pytest.raises(v.VideoLoadStopped):
            small_pc._load_on_cuda(v.VideoBackend(), transformer_quant = "int8")
    return v._h3_initial_fit_canvas(small_pc.H3, "cuda")


def test_the_first_clip_renders_with_the_free_ram_of_a_32_gb_pc(host, fake_runtime, monkeypatch):
    """RTX 3080 Ti, 47 GiB of RAM, 33 GB free: loaded for minutes, then every clip was refused (needs 38 GB)."""
    host(total_gb = TOTAL, available_gb = 33.0)
    assert _load(monkeypatch, USABLE[12]) == small_pc.H3.ui_default_resolution
    host(total_gb = TOTAL, available_gb = 33.0 - 24.6, held_gb = 24.6)
    with pytest.raises(_Admitted):
        small_pc._render_streamed(monkeypatch, 12.4)


def test_with_the_ram_free_the_plan_stays(host, fake_runtime, monkeypatch):
    host(total_gb = TOTAL, available_gb = 33.0)
    _load(monkeypatch, USABLE[12])
    assert vmh3.h3_small_host()
    host(total_gb = TOTAL, available_gb = 45.0)
    assert _load(monkeypatch, USABLE[12]) == (1024, 1024)
    assert not vmh3.h3_small_host()
    assert vmh3.h3_released_set_gb() == vmh3.H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB


def test_the_plan_of_a_load_holds_for_its_clips(host, fake_runtime, monkeypatch):
    host(total_gb = TOTAL, available_gb = 33.0)
    _load(monkeypatch, USABLE[12])
    host(total_gb = TOTAL, available_gb = 48.0)
    assert vmh3.h3_small_host() and vmh3._h3_budgeted_pins_apply()
    assert v._h3_initial_fit_canvas(small_pc.H3, "cuda") == small_pc.H3.ui_default_resolution


def _settled(
    monkeypatch,
    usable_gb,
    quantised = True,
):
    monkeypatch.setattr(v, "_h3_signed_free_device_bytes", lambda *a, **k: int(usable_gb * GB))
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda *a, **k: 0)
    v._h3_settle_host_plan(small_pc.H3, _target(), _denoiser(), "int8", quantised)
    return vmh3._small_plan_by_free_ram


@pytest.mark.parametrize("total_gb", [25.8, 33.4, 50.5, 67.4, 101.0, 137.4])
@pytest.mark.parametrize("card_gb", sorted(USABLE))
def test_only_a_pc_the_usual_plan_refuses_changes(host, monkeypatch, total_gb, card_gb):
    changed = []
    for free_gb in range(16, int(total_gb) + 1):
        host(total_gb = total_gb, available_gb = float(free_gb), held_gb = 0.0)
        small = _settled(monkeypatch, USABLE[card_gb])
        given = v._h3_default_clip_release_gb(small_pc.H3, _denoiser(), "cuda", "int8", None)
        usual = 40.0 - given
        if total_gb < 40 or free_gb >= usual + 0.5:
            assert not small, (free_gb, given)
        elif small:
            changed.append(free_gb)
            need = vmh3.h3_released_host_ram_gb(given, 0.0, budgeted_pins = True)
            assert need < usual and free_gb + 0.5 >= need, (free_gb, given)
        else:
            assert free_gb + 0.5 < min(29.0, 34.0 - given if given >= 4 else 29.0) or usual <= 26.5
    if total_gb < 40:
        assert not changed
    elif card_gb < 24:
        assert changed and changed == list(range(changed[0], changed[-1] + 1))


@pytest.mark.parametrize(
    "free_gb, small", [(27.0, False), (27.8, True), (28.5, True), (36.5, False)]
)
def test_a_load_let_in_with_little_ram_still_draws_its_clips(host, monkeypatch, free_gb, small):
    """16 GB card that gives 4.2 GB back, 28.5 GB free: loaded for minutes, then every clip asked for 36 GB."""
    monkeypatch.setattr(v, "_h3_default_clip_release_gb", lambda *a, **k: 4.2)
    host(total_gb = TOTAL, available_gb = free_gb, held_gb = 0.0)
    assert _settled(monkeypatch, USABLE[16]) is small
    need = vmh3.h3_released_host_ram_gb(4.2, 0.0, budgeted_pins = True)
    assert (free_gb + 0.5 >= need) is (free_gb > 27.0)


@pytest.mark.parametrize("case", ["Windows", "WSL2", "AMD", "switch", "floor switch", "bf16"])
def test_where_it_was_not_measured_nothing_changes(host, card, monkeypatch, case):
    host(total_gb = TOTAL, available_gb = 33.0)
    card(12282)
    if case == "Windows":
        monkeypatch.setattr(platform, "system", lambda: "Windows")
    elif case == "WSL2":
        monkeypatch.setattr(small_pc.path_utils, "_is_wsl", lambda: True)
    elif case == "AMD":
        small_pc._radeon(monkeypatch, "gfx1201")
    elif case == "switch":
        monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
    elif case == "floor switch":
        monkeypatch.setenv(small_pc.ENV, "0")
    assert _settled(monkeypatch, USABLE[12], quantised = case != "bf16") is False


@pytest.mark.parametrize("total_mib", [8188, 12282, 16376])
def test_a_load_whose_clips_would_all_be_refused_says_so_first(host, card, total_mib):
    host(total_gb = TOTAL, available_gb = 22.0)
    card(total_mib)
    with pytest.raises(RuntimeError, match = "needs about 29 GB of free system RAM") as refused:
        small_pc._gate()
    assert "22 GB of 50 GB is free, so it was not downloaded or loaded" in str(refused.value)
    for free_gb in (28.6, 33.0, 45.0):
        host(total_gb = TOTAL, available_gb = free_gb)
        small_pc._gate()


def test_the_refusal_counts_the_model_that_is_unloaded_first(host, card, monkeypatch):
    from core.inference import gpu_residency

    host(total_gb = TOTAL, available_gb = 22.0)
    card(12282)
    monkeypatch.setattr(gpu_residency, "outgoing_server_host_bytes", lambda: 9 * GB)
    small_pc._gate()


@pytest.mark.parametrize("free_gb", [23.0, 26.0])
def test_a_card_that_keeps_more_than_foreseen_may_load(host, card, free_gb):
    """The prediction leaves out what a card without a desktop gives back: such a PC rendered, so it still loads."""
    host(total_gb = TOTAL, available_gb = free_gb)
    card(24564)
    small_pc._gate()


@pytest.mark.parametrize(
    "case, needs, loads_from",
    [
        ("Windows", 40, 36.0),
        ("WSL2", 36, 36.0),
        ("AMD", 32, 31.8),
        ("AMD without a small plan", 40, 39.5),
        ("switch", 36, 36.0),
    ],
)
def test_where_only_the_usual_plan_exists_the_refusal_comes_before_the_load(
    host, card, monkeypatch, case, needs, loads_from
):
    card(16304 if case == "AMD" else 12282)
    if case == "Windows":
        monkeypatch.setattr(platform, "system", lambda: "Windows")
    elif case == "WSL2":
        monkeypatch.setattr(small_pc.path_utils, "_is_wsl", lambda: True)
    elif case == "switch":
        monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
    else:
        small_pc._radeon(monkeypatch, "gfx1201" if case == "AMD" else "gfx1100")
    host(total_gb = TOTAL, available_gb = 30.0)
    with pytest.raises(RuntimeError, match = f"needs about {needs} GB of free system RAM.*GGUF"):
        small_pc._gate()
    host(total_gb = TOTAL, available_gb = loads_from - 0.5 - 0.6)
    with pytest.raises(RuntimeError, match = "was not downloaded or loaded"):
        small_pc._gate()
    host(total_gb = TOTAL, available_gb = loads_from)
    small_pc._gate()
