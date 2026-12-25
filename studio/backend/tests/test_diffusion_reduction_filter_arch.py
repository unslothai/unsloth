# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.1, Z-Image and Qwen-Image pin inductor's reduction-config filter on sm80, sm86, sm89, sm120 and B200 (sm100), so
one seed renders one image in every fresh server there.

A few of their norm reductions get several configs that sum in different orders, and a cold-cache server benchmarks
them in its own process on near-equal timings: fresh servers rendered 2-4 variants per seed on an RTX PRO 6000, A100
and L4, and on B200 for all three; on sm86 only Z-Image was measured (RTX 3090). The opt-in is
per (family, compute capability)."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
from torch.torch_version import TorchVersion  # noqa: E402


from core.inference import diffusion_compile_config as cc  # noqa: E402
from core.inference import diffusion_speed as ds  # noqa: E402

# Studio reads +rocm too (AMD wheels leave torch.version.hip unset); fake NVIDIA clears both.
_CUDA_TORCH_VERSION = TorchVersion(str(torch.__version__).split("+")[0] + "+cu130")

_SM120 = (12, 0)
_PINNED_ARCHS = ((8, 0), (8, 6), (8, 9), (12, 0))
_IMAGE_FAMILIES = ("flux.1", "z-image", "qwen-image", "flux.1-kontext", "qwen-image-edit")
_QWEN_FAMILIES = ("qwen-image", "qwen-image-edit", "qwen-image-layered")
_FLUX1_FAMILIES = ("flux.1", "flux.1-kontext")
_B200_PINNED = (*_QWEN_FAMILIES, "z-image", *_FLUX1_FAMILIES)


def _family(name):
    from core.inference import diffusion_families, video_families
    for fam in (*video_families._FAMILIES, *diffusion_families._FAMILIES):
        if fam.name == name:
            return fam
    raise AssertionError(f"no family {name}")


def _on(monkeypatch, cap):
    monkeypatch.setattr(cc, "_device_capability", lambda: cap)


def _filter_reaching_compile(monkeypatch, family):
    seen = {}

    def fake_compile(pipe, logger, **kwargs):
        seen.update(kwargs)
        return False

    monkeypatch.setattr(ds, "compile_eligible", lambda *a, **k: True)
    monkeypatch.setattr(ds, "_compile_repeated_blocks", fake_compile)
    target = types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16, backend = "cuda")
    ds.apply_speed_optims(
        types.SimpleNamespace(), target, is_gguf = False, family = family, speed_mode = ds.SPEED_DEFAULT
    )
    return seen["filter_reductions"]


@pytest.mark.parametrize("cap", _PINNED_ARCHS)
@pytest.mark.parametrize("name", _IMAGE_FAMILIES)
def test_image_family_opts_in_on_the_pinned_archs(monkeypatch, name, cap):
    fam = _family(name)
    assert cap in fam.filter_reduction_configs_archs
    _on(monkeypatch, cap)
    assert cc.family_filters_reductions(fam) is True
    assert _filter_reaching_compile(monkeypatch, fam) is True


def test_the_race_families_share_one_arch_list():
    from core.inference import diffusion_families

    for name in _IMAGE_FAMILIES:
        expected = (
            diffusion_families._FLUX1_REDUCTION_RACE_ARCHS
            if name in _FLUX1_FAMILIES
            else diffusion_families._QWEN_REDUCTION_RACE_ARCHS
            if name in _B200_PINNED
            else diffusion_families._REDUCTION_RACE_ARCHS
        )
        if name == "z-image":
            # + gfx1151: the explicit int8 W8A8 build raced there across fresh processes
            expected = tuple(expected) + ("gfx1151",)
        assert tuple(_family(name).filter_reduction_configs_archs) == tuple(expected)
    assert set(diffusion_families._REDUCTION_RACE_ARCHS) == set(_PINNED_ARCHS)
    assert set(diffusion_families._QWEN_REDUCTION_RACE_ARCHS) == {*_PINNED_ARCHS, (10, 0)}
    assert set(diffusion_families._FLUX1_REDUCTION_RACE_ARCHS) == {*_PINNED_ARCHS, (10, 0)}


@pytest.mark.parametrize("name", _B200_PINNED)
def test_b200_race_families_also_pin_on_b200(monkeypatch, name):
    _on(monkeypatch, (10, 0))
    fam = _family(name)
    assert cc.family_filters_reductions(fam) is True
    assert _filter_reaching_compile(monkeypatch, fam) is True


@pytest.mark.parametrize("cap", [(10, 0), (10, 3), (9, 0), (7, 5), (12, 1), None])
@pytest.mark.parametrize("name", _IMAGE_FAMILIES)
def test_image_family_keeps_inductor_pick_elsewhere(monkeypatch, name, cap):
    if cap == (10, 0) and name in _B200_PINNED:
        pytest.skip(
            "FLUX.1, Qwen-Image and Z-Image pin on B200 (test_b200_race_families_also_pin_on_b200)"
        )
    _on(monkeypatch, cap)
    fam = _family(name)
    assert cc.family_filters_reductions(fam) is False
    assert _filter_reaching_compile(monkeypatch, fam) is False


@pytest.mark.parametrize("name", ["sdxl", "wan2.1-t2v-1.3b"])
def test_unmeasured_families_stay_off_on_sm120(monkeypatch, name):
    _on(monkeypatch, _SM120)
    assert cc.family_filters_reductions(_family(name)) is False


def test_all_arch_opt_in_still_applies_everywhere(monkeypatch):
    for cap in (_SM120, (10, 0), None):
        _on(monkeypatch, cap)
        assert cc.family_filters_reductions(_family("ltx-2")) is True


def test_no_family_or_plain_object(monkeypatch):
    _on(monkeypatch, _SM120)
    assert cc.family_filters_reductions(None) is False
    assert cc.family_filters_reductions(types.SimpleNamespace()) is False
    assert (
        cc.family_filters_reductions(
            types.SimpleNamespace(filter_reduction_configs_archs = [[12, 0]])
        )
        is True
    )


def test_capability_query_never_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_TORCH_VERSION, raising = False)

    def boom(*a, **k):
        raise RuntimeError("no device")

    monkeypatch.setattr(torch.cuda, "get_device_capability", boom)
    assert cc._device_capability() is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    assert cc._device_capability() == _SM120
    monkeypatch.setattr(torch.version, "hip", "6.4", raising = False)
    assert cc._device_capability() is None


def test_load_paths_key_the_bundle_on_the_same_decision():
    # the bundle key must follow the arch-scoped decision or a load reuses the wrong bundle
    import inspect

    from core.inference import diffusion

    src = inspect.getsource(diffusion)
    assert src.count("reduction_filter = family_filters_reductions(") == 2
    assert 'getattr(fam, "filter_reduction_configs"' not in src
    assert 'getattr(state.family, "filter_reduction_configs"' not in src


@pytest.mark.parametrize("cap", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), None])
@pytest.mark.parametrize(
    "repo", ["black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-9B"]
)
def test_klein_pins_the_reduction_filter_on_every_arch(monkeypatch, repo, cap):
    from core.inference.diffusion_families import detect_family

    fam = detect_family(repo)
    assert fam is not None and fam.name == "flux.2-klein"
    _on(monkeypatch, cap)
    assert cc.family_filters_reductions(fam) is True
    assert _filter_reaching_compile(monkeypatch, fam) is True


def test_klein_filter_kill_switch(monkeypatch):
    _on(monkeypatch, (7, 5))
    monkeypatch.setenv(cc.DYNAMIC_SCALE_RBLOCK_ENV, "1")
    assert cc.reduction_config_filter_available() is False


@pytest.mark.parametrize("cap", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), None])
@pytest.mark.parametrize(
    "repo", ["Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo"]
)
def test_qwen_image_21_pins_the_reduction_filter_on_every_arch(monkeypatch, repo, cap):
    from core.inference.diffusion_families import detect_family

    fam = detect_family(repo)
    assert fam is not None and fam.name == "qwen-image-2.1"
    _on(monkeypatch, cap)
    assert cc.family_filters_reductions(fam) is True
    assert _filter_reaching_compile(monkeypatch, fam) is True


def test_qwen_image_21_filter_kill_switch(monkeypatch):
    from core.inference.diffusion_families import detect_family

    _on(monkeypatch, (8, 9))
    monkeypatch.setenv(cc.DYNAMIC_SCALE_RBLOCK_ENV, "1")
    assert cc.reduction_config_filter_available() is False
    # The family still asks, but no pinned option reaches torch.compile.
    assert cc.family_filters_reductions(detect_family("Qwen/Qwen-Image-2.1")) is True
    kwargs = {"options": {}}
    assert ds.pin_reduction_configs(kwargs) is False
    assert ds.REDUCTION_FILTER_OPTION not in kwargs["options"]


@pytest.mark.parametrize("cap", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), None])
@pytest.mark.parametrize(
    "repo, name",
    [
        ("black-forest-labs/flux-3-image-klein-base", "flux.3-klein-base"),
        ("black-forest-labs/flux-3-image-klein", "flux.3-klein"),
    ],
)
def test_flux3_pins_the_reduction_filter_and_conv_pick_on_every_arch(monkeypatch, repo, name, cap):
    """Fresh L4 processes rendered one Klein base seed 0.003-0.007 LPIPS apart (per-process reduction-config and
    cuDNN conv picks); FLUX.3 shares FLUX.2 Klein's q/k RMSNorm and VAE, so it pins both the same way."""
    from core.inference.diffusion_families import detect_family

    fam = detect_family(repo)
    assert fam is not None and fam.name == name
    _on(monkeypatch, cap)
    assert cc.family_filters_reductions(fam) is True
    assert _filter_reaching_compile(monkeypatch, fam) is True
    assert fam.cudnn_benchmark is False


# Krea-2 pins on all arches: cached reduction configs made one INT8 seed render two ways.
@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), None])
def test_krea2_pins_the_reduction_filter_and_conv_pick_on_every_arch(monkeypatch, cap):
    _on(monkeypatch, cap)
    fam = _family("krea-2")
    assert fam.filter_reduction_configs is True
    assert cc.family_filters_reductions(fam) is True
    assert _filter_reaching_compile(monkeypatch, fam) is True
    # cudnn.benchmark decoded one fixed latent 3 ways over 3 fresh L4 homes.
    assert fam.cudnn_benchmark is False
