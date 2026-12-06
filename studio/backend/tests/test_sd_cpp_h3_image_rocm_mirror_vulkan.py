# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image GGUF loads on an AMD ROCm host (Linux, or Windows with the HIP SDK).

The pinned mirror release ships no ROCm bundle, so a ROCm request installs the upstream ROCm build of the release the
mirror tag descends from (master-982), which predates MiniMax-H3-Image (upstream master-1088). Every H3-Image GGUF
load was then refused with "the installed sd.cpp build predates 'minimax-h3-image' support". Image loads of a family
only the mirror carries now ask for the mirror's Vulkan build at every image resolution site, so none of them
reinstalls the others' build; families the upstream ROCm build runs keep ROCm."""

from __future__ import annotations

import types

import pytest

from core.inference import diffusion_engine_router as r
from core.inference import sd_cpp_backend as sd_backend
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import ENGINE_SD_CPP

from .test_diffusion_engine_router import (  # noqa: F401 -- the autouse fixture resets router state
    _clean_env_and_state,
    _set_runnable,
)

_H3I_REPO = "unsloth/MiniMax-H3-Image-GGUF"
_ENVS = (
    "UNSLOTH_SD_CPP_WINDOWS_ROCM",
    "UNSLOTH_SD_CPP_TAG",
    "UNSLOTH_SD_CPP_REPO",
    "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK",
    "UNSLOTH_SD_CPP_H3_MIRROR_VULKAN",
    "UNSLOTH_DIFFUSION_SD_CPP_INSTALL",
    "UNSLOTH_DIFFUSION_SD_CPP_DEVICE",
)


def _h3i():
    fam = detect_family(_H3I_REPO)
    assert fam is not None and fam.name == "minimax-h3-image"
    return fam


@pytest.fixture
def fake_settings(monkeypatch):
    from storage import studio_db

    store: dict = {}
    monkeypatch.setattr(
        studio_db, "get_app_setting", lambda key, fallback = None: store.get(key, fallback)
    )
    monkeypatch.setattr(
        studio_db,
        "upsert_app_settings",
        lambda settings, **_k: store.update(settings) or dict(store),
    )
    return store


class _Tree:
    """The managed sd.cpp tree: one build at a time. The mirror's Vulkan build carries the H3-Image marker; the
    upstream ROCm build (the fallback for the pinned tag) does not."""

    def __init__(
        self,
        tmp_path,
        resident = None,
    ):
        self.tmp_path = tmp_path
        self.accel = resident
        self.ensured: list[str] = []

    def binary(self, accel):
        path = self.tmp_path / f"sd-cli-{accel}"
        body = b"MiniMax-H3-Image" if accel != "rocm" else b"MiniMax-H3 P-H3-Image"
        path.write_bytes(b"ELF-ish padding " * 64 + body + b" trailing")
        return str(path)

    def accel_of(self, binary):
        if not binary:
            return None
        return str(binary).rsplit("sd-cli-", 1)[-1]

    def ensure(
        self,
        *,
        allow_install = True,
        accelerator = "cpu",
    ):
        accel = "cpu" if accelerator in ("auto", "cpu") else accelerator
        if allow_install and self.accel != accel:
            self.ensured.append(accel)
            self.accel = accel
        return self.binary(self.accel) if self.accel else None


@pytest.fixture
def amd_host(monkeypatch, tmp_path, fake_settings):
    """An AMD host with a ROCm torch. ``host(system)`` picks Linux or Windows (HIP SDK present)."""
    for env in _ENVS:
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(sd_backend, "_image_mirror_vulkan_logged", set(), raising = False)

    def _make(
        system = "Linux",
        machine = None,
        resident = None,
    ):
        tree = _Tree(tmp_path, resident)
        windows = system == "Windows"
        monkeypatch.setattr(sd_backend, "_on_windows", lambda: windows)
        monkeypatch.setattr(
            sd_backend, "windows_hip_runtime_missing_dlls", lambda: [] if windows else None
        )
        monkeypatch.setattr(
            "platform.machine", lambda: machine or ("AMD64" if windows else "x86_64")
        )
        monkeypatch.setattr(
            r,
            "resolve_diffusion_device_target",
            lambda: types.SimpleNamespace(backend = "rocm", device = "cuda"),
        )
        monkeypatch.setattr(
            sd_backend,
            "resolve_diffusion_device_target",
            lambda: types.SimpleNamespace(backend = "rocm", device = "cuda", dtype = None),
            raising = False,
        )
        for mod in (r, sd_backend):
            monkeypatch.setattr(mod, "ensure_sd_server_binary", lambda **_k: None)
            monkeypatch.setattr(mod, "ensure_sd_cpp_binary", tree.ensure)
            monkeypatch.setattr(mod, "_managed_tree_in_use", lambda: False)
            monkeypatch.setattr(mod, "_install_allowed", lambda: True)
        monkeypatch.setattr(sd_backend, "_installed_accelerator_of", tree.accel_of)
        monkeypatch.setattr(r, "_pin_moved", lambda *_a: False)
        monkeypatch.setattr(
            r, "_accelerator_changed", lambda b, a: tree.accel_of(b) != a, raising = False
        )
        monkeypatch.setattr(sd_backend, "_tree_in_use", lambda _b: False)
        _set_runnable(monkeypatch)
        return tree

    return _make


# ── The premise, re-checked whenever DEFAULT_TAG moves ──


def test_the_pinned_mirror_release_ships_vulkan_but_no_rocm_on_linux_and_windows():
    inst = sd_backend._installer_module()
    names = list(inst.PINNED_RELEASE_ASSETS[inst.DEFAULT_TAG])

    def pick(system, machine, accel):
        return inst.resolve_release_asset(names, system = system, machine = machine, accelerator = accel)

    for system, machine in (("Linux", "x86_64"), ("Windows", "AMD64")):
        assert pick(system, machine, "rocm") is None
        assert "vulkan" in (pick(system, machine, "vulkan") or "")
    assert inst.is_mirror_only_tag(inst.DEFAULT_TAG)


def test_the_upstream_base_of_the_pin_predates_h3_image_only():
    inst = sd_backend._installer_module()
    assert inst.upstream_tag_for(inst.DEFAULT_TAG) == "master-982-0518b34"
    assert inst.upstream_fallback_lacks_marker("MiniMax-H3-Image")
    assert sd_backend.family_needs_mirror_build(_h3i())
    # A base at or after upstream master-1088 carries it; unknown markers never change a route.
    assert not inst.upstream_fallback_lacks_marker(
        "MiniMax-H3-Image", "master-1088-32d516c-uabcdef0"
    )
    assert not inst.upstream_fallback_lacks_marker("MOSS-Image")
    assert not inst.upstream_fallback_lacks_marker(None)
    for name in ("z-image", "moss-image"):
        fam = detect_family(name)
        assert fam is not None and not sd_backend.family_needs_mirror_build(fam), name


# ── The load: the router, the prediction, the probes and the backend agree on the mirror's Vulkan build ──


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_an_h3_image_gguf_on_rocm_installs_the_mirror_vulkan_build_and_loads_natively(
    amd_host, system
):
    """On main this installs the upstream ROCm build and refuses: "predates 'minimax-h3-image' support"."""
    tree = amd_host(system)
    fam = _h3i()
    assert r.predict_engine(fam, model_kind = "gguf") == ENGINE_SD_CPP
    r.select_and_activate_engine(fam, model_kind = "gguf")
    assert r.active_engine_name() == ENGINE_SD_CPP
    assert tree.ensured == ["vulkan"], tree.ensured
    assert r.native_binary_installed(fam = fam)


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_a_resident_upstream_rocm_build_is_replaced_not_refused(amd_host, system):
    """A ROCm host that already ran another family has the upstream ROCm build resident."""
    tree = amd_host(system, resident = "rocm")
    fam = _h3i()
    assert not r.native_binary_installed(fam = fam)
    assert r._resident_build_upgrades_on_load(None, fam)
    assert r.predict_engine(fam, model_kind = "gguf") == ENGINE_SD_CPP
    r.select_and_activate_engine(fam, model_kind = "gguf")
    assert r.active_engine_name() == ENGINE_SD_CPP
    assert tree.ensured == ["vulkan"], tree.ensured


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_every_image_resolution_site_answers_the_same_build(amd_host, system):
    amd_host(system)
    fam = _h3i()
    assert r.image_build_accelerator("rocm", None, fam) == "vulkan"
    backend = sd_backend.SdCppDiffusionBackend()
    backend._loading_family = fam
    assert backend._load_accelerator() == "vulkan"
    # Without the family (and for every other family) the request stays ROCm.
    assert r.image_build_accelerator("rocm", None, None) == "rocm"
    backend._loading_family = detect_family("z-image")
    assert backend._load_accelerator() == "rocm"


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_the_backend_resolves_and_accepts_the_mirror_vulkan_build(amd_host, system):
    tree = amd_host(system)
    backend = sd_backend.SdCppDiffusionBackend()
    backend._loading_family = _h3i()
    mode, server, engine = backend._resolve_backend()
    assert mode == "oneshot" and server is None
    assert tree.accel_of(engine.binary) == "vulkan"
    assert tree.ensured == ["vulkan"], tree.ensured


# ── Unchanged routes ──


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_other_families_keep_the_rocm_build(amd_host, system):
    tree = amd_host(system)
    r.select_and_activate_engine(detect_family("z-image"), model_kind = "gguf", engine = "sd_cpp")
    assert tree.ensured == ["rocm"], tree.ensured


@pytest.mark.parametrize(
    "env,value",
    [
        ("UNSLOTH_SD_CPP_H3_MIRROR_VULKAN", "0"),
        ("UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK", "0"),
        ("UNSLOTH_SD_CPP_TAG", "master-982-0518b34"),
        ("UNSLOTH_SD_CPP_TAG", ""),
        ("UNSLOTH_SD_CPP_REPO", "leejet/stable-diffusion.cpp"),
    ],
)
@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_a_user_override_keeps_the_rocm_build(amd_host, monkeypatch, system, env, value):
    tree = amd_host(system)
    monkeypatch.setenv(env, value)
    assert r.image_build_accelerator("rocm", None, _h3i()) == "rocm"
    with pytest.raises(ValueError, match = "predates 'minimax-h3-image' support"):
        r.select_and_activate_engine(_h3i(), model_kind = "gguf")
    assert tree.ensured == ["rocm"], tree.ensured


def test_forcing_windows_rocm_keeps_the_rocm_build(amd_host, monkeypatch):
    amd_host("Windows")
    monkeypatch.setenv("UNSLOTH_SD_CPP_WINDOWS_ROCM", "1")
    assert r.image_build_accelerator("rocm", None, _h3i()) == "rocm"


def test_a_recorded_vulkan_failure_keeps_the_rocm_request(amd_host, monkeypatch):
    amd_host("Linux")
    monkeypatch.setattr(
        sd_backend, "accelerator_runtime_failed", lambda klass, card = None: klass == "vulkan"
    )
    assert r.image_build_accelerator("rocm", None, _h3i()) == "rocm"


def test_a_host_the_mirror_ships_no_vulkan_for_keeps_rocm(amd_host):
    amd_host("Linux", machine = "aarch64")
    assert r.image_build_accelerator("rocm", None, _h3i()) == "rocm"


def test_a_mirror_release_with_a_rocm_bundle_keeps_rocm(amd_host, monkeypatch):
    amd_host("Linux")
    inst = sd_backend._installer_module()
    names = dict(inst.PINNED_RELEASE_ASSETS[inst.DEFAULT_TAG])
    names[f"sd-{inst.DEFAULT_TAG}-bin-Linux-Ubuntu-22.04-x86_64-rocm.zip"] = "0" * 64
    monkeypatch.setitem(inst.PINNED_RELEASE_ASSETS, inst.DEFAULT_TAG, names)
    assert r.image_build_accelerator("rocm", None, _h3i()) == "rocm"


@pytest.mark.parametrize("accelerator", ["cuda", "vulkan", "cpu", "auto"])
def test_only_a_rocm_request_is_redirected(amd_host, accelerator):
    amd_host("Linux")
    assert sd_backend.image_family_install_accelerator(accelerator, _h3i()) == accelerator


def test_h3_video_on_linux_rocm_is_unchanged(amd_host):
    """The upstream ROCm build carries the H3 video model, so only Windows video takes the mirror Vulkan build."""
    amd_host("Linux")
    assert sd_backend.h3_install_accelerator("rocm") == "rocm"


def test_the_kill_switch_also_keeps_windows_h3_video_on_rocm(amd_host, monkeypatch):
    amd_host("Windows")
    monkeypatch.setattr(sd_backend, "_h3_mirror_vulkan_logged", False, raising = False)
    assert sd_backend.h3_install_accelerator("rocm") == "vulkan"
    monkeypatch.setenv("UNSLOTH_SD_CPP_H3_MIRROR_VULKAN", "0")
    assert sd_backend.h3_install_accelerator("rocm") == "rocm"
