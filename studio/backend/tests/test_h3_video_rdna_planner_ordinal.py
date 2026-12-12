# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The H3 video download planner asks the RDNA int8 route about the SELECTED card, not card 0.

The planner runs outside the device scope, so ``resolve_diffusion_device_target()`` without an ordinal answers for
the current device (card 0). On a mixed-arch ROCm host (an RDNA APU plus a dGPU) a non-zero selection then picked
the wrong hosted file. CPU only: the target resolver and the RDNA verdict are faked."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

pytest.importorskip("torch")

from core.inference import video as V  # noqa: E402

H3 = SimpleNamespace(name = "minimax-h3")


@pytest.fixture
def rdna_only_on_card_1(monkeypatch):
    seen: list = []

    def fake_target(*, ordinal = None):
        seen.append(ordinal)
        return SimpleNamespace(ordinal = ordinal)

    def fake_reason(
        fam,
        target,
        scheme,
        *,
        probe = False,
    ):
        return "rdna" if getattr(target, "ordinal", None) == 1 else None

    monkeypatch.setattr(V, "resolve_diffusion_device_target", fake_target)
    monkeypatch.setattr(V, "_h3_video_rdna_int8_reason", fake_reason)
    return seen


def test_rdna_reads_without_torchao_uses_selected_ordinal(rdna_only_on_card_1):
    assert V._h3_video_rdna_reads_without_torchao(H3, "int8", gpu_ordinal = 1) is True
    assert rdna_only_on_card_1 == [1]
    # No selection keeps the old default answer (current device).
    assert V._h3_video_rdna_reads_without_torchao(H3, "int8") is False
    assert rdna_only_on_card_1[-1] is None


def test_source_list_and_verified_forward_ordinal(rdna_only_on_card_1, monkeypatch):
    import inspect

    for fn in (
        V.VideoBackend._denoiser_prequant_source_list,
        V.VideoBackend._denoiser_prequant_verified,
    ):
        assert "gpu_ordinal" in inspect.signature(fn).parameters, fn.__name__

    calls: list = []
    real = V._h3_video_rdna_reads_without_torchao

    def spy(
        fam,
        quant,
        gpu_ordinal = None,
    ):
        calls.append(gpu_ordinal)
        return real(fam, quant, gpu_ordinal)

    monkeypatch.setattr(V, "_h3_video_rdna_reads_without_torchao", spy)
    from core.inference import diffusion_prequant, video_denoiser_prequant

    src = SimpleNamespace(kind = "repo", location = "x/y")
    monkeypatch.setattr(diffusion_prequant, "resolve_prequant_source", lambda *a, **k: src)
    monkeypatch.setattr(video_denoiser_prequant, "hosted_denoiser_refused", lambda *a, **k: False)
    fam = SimpleNamespace(name = "minimax-h3", modular_workflow = True)
    V.VideoBackend._denoiser_prequant_source_list(fam, "int8", "base", gpu_ordinal = 1)
    assert calls == [1]


@pytest.mark.parametrize("local_files_only", [True, False])
def test_verified_hands_ordinal_to_the_file_probe(
    rdna_only_on_card_1, monkeypatch, local_files_only
):
    seen: dict = {}

    def probe(name, ret):
        def fake(*a, **k):
            seen[name] = k.get("gpu_ordinal")
            return ret

        return staticmethod(fake)

    monkeypatch.setattr(
        V.VideoBackend, "_denoiser_prequant_covered", staticmethod(lambda *a, **k: True)
    )
    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_cached_repo", probe("cached", "x/y"))
    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_hub_files", probe("hub", ("x/y", [])))
    from core.inference import diffusion_prequant

    monkeypatch.setattr(
        diffusion_prequant, "restricted_prequant_load_supported", lambda *a, **k: True
    )
    fam = SimpleNamespace(name = "minimax-h3", modular_workflow = True)
    assert V.VideoBackend()._denoiser_prequant_verified(
        fam, "int8", "base", None, None, local_files_only = local_files_only, gpu_ordinal = 1
    )
    assert seen == {"cached" if local_files_only else "hub": 1}
