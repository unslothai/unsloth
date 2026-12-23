# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on a Mac with 36 to 64 GB: the int8 Gemma 4 encoder streams from its file for each new prompt instead of
holding 12 GB of Metal memory through the denoise and the decode."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_video_backend as tvb  # noqa: E402
from test_video_backend import fake_runtime  # noqa: E402,F401

# unsloth/LTX-2.5-GGUF distilled UD-Q4_K_XL, the default pick (14.00 GB).
_GGUF_BYTES = 14_000_000_000


def _mac(total_gib):
    """10 GiB taken by macOS and other apps, Metal's working set at 75% of RAM."""
    from core.inference.diffusion_memory import DeviceMemory

    total, working_set = total_gib * 1024, total_gib * 1024 * 3 // 4
    free = min(total - 10 * 1024, working_set)
    return lambda target: DeviceMemory(
        "mps", "mps", "unified_memory", free, working_set, metal_working_set_mib = working_set
    )


def _load(monkeypatch, tmp_path, total_gib):
    import core.inference.video as video_mod
    from core.inference.diffusion_device import DiffusionDeviceTarget

    started: list[dict] = []

    def _start(**kwargs):
        started.append(kwargs)
        return tvb._FakeLtx25Encoder()

    target = DiffusionDeviceTarget(
        device = "mps",
        dtype = sys.modules["torch"].bfloat16,
        backend = "mps",
        vendor = "apple",
        supports_model_cpu_offload = False,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )
    monkeypatch.setattr(video_mod, "resolve_diffusion_device_target", lambda *_a, **_k: target)
    monkeypatch.setattr(video_mod, "settled_snapshot_device_memory", _mac(total_gib))
    monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", _start)
    monkeypatch.setattr(
        "core.inference.diffusion_te_prequant.te_prequant_budget_scale", lambda *_a, **_k: 0.55
    )
    monkeypatch.setattr(
        "core.inference.video_ltx25.load_ltx25_transformer",
        lambda *_a, **_k: tvb._FakeTransformer(),
    )
    gguf = tmp_path / "model.gguf"
    with open(gguf, "wb") as fh:
        fh.truncate(_GGUF_BYTES)  # sparse
    status = tvb.VideoBackend().load_pipeline(
        str(tmp_path),
        gguf_filename = "model.gguf",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
    )
    return status, started


def test_a_48_gb_mac_loads_the_default_model(fake_runtime, monkeypatch, tmp_path):  # noqa: F811
    status, started = _load(monkeypatch, tmp_path, 48)
    assert status["loaded"] is True
    assert [k["resident"] for k in started] == [False]


def test_a_64_gb_mac_does_not_hold_the_encoder_through_the_render(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    _status, started = _load(monkeypatch, tmp_path, 64)
    assert [k["resident"] for k in started] == [False]


def test_a_128_gb_mac_keeps_the_encoder_resident(fake_runtime, monkeypatch, tmp_path):  # noqa: F811
    _status, started = _load(monkeypatch, tmp_path, 128)
    assert [k["resident"] for k in started] == [True]


def test_the_switch_forces_it_on_a_large_mac(fake_runtime, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("UNSLOTH_LTX25_TE_MPS_STAGED", "1")
    _status, started = _load(monkeypatch, tmp_path, 128)
    assert [k["resident"] for k in started] == [False]


def test_switch_off_restores_the_refusal(fake_runtime, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("UNSLOTH_LTX25_TE_MPS_STAGED", "0")
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load(monkeypatch, tmp_path, 48)


def _model():
    from test_video_ltx25_te_stream_fit import _model as build
    return build()


@pytest.mark.parametrize("stream", ["1", "0"])
def test_a_staged_encode_leaves_the_weights_on_their_file_view(monkeypatch, stream):
    """The worker's real encode path. "mps" is mapped to the CPU, with every copy counted."""
    from core.inference import video_ltx25_te_worker as worker

    monkeypatch.setenv("UNSLOTH_LTX25_TE_STREAM", stream)
    model = _model()
    ids = torch.arange(6).reshape(1, 6)
    inputs = SimpleNamespace(input_ids = ids, attention_mask = torch.ones_like(ids))
    want = worker._pack_hidden_states(model, ids, inputs.attention_mask)
    pointers = {n: p.data_ptr() for n, p in model.named_parameters()}

    live, peak, emptied = [0], [0], []

    class _Counted(worker._Onload):
        def _copy(self, key, tensor):
            out = tensor.clone()
            live[0] += out.numel() * out.element_size()
            peak[0] = max(peak[0], live[0])
            self.__dict__.setdefault("bytes", []).append(out.numel() * out.element_size())
            return out

        def restore(self):
            live[0] -= sum(self.__dict__.pop("bytes", []))
            super().restore()

    monkeypatch.setattr(worker, "_Onload", _Counted)
    monkeypatch.setattr(worker, "_empty_accelerator_cache", emptied.append)
    monkeypatch.setattr(
        worker,
        "_forward_to_host",
        lambda m, _c, i, _d: (worker._pack_hidden_states(m, i.input_ids, None), None),
    )
    moves = []
    monkeypatch.setattr(type(model), "to", lambda self, *a, **k: moves.append(a) or self)
    monkeypatch.setattr("core.inference.diffusion_te_embed_host.set_device", lambda *_a: None)

    config = {"device": "mps", "resident": False}
    device, parts = worker._encode_plan(config, model)
    assert device == "mps"
    assert (parts is not None) == (stream == "1")
    got, _mask = worker._run_encode(model, config, inputs, device, parts)

    assert torch.equal(got, want)
    assert moves == [], "Module.to would leave a private copy of the encoder"
    assert {n: p.data_ptr() for n, p in model.named_parameters()} == pointers
    assert live[0] == 0 and emptied == ["mps"]
    whole = sum(p.numel() * p.element_size() for p in model.parameters())
    if stream == "1":
        assert peak[0] < whole / 2
