# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on a Mac with 48 to 64 GB: the int8 Gemma 4 encoder streams from its file for each new prompt instead of
holding 12 GB of Metal memory through the denoise and the decode."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_video_backend as tvb  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402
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


@pytest.fixture(autouse = True)
def _first_load(monkeypatch):
    from core.inference import video_ltx25
    monkeypatch.setitem(video_ltx25._APPLE_STAGED, "required_mib", None)
    monkeypatch.delenv(video_ltx25.LTX25_TE_MPS_STAGED_ENV, raising = False)


def _load(monkeypatch, tmp_path, total_gib, **kwargs):
    import core.inference.video as video_mod
    from core.inference.diffusion_device import DiffusionDeviceTarget

    started: list[dict] = []

    def _start(**kwargs):
        started.append(kwargs)
        client = tvb._FakeLtx25Encoder()
        client.config = {"te_quant": kwargs["te_quant"]}
        return client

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
        extend_sparse(fh, _GGUF_BYTES)
    status = tvb.VideoBackend().load_pipeline(
        str(tmp_path),
        gguf_filename = "model.gguf",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        **kwargs,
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


def test_a_precision_the_user_picked_is_not_streamed(fake_runtime, monkeypatch, tmp_path):  # noqa: F811
    _status, started = _load(monkeypatch, tmp_path, 64, text_encoder_quant = "int8")
    assert [k["resident"] for k in started] == [True]
    with pytest.raises(RuntimeError, match = "unified memory"):
        _load(monkeypatch, tmp_path, 48, text_encoder_quant = "int8")


def test_only_a_load_that_fits_no_other_way_refuses_the_dense_fallback(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    assert _load(monkeypatch, tmp_path, 48)[1][0].get("hosted_only") is True
    assert not _load(monkeypatch, tmp_path, 64)[1][0].get("hosted_only")


def _plan(
    device,
    budget,
    required = 46168,
    free = 36864,
):
    return SimpleNamespace(
        device_memory = SimpleNamespace(device = device, free_mib = free),
        estimates = {
            "resident_required_mib": required,
            "safe_device_budget_mib": budget,
            "model_dense_mib": 26606,
            "base_overhead_mib": 2048,
            "runtime_headroom_mib": 7839,
        },
    )


@pytest.mark.parametrize("force", ["", "1"])
@pytest.mark.parametrize("device", ["cuda", "xpu", "cpu"])
def test_other_devices_never_stage(monkeypatch, device, force):
    from core.inference.video_ltx25 import stage_encoder_on_apple
    monkeypatch.setenv("UNSLOTH_LTX25_TE_MPS_STAGED", force)
    assert not stage_encoder_on_apple(_plan(device, 1000), 0.55)


def test_a_plan_near_the_limit_keeps_its_placement_between_loads():
    from core.inference.video_ltx25 import stage_encoder_on_apple

    def staged(budget, required = 46168):
        return stage_encoder_on_apple(_plan("mps", budget, required), 0.55)

    assert not staged(54400)
    assert staged(54200)
    assert staged(54400) and staged(56000) and staged(54400)
    assert not staged(54400, required = 46000), "another model is judged on its own"
    assert staged(54200)
    assert not staged(62000), "clearly enough memory again"
    assert not staged(54400)


def test_no_staging_when_the_worker_may_not_stream(monkeypatch):
    from core.inference.video_ltx25 import stage_encoder_on_apple
    monkeypatch.setenv("UNSLOTH_LTX25_TE_STREAM", "0")
    assert not stage_encoder_on_apple(_plan("mps", 1000), 0.55)


def test_a_clip_larger_than_the_memory_left_is_refused():
    from core.inference.video_ltx25 import staged_clip_refusal, staged_clip_room_mib

    room = staged_clip_room_mib(_plan("mps", 31335))
    assert staged_clip_refusal(room, 1280, 704, 121) is None
    assert "shorter clip" in staged_clip_refusal(room, 1920, 1088, 241)
    busy = staged_clip_room_mib(_plan("mps", 28700, free = 34300))
    assert staged_clip_refusal(busy, 1280, 704, 121) is None, "the clip the load was sized for"
    assert staged_clip_refusal(None, 1920, 1088, 241) is None


@pytest.mark.parametrize("hosted_only", [True, False])
def test_a_broken_encoder_file_is_not_rebuilt_in_private_memory(monkeypatch, hosted_only):
    from core.inference import video_ltx25_te_worker as worker

    class _Reached(Exception):
        pass

    def _gone(*_a):
        raise FileNotFoundError("encoder.safetensors")

    def _dense(*_a):
        raise _Reached

    transformers = SimpleNamespace(
        __version__ = "5.13.0",
        Gemma4UnifiedForConditionalGeneration = object,
        AutoTokenizer = SimpleNamespace(from_pretrained = lambda *_a, **_k: object()),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr("utils.lean_media_imports.install_lean_media_imports", lambda: None)
    monkeypatch.setattr("core.inference.tokenizer_hub_probe.install", lambda: None)
    monkeypatch.setattr(worker, "_load_hosted", _gone)
    monkeypatch.setattr(worker, "_load_dense", _dense)
    config = {
        "repo": "x",
        "device": "mps",
        "resident": False,
        "te_quant": "int8",
        "te_prequant": {"repo": "x"},
        "hosted_only": hosted_only,
    }
    with pytest.raises(RuntimeError if hosted_only else _Reached) as caught:
        worker._load(config)
    if hosted_only:
        assert isinstance(caught.value.__cause__, OSError), "reported as a missing file"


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
