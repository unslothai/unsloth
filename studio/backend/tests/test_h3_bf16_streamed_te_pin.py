# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Released bf16 MiniMax-H3 denoiser placement beside a streamed conditioner."""

import inspect

import pytest


def _family():
    from core.inference.video_families import detect_video_family
    return detect_video_family("MiniMaxAI/MiniMax-H3")


class _Denoiser:
    def parameters(self):
        import torch
        return iter([torch.empty(8, dtype = torch.bfloat16)])

    def buffers(self):
        return iter(())


def _sizes(
    monkeypatch,
    *,
    te_scheme,
    te_streamed,
    denoiser_gb = 66.3,
):
    import torch

    from core.inference import diffusion_prequant
    from core.inference import video as vid

    monkeypatch.setattr(
        diffusion_prequant, "tensor_payload_bytes", lambda t: int(denoiser_gb * 1e9)
    )
    return vid._h3_dense_denoiser_resident_bytes(
        _family(),
        denoiser = _Denoiser(),
        te_scheme = te_scheme,
        dtype = torch.bfloat16,
        rotating = True,
        te_streamed = te_streamed,
    )


def _plan(
    monkeypatch,
    free_gb,
    te_scheme = None,
):
    from core.inference import video as vid

    rotating = _sizes(monkeypatch, te_scheme = te_scheme, te_streamed = False)
    streamed = _sizes(monkeypatch, te_scheme = te_scheme, te_streamed = True)
    return vid._h3_dense_pin_plan(rotating, streamed, int(free_gb * 1e9))


def test_streamed_conditioner_is_sized_at_its_encode_footprint(monkeypatch):
    from core.inference.video_minimax_h3_te import H3_TE_STREAMED_GB

    fam = _family()
    rotating = _sizes(monkeypatch, te_scheme = None, te_streamed = False)
    streamed = _sizes(monkeypatch, te_scheme = None, te_streamed = True)
    assert rotating[0] == streamed[0]
    vae_gb = fam.bf16_components_gb[2]
    expected = int(fam.bf16_components_gb[1] * 1e9) - int(max(H3_TE_STREAMED_GB, vae_gb) * 1e9)
    assert abs((rotating[1] - streamed[1]) - expected) < 1000
    import torch

    from core.inference import video as vid

    default = vid._h3_dense_denoiser_resident_bytes(
        fam, denoiser = _Denoiser(), te_scheme = None, dtype = torch.bfloat16, rotating = True
    )
    assert default == rotating


@pytest.mark.parametrize(
    "free_gb, te_scheme, expected",
    [
        (101.4, None, "pin_stream_te"),
        (101.4, "int8", "pin_stream_te"),
        (178.0, None, "pin"),
        (178.0, "int8", "pin"),
        (79.0, None, None),
        (47.0, None, None),
        (12.0, "int8", None),
    ],
)
def test_bf16_denoiser_placement_by_card(monkeypatch, free_gb, te_scheme, expected):
    assert _plan(monkeypatch, free_gb, te_scheme) == expected


def test_unreadable_or_unsized_keeps_the_rotation():
    from core.inference import video as vid

    assert vid._h3_dense_pin_plan(None, None, 100 * 10**9) is None
    assert vid._h3_dense_pin_plan((1, 1), (1, 1), None) is None
    assert vid._h3_dense_pin_plan((60 * 10**9, 60 * 10**9), None, 100 * 10**9) is None


def test_load_moves_the_denoiser_before_pinning_the_conditioner_and_falls_back_when_refused():
    from core.inference import video as vid

    src = inspect.getsource(vid.VideoBackend)
    start = src.index('if pin_plan == "pin_stream_te":')
    end = src.index('elif pin_plan == "pin":', start)
    block = src[start:end]
    pin_at = block.index("pin_prequantized_module(")
    stream_at = block.index("stream_h3_text_encoder(\n")
    assert pin_at < stream_at
    refused = block[stream_at:]
    assert "_h3_dense_unpin(manager, denoiser, device, logger = logger)" in refused
    assert "pin_plan = None" in refused and "denoiser_pinned = False" in refused
    assert (
        "_h3_group_offload_available()" in src[src.rindex("streamed_sizes = (", 0, start) : start]
    )


def test_unpin_returns_the_denoiser_to_the_rotation():
    from core.inference import video as vid

    calls = []

    class _Module:
        def to(self, device):
            calls.append(("to", device))

    class _Manager:
        def disable_auto_cpu_offload(self):
            calls.append(("disable",))

        def enable_auto_cpu_offload(
            self,
            device = None,
            memory_reserve_margin = None,
        ):
            calls.append(("enable", device, memory_reserve_margin))

    vid._h3_dense_unpin(_Manager(), _Module(), "cuda")
    assert calls == [("to", "cpu"), ("disable",), ("enable", "cuda", "40GB")]


def test_resident_bf16_denoiser_compiles_by_default(monkeypatch):
    from core.inference import video as vid

    monkeypatch.delenv(vid.H3_DENSE_COMPILE_ENV, raising = False)
    assert vid._h3_dense_compile_held() is False
    for value in ("1", "on", "true", ""):
        monkeypatch.setenv(vid.H3_DENSE_COMPILE_ENV, value)
        assert vid._h3_dense_compile_held() is False


@pytest.mark.parametrize("value", ["0", "off", "false", "no", " OFF "])
def test_opt_out_keeps_the_resident_bf16_denoiser_eager(monkeypatch, value):
    from core.inference import video as vid
    monkeypatch.setenv(vid.H3_DENSE_COMPILE_ENV, value)
    assert vid._h3_dense_compile_held() is True


def test_streamed_conditioner_tier_compiles_unless_opted_out():
    from core.inference import video as vid

    src = inspect.getsource(vid.VideoBackend)
    start = src.index("pin_plan = _h3_dense_pin_plan(")
    rotation_log = src.index("video.h3_denoiser_placement: %.1f GB free is under", start)
    # 96 GB cards compile by default; the tier only the built-VAE sizing admits (80 GB) holds it unless opted in.
    held = src.index(
        "dense_compile_held = bool(denoiser_pinned) and _h3_dense_compile_held(", start
    )
    assert held < rotation_log
    assert "dense_compile_held = bool(denoiser_pinned)\n" not in src[start:rotation_log]
    gate = src.index("if effective_speed in (SPEED_DEFAULT, SPEED_MAX) and dense_compile_held:")
    assert src.index("effective_speed = SPEED_EAGER", gate) < src.index(
        "snapshot_backend_flags()", gate
    )


class _Hook:
    def __init__(
        self,
        model,
        device = "cuda:0",
    ):
        self.model = model
        self.hook = type("H", (), {"execution_device": device})()
        self.others = []
        self.offloaded = False

    def add_other_hook(self, other):
        self.others.append(other)

    def offload(self):
        self.offloaded = True


def _demote_fixture(monkeypatch, available_mib):
    import torch

    import sys
    import types

    # A stand-in module, not importorskip: an earlier diffusers import that cached xformers as available
    # makes the real import raise under hide_xformers_built_for_another_torch, which skipped these tests.
    cm = types.ModuleType("diffusers.modular_pipelines.components_manager")
    cm.custom_offload_with_hook = None
    monkeypatch.setitem(sys.modules, cm.__name__, cm)

    from core.inference import diffusion_memory
    from core.inference import video as vid

    denoiser = torch.nn.Linear(4, 4)
    conditioner_vae = object()
    manager = type("M", (), {})()
    manager.components = {"transformer_1": denoiser, "vae_2": conditioner_vae}
    manager.model_hooks = [_Hook(conditioner_vae)]
    manager._auto_offload_device = "cuda:0"
    manager._offload_strategy = None
    pipe = type("P", (), {})()
    pipe._components_manager = manager
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: available_mib)
    monkeypatch.setattr(
        cm,
        "custom_offload_with_hook",
        lambda name, model, device, offload_strategy = None: _Hook(model, device),
    )
    monkeypatch.setattr(vid, "clear_gpu_cache", lambda: None)
    return vid, pipe, manager, denoiser


def test_a_request_past_the_pin_budget_returns_the_denoiser_to_the_rotation(monkeypatch):
    vid, pipe, manager, denoiser = _demote_fixture(monkeypatch, 200_000)
    assert vid._h3_dense_demote(pipe, denoiser)
    added = manager.model_hooks[-1]
    assert added.model is denoiser and added.offloaded
    assert added in manager.model_hooks[0].others and manager.model_hooks[0] in added.others
    assert vid._h3_dense_demote(pipe, denoiser) and len(manager.model_hooks) == 2


def test_no_host_room_keeps_the_pin_and_the_refusal(monkeypatch):
    vid, pipe, manager, denoiser = _demote_fixture(monkeypatch, 1)
    assert not vid._h3_dense_demote(pipe, denoiser)
    assert len(manager.model_hooks) == 1


def test_request_guard_tries_the_rotation_before_refusing():
    from core.inference import video as vid

    src = inspect.getsource(vid.VideoBackend)
    demote = src.index("_h3_dense_demote(\n")
    refuse = src.index('f"MiniMax-H3 needs about {required_vram_gb:.1f} GB available "')
    assert demote < refuse
    assert "required_vram_gb = rotation_gb" in src[demote:refuse]


def _compiled_denoiser():
    import torch

    from core.inference.diffusion_speed import guard_compiled_blocks

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.lin(x)

    denoiser = torch.nn.Module()
    denoiser.blocks = torch.nn.ModuleList([_Block(), _Block()])
    for block in denoiser.blocks:
        block.compile(dynamic = True)
    assert guard_compiled_blocks(denoiser) == 2
    denoiser._unsloth_regional_compile_kwargs = {"dynamic": True}
    return denoiser


def _pinned_state(vid):
    from core.inference.diffusion_auto_policy import build_resolved_record
    reason = "regional compile over the resident bf16 denoiser"
    return vid._VideoLoadState(
        pipe = None,
        family = _family(),
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = "MiniMaxAI/MiniMax-H3",
        device = "cuda",
        dtype = "bfloat16",
        kind = "pipeline",
        speed_mode = "default",
        speed_optims = ("compiled", "tf32"),
        denoiser_pinned = True,
        te_streamed = True,
        resolved = build_resolved_record(
            {
                "memory_mode": (
                    None,
                    "auto",
                    "MiniMax-H3 ComponentsManager auto CPU offload"
                    "; the pre-quantized denoiser stays resident"
                    "; the conditioner streams leaf by leaf (group offload)",
                ),
                "speed_mode": ("default", "default", reason),
            }
        ),
    )


def test_demoting_a_compiled_resident_denoiser_runs_it_eager_and_says_so(monkeypatch):
    vid, pipe, manager, _ = _demote_fixture(monkeypatch, 200_000)
    denoiser = _compiled_denoiser()
    manager.components["transformer_1"] = denoiser
    state = _pinned_state(vid)
    assert vid._h3_dense_demote(pipe, denoiser, state = state)
    assert manager.model_hooks[-1].model is denoiser
    assert all(block._compiled_call_impl is None for block in denoiser.blocks)
    assert state.denoiser_pinned is False
    assert "compiled" not in state.speed_optims and "tf32" in state.speed_optims
    assert state.resolved["speed_mode"]["reason"] == (
        "lossless optimisations only; the denoiser is in the CPU-offload rotation"
    )
    # Same record a load that placed the denoiser in the rotation writes.
    assert state.speed_mode == "eager" and state.resolved["speed_mode"]["value"] == "eager"
    assert state.resolved["memory_mode"]["reason"] == (
        "MiniMax-H3 ComponentsManager auto CPU offload"
        "; the denoiser is in the CPU-offload rotation"
        "; the conditioner streams leaf by leaf (group offload)"
    )
    # Nothing reads the demoted denoiser as compiled any more
    from core.inference.diffusion_cfg_batch import compiled_denoiser
    from core.inference.diffusion_speed import compiled_dits_active

    assert compiled_denoiser(denoiser) is None
    assert not compiled_dits_active(type("P", (), {"transformer": denoiser})())
    assert "_unsloth_regional_compile_kwargs" not in denoiser.__dict__


def test_refused_demote_keeps_the_compiled_pin(monkeypatch):
    vid, pipe, manager, _ = _demote_fixture(monkeypatch, 1)
    denoiser = _compiled_denoiser()
    manager.components["transformer_1"] = denoiser
    state = _pinned_state(vid)
    assert not vid._h3_dense_demote(pipe, denoiser, state = state)
    assert all(block._compiled_call_impl is not None for block in denoiser.blocks)
    assert "_unsloth_compile_guard" in denoiser.__dict__
    assert state.denoiser_pinned is True and "compiled" in state.speed_optims
    assert state.speed_mode == "default"


def test_demoting_an_eager_denoiser_only_updates_the_record(monkeypatch):
    vid, pipe, manager, denoiser = _demote_fixture(monkeypatch, 200_000)
    state = _pinned_state(vid)
    object.__setattr__(state, "speed_optims", ("tf32",))
    assert vid._h3_dense_demote(pipe, denoiser, state = state)
    assert state.denoiser_pinned is False and state.speed_optims == ("tf32",)


def test_request_guard_hands_the_load_state_to_the_demote():
    from core.inference import video as vid

    src = inspect.getsource(vid.VideoBackend)
    demote = src.index("_h3_dense_demote(\n")
    assert "state = state," in src[demote : src.index("):", demote)]
