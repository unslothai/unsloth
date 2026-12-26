# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A transformer held whole leaves the rest of the card to the text encoder on every tier that streams it."""

from __future__ import annotations

import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_measured_peaks as dmp  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402

from .test_diffusion_backend import _stub_pipeline_dense_quant, fake_runtime  # noqa: E402, F401

_BACKEND = pathlib.Path(__file__).resolve().parents[1]
CARD = 12288
# family, loaded MiB (INT8 transformer, bf16 encoder without its unread layers, VAE) as 12 GB cards logged them, and the
# runtime headroom the load plans with.
KLEIN_4B = ("flux.2-klein", 3887, 5940, 160, 8192)
Z_IMAGE = ("z-image", 6000, 7480, 160, 6963)


@pytest.fixture(autouse = True)
def _env(monkeypatch, tmp_path):
    for env in (
        dm.MEASURED_ACTIVATION_ENV,
        dm.PARTIAL_RESIDENT_ENV,
        dm.RESIDENT_DIT_ENV,
        dm.STREAMED_RESIDENCY_ENV,
        dm.TE_RESIDENT_ROOM_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(dmp.LEARNED_PEAKS_FILE_ENV, str(tmp_path / "peaks.json"))
    monkeypatch.setattr(dm, "_vram_budget_fraction", lambda: 1.0)
    monkeypatch.setattr(dm, "_stream_window_mib", lambda pipe: 702)
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: True)
    monkeypatch.setattr(dm, "_free_reading_untrusted", lambda: False)


def _pipe():
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(dtype = torch.bfloat16), _unsloth_phase_seeds = True
    )


def _plan(
    monkeypatch,
    model,
    free,
    total = CARD,
    pipe = None,
):
    family, dit, te, vae, runtime = model
    loaded = {
        "transformer": (dit, "dit"),
        "text_encoder": (te, "text_encoder"),
        "vae": (vae, "other"),
    }
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(loaded))
    plan = dm.plan_diffusion_memory(
        target = types.SimpleNamespace(supports_model_cpu_offload = True),
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", free, total),
        # FLUX.2 klein's edits have no price, so its load plans without the calibrated table.
        calibrated_activation = None
        if family == "flux.2-klein"
        else dm.calibrated_image_activation(family),
        model_dense_mib = dit + te + vae,
        companion_dense_mib = te + vae,
        text_encoder_dense_mib = te,
        runtime_headroom_mib = runtime,
    )
    if plan.offload_policy == dm.OFFLOAD_MODEL:
        plan = dm.torchao_streaming_plan(plan)
    return dm.refine_plan_from_loaded_weights(
        pipe or _pipe(), plan, family = family, speed_mode = "default"
    )


def _whole(plan, dit) -> bool:
    return not plan.stream_transformer or int(plan.resident_transformer_mib or 0) >= dit


def test_this_tree_is_imported():
    assert pathlib.Path(dm.__file__).resolve().is_relative_to(_BACKEND)


@pytest.mark.parametrize(
    "model, free, tier",
    [
        (KLEIN_4B, 11267, dm.OFFLOAD_STREAMING),
        (Z_IMAGE, 11368, dm.OFFLOAD_GROUP),
    ],
)
def test_a_12gb_card_keeps_part_of_the_encoder(monkeypatch, model, free, tier):
    _, dit, te, vae, _ = model
    plan = _plan(monkeypatch, model, free)
    assert plan.offload_policy == tier and plan.stream_transformer
    assert plan.resident_transformer_mib == dit
    headroom = plan.estimates["measured_runtime_headroom_mib"]
    slack = dm._resident_dit_slack_mib(plan.device_memory)
    assert plan.resident_text_encoder_mib == free - slack - vae - headroom - dit > 900
    assert plan.estimates["resident_te_slack_mib"] == slack
    monkeypatch.setenv(dm.TE_RESIDENT_ROOM_ENV, "0")
    off = _plan(monkeypatch, model, free)
    assert off.resident_text_encoder_mib is None and off.resident_transformer_mib == dit


@pytest.mark.parametrize("total", [12288, 16380])
@pytest.mark.parametrize("model", [KLEIN_4B, Z_IMAGE], ids = lambda m: m[0])
def test_more_free_memory_never_keeps_less_of_the_encoder(monkeypatch, model, total):
    dit = model[1]
    kept = None
    whole = 0
    for free in range(8000, total - 200, 100):
        plan = _plan(monkeypatch, model, free, total)
        if plan.offload_policy == dm.OFFLOAD_NONE:
            break  # everything is on the card
        if not _whole(plan, dit):
            continue
        whole += 1
        te = int(plan.resident_text_encoder_mib or 0)
        if plan.offload_policy == dm.OFFLOAD_GROUP and not plan.stream_text_encoders:
            te = model[2]
        assert (
            kept is None or te >= kept[1]
        ), f"{free} MiB free keeps {te}, {kept[0]} kept {kept[1]}"
        kept = (free, te)
    assert whole > 5


def test_the_load_pins_the_encoder_groups_beside_the_transformer(monkeypatch):
    class Module(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    hooks = types.ModuleType("diffusers.hooks")
    hooks.apply_group_offloading = lambda module, **kwargs: None
    if "diffusers" not in sys.modules:
        monkeypatch.setitem(sys.modules, "diffusers", types.ModuleType("diffusers"))
    monkeypatch.setitem(sys.modules, "diffusers.hooks", hooks)
    kept: dict = {}

    def keep(
        module,
        room,
        device,
        logger = None,
        **kwargs,
    ):
        kept[module.name] = int(room)
        return int(room)

    monkeypatch.setattr(dm, "_keep_groups_resident", keep)
    parts = {name: Module(name) for name in ("transformer", "text_encoder", "vae")}
    pipe = types.SimpleNamespace(**parts, components = parts, _unsloth_phase_seeds = True)
    plan = _plan(monkeypatch, KLEIN_4B, 11267, pipe = pipe)
    effective, _ = dm.apply_memory_plan(pipe, plan, device = "cpu")
    assert effective == dm.OFFLOAD_STREAMING
    assert kept == {"transformer": 3887, "text_encoder": 11267 - 1228 - 160 - 3072 - 3887}


def test_a_card_that_filled_up_meanwhile_gets_the_transformer_back_first(monkeypatch):
    def module(name):
        group = types.SimpleNamespace(
            _unsloth_resident = True, _unsloth_resident_bytes = 100 << 20, _unsloth_tied_groups = []
        )
        return types.SimpleNamespace(
            name = name, groups = [group], _unsloth_resident_room = 100, _unsloth_resident_device = "cpu"
        )

    parts = {name: module(name) for name in ("text_encoder", "transformer")}
    pipe = types.SimpleNamespace(**parts, components = parts)
    free = [0]
    monkeypatch.setattr(dm, "_offload_groups", lambda m: m.groups)
    monkeypatch.setattr(dm, "rebuild_dropped_host_copies", lambda groups: None)
    monkeypatch.setattr(dm, "_release_group_range", lambda module, group: None)

    def release(group):
        group._unsloth_resident = False
        free[0] += 100

    def keep(module, room, device, logger = None, only = None, **kwargs):  # fmt: skip
        if free[0] < 100:
            return 0
        free[0] -= 100
        module.groups[0]._unsloth_resident = True
        return 100

    monkeypatch.setattr(dm, "_release_group", release)
    monkeypatch.setattr(dm, "_keep_groups_resident", keep)
    restore = dm.release_resident_groups(pipe, 200)
    assert free == [200]
    free[0] -= 50  # another program, while the large picture ran
    restore()
    assert parts["transformer"].groups[0]._unsloth_resident
    assert not parts["text_encoder"].groups[0]._unsloth_resident


@pytest.mark.parametrize(
    "repo, model, free, tier",
    [
        ("black-forest-labs/FLUX.2-klein-4B", KLEIN_4B, 11267, dm.OFFLOAD_STREAMING),
        ("Tongyi-MAI/Z-Image-Turbo", Z_IMAGE, 11368, dm.OFFLOAD_GROUP),
    ],
)
def test_a_load_hands_the_encoder_share_to_the_placement(
    fake_runtime, tmp_path, monkeypatch, repo, model, free, tier
):
    from core.inference import diffusion as dmod

    family, dit, te, vae, _ = model
    fake = sys.modules["diffusers"]
    fake.Flux2KleinPipeline = fake.ZImagePipeline
    fake.Flux2Transformer2DModel = fake.ZImageTransformer2DModel
    backend = dmod.DiffusionBackend()
    _stub_pipeline_dense_quant(backend, monkeypatch, engages = "int8")
    monkeypatch.setattr(dmod, "select_transformer_quant_scheme", lambda *a, **k: "int8")
    monkeypatch.setattr(dmod, "compile_eligible", lambda *a, **k: True)  # Windows CI has no Triton
    monkeypatch.setattr(dm, "_installed_torchao_version", lambda: (0, 18))
    monkeypatch.setattr(
        dm, "_installed_diffusers_version", lambda: (0, 40)
    )  # absent on most runners
    monkeypatch.setattr(dm, "_torchao_stream_pinnable", lambda plan, *a: True)
    card = dm.DeviceMemory("cuda", "cuda", "discrete_vram", free, CARD)
    monkeypatch.setattr(dmod, "settled_snapshot_device_memory", lambda *a, **k: card)
    loaded = {
        "transformer": (dit, "dit"),
        "text_encoder": (te, "text_encoder"),
        "vae": (vae, "other"),
    }
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(loaded))
    plan_memory = dmod.DiffusionBackend._plan_memory

    def sized(self, *args, **kwargs):
        sizes = dict(
            transformer_resident_override_mib = dit,
            companion_override_mib = te + vae,
            text_encoder_override_mib = te,
        )
        return plan_memory(self, *args, **{**kwargs, **sizes})

    monkeypatch.setattr(dmod.DiffusionBackend, "_plan_memory", sized)
    table = dm.calibrated_image_activation("z-image")

    def calibrated(
        *args,
        unpriced_references_ok = False,
        **kwargs,
    ):
        # FLUX.2 klein's edits have no price: its plan gets no table, its loaded weights get the measured seeds
        return table if family == "z-image" or unpriced_references_ok else None

    monkeypatch.setattr(dmod, "_calibrated_activation", calibrated)
    placed = []

    def place(pipe, plan, **kwargs):
        placed.append(plan)
        return plan.offload_policy, False

    monkeypatch.setattr(dmod, "apply_memory_plan", place)
    status = backend.load_pipeline(repo, model_kind = "pipeline", _base_local_dir = str(tmp_path))
    backend.unload()
    assert status["transformer_quant"] == "int8" and status["offload_policy"] == tier
    assert len(placed) == 1 and placed[0].resident_transformer_mib == dit
    assert int(placed[0].resident_text_encoder_mib or 0) > 900
