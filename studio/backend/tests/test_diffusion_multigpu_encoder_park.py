# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two cards where no split fits (Qwen-Image-2.1 float16 on 2x T4): the denoiser streams on cuda:0 under group
offload, and the text encoders park resident on the otherwise idle cuda:1 when they fit there with an encoder
forward's room. Sizes are the measured 2x T4 ones: an int8 Qwen3-VL encoder (8600 MiB), the dense one (16717 MiB)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from core.inference import diffusion_memory as dm
from core.inference import diffusion_multigpu as mg

T4_TE_INT8 = {
    "transformer": (13568, "dit"),
    "text_encoder": (8600, "text_encoder"),
    "vae": (1290, "other"),
}
T4_TE_DENSE = {**T4_TE_INT8, "text_encoder": (16717, "text_encoder")}
# A T4 after its CUDA context: 14930 MiB free, minus the 1200 MiB per-card floor.
T4_ENCODERS_LIMIT = 14930 - 1200
T4_RESIDENT_LIMIT = 10900


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(mg.MULTIGPU_ENV, raising = False)
    monkeypatch.delenv(mg.CFG_PARALLEL_ENV, raising = False)
    monkeypatch.delenv(mg.PARK_ENCODERS_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(mg, "_capability", lambda o: None)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    yield


def _park(
    sizes,
    *,
    encoders = T4_ENCODERS_LIMIT,
    resident = T4_RESIDENT_LIMIT,
    headroom = 9177,
):
    return mg.plan_encoder_park(
        sizes,
        encoders_limit_mib = encoders,
        resident_limit_mib = resident,
        headroom_mib = headroom,
        overhead_mib = 1024,
    )


def test_int8_encoder_parks_alone_on_a_t4():
    names, why = _park(T4_TE_INT8)
    # the VAE would need the full runtime headroom there (a decode): only the encoder parks
    assert names == ("text_encoder",)
    assert "text_encoder" in why


def test_dense_encoder_does_not_fit_a_t4():
    names, why = _park(T4_TE_DENSE)
    assert names is None
    assert "needs 17.3 GiB" in why


def test_vae_parks_too_when_the_card_also_holds_the_decode():
    names, _ = _park(T4_TE_INT8, resident = 22000, headroom = 4096)
    assert names == ("text_encoder", "vae")


def test_oom_edge_is_inclusive_and_one_mib_over_declines():
    need = 8600 + mg.TEXT_ENCODER_HEADROOM_MIB
    assert _park(T4_TE_INT8, encoders = need)[0] == ("text_encoder",)
    names, why = _park(T4_TE_INT8, encoders = need - 1)
    assert names is None and "allowed" in why


def test_unknown_memory_and_no_encoder_never_park():
    assert _park(T4_TE_INT8, encoders = None, resident = None)[0] is None
    assert _park({"transformer": (13568, "dit"), "vae": (1290, "other")})[0] is None


def _memory(free = 14930, total = 15360):
    return dm.DeviceMemory(
        backend = "cuda", device = "cuda", memory_kind = "discrete_vram", free_mib = free, total_mib = total
    )


@dataclasses.dataclass
class _Target:
    supports_model_cpu_offload: bool = True
    ordinal: int = 0
    device: str = "cuda"
    backend: str = "cuda"
    is_cuda_torch_device: bool = True


def _group_plan():
    plan = dm.plan_diffusion_memory(
        target = _Target(),
        device_memory = _memory(),
        model_dense_mib = 23458,
        companion_dense_mib = 9890,
        text_encoder_dense_mib = 8600,
        runtime_headroom_mib = 9177,
    )
    return dataclasses.replace(plan, offload_policy = dm.OFFLOAD_GROUP, stream_text_encoders = True)


def _t4_pair(
    monkeypatch,
    sizes,
    *,
    used_mib = 430,
):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LAYER_SPLIT", "0")
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: sizes)
    monkeypatch.setattr(mg, "secondary_resident_limit_mib", lambda o, mode: T4_RESIDENT_LIMIT)
    monkeypatch.setattr(mg, "encoder_card_limit_mib", lambda o: T4_ENCODERS_LIMIT)
    monkeypatch.setattr(mg, "best_secondary", lambda selection, probes = None, **_: 1)
    monkeypatch.setattr(mg, "replica_layout", lambda *a, **k: (None, None))
    monkeypatch.setattr(mg, "_hidden_stream_reason", lambda *a, **k: None)
    monkeypatch.setattr(mg, "_free_total_mib", lambda o: (15360 - used_mib, 15360))
    monkeypatch.setattr(mg, "_smi_util_pct", lambda o: 0.0)


class _Pipe:
    pass


def _refine(plan):
    pipe = _Pipe()
    with mg.selection_scope(mg.make_selection(0, [0, 1])):
        return pipe, mg.refine_plan_for_multigpu(pipe, plan)


def test_streamed_fallback_parks_the_encoder_on_the_idle_card(monkeypatch):
    _t4_pair(monkeypatch, T4_TE_INT8)
    plan = _group_plan()
    pipe, refined = _refine(plan)
    assert refined.offload_policy == dm.OFFLOAD_GROUP
    assert refined.secondary_ordinal is None and refined.layer_split is None
    assert refined.parked_ordinal == 1 and refined.parked_components == ("text_encoder",)
    decision = mg.placement_decision(pipe)
    assert decision.chosen == "offload"
    assert "text_encoder resident on cuda:1" in decision.summary
    assert refined.as_public_dict()["parked_components"] == ["text_encoder"]


def test_dense_encoder_keeps_the_one_card_fallback(monkeypatch):
    _t4_pair(monkeypatch, T4_TE_DENSE)
    plan = _group_plan()
    pipe, refined = _refine(plan)
    assert refined.parked_ordinal is None
    kinds = {c.kind: c.reason for c in mg.placement_decision(pipe).rejected}
    assert "needs 17.3 GiB" in kinds["encoder_park"]


def test_a_card_another_process_holds_is_never_parked_on(monkeypatch):
    _t4_pair(monkeypatch, T4_TE_INT8, used_mib = 6000)
    pipe, refined = _refine(_group_plan())
    assert refined.parked_ordinal is None
    kinds = {c.kind: c.reason for c in mg.placement_decision(pipe).rejected}
    assert "in use" in kinds["encoder_park"]


def test_kill_switch_keeps_the_one_card_fallback(monkeypatch):
    _t4_pair(monkeypatch, T4_TE_INT8)
    monkeypatch.setenv(mg.PARK_ENCODERS_ENV, "0")
    pipe, refined = _refine(_group_plan())
    assert refined.parked_ordinal is None
    kinds = {c.kind: c.reason for c in mg.placement_decision(pipe).rejected}
    assert kinds["encoder_park"] == f"{mg.PARK_ENCODERS_ENV}=0"


def test_a_lower_card_that_cannot_run_the_encoder_is_never_parked_on(monkeypatch):
    _t4_pair(monkeypatch, T4_TE_INT8)
    caps = {0: (8, 9), 1: (7, 5)}
    monkeypatch.setattr(mg, "_capability", lambda o: caps.get(int(o)))
    pipe = _Pipe()
    pipe.text_encoder = torch.nn.Linear(2, 2).to(torch.bfloat16)
    with mg.selection_scope(mg.make_selection(0, [0, 1])):
        refined = mg.refine_plan_for_multigpu(pipe, _group_plan())
    assert refined.parked_ordinal is None
    kinds = {c.kind: c.reason for c in mg.placement_decision(pipe).rejected}
    assert "bf16 compute needs sm 8.0" in kinds["encoder_park"]


def test_only_group_offload_parks(monkeypatch):
    _t4_pair(monkeypatch, T4_TE_INT8)
    plan = dataclasses.replace(_group_plan(), offload_policy = dm.OFFLOAD_MODEL)
    _pipe, refined = _refine(plan)
    assert refined.parked_ordinal is None


def test_group_offload_receives_the_parked_components(monkeypatch):
    plan = dataclasses.replace(_group_plan(), parked_ordinal = 1, parked_components = ("text_encoder",))
    seen = []
    monkeypatch.setattr(
        dm, "_apply_group_offload", lambda pipe, placement, logger, **kw: seen.append(kw) or True
    )

    class Pipe:
        components: dict = {}

    dm.apply_memory_plan(Pipe(), plan, device = "cuda", placement_device = "cuda:0")
    assert seen and seen[0]["parked"] == (1, ("text_encoder",))
    unparked = dataclasses.replace(plan, parked_ordinal = None, parked_components = None)
    seen.clear()
    dm.apply_memory_plan(Pipe(), unparked, device = "cuda", placement_device = "cuda:0")
    assert "parked" not in seen[0]


class _Enc(torch.nn.Module):
    """Records where it was moved; stays on the CPU so the test runs without a GPU."""

    def __init__(self, fail = False):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        self.moves = []
        self.fail = fail

    def to(self, *args, **kwargs):
        device = torch.device(args[0]) if args else kwargs.get("device")
        if self.fail and getattr(device, "type", None) == "cuda":
            raise torch.OutOfMemoryError("CUDA out of memory")
        self.moves.append(str(device))
        return self

    def forward(self, x):
        return self.lin(x)


class _ParkPipe:
    def __init__(self, fail = False):
        self.text_encoder = _Enc(fail)
        self.vae = _Enc()
        self.components = {"text_encoder": self.text_encoder, "vae": self.vae}


def _no_upload(monkeypatch):
    import contextlib

    from core.inference import diffusion_fast_load

    monkeypatch.setattr(
        diffusion_fast_load, "fast_upload", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(mg, "install_execution_device_patch", lambda: True)
    monkeypatch.setattr(mg, "_empty_cache_synced", lambda: None)
    monkeypatch.setattr(mg, "_smi_util_pct", lambda o: 0.0)


def test_park_places_the_encoder_with_a_boundary_and_records_it(monkeypatch):
    _no_upload(monkeypatch)
    monkeypatch.setattr(mg, "_free_total_mib", lambda o: (14930, 15360))
    pipe = _ParkPipe()
    moved = mg.park_beside_stream(
        pipe, primary = "cuda:0", secondary_ordinal = 1, names = ("text_encoder",)
    )
    assert moved == ("text_encoder",)
    assert pipe.text_encoder.moves == ["cuda:1"]
    assert getattr(pipe.text_encoder.forward, "_unsloth_boundary", None) is not None
    assert pipe.vae._unsloth_split_home == torch.device("cuda", 0)
    assert mg.parked_components(pipe) == ("text_encoder",)
    assert mg.placement_status(pipe)["secondary"] == "cuda:1"
    mg.unpark_components(pipe)
    assert mg.parked_components(pipe) == ()
    assert "forward" not in pipe.text_encoder.__dict__
    assert pipe.text_encoder.moves[-1] == "cpu"


def test_park_declines_at_placement_when_the_card_filled_since_the_plan(monkeypatch):
    _no_upload(monkeypatch)
    monkeypatch.setattr(mg, "_free_total_mib", lambda o: (2000, 15360))
    pipe = _ParkPipe()
    assert (
        mg.park_beside_stream(pipe, primary = "cuda:0", secondary_ordinal = 1, names = ("text_encoder",))
        == ()
    )
    assert pipe.text_encoder.moves == [] and mg.parked_components(pipe) == ()


def test_park_failure_leaves_the_encoder_for_the_stream(monkeypatch):
    _no_upload(monkeypatch)
    monkeypatch.setattr(mg, "_free_total_mib", lambda o: (14930, 15360))
    pipe = _ParkPipe(fail = True)
    assert (
        mg.park_beside_stream(pipe, primary = "cuda:0", secondary_ordinal = 1, names = ("text_encoder",))
        == ()
    )
    assert mg.parked_components(pipe) == ()
    assert "forward" not in pipe.text_encoder.__dict__
