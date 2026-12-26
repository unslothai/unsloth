# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2 text connectors on a card without bfloat16: stored at the file's bf16, computed in float32."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.hooks")

import core.inference.diffusion_memory as dm
import core.inference.video_ltx25_lowram as lr


class LTX2TextConnectors(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.out = torch.nn.Linear(8, 8, bias = False)
        self.seen = []

    def forward(self, x):
        self.seen.append(self.out.weight.dtype)
        return self.out(self.norm(self.proj(x)))


def _pipe():
    torch.manual_seed(0)
    module = LTX2TextConnectors().to(torch.bfloat16).to(torch.float32)
    return types.SimpleNamespace(connectors = module, components = {"connectors": module})


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(lr.CONNECTORS_BF16_ENV, raising = False)


def test_stored_at_bf16_with_the_same_output_bit_for_bit():
    pipe = _pipe()
    x = torch.randn(3, 16)
    want = pipe.connectors(x)
    before = {k: v.clone() for k, v in pipe.connectors.state_dict().items()}
    lr.keep_connectors_bf16_(pipe)
    assert pipe.connectors.proj.weight.dtype == pipe.connectors.out.weight.dtype == torch.bfloat16
    assert pipe.connectors.norm.weight.dtype == torch.float32
    got = pipe.connectors(x)
    assert got.dtype == torch.float32 and torch.equal(got, want)
    for key, value in pipe.connectors.state_dict().items():
        assert torch.equal(value.float(), before[key]), key
    assert pipe.connectors.out.weight.dtype == torch.bfloat16  # narrow again after the call


def test_reports_the_mib_kept_and_covers_every_bit_pattern():
    values = torch.arange(1 << 16, dtype = torch.int32).to(torch.int16).view(torch.bfloat16)
    narrow = lr._exact_bf16(values.float().reshape(256, 256))
    finite = ~torch.isnan(values)
    assert torch.equal(
        narrow.reshape(-1).view(torch.int16)[finite], values.view(torch.int16)[finite]
    )
    assert torch.isnan(narrow.reshape(-1)[~finite]).all()
    pipe = _pipe()
    pipe.connectors.proj = torch.nn.Linear(1024, 1024, bias = False)
    torch.nn.init.ones_(pipe.connectors.proj.weight)
    assert lr.keep_connectors_bf16_(pipe) == 2


def test_a_weight_a_lora_changed_stays_float32():
    pipe = _pipe()
    with torch.no_grad():
        pipe.connectors.out.weight[0, 0] = 0.1  # no bf16 value
    x = torch.randn(3, 16)
    want = pipe.connectors(x)
    lr.keep_connectors_bf16_(pipe)
    assert pipe.connectors.out.weight.dtype == torch.float32
    assert pipe.connectors.proj.weight.dtype == torch.bfloat16
    assert torch.equal(pipe.connectors(x), want)


@pytest.mark.parametrize("case", ["switch", "bf16", "other", "none"])
def test_left_alone(monkeypatch, case):
    pipe = _pipe()
    if case == "switch":
        monkeypatch.setenv(lr.CONNECTORS_BF16_ENV, "0")
    elif case == "bf16":
        pipe.connectors.to(torch.bfloat16)
    elif case == "other":
        pipe.connectors = torch.nn.Sequential(torch.nn.Linear(4, 4))
    else:
        pipe.connectors = None
    dtypes = [p.dtype for p in pipe.connectors.parameters()] if pipe.connectors is not None else []
    assert lr.keep_connectors_bf16_(pipe) == 0
    if pipe.connectors is not None:
        assert [p.dtype for p in pipe.connectors.parameters()] == dtypes
        assert not any(hasattr(m, "_diffusers_hook") for m in pipe.connectors.modules())


@pytest.mark.parametrize("slice_bytes", [1, 40, 1 << 20])
def test_a_layer_widened_in_slices_is_the_same_weight(monkeypatch, slice_bytes):
    monkeypatch.setattr(lr, "_WIDEN_SLICE_BYTES", slice_bytes)
    for shape in ((7, 5), (9,), (1, 3)):
        value = torch.randn(shape).to(torch.bfloat16)
        wide = lr._widened_on(torch.device("cpu"), value, torch.float32)
        assert wide.dtype == torch.float32 and torch.equal(wide, value.float())


def test_narrowed_smallest_first_with_each_float32_copy_freed(monkeypatch):
    pipe = _pipe()
    seen = []
    real = lr._exact_bf16

    def one(tensor):
        # everything handed over before this one is narrow already
        wide = [
            m.weight.numel()
            for m in pipe.connectors.modules()
            if isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.float32
        ]
        assert min(wide) == tensor.numel()
        seen.append(tensor.numel())
        return real(tensor)

    monkeypatch.setattr(lr, "_exact_bf16", one)
    lr.keep_connectors_bf16_(pipe)
    assert seen == [64, 128]


def _group(layer):
    from diffusers.hooks import group_offloading as go
    return layer._diffusers_hook.get_hook(go._GROUP_OFFLOADING).group


@pytest.mark.parametrize("fails", [False, True])
def test_unpinned_layers_stay_in_ram(monkeypatch, fails):
    pipe = _pipe()
    x = torch.randn(3, 16)
    want = pipe.connectors(x)
    lr.keep_connectors_bf16_(pipe)
    assert lr.widen_from_host_(pipe) == 0  # no group offload: nothing to change
    assert dm._stream_companion_unpinned(pipe.connectors, "cpu")
    assert lr.widen_from_host_(pipe) == 2
    kept = {k: v.data_ptr() for k, v in pipe.connectors.named_parameters()}
    moved = []
    monkeypatch.setattr(
        type(_group(pipe.connectors.proj)), "_offload_to_memory", lambda g: moved.append(g.modules)
    )
    widened = []
    real = lr._widened_on

    def counted(card, data, dtype):
        widened.append(tuple(data.shape))
        if fails:
            raise RuntimeError("CUDA out of memory")
        return real(card, data, dtype)

    monkeypatch.setattr(lr, "_widened_on", counted)
    for _ in range(2):
        if fails:
            with pytest.raises(RuntimeError):
                pipe.connectors(x)
        else:
            assert torch.equal(pipe.connectors(x), want)
    if not fails:
        # the bias too, the group no longer brings it; only the norm (no layer of its own to offload) is copied back
        assert widened == [(8, 16), (8,), (8, 8)] * 2
        assert moved == [[], []]
    for name in ("proj.weight", "proj.bias", "out.weight"):
        assert pipe.connectors.get_parameter(name).data_ptr() == kept[name]
    assert pipe.connectors.proj.weight.dtype == pipe.connectors.out.weight.dtype == torch.bfloat16


def test_with_a_stream_the_next_layer_still_waits_for_the_copy_before():
    pipe = _pipe()
    x = torch.randn(3, 16)
    want = pipe.connectors(x)
    lr.keep_connectors_bf16_(pipe)
    assert dm._stream_companion_unpinned(pipe.connectors, "cpu")
    waits = []
    for layer in (pipe.connectors.proj, pipe.connectors.out):
        _group(layer).stream = types.SimpleNamespace(synchronize = lambda: waits.append(1))
    assert lr.widen_from_host_(pipe) == 2
    assert torch.equal(pipe.connectors(x), want)
    assert waits == [1, 1]


@pytest.mark.parametrize("policy", ["streaming", "group"])
def test_the_placement_check_prices_the_connectors_as_before(policy):
    import core.inference.video as video

    pipe = _pipe()
    pipe.connectors.proj = torch.nn.Linear(2048, 1024, bias = False)
    pipe.connectors.proj.weight.data = pipe.connectors.proj.weight.data.to(torch.bfloat16).float()
    pipe.components = {"transformer": torch.nn.Linear(8, 8), "connectors": pipe.connectors}
    plan = types.SimpleNamespace(
        offload_policy = policy, stream_transformer = True, stream_text_encoders = True
    )
    before = video._video_offload_vram_floor_mib(pipe, plan)
    assert lr.keep_connectors_bf16_(pipe) == 4
    assert video._video_offload_vram_floor_mib(pipe, plan) == before == 8


def test_a_weight_a_lora_changed_keeps_its_offload():
    pipe = _pipe()
    with torch.no_grad():
        pipe.connectors.out.weight[0, 0] = 0.1  # no bf16 value
    x = torch.randn(3, 16)
    want = pipe.connectors(x)
    lr.keep_connectors_bf16_(pipe)
    assert dm._stream_companion_unpinned(pipe.connectors, "cpu")
    assert lr.widen_from_host_(pipe) == 1
    assert "onload_" not in vars(_group(pipe.connectors.out))
    assert torch.equal(pipe.connectors(x), want)


def test_every_fit_check_prices_the_connectors_as_before(monkeypatch):
    import core.inference.video as video
    from core.inference.diffusion_multistage import module_bytes

    pipe = _pipe()
    pipe.connectors.proj = torch.nn.Linear(2048, 1024, bias = False)
    pipe.connectors.proj.weight.data = pipe.connectors.proj.weight.data.to(torch.bfloat16).float()
    pipe.transformer = torch.nn.Linear(2048, 2048, bias = False)
    pipe.components = {"transformer": pipe.transformer, "connectors": pipe.connectors}
    memory = types.SimpleNamespace(is_unified = False)
    # room for the connectors at bf16 only: they have to stream
    plan = dm.MemoryPlan(
        device_memory = memory,
        requested_mode = "auto",
        offload_policy = dm.OFFLOAD_MODEL,
        vae_tiling = True,
        vae_slicing = True,
        estimates = {"safe_device_budget_mib": 7},
        reasons = (),
    )
    monkeypatch.setattr(video, "multigpu_is_split", lambda p: True)
    monkeypatch.setattr(
        video,
        "multigpu_placement_status",
        lambda p: {"placement": {"transformer": "cuda:0", "connectors": "cuda:1"}},
    )

    def read():
        refined = dm.refine_memory_plan_for_components(pipe, plan)
        return (
            dm._loaded_component_mib(pipe)["connectors"],
            module_bytes(pipe.connectors),
            refined.offload_policy,
            dm.streams_companions_unpinned(refined),
            video._video_split_card_floors(pipe),
        )

    before = read()
    assert before[2:4] == (dm.OFFLOAD_STREAMING, True) and before[4][1][1] == 8
    assert lr.keep_connectors_bf16_(pipe) == 4
    assert read() == before


def test_a_layer_waits_for_its_background_pin():
    pipe = _pipe()
    lr.keep_connectors_bf16_(pipe)
    assert dm._stream_companion_unpinned(pipe.connectors, "cpu")
    group = _group(pipe.connectors.proj)
    waited = []
    setattr(group, dm._BG_PIN_ATTR, types.SimpleNamespace(wait = waited.append))
    assert lr.widen_from_host_(pipe) == 2
    pipe.connectors(torch.randn(3, 16))
    assert waited == [group]


@pytest.mark.parametrize("per_modality", [False, True], ids = ["ltx-2", "ltx-2.3"])
def test_the_diffusers_connectors_give_the_same_embeddings(per_modality):
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors as Real

    kwargs = dict(
        caption_channels = 16,
        text_proj_in_factor = 3,
        video_connector_num_attention_heads = 2,
        video_connector_attention_head_dim = 8,
        video_connector_num_layers = 1,
        video_connector_num_learnable_registers = 8,
        audio_connector_num_attention_heads = 2,
        audio_connector_attention_head_dim = 8,
        audio_connector_num_layers = 1,
        audio_connector_num_learnable_registers = 8,
        connector_rope_base_seq_len = 64,
        rope_theta = 10000.0,
        rope_double_precision = False,
        causal_temporal_positioning = False,
    )
    if per_modality:
        kwargs.update(
            per_modality_projections = True,
            video_hidden_dim = 16,
            audio_hidden_dim = 16,
            proj_bias = True,
        )
    torch.manual_seed(0)
    module = Real(**kwargs).to(torch.bfloat16).to(torch.float32).eval()
    pipe = types.SimpleNamespace(connectors = module, components = {"connectors": module})
    hidden, mask = torch.randn(2, 8, 16, 3), torch.ones(2, 8, dtype = torch.int64)
    mask[1, :3] = 0
    with torch.no_grad():
        want = module(hidden, mask)
        lr.keep_connectors_bf16_(pipe)
        assert module.dtype == torch.float32
        linears = [m for m in module.modules() if isinstance(m, torch.nn.Linear)]
        assert {m.weight.dtype for m in linears} == {torch.bfloat16}
        assert all(map(torch.equal, module(hidden, mask), want))
        assert dm._stream_companion_unpinned(module, "cpu")
        assert lr.widen_from_host_(pipe) == len(linears)
        for _ in range(2):
            assert all(map(torch.equal, module(hidden, mask), want))
