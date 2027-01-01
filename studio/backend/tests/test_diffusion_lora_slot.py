# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("peft")
pytest.importorskip("diffusers")

from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.inference.diffusion as diff  # noqa: E402
import core.inference.diffusion_lora as dl  # noqa: E402
import core.inference.prequant_legacy_int8 as i8  # noqa: E402
from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference import diffusion_lora_slot as slot  # noqa: E402
from core.inference.diffusion_convrot import _install_rotation, quantize_convrot_int8_weight  # noqa: E402

GROUP = 16
DOUBLE, SINGLE = "transformer_blocks.0.attn.", "single_transformer_blocks.0."
LAYERS = [
    DOUBLE + "to_q",
    DOUBLE + "to_k",
    DOUBLE + "to_v",
    SINGLE + "attn.to_q",
    SINGLE + "proj_out",
]
FILES = {
    "one": (LAYERS, 4, ()),
    "two": (LAYERS, 4, ()),
    "three": (LAYERS, 4, ()),
    "small": (LAYERS[1:4], 2, ()),
    "high": (LAYERS, 5, ()),
    "wide": ([*LAYERS, SINGLE + "attn.to_v"], 4, ()),
    "text": (LAYERS, 4, ("text_encoder.text_model.encoder.layers.0.self_attn.q_proj",)),
    "mini": (LAYERS[1:4], 2, ()),
    "half": (LAYERS, 4, ()),
}


def _flux():
    from diffusers import FluxPipeline, FluxTransformer2DModel

    torch.manual_seed(0)
    net = FluxTransformer2DModel(
        in_channels = 4,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 32,
        pooled_projection_dim = 32,
        axes_dims_rope = (4, 4, 8),
    ).requires_grad_(False)
    for name, m in net.named_modules():
        if isinstance(m, torch.nn.Linear) and "attn" in name:
            codes, scale = quantize_convrot_int8_weight(m.weight.detach().float(), GROUP)
            weight = i8._to_int8_tensor(codes, scale, torch.bfloat16, i8._int8_tensor_api())
            m.weight = torch.nn.Parameter(weight, requires_grad = False)
            _install_rotation(m, GROUP)
    return FluxPipeline(None, None, None, None, None, None, net)


@pytest.fixture(autouse = True)
def files(tmp_path, monkeypatch):
    from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard

    install_peft_torchao_dispatch_guard()
    net = _flux().transformer
    for seed, (name, (layers, rank, extra)) in enumerate(FILES.items()):
        torch.manual_seed(100 + seed)
        tensors = {}
        for layer in layers:
            m = net.get_submodule(layer)
            tensors[f"transformer.{layer}.lora_A.weight"] = torch.randn(rank, m.in_features) * 0.1
            tensors[f"transformer.{layer}.lora_B.weight"] = torch.randn(m.out_features, rank) * 0.1
            tensors[f"transformer.{layer}.alpha"] = torch.tensor(float(seed + 1))
        for layer in extra:
            tensors[f"{layer}.lora_A.weight"] = torch.randn(rank, 32)
            tensors[f"{layer}.lora_B.weight"] = torch.randn(32, rank)
        save_file(tensors, str(tmp_path / f"{name}.safetensors"))
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, i, str(tmp_path / f"{i}.safetensors"), "safetensors", w)
            for i, w in specs
        ],
    )
    return tmp_path


def _load(loras, stream = False):
    pipe = _flux()
    baked = diff.DiffusionBackend._resolve_lora_set(loras, family = "flux.1", hf_token = None)
    for name, path, _w in baked:
        lf.load_adapter(pipe, path, name, "flux.1")
    lf.set_adapter_weights(pipe, [b[0] for b in baked], [b[2] for b in baked])
    pipe._unsloth_loras = baked
    pipe._unsloth_loras_baked = True
    diff._record_baked_lora_specs(pipe, loras)
    if stream:
        pipe.transformer.enable_group_offload(
            onload_device = torch.device("cpu"),
            offload_device = torch.device("cpu"),
            offload_type = "block_level",
            num_blocks_per_group = 1,
        )
    assert diff._pin_baked_lora_scales(pipe, "cpu") == sum(len(FILES[n][0]) for n, _w in loras)
    return types.SimpleNamespace(
        pipe = pipe,
        transformer_quant = "int8",
        family = types.SimpleNamespace(name = "flux.1"),
        hf_token = None,
        cuda_graphs = (),
        offload_policy = "group" if stream else diff.OFFLOAD_NONE,
    )


def _apply(
    state,
    loras,
    cancel = None,
):
    backend = diff.DiffusionBackend.__new__(diff.DiffusionBackend)
    backend._apply_loras(state, loras, cancel or threading.Event())


def _picture(state):
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        return state.pipe.transformer(
            hidden_states = torch.randn(1, 4, 4, generator = g),
            encoder_hidden_states = torch.randn(1, 3, 32, generator = g),
            pooled_projections = torch.randn(1, 32, generator = g),
            timestep = torch.tensor([0.5]),
            img_ids = torch.zeros(4, 3),
            txt_ids = torch.zeros(3, 3),
            return_dict = False,
        )[0]


def _where(state):
    return {
        n: p.data_ptr()
        for n, p in state.pipe.transformer.named_parameters()
        if "lora_" in n and not state.offload_policy == "group"
    }


CHANGES = (
    [("two", 0.8)],
    [("small", 1.0)],
    [("two", 0.3)],
    [],
    [("one", 1.0)],
)


def test_other_loras_take_the_tensors_of_the_old_one_without_a_compile():
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()
    state = _load([("one", 1.0)])
    for blocks in ("transformer_blocks", "single_transformer_blocks"):
        getattr(state.pipe.transformer, blocks)[0].compile(backend = counter)
    first, where = _picture(state), _where(state)
    assert counter.frame_count == 2
    try:
        for loras in CHANGES:
            _apply(state, loras)
            if loras:
                assert torch.equal(_picture(state), _picture(_load(loras))), loras
                assert diff._baked_lora_names(state.pipe) == [loras[0][0]]
                assert diff._active_lora_pairs(state.pipe) == loras
                assert diff._baked_lora_specs(state.pipe) == [
                    {"id": loras[0][0], "weight": loras[0][1]}
                ]
                assert counter.frame_count == 2, loras
            assert _where(state) == where
        assert torch.equal(_picture(state), first)
    finally:
        torch._dynamo.reset()


def test_a_lora_named_like_a_method_of_a_module_is_traded_in_and_out():
    state = _load([("one", 1.0)])
    first, where = _picture(state), _where(state)
    _apply(state, [("half", 0.8)])
    assert torch.equal(_picture(state), _picture(_load([("half", 0.8)])))
    assert diff._baked_lora_names(state.pipe) == ["half_lora"]
    assert diff._baked_lora_specs(state.pipe) == [{"id": "half", "weight": 0.8}]
    _apply(state, [("one", 1.0)])
    assert torch.equal(_picture(state), first) and _where(state) == where


@pytest.mark.parametrize("stream", [False, True])
def test_a_lora_with_one_matrix_for_q_k_and_v_is_traded_for_one_with_three(files, stream):
    """diffusers hands the three layers one tensor, which stays one in RAM."""
    a, b = torch.randn(4, 32) * 0.1, torch.randn(96, 4) * 0.1
    fused = {"lora_A": a.bfloat16(), "lora_B": b.bfloat16()}
    split = {
        f"transformer.{DOUBLE}to_{c}.{n}.weight": torch.randn(shape) * 0.1
        for c in "qkv"
        for n, shape in (("lora_A", (4, 32)), ("lora_B", (32, 4)))
    }
    save_file(
        {f"diffusion_model.double_blocks.0.img_attn.qkv.{n}.weight": t for n, t in fused.items()},
        str(files / "fused.safetensors"),
    )
    save_file(split, str(files / "split.safetensors"))
    FILES["fused"] = FILES["split"] = (LAYERS[:3], 4, ())
    state = _load([("fused", 1.0)], stream)
    _apply(state, [("split", 1.0)])
    assert diff._baked_lora_names(state.pipe) == ["split"]
    assert torch.equal(_picture(state), _picture(_load([("split", 1.0)], stream)))


def test_one_of_two_is_traded():
    state = _load([("one", 0.7), ("two", 1.0)])
    assert slot.count(state.pipe) == 2
    _apply(state, [("one", 0.5), ("three", 0.75)])
    assert torch.equal(_picture(state), _picture(_load([("one", 0.5), ("three", 0.75)])))
    assert diff._baked_lora_names(state.pipe) == ["one", "three"]


def test_the_loads_pair_comes_back_after_its_small_one_sat_in_the_large_place():
    pair = [("one", 1.0), ("small", 0.5)]
    state = _load(pair)
    first, where = _picture(state), _where(state)
    for loras in ([("two", 1.0), ("mini", 1.0)], [("small", 1.0)], pair):
        _apply(state, loras)
        assert sorted(diff._active_lora_pairs(state.pipe)) == sorted(loras)
    assert torch.equal(_picture(state), first) and _where(state) == where


@pytest.mark.parametrize("ends", ["no fit", "stop", "error"])
def test_dealing_all_out_again_ends_after_one_more_try(monkeypatch, ends):
    pair = [("one", 1.0), ("small", 0.5)]
    state = _load(pair)
    for loras in ([("two", 1.0), ("mini", 1.0)], [("small", 1.0)]):
        _apply(state, loras)
    before, held = _picture(state), state.pipe._unsloth_loras
    real, cancel, tries = slot.plan, threading.Event(), []

    def plan(*args):
        tries.append(1)
        if len(tries) == 2 and ends == "stop":
            cancel.set()
        if len(tries) == 2 and ends == "no fit":
            raise slot.NoFit("too wide")
        return real(*args)

    def write(*_args):
        raise RuntimeError("no memory")

    monkeypatch.setattr(slot, "plan", plan)
    if ends == "error":
        monkeypatch.setattr(slot, "write", write)
    refusal = RuntimeError if ends == "stop" else dl.LoraReloadRequiredError
    with pytest.raises(refusal, match = diff.DIFFUSION_CANCELLED_MSG if ends == "stop" else None):
        _apply(state, pair, cancel)
    assert len(tries) == 2
    if ends == "error":
        assert torch.equal(_picture(state), _picture(types.SimpleNamespace(pipe = _flux())))
    else:
        assert torch.equal(_picture(state), before) and state.pipe._unsloth_loras == held
    monkeypatch.undo()


@pytest.mark.parametrize("beside", [[], [("two", 0.5)]])
def test_a_smaller_lora_equals_its_file_filled_up_with_zeros(files, monkeypatch, beside):
    from safetensors.torch import load_file

    full, small = (load_file(str(files / f"{n}.safetensors")) for n in ("one", "small"))
    out = {k: v if k.endswith("alpha") else torch.zeros_like(v) for k, v in full.items()}
    for k, v in small.items():
        if k.endswith("alpha"):
            out[k] = v * 4 / 2
        else:
            out[k][: v.shape[0], : v.shape[1]] = v
    save_file(out, str(files / "filled.safetensors"))
    state = _load([("one", 1.0), *beside])
    _apply(state, [("small", 0.75), *beside])
    monkeypatch.setitem(FILES, "filled", FILES["one"])
    fresh = _load([("filled", 0.75), *beside])
    got, want = (slot._layers(s.pipe.transformer) for s in (state, fresh))
    assert got.keys() == want.keys()
    for name, layer in want.items():
        for mine, its in zip(got[name].lora_A, layer.lora_A):
            for side in ("lora_A", "lora_B"):
                a, b = getattr(got[name], side)[mine].weight, getattr(layer, side)[its].weight
                assert torch.equal(a, b), name
            if b.any():
                assert float(got[name].scaling[mine]) == float(layer.scaling[its]), name
    assert torch.equal(_picture(state), _picture(fresh))


def test_a_model_that_streams_its_blocks_reads_the_new_one_from_ram():
    state = _load([("one", 1.0)], stream = True)
    first = _picture(state)
    for loras in ([("two", 0.8)], [("small", 1.0)], [("one", 1.0)]):
        _apply(state, loras)
        assert torch.equal(_picture(state), _picture(_load(loras))), loras
    assert torch.equal(_picture(state), first)


def _refused(state, loras):
    before = _picture(state), state.pipe._unsloth_loras, _where(state)
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, loras)
    assert torch.equal(_picture(state), before[0])
    assert (state.pipe._unsloth_loras, _where(state)) == before[1:]


@pytest.mark.parametrize("name", ["high", "wide", "text"])
def test_a_lora_that_does_not_fit_asks_for_the_reload(name):
    _refused(_load([("one", 1.0)]), [(name, 1.0)])


def test_a_second_lora_or_the_switch_asks_for_the_reload(monkeypatch):
    state = _load([("one", 1.0)])
    _refused(state, [("one", 1.0), ("two", 1.0)])
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LORA_SLOT", "0")
    assert slot.count(state.pipe) == 0
    _refused(state, [("two", 1.0)])


def test_an_error_in_the_middle_leaves_no_half_lora(monkeypatch):
    from core.inference import video_lora_diffs

    state = _load([("one", 1.0)])
    real, calls = video_lora_diffs.every_copy, []

    def every_copy(root):
        write = real(root)

        def put(param, value):
            calls.append(1)
            if len(calls) == 4:
                raise RuntimeError("CUDA out of memory")
            write(param, value)

        return put

    monkeypatch.setattr(video_lora_diffs, "every_copy", every_copy)
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, [("two", 1.0)])
    plain = types.SimpleNamespace(pipe = _flux())
    assert torch.equal(_picture(state), _picture(plain))
    assert [w for (_n, _p, w) in state.pipe._unsloth_loras] == [0.0]
    for loras in ([("one", 1.0)], [("two", 1.0)]):
        _apply(state, loras)
        assert torch.equal(_picture(state), _picture(_load(loras)))


def test_an_error_with_a_lora_that_stays_reads_that_one_again_too(monkeypatch):
    """Its INT8 columns lie beside those of the one that leaves, so they can be half written as well."""
    state = _load([("one", 1.0), ("two", 0.5)])
    monkeypatch.setattr(slot, "write", lambda *_: (_ for _ in ()).throw(RuntimeError("no memory")))
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, [("three", 1.0), ("two", 0.5)])
    assert [(p, w) for (_n, p, w) in state.pipe._unsloth_loras] == [("", 0.0)] * 2
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, [("two", 1.0)])
    monkeypatch.undo()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_a_strength_rounds_as_a_load_rounds_it(files, dtype):
    from safetensors.torch import load_file

    for seed, name in enumerate(("one", "two")):
        path = str(files / f"{name}.safetensors")
        alpha = torch.tensor(3.0 + 4 * seed, dtype = dtype)
        save_file(
            {k: alpha.clone() if k.endswith("alpha") else v for k, v in load_file(path).items()},
            path,
        )
    state = _load([("one", 1.0)])
    for loras in ([("one", 0.8)], [("two", 0.8)], [("two", 0.3)], [("one", 1.7)]):
        _apply(state, loras)
        assert torch.equal(_picture(state), _picture(_load(loras))), loras


@pytest.mark.parametrize("who", ["the new one", "the loaded one"])
def test_norms_that_diffusers_loads_ask_for_the_reload(files, who):
    from safetensors.torch import load_file

    path = str(files / "two.safetensors")
    size = _flux().transformer.get_submodule(DOUBLE + "norm_q").weight.shape
    save_file(
        {**load_file(path), f"transformer.{DOUBLE}norm_q.weight": torch.full(size, 3.0)}, path
    )
    old, new = ("one", "two") if who == "the new one" else ("two", "one")
    state = _load([(old, 1.0)])
    assert slot.count(state.pipe) == (old == "one")
    assert not torch.equal(_picture(_load([("two", 1.0)])), _picture(_load([("one", 1.0)])))
    _refused(state, [(new, 1.0)])


def test_a_cancel_keeps_the_old_lora():
    state = _load([("one", 1.0)])
    before = _picture(state)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match = diff.DIFFUSION_CANCELLED_MSG):
        _apply(state, [("two", 1.0)], cancel)
    assert torch.equal(_picture(state), before)


def test_the_measured_room_of_the_old_lora_stays_valid():
    from core.inference import diffusion_lora_memory as room

    state = _load([("one", 1.0)])
    assert room.price_attached_loras(state.pipe, cfg = False) is not None
    _apply(state, [("two", 1.0)])
    assert room.priced(state.pipe) is not None


def _family(name):
    import test_diffusion_lora_loader_correctness as tiny

    if name == "qwen-image-2.1":
        return tiny.qwen21(), ("transformer_blocks.0.attn.to_q", "img_in")
    if name == "krea-2":
        net = tiny._model(
            "Krea2Transformer2DModel",
            in_channels = 4,
            num_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 8,
            num_key_value_heads = 2,
            intermediate_size = 32,
            timestep_embed_dim = 16,
            text_hidden_dim = 24,
            num_text_layers = 2,
            text_num_attention_heads = 3,
            text_num_key_value_heads = 3,
            text_intermediate_size = 16,
            num_layerwise_text_blocks = 1,
            num_refiner_text_blocks = 1,
            axes_dims_rope = (4, 2, 2),
        )
        return tiny._pipe("Krea2LoraLoaderMixin", net), ("blocks.0.attn.wq", "blocks.0.mlp.down")
    net = tiny._model(
        "Flux2Transformer2DModel",
        in_channels = 4,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 16,
        timestep_guidance_channels = 16,
        axes_dims_rope = (4, 4, 4, 4),
    )
    return tiny._pipe("Flux2LoraLoaderMixin", net), (
        "double_blocks.0.img_attn.qkv",
        "single_blocks.0.linear2",
    )


@pytest.mark.parametrize("family", ["qwen-image-2.1", "krea-2", "flux.2-klein"])
def test_every_loader_reads_the_new_file_as_a_load_does(tmp_path, family):
    kohya = family == "qwen-image-2.1"
    klein = family == "flux.2-klein"
    down, up = ("lora_A", "lora_B") if klein else ("lora_down", "lora_up")

    def file(name, rank):
        pipe, layers = _family(family)
        path = tmp_path / f"{name}.safetensors"
        tensors = {}
        for i, layer in enumerate(layers):
            name_here = {
                "blocks.0.attn.wq": "transformer_blocks.0.attn.to_q",
                "blocks.0.mlp.down": "transformer_blocks.0.ff.down",
                "double_blocks.0.img_attn.qkv": "transformer_blocks.0.attn.to_q",
                "single_blocks.0.linear2": "single_transformer_blocks.0.attn.to_out",
            }.get(layer, layer)
            m = pipe.transformer.get_submodule(name_here)
            out = m.out_features * (3 if layer.endswith(".qkv") else 1)
            torch.manual_seed(len(name) * 10 + i)
            stem = "lora_unet_" + layer.replace(".", "_") if kohya else f"diffusion_model.{layer}"
            tensors[f"{stem}.{down}.weight"] = torch.randn(rank, m.in_features)
            tensors[f"{stem}.{up}.weight"] = torch.randn(out, rank)
            if not klein:
                tensors[f"{stem}.alpha"] = torch.tensor(rank / 2)
        save_file(tensors, str(path))
        return str(path)

    def load(path):
        pipe, _layers = _family(family)
        lf.load_adapter(pipe, path, "a", family)
        lf.set_adapter_weights(pipe, ["a"], [1.0])
        return pipe

    old, new = file("a", 4), file("another", 3)
    live, fresh = load(old), load(new)
    slot.write(live, slot.plan(live, {new: 1.0}, ["a"], {}, family, lambda: None), {"a": 1.0})
    found, want = slot._layers(live.transformer), slot._layers(fresh.transformer)
    assert found.keys() == want.keys() and found
    for name, layer in want.items():
        a, b = found[name].lora_A["a"].weight, found[name].lora_B["a"].weight
        assert torch.equal(a[:3], layer.lora_A["a"].weight) and not a[3:].any()
        assert torch.equal(b[:, :3], layer.lora_B["a"].weight) and not b[:, 3:].any()
        assert found[name].lora_alpha["a"] / 4 == layer.scaling["a"]


@pytest.mark.parametrize("who", ["the new one", "the loaded one"])
def test_a_lora_that_also_changes_norms_or_biases_asks_for_the_reload(tmp_path, who):
    paths = {}
    for name in ("plain", "norms"):
        torch.manual_seed(5)
        net = _family("krea-2")[0].transformer
        layer = net.get_submodule("transformer_blocks.0.attn.to_q")
        tensors = {
            "diffusion_model.blocks.0.attn.wq.lora_down.weight": torch.randn(4, layer.in_features),
            "diffusion_model.blocks.0.attn.wq.lora_up.weight": torch.randn(layer.out_features, 4),
        }
        if name == "norms":
            bias = net.get_submodule("time_embed.linear_1").bias
            tensors["diffusion_model.tmlp.0.diff_b"] = torch.ones_like(bias)
        paths[name] = str(tmp_path / f"{name}.safetensors")
        save_file(tensors, paths[name])
    old, new = ("plain", "norms") if who == "the new one" else ("norms", "plain")
    pipe = _family("krea-2")[0]
    lf.load_adapter(pipe, paths[old], "a", "krea-2")
    assert bool(vars(pipe).get(slot._CHANGES_ATTR)) == (old == "norms")
    before = {n: p.clone() for n, p in pipe.transformer.named_parameters()}
    with pytest.raises((slot.NoFit, RuntimeError)):
        slot.plan(pipe, {paths[new]: 1.0}, ["a"], {}, "krea-2", lambda: None)
    assert all(torch.equal(p, before[n]) for n, p in pipe.transformer.named_parameters())
