# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import os
import sys

import pytest

torch = pytest.importorskip("torch")
planner = pytest.importorskip("unsloth_zoo.device_map_planner")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from unsloth_models_loader import load_models_module  # noqa: E402

MiB = 1024**2
FORMATS = ["nvfp4", "mxfp4"]


@pytest.fixture(autouse = True)
def _keep_transformers_hooks(monkeypatch):
    # The load hooks stay for the process: put transformers back, and let the next user install them again.
    cls = transformers.PreTrainedModel
    for name in ("_load_pretrained_model", "_finalize_model_loading", "save_pretrained"):
        if name in cls.__dict__:
            monkeypatch.setattr(cls, name, cls.__dict__[name])
    monkeypatch.setattr(load_models_module("onthefly_quant"), "_HOOKS_INSTALLED", [False])


def _dense(tied = False, **kwargs):
    sizes = dict(hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2, vocab_size = 512)
    return transformers.LlamaConfig(
        **{**sizes, **kwargs}, num_attention_heads = 4, tie_word_embeddings = tied, dtype = "bfloat16"
    )


def _moe(layers = 2):
    return transformers.Qwen3MoeConfig(
        hidden_size = 256,
        intermediate_size = 512,
        moe_intermediate_size = 128,
        num_experts = 10,
        num_experts_per_tok = 2,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        head_dim = 64,
        vocab_size = 512,
        dtype = "bfloat16",
    )


def _vision():
    text = dict(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 32,
        vocab_size = 512,
    )
    vision = dict(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        image_size = 28,
        patch_size = 14,
    )
    return transformers.Gemma3Config(
        text_config = text, vision_config = vision, mm_tokens_per_image = 4, dtype = "bfloat16"
    )


def _bytes(module):
    found = {}
    for tensor in [*module.parameters(), *module.buffers()]:
        for t in [tensor, *vars(tensor).values()]:
            if isinstance(t, torch.Tensor):
                found[id(t)] = t.nbytes
    return sum(found.values())


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "config, experts",
    [(_dense(), ""), (_dense(True), ""), (_moe(), ""), (_moe(), "0"), (_vision(), "")],
    ids = ["dense", "tied", "moe", "moe-experts-16bit", "vision"],
)
def test_planned_sizes_match_the_loaded_model(tmp_path, monkeypatch, config, experts, fmt):
    oq = load_models_module("onthefly_quant")
    monkeypatch.setattr(oq, "_QUANT_DEVICES", ("cpu",))
    monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", experts)
    cls = planner._auto_class_for(config)
    torch.manual_seed(0)
    model = cls.from_config(config)
    for p in model.parameters():
        torch.nn.init.normal_(p, std = 0.02)
    model.to(torch.bfloat16).save_pretrained(tmp_path)
    dense = _bytes(model)
    with oq.onthefly_fp4_loading(fmt):
        meta, quantizer, _ = oq.onthefly_fp4_planner_inputs(str(tmp_path), dtype = torch.bfloat16)()
        real = _bytes(cls.from_pretrained(tmp_path, dtype = torch.bfloat16, device_map = "cpu"))
    planned = planner._compute_module_sizes(meta, quantizer)[""]
    assert real < dense
    # MXFP4 is planned with the 16-bit block scales it needs when a weight spans many exponents.
    assert planned == real if fmt == "nvfp4" else real <= planned < 1.15 * real


@pytest.mark.parametrize("chunk", [None, 1 << 16], ids = ["one_step", "many_steps"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_load_peak_covers_the_quantizer(monkeypatch, fmt, chunk):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_iter
    from torch.utils.weak import WeakIdKeyDictionary

    from unsloth.kernels import fp4_quantize

    if chunk is not None:
        monkeypatch.setattr(fp4_quantize, "_CHUNK_ELEMENTS", chunk)
    oq = load_models_module("onthefly_quant")

    class Peak(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.live, self.peak = WeakIdKeyDictionary(), 0

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in tree_iter(out):
                if isinstance(t, torch.Tensor):
                    self.live[t] = (t.untyped_storage()._cdata, t.untyped_storage().nbytes())
            self.peak = max(self.peak, sum(dict(self.live.values()).values()))
            return out

    model = torch.nn.Sequential(torch.nn.Linear(1024, 2048, bias = False, dtype = torch.bfloat16))
    weight = model[0].weight.detach().clone()
    with Peak() as measured:
        source = weight.view_as(weight)  # the 16-bit source is alive throughout
        packed = fp4_quantize.fp4_quantize_weight(source, fmt)
    model.to("meta")
    # The packed weight is part of the planned model size, not of the load peak.
    needed = measured.peak - sum(t.nbytes for t in packed)
    assert needed <= oq._apply_planned_sizes(model, fmt) < 2.5 * needed


def _cards(monkeypatch, count, free):
    utils, lu = load_models_module("_utils"), load_models_module("loader_utils")
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(utils, "usable_cuda_bytes", lambda index: free)
    monkeypatch.setattr(utils, "capped_cuda_free_bytes", lambda index: free)
    return lu


_BIG = dict(hidden_size = 2048, intermediate_size = 8192, num_hidden_layers = 16, vocab_size = 8192)


@pytest.mark.parametrize("fmt", FORMATS)
def test_auto_offload_keeps_a_model_that_fits_in_fp4(tmp_path, monkeypatch, fmt):
    oq = load_models_module("onthefly_quant")
    _dense(**_BIG).save_pretrained(tmp_path)

    def layers(free, reserve):
        lu = _cards(monkeypatch, 1, free * MiB)
        options = {"reserve_bytes": reserve * MiB, "safety_bytes": 0}
        return lu.resolve_auto_block_swap(
            "cuda:0",
            str(tmp_path),
            max_seq_length = 512,
            planner_kwargs = options,
            dtype = torch.bfloat16,
        )[0]

    assert layers(1536, 512) > 0
    dense = layers(800, 16)
    with oq.onthefly_fp4_loading(fmt):
        assert layers(1536, 512) == 0
        # Quantizing the largest weight takes more than the 16 MiB asked for: leave room for the load itself.
        assert 0 < layers(900, 16) < layers(800, 16)
        # When no count keeps that much free, the 16-bit plan decides.
        monkeypatch.setattr(oq, "_QUANTIZE_CHUNK_COPIES", 100)
        assert layers(800, 16) == dense


@pytest.mark.parametrize("fmt", FORMATS)
def test_two_cards_are_planned_in_fp4(tmp_path, monkeypatch, fmt):
    oq = load_models_module("onthefly_quant")
    _dense(**_BIG).save_pretrained(tmp_path)

    def place(name, free):
        lu = _cards(monkeypatch, 2, free * MiB)
        options = {"safety_bytes": 0, "rows_per_chunk": 1, "activation_reserve_bytes": 64 * MiB}
        return lu.resolve_unsloth_device_map(
            name, str(tmp_path), planner_kwargs = options, dtype = torch.bfloat16
        )

    with pytest.raises(planner.DeviceMapInfeasible):
        place("unsloth_balanced", 900)
    with oq.onthefly_fp4_loading(fmt):
        assert set(place("unsloth_balanced", 900).values()) == {0, 1}
        assert place("unsloth", 1536) == {"": 0}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("config", [_dense(num_hidden_layers = 12), _moe(12)], ids = ["dense", "moe"])
def test_from_pretrained_places_the_model_at_its_fp4_size(tmp_path, monkeypatch, config, fmt):
    from transformers import modeling_utils

    oq = load_models_module("onthefly_quant")
    cls = planner._auto_class_for(config)
    torch.manual_seed(0)
    cls.from_config(config).to(torch.bfloat16).save_pretrained(tmp_path)

    class Placed(Exception):
        pass

    def place(
        free,
        cards = 1,
        device_map = "sequential",
        max_memory = None,
    ):
        _cards(monkeypatch, cards, free)
        monkeypatch.setattr("accelerate.utils.get_max_memory", _budgets(cards, free))
        with oq.onthefly_fp4_loading(fmt):
            infer = modeling_utils._get_device_map

            def record(*args, **kwargs):
                raise Placed(infer(*args, **kwargs))

            with monkeypatch.context() as patch:
                patch.setattr(modeling_utils, "_get_device_map", record)
                with pytest.raises(Placed) as placed:
                    cls.from_pretrained(
                        tmp_path,
                        dtype = torch.bfloat16,
                        device_map = device_map,
                        max_memory = max_memory,
                    )
        return placed.value.args[0]

    meta, quantizer, _ = _planned(oq, tmp_path, fmt)
    weights = planner._compute_module_sizes(meta, quantizer)[""]
    fits = weights + meta._unsloth_load_peak_bytes
    dense = sum(p.numel() * 2 for p in planner.build_meta_model(str(tmp_path))[0].parameters())
    assert weights < 0.65 * dense
    assert place(fits + MiB) == {"": 0}
    assert place(fits + MiB, max_memory = {0: weights + MiB, "cpu": 2**34}) == {"": 0}
    assert "cpu" in place(fits - weights // 2).values()
    split = place(fits - weights // 4, cards = 2, device_map = "balanced")
    assert set(split.values()) == {0, 1}


def _budgets(cards, free):
    def get_max_memory(max_memory = None):
        return dict(max_memory or {**dict.fromkeys(range(cards), free), "cpu": 2**34})

    return get_max_memory


def _planned(oq, folder, fmt):
    with oq.onthefly_fp4_loading(fmt):
        return oq.onthefly_fp4_planner_inputs(str(folder), dtype = torch.bfloat16)()


def test_an_offloaded_layer_still_has_a_weight_to_read():
    # get_peft_model reads `.weight` of every module, also of layers whose packed tensor is in host RAM.
    linear = torch.nn.Linear(64, 32, bias = False, device = "meta")
    del linear.weight
    empty = torch.empty(0, dtype = torch.uint8)
    for name in ("weight_packed", "weight_scale", "weight_global_scale"):
        linear.register_parameter(name, torch.nn.Parameter(empty.clone(), requires_grad = False))
    linear.__class__ = load_models_module("loader_utils")._UnslothNVFP4Linear
    assert linear.weight.quant_state.shape == (32, 64)


def test_a_load_that_cannot_be_sized_is_placed_as_before(tmp_path, monkeypatch):
    oq = load_models_module("onthefly_quant")
    _dense().save_pretrained(tmp_path)
    model = planner.build_meta_model(str(tmp_path))[0]
    monkeypatch.setattr("accelerate.utils.get_max_memory", _budgets(1, 2**30))
    seen = []
    place = oq._fp4_device_map(lambda model, *args: seen.append((model, *args)) or {"": "asked"})

    def fail(*args, **kwargs):
        raise ImportError("an older unsloth_zoo")

    with oq.onthefly_fp4_loading("nvfp4"):
        with monkeypatch.context() as patch:
            patch.setattr(oq, "_apply_planned_sizes", fail)
            assert place(model, "sequential", None, None) == {"": "asked"}
        monkeypatch.setattr("accelerate.utils.get_max_memory", lambda _ = None: {"mps": 2**30})
        assert place(model, "sequential", None, None) == {"": "asked"}
    assert seen == [(model, "sequential", None, None)] * 2


@pytest.mark.parametrize("fmt", FORMATS)
def test_layers_on_the_cpu_count_in_16_bit(tmp_path, monkeypatch, fmt):
    import inspect

    from transformers import modeling_utils

    oq = load_models_module("onthefly_quant")
    _dense(num_hidden_layers = 12).save_pretrained(tmp_path)
    model = planner.build_meta_model(str(tmp_path))[0].to(torch.bfloat16)
    sized, _, _ = _planned(oq, tmp_path, fmt)
    dense = sum(p.nbytes for p in model.parameters())
    card = sized._unsloth_load_peak_bytes + dense // 8
    _cards(monkeypatch, 1, card)
    rest = [None] * (len(inspect.signature(modeling_utils._get_device_map).parameters) - 3)

    def on_cpu(budget):
        with oq.onthefly_fp4_loading(fmt):
            placed = modeling_utils._get_device_map(
                model, "sequential", {0: card, "cpu": budget}, *rest
            )
        assert 0 in placed.values()
        return placed, sum(
            p.nbytes
            for name, p in model.named_parameters()
            if placed[max((k for k in placed if name.startswith(k)), key = len)] == "cpu"
        )

    roomy, used = on_cpu(dense)
    assert "disk" not in roomy.values()
    tight, kept = on_cpu(used // 2)
    assert "disk" in tight.values() and 0 < kept <= used // 2
