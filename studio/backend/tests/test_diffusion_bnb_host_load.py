# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A bnb-4bit pipeline that does not fit the card whole is read into host RAM, as its offload plan expects.

The stock 4-bit quantizers place every component on ``cuda`` inside ``from_pretrained``, so
``unsloth/Qwen-Image-2512-unsloth-bnb-4bit`` (6.4 + 10.7 GiB) ran out of memory on a 16 GB card."""

import json
import sys
import types

import pytest

from core.inference.diffusion import DiffusionBackend

from .test_diffusion_backend import _FakePipe, _FakePipeline, fake_runtime  # noqa: F401 - fixture

try:  # bound to the real torch at collection: first imported under ``fake_runtime`` it would keep the fake one
    import transformers.modeling_utils  # noqa: F401
except ImportError:
    pass

REPO = "unsloth/Qwen-Image-2512-unsloth-bnb-4bit"
# GiB of each 4-bit component, from the published shard headers
SIZES = {"text_encoder": 6.43, "transformer": 10.72}


class _CardOOM(RuntimeError):
    pass


class _Device:
    index = None

    def __init__(self, name):
        self.type = str(name).split(":")[0]

    def __str__(self):
        return self.type


class _StockQuantizer:
    """The device rule both libraries' 4-bit quantizers share, diffusers' refusal of a cpu entry included."""

    pre_quantized = True

    def validate_environment(self, *args, **kwargs):
        if "cpu" in (kwargs.get("device_map") or {}).values():
            raise ValueError("Some modules are dispatched on the CPU or the disk.")

    def update_device_map(self, device_map):
        return {"": "cuda:0"} if device_map is None else device_map


class _State:
    def __init__(self):
        self.device = "cpu"

    def to(self, device):
        self.device = str(device)


class _Component:
    def __init__(self):
        self.weight = types.SimpleNamespace(quant_state = _State())

    def parameters(self):
        return iter([self.weight, types.SimpleNamespace()])


@pytest.fixture
def card(fake_runtime, monkeypatch):  # noqa: F811
    """A card of ``card.gib`` that the fake ``from_pretrained`` fills as the stock loaders do."""
    import torch

    card = types.SimpleNamespace(gib = 15.6, used = 0.0, placed = {}, pipe = None)
    torch.device = _Device
    torch.cuda.mem_get_info = lambda d = None: (
        int((card.gib - card.used) * 2**30),
        int(card.gib * 2**30),
    )
    torch.cuda.memory_reserved = torch.cuda.memory_allocated = lambda d = None: 0

    class DiffusersQuantizer(_StockQuantizer):
        pass

    class TransformersQuantizer(_StockQuantizer):
        pass

    for name, attrs in {
        "diffusers.quantizers": {},
        "diffusers.quantizers.bitsandbytes": {"BnB4BitDiffusersQuantizer": DiffusersQuantizer},
        "transformers.quantizers.quantizer_bnb_4bit": {"Bnb4BitHfQuantizer": TransformersQuantizer},
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    def from_pretrained(cls, base, **kwargs):
        pipe = _FakePipe()
        for name, quantizer in (
            ("text_encoder", TransformersQuantizer()),
            ("transformer", DiffusersQuantizer()),
        ):
            quantizer.validate_environment(device_map = None)
            device_map = quantizer.update_device_map(None)
            quantizer.validate_environment(device_map = device_map)
            card.placed[name] = device_map[""]
            if device_map[""] != "cpu":
                card.used += SIZES[name]
                if card.used > card.gib:
                    raise _CardOOM(f"CUDA out of memory loading {name}")
        pipe.components = {name: _Component() for name in SIZES}
        card.pipe = pipe
        return pipe

    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(from_pretrained))
    import core.inference.diffusion_small_host as small_host

    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (32000, 28000))
    monkeypatch.setattr(small_host, "host_commit_mib", lambda: None)
    return card


def _load(
    monkeypatch,
    tmp_path,
    policy = "model",
):
    from core.inference.diffusion_memory import DeviceMemory, MemoryPlan

    plan = MemoryPlan(
        requested_mode = "auto",
        offload_policy = policy,
        vae_tiling = False,
        vae_slicing = False,
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 15000, 16000),
        estimates = {"model_dense_mib": 17795, "companion_dense_mib": 6822},
    )
    monkeypatch.setattr(DiffusionBackend, "_plan_memory", lambda self, *a, **k: plan)
    torch = sys.modules["torch"]
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda: ("cuda", torch.bfloat16))
    status = backend.load_pipeline(REPO, model_kind = "pipeline", _base_local_dir = str(tmp_path))
    return backend, status


def test_an_offloaded_bnb_pipeline_loads_on_a_card_it_does_not_fit(card, monkeypatch, tmp_path):
    backend, status = _load(monkeypatch, tmp_path)
    assert status["loaded"] is True
    assert card.placed == {"text_encoder": "cpu", "transformer": "cpu"}
    # group offload re-points ``.data`` only, so the scales must already be on the card
    states = [c.weight.quant_state.device for c in card.pipe.components.values()]
    assert all(d.startswith("cuda") for d in states)
    backend.unload()


def test_a_card_that_holds_the_pipeline_keeps_the_stock_load(card, monkeypatch, tmp_path):
    card.gib = 23.6
    backend, status = _load(monkeypatch, tmp_path)
    assert status["loaded"] is True
    assert card.placed == {"text_encoder": "cuda:0", "transformer": "cuda:0"}
    backend.unload()


def test_the_kill_switch_restores_the_stock_load(card, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_BNB_HOST_LOAD", "0")
    with pytest.raises(RuntimeError, match = "out of memory"):
        _load(monkeypatch, tmp_path)


def test_a_host_too_small_for_the_weights_keeps_the_stock_load(card, monkeypatch, tmp_path):
    import core.inference.diffusion_small_host as small_host

    # 12.7 GiB of RAM, as a free Colab T4: 17.4 GiB read there would get the process killed
    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (13000, 11500))
    with pytest.raises(RuntimeError, match = "out of memory"):
        _load(monkeypatch, tmp_path)
    assert card.placed["text_encoder"] == "cuda:0"


def test_a_host_short_of_windows_commit_keeps_the_stock_load(card, monkeypatch, tmp_path):
    import core.inference.diffusion_small_host as small_host

    monkeypatch.setattr(small_host, "host_commit_mib", lambda: 9000)
    with pytest.raises(RuntimeError, match = "out of memory"):
        _load(monkeypatch, tmp_path)
    assert card.placed["text_encoder"] == "cuda:0"


def test_only_the_loading_thread_sees_the_host_rule(card, monkeypatch):
    """The quantizer classes are shared with every other load in the process, training included."""
    import threading

    from core.inference import diffusion_bnb_host_load as host

    monkeypatch.setattr(host, "wanted", lambda plan, device, logger = None: True)
    quantizers = [cls() for cls in host._quantizers()]
    seen = []

    def other_load():
        for quantizer in quantizers:
            seen.append(quantizer.update_device_map(None))
            with pytest.raises(ValueError, match = "CPU or the disk"):
                quantizer.validate_environment(device_map = {"": "cpu"})

    with host.host_bnb_load(object(), "cuda"):
        assert [q.update_device_map(None) for q in quantizers] == [{"": "cpu"}] * 2
        assert quantizers[0].update_device_map({"": 1}) == {"": 1}  # a caller's own map stands
        thread = threading.Thread(target = other_load)
        thread.start()
        thread.join()
    assert seen == [{"": "cuda:0"}] * 2
    assert [q.update_device_map(None) for q in quantizers] == [{"": "cuda:0"}] * 2


def test_quantizers_without_these_methods_keep_the_stock_load(card, monkeypatch):
    from core.inference import diffusion_bnb_host_load as host

    monkeypatch.setattr(host, "wanted", lambda plan, device, logger = None: True)
    stock = host._quantizers()[0]
    monkeypatch.setattr(host, "_quantizers", lambda: [stock, type("Renamed", (), {})])
    with host.host_bnb_load(object(), "cuda") as load:
        assert stock().update_device_map(None) == {"": "cuda:0"}
    assert load.components == 0 and load.settle(None) == 0


def _save_4bit(model, path, filename, skip):
    """``model`` with its Linears as double-quantised NF4, written as a published bnb checkpoint."""
    import torch
    from safetensors.torch import save_file

    bnb = pytest.importorskip("bitsandbytes")
    if not hasattr(getattr(bnb, "nn", None), "Params4bit"):
        pytest.skip("bitsandbytes is stubbed here")
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if type(child) is not torch.nn.Linear or any(s in full for s in skip):
                continue
            lin = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias = child.bias is not None,
                compute_dtype = torch.bfloat16,
                quant_type = "nf4",
            )
            lin.weight = bnb.nn.Params4bit(child.weight.detach().clone(), quant_type = "nf4")
            lin.bias = child.bias
            setattr(mod, cname, lin.to("cpu"))
    path.mkdir(parents = True)
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path / filename), metadata = {"format": "pt"})


_QUANT = {
    "quant_method": "bitsandbytes",
    "load_in_4bit": True,
    "load_in_8bit": False,
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_quant_storage": "uint8",
}


@pytest.mark.parametrize("library", ["diffusers", "transformers"])
def test_the_real_loaders_read_a_4bit_checkpoint_on_the_host(library, tmp_path, monkeypatch):
    """The installed libraries, not the stand-ins: every packed weight on the host, and the same output."""
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_bnb_host_load as host

    torch.manual_seed(0)
    if library == "diffusers":
        diffusers = pytest.importorskip("diffusers")
        cls = diffusers.QwenImageTransformer2DModel
        model = cls(
            patch_size = 2,
            in_channels = 16,
            out_channels = 4,
            num_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 4,
            joint_attention_dim = 16,
            axes_dims_rope = (8, 4, 4),
        )
        weights, skip = "diffusion_pytorch_model.safetensors", ("proj_out", "norm_out")
        call = lambda m: m(  # noqa: E731
            hidden_states = torch.ones(1, 16, 16, dtype = torch.bfloat16),
            encoder_hidden_states = torch.ones(1, 4, 16, dtype = torch.bfloat16),
            encoder_hidden_states_mask = torch.ones(1, 4, dtype = torch.long),
            timestep = torch.tensor([0.5], dtype = torch.bfloat16),
            img_shapes = [[(1, 4, 4)]],
        ).sample
    else:
        transformers = pytest.importorskip("transformers")
        cls = transformers.Qwen3ForCausalLM
        model = cls(
            transformers.Qwen3Config(
                vocab_size = 32,
                hidden_size = 32,
                intermediate_size = 64,
                num_hidden_layers = 1,
                num_attention_heads = 4,
                num_key_value_heads = 4,
                head_dim = 8,
                tie_word_embeddings = False,
            )
        )
        weights, skip = "model.safetensors", ("lm_head",)
        call = lambda m: m(torch.arange(6)[None]).logits  # noqa: E731
    model = model.eval().requires_grad_(False)
    for param in model.parameters():  # not the rotary buffers, which a load keeps in float32
        param.data = param.data.to(torch.bfloat16)
    _save_4bit(model, tmp_path / "m", weights, skip)
    config = (
        json.loads(model.config.to_json_string())
        if library == "transformers"
        else dict(model.config)
    )
    config["quantization_config"] = {**_QUANT, "llm_int8_skip_modules": list(skip)}
    if library == "diffusers":
        config["_class_name"] = cls.__name__
    (tmp_path / "m" / "config.json").write_text(json.dumps(config))

    # A CUDA answer without a CUDA device: only the placement rule runs, nothing may reach the card.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(host, "wanted", lambda plan, device, logger = None: True)
    with host.host_bnb_load(object(), "cpu") as load:
        got = cls.from_pretrained(str(tmp_path / "m"), torch_dtype = torch.bfloat16)
    monkeypatch.undo()
    assert load.components == 1
    packed = [p for p in got.parameters() if type(p).__name__ == "Params4bit"]
    assert packed and all(p.device.type == "cpu" and p.quant_state is not None for p in packed)
    assert not any(getattr(m, "_hf_hook", None) is not None for m in got.modules())
    assert load.settle(types.SimpleNamespace(components = {"m": got})) == len(packed)
    for sub in (*model.modules(), *got.modules()):
        if hasattr(sub, "support_avx512bf16_for_cpu"):
            sub.support_avx512bf16_for_cpu = (
                False  # repacks in place, for layers of whole 64-wide blocks only
            )
    with torch.no_grad():
        assert torch.equal(call(model), call(got.eval()))
    # outside the context the stock rule is back
    quantizer = got.hf_quantizer
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert "cpu" not in quantizer.update_device_map(None).values()


def test_a_float32_load_gives_the_4bit_denoiser_float32_prompt_embeddings():
    """An fp16-only card: float32 denoiser layers, but the pre-quantized encoder stays in its stored bf16."""
    torch = pytest.importorskip("torch")
    from core.inference.diffusion_bnb_host_load import match_prompt_dtype

    class Denoiser(torch.nn.Module):
        def __init__(self, dtype):
            super().__init__()
            self.time = torch.nn.Linear(4, 4).to(dtype)
            self.packed = torch.nn.Parameter(torch.zeros(4, dtype = torch.uint8), requires_grad = False)
            self.packed.quant_state = object()

    class Pipe:
        def __init__(self, dtype):
            self.transformer = Denoiser(dtype)
            self.text_encoder = types.SimpleNamespace(dtype = torch.bfloat16)

        def _get_qwen_prompt_embeds(
            self,
            prompt,
            device = None,
        ):
            return torch.ones(1, 2, 4, dtype = self.text_encoder.dtype), None

    pipe = Pipe(torch.float32)
    assert match_prompt_dtype(pipe) and match_prompt_dtype(pipe)
    embeds, mask = pipe._get_qwen_prompt_embeds("a", None)
    assert mask is None
    pipe.transformer.time(embeds)  # raised "mat1 and mat2 must have the same dtype"
    # a bf16 card, and a denoiser that is not 4-bit, are left alone
    assert not match_prompt_dtype(Pipe(torch.bfloat16))
    dense = Pipe(torch.float32)
    del dense.transformer.packed
    assert not match_prompt_dtype(dense)
