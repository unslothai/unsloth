# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's in-place merge/unmerge drifts a bf16 base, so Unsloth streams merged copies."""

import types
from contextlib import nullcontext

import pytest
import torch


def _tiny_lora(dtype = torch.bfloat16, target_modules = "all-linear"):
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    model = transformers.LlamaForCausalLM(config).to(dtype)
    lora = peft.LoraConfig(
        r = 8, lora_alpha = 16, target_modules = target_modules, init_lora_weights = False
    )
    return peft.get_peft_model(model, lora)


def _optimizer_step(model, step):
    generator = torch.Generator().manual_seed(step)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                noise = torch.randn(param.shape, generator = generator) * 0.01
                param.add_(noise.to(param.dtype))


def _base_weights(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}


def _reference(model):
    """W + scaling * B @ A in fp32, rounded once, under vLLM's names."""
    out = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            continue
        vllm_name = name.removeprefix("base_model.model.").replace(".base_layer", "")
        out[vllm_name] = param.detach().clone()
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A") or "default" not in module.lora_A:
            continue
        weight = module.base_layer.weight
        delta = module.lora_B["default"].weight.float() @ module.lora_A["default"].weight.float()
        merged = (weight.float() + delta * module.scaling["default"]).to(weight.dtype)
        vllm_name = name.removeprefix("base_model.model.") + ".weight"
        out[vllm_name] = merged
    return out


class _Engine:
    def __init__(self):
        self.state = {}
        self.calls = 0
        self.resets = 0

    def load_weights(self, weights):
        self.calls += 1
        for name, tensor in weights:
            self.state[name] = tensor.detach().clone()


class _LLM:
    def __init__(self, engine):
        self.llm_engine = types.SimpleNamespace(
            model_executor = types.SimpleNamespace(
                driver_worker = types.SimpleNamespace(
                    model_runner = types.SimpleNamespace(model = engine)
                )
            )
        )

    def sleep(self, level = 1):
        pass

    def wake_up(self, tags = None):
        pass

    def collective_rpc(self, method, *args, **kwargs):
        pass

    def reset_prefix_cache(self):
        pass


class _TrlGeneration:
    """TRL 1.15-1.18 VLLMGeneration._iter_named_params, unsharded PEFT branch, as shipped."""

    def __init__(
        self,
        model,
        sharded = False,
    ):
        self.model = model
        self.engine = _Engine()
        self.llm = _LLM(self.engine)
        plugin = types.SimpleNamespace(zero_stage = 3) if sharded else None
        self.accelerator = types.SimpleNamespace(
            state = types.SimpleNamespace(deepspeed_plugin = plugin, fsdp_plugin = None),
            is_main_process = True,
        )
        self._dist = types.SimpleNamespace(is_fsdp = False, gather_params = lambda p: nullcontext())

    def _fix_param_name_to_vllm(
        self,
        name,
        extra_prefixes = None,
    ):
        for prefix in ["_checkpoint_wrapped_module."] + (extra_prefixes or []):
            name = name.replace(prefix, "")
        return name

    def _iter_named_params(self):
        model = self.model
        if hasattr(model, "merge_adapter"):
            with self._dist.gather_params(list(model.parameters())):
                model.merge_adapter()
                for name, param in model.named_parameters():
                    name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                    if model.prefix in name:
                        continue
                    if "original_module" in name:
                        continue
                    name = self._fix_param_name_to_vllm(
                        name, extra_prefixes = ["modules_to_save.default."]
                    )
                    yield name, param.data
                model.unmerge_adapter()
        else:
            for name, param in model.named_parameters():
                yield self._fix_param_name_to_vllm(name), param.data

    def sync_weights(self):
        for name, param in self._iter_named_params():
            self.engine.load_weights([(name, param)])


def _patched_class():
    from unsloth.models.rl_replacements import _unsloth_vllm_patch_iter_named_params

    cls = type("_PatchedTrlGeneration", (_TrlGeneration,), {})
    cls._iter_named_params = _TrlGeneration._iter_named_params
    assert _unsloth_vllm_patch_iter_named_params(cls)
    assert not _unsloth_vllm_patch_iter_named_params(cls)
    return cls


def _assert_no_drift_and_exact(
    generation,
    model,
    syncs = 8,
):
    base = _base_weights(model)
    for step in range(syncs):
        _optimizer_step(model, step)
        generation.sync_weights()
        for name, param in model.named_parameters():
            if name in base:
                assert torch.equal(param, base[name]), f"{name} drifted after sync {step + 1}"
        want = _reference(model)
        assert sorted(generation.engine.state) == sorted(want)
        for name, tensor in want.items():
            assert torch.equal(generation.engine.state[name], tensor), name


def test_trl_in_place_merge_drifts_bf16_base():
    model = _tiny_lora()
    generation = _TrlGeneration(model)
    base = _base_weights(model)
    for step in range(8):
        _optimizer_step(model, step)
        generation.sync_weights()
    drift = max(
        (p.float() - base[n].float()).abs().max().item()
        for n, p in model.named_parameters()
        if n in base
    )
    assert drift > 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_out_of_place_merge_keeps_base_exact(dtype):
    model = _tiny_lora(dtype)
    generation = _patched_class()(model)
    _assert_no_drift_and_exact(generation, model)
    assert generation._unsloth_vllm_out_of_place_syncs == 8


def test_sharded_and_kill_switch_keep_trl_branch(monkeypatch):
    model = _tiny_lora()
    cls = _patched_class()
    sharded = cls(model, sharded = True)
    sharded.sync_weights()
    assert getattr(sharded, "_unsloth_vllm_out_of_place_syncs", 0) == 0
    monkeypatch.setenv("UNSLOTH_VLLM_INPLACE_MERGE", "1")
    opted_out = cls(model)
    opted_out.sync_weights()
    assert getattr(opted_out, "_unsloth_vllm_out_of_place_syncs", 0) == 0


def test_dense_model_keeps_trl_branch():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    generation = _patched_class()(model)
    generation.sync_weights()
    assert getattr(generation, "_unsloth_vllm_out_of_place_syncs", 0) == 0
    assert sorted(generation.engine.state) == ["0.bias", "0.weight", "1.bias", "1.weight"]


def test_frozen_weight_skip_still_engages():
    """unsloth #18609: frozen non-adapter weights are sent once, merged ones every sync."""
    from unsloth.models.rl_replacements import _unsloth_vllm_sync_colocate

    model = _tiny_lora(target_modules = ["q_proj", "v_proj"])
    generation = _patched_class()(model)
    engine = generation.engine
    for step in range(3):
        _optimizer_step(model, step)
        before = dict(engine.state)
        engine.state.clear()
        _unsloth_vllm_sync_colocate(generation, engine)
        sent = sorted(engine.state)
        engine.state = {**before, **engine.state}
        if step > 0:
            assert sent == sorted(
                f"model.layers.{i}.self_attn.{p}.weight"
                for i in range(2)
                for p in ("q_proj", "v_proj")
            )
        want = _reference(model)
        for name, tensor in want.items():
            assert torch.equal(engine.state[name], tensor), name
    assert generation._unsloth_vllm_frozen_sync["skipped"] > 0


def test_real_trl_vllm_generation_sync_weights_keeps_base_exact():
    vllm_generation = pytest.importorskip("trl.generation.vllm_generation")
    from unsloth.models.rl_replacements import vllm_generation_init_patch

    vllm_generation_init_patch()
    cls = vllm_generation.VLLMGeneration
    model = _tiny_lora()
    generation = cls.__new__(cls)
    fake = _TrlGeneration(model)
    generation.model = model
    generation.mode = "colocate"
    generation.enable_sleep_mode = False
    generation.accelerator = fake.accelerator
    generation._dist = fake._dist
    generation.is_fsdp_enabled = False  # TRL 0.28 - 1.0
    generation.llm = fake.llm
    generation.engine = fake.engine
    _assert_no_drift_and_exact(generation, model)
    assert generation._unsloth_vllm_out_of_place_syncs == 8


@pytest.mark.parametrize("main_process", [True, False])
def test_real_trl_server_sync_before_iter_named_params(main_process):
    """TRL 0.28 - 1.10 to a vLLM server: only the main process has a client."""
    vllm_generation = pytest.importorskip("trl.generation.vllm_generation")
    from unsloth.models.rl_replacements import vllm_generation_init_patch

    vllm_generation_init_patch()
    cls = vllm_generation.VLLMGeneration
    if hasattr(cls, "_iter_named_params"):
        pytest.skip("this TRL has _iter_named_params")
    model = _tiny_lora()
    base = _base_weights(model)
    sent, resets = {}, []
    generation = cls.__new__(cls)
    generation.model = model
    generation.mode = "server"
    generation.enable_sleep_mode = False
    generation.is_fsdp_enabled = False
    generation.accelerator = types.SimpleNamespace(
        state = types.SimpleNamespace(deepspeed_plugin = None, fsdp_plugin = None),
        is_main_process = main_process,
    )
    generation._dist = types.SimpleNamespace(is_fsdp = False, gather_params = lambda p: nullcontext())
    if main_process:
        generation.vllm_client = types.SimpleNamespace(
            update_named_param = lambda name, tensor: sent.update({name: tensor.clone()}),
            reset_prefix_cache = lambda: resets.append(1),
        )
    generation.sync_weights()
    for name, param in model.named_parameters():
        assert name not in base or torch.equal(param, base[name]), name
    want = _reference(model) if main_process else {}
    assert sorted(sent) == sorted(want) and len(resets) == main_process
    for name, tensor in want.items():
        assert torch.equal(sent[name], tensor), name


@pytest.mark.parametrize("bits", ["is_loaded_in_4bit", "is_loaded_in_8bit"])
@pytest.mark.parametrize("stale", ["0", "1"])
def test_real_trl_sync_never_merges_into_a_quantized_base(monkeypatch, bits, stale):
    """TRL 0.28 - 1.10 merged into the packed bytes and sent them."""
    vllm_generation = pytest.importorskip("trl.generation.vllm_generation")
    from unsloth.models.rl_replacements import (
        _unsloth_vllm_trl_dequantizes,
        vllm_generation_init_patch,
    )

    monkeypatch.setenv("UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS", stale)
    vllm_generation_init_patch()
    cls = vllm_generation.VLLMGeneration
    own = getattr(cls, "_iter_named_params", None)
    if bits == "is_loaded_in_4bit" and _unsloth_vllm_trl_dequantizes(
        getattr(own, "__wrapped__", own)
    ):
        pytest.skip("this TRL sends 4-bit weights dequantized")
    model = _tiny_lora()
    setattr(model, bits, True)
    merges = []
    monkeypatch.setattr(model, "merge_adapter", lambda *a, **k: merges.append(1), raising = False)
    fake = _TrlGeneration(model)
    generation = cls.__new__(cls)
    generation.model = model
    generation.mode = "colocate"
    generation.enable_sleep_mode = False
    generation.is_fsdp_enabled = False
    generation.accelerator, generation._dist, generation.llm = (
        fake.accelerator,
        fake._dist,
        fake.llm,
    )
    if stale == "1":
        generation.sync_weights()
    else:
        with pytest.raises(RuntimeError, match = "fast_inference = True"):
            generation.sync_weights()
    assert merges == [] and fake.engine.calls == 0


def _packed_pair(kind, targets):
    """A packed base that Unsloth's merge unpacks and its unmerge restores, and its 16-bit twin."""
    peft = pytest.importorskip("peft")
    generator = torch.Generator().manual_seed(0)
    packed, plain = torch.nn.Module(), torch.nn.Module()
    for name in ("q_proj", "o_proj"):
        if kind == "fp8":
            fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
            base = fp8.FP8Linear(64, 64, block_size = (32, 32))
            values = (torch.randn(64, 64, generator = generator) * 64).to(torch.float8_e4m3fn)
            base.weight.data, base.weight_scale_inv.data = values, torch.full((2, 2), 2.0**-10)
            weight = values.float() * 2.0**-10
        elif kind == "mxfp4":
            from unsloth.models.mxfp4_compressed_linear import make_mxfp4_packed_linear

            base = make_mxfp4_packed_linear(64, 64)
            base.weight_packed.data.random_(0, 256, generator = generator)
            base.weight_scale.data.random_(118, 124, generator = generator)
            weight = base.dequantize_weight()
        elif kind == "int4":
            from unsloth.models.compressed_tensors_int4 import Int4PackedLinear

            base = Int4PackedLinear.__new__(Int4PackedLinear)
            torch.nn.Module.__init__(base)
            base.in_features = base.out_features = 64
            base.bias, weight = None, (torch.randn(64, 64, generator = generator) * 0.05).bfloat16()
            words = torch.zeros(64, 8, dtype = torch.int32)
            base.weight_packed = torch.nn.Parameter(words, requires_grad = False)
            base.weight_scale = torch.nn.Parameter(torch.ones(64, 2), requires_grad = False)
            base.dequantize_weight = weight.clone
            base.__dict__["_int4_bits"], base.__dict__["_int4_group_size"] = 4, 32
        else:
            from unsloth.kernels import gguf_reference as ref
            from unsloth.models.gguf_packed import UnslothGGUFLinear

            q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
            blocks = torch.randint(
                0, 256, (64, ref.row_bytes(q8_0, 64)), generator = generator, dtype = torch.uint8
            )
            blocks[:, ::34], blocks[:, 1::34] = 0, 0x14  # each block's fp16 scale
            base = UnslothGGUFLinear.from_packed(blocks, q8_0, 64, 64, compute_dtype = torch.bfloat16)
            weight = ref.dequantize_gguf(blocks, q8_0, (64, 64), torch.float32)
        packed.add_module(name, base)
        dense = torch.nn.Linear(64, 64, bias = False, dtype = torch.bfloat16)
        dense.weight.data.copy_(weight)
        plain.add_module(name, dense)
    models = []
    for model in (packed, plain):
        torch.manual_seed(1)
        # DoRA: a packed GGUF base with plain LoRA is merged by Unsloth itself.
        lora = peft.LoraConfig(r = 4, target_modules = targets, use_dora = kind == "gguf")
        model = peft.get_peft_model(model, lora)
        generator = torch.Generator().manual_seed(2)
        for name, param in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.data = torch.randn(param.shape, generator = generator) * 0.1
        models.append(model)
    return models


@pytest.mark.parametrize("engine", ["server", "colocate", "quantized colocate"])
@pytest.mark.parametrize("targets", [["q_proj", "o_proj"], ["q_proj"]])
@pytest.mark.parametrize("kind", ["fp8", "mxfp4", "int4", "gguf"])
def test_real_trl_sync_of_a_base_that_the_merge_unpacks(monkeypatch, kind, targets, engine):
    """FP8, MXFP4, INT4 and GGUF layers with a LoRA reach TRL 0.28 - 1.10's sync as 16-bit weights."""
    vllm_generation = pytest.importorskip("trl.generation.vllm_generation")
    from unsloth.models.rl_replacements import vllm_generation_init_patch

    monkeypatch.delenv("UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS", raising = False)
    vllm_generation_init_patch()
    cls = vllm_generation.VLLMGeneration
    if hasattr(cls, "_iter_named_params"):
        pytest.skip("this TRL has _iter_named_params")
    model, plain = _packed_pair(kind, targets)
    sent, want = {}, {}
    for target, out in ((model, sent), (plain, want)):
        fake = _TrlGeneration(target)
        generation = cls.__new__(cls)
        generation.model = target
        generation.mode = "server" if engine == "server" else "colocate"
        generation.enable_sleep_mode = generation.is_fsdp_enabled = False
        generation.accelerator, generation._dist = fake.accelerator, fake._dist
        if engine == "quantized colocate":
            generation._unsloth_vllm_engine_quantization = "fp8"
        keep = lambda name, tensor, out = out: out.update({name: tensor.clone()})  # noqa: E731
        if engine == "server":
            generation.vllm_client = types.SimpleNamespace(
                update_named_param = keep, reset_prefix_cache = lambda: None
            )
        else:
            generation.llm = fake.llm
            fake.engine.load_weights = lambda pairs, keep = keep: [keep(*pair) for pair in pairs]
        before = {n: (id(p), p.detach().clone()) for n, p in target.named_parameters()}
        if target is model and (len(targets) == 1 or engine == "quantized colocate"):
            with pytest.raises(RuntimeError, match = "16-bit base"):
                generation.sync_weights()
            assert sent == {}
        else:
            generation.sync_weights()
        after = dict(target.named_parameters())
        assert list(after) == list(before)
        assert all(torch.equal(after[n], p) for n, (_, p) in before.items())
    if sent:
        assert sorted(sent) == sorted(want) == ["o_proj.weight", "q_proj.weight"]
        for name, tensor in want.items():
            assert sent[name].dtype == tensor.dtype == torch.bfloat16
            torch.testing.assert_close(sent[name], tensor, rtol = 0.01, atol = 1e-4)


@pytest.mark.parametrize("case", ["lora", "zero3", "fsdp", "4bit", "quantization_config"])
def test_only_an_unsharded_16bit_base_is_merged_by_unsloth(monkeypatch, case):
    from unsloth.models import rl_replacements

    sent = []
    monkeypatch.setattr(rl_replacements, "_unsloth_vllm_sync_peft_merged", sent.append)
    model = _tiny_lora()
    generation = _TrlGeneration(model, sharded = case == "zero3")
    if case == "fsdp":
        generation.accelerator.state.fsdp_plugin = types.SimpleNamespace(fsdp_version = 2)
    elif case == "4bit":
        model.is_loaded_in_4bit = True
    elif case == "quantization_config":
        model.config.quantization_config = {"quant_method": "gptq"}
    if case in ("4bit", "quantization_config"):  # the sync itself refuses these
        assert not rl_replacements._unsloth_vllm_generation_merges_out_of_place(generation)
        return
    merged = rl_replacements._unsloth_vllm_generation_sync_merged(generation)
    assert merged == bool(sent) == (case == "lora")


def test_unrelated_mode_attribute_does_not_stop_the_sync():
    """TRL 0.18 trainers have no vllm_mode; a subclass may use `mode` for something else."""
    from unsloth.models.rl_replacements import _unsloth_vllm_sync_peft_merged

    model = _tiny_lora()
    trainer = _TrlGeneration(model)
    trainer.mode = "train"
    _unsloth_vllm_sync_peft_merged(trainer)
    want = _reference(model)
    assert sorted(trainer.engine.state) == sorted(want)
    for name, tensor in want.items():
        assert torch.equal(trainer.engine.state[name], tensor), name


def test_one_sync_walks_the_model_once_per_question(monkeypatch):
    from unsloth.models import rl_replacements

    model = _tiny_lora()
    trainer = _TrlGeneration(model)
    walks, modules = [], model.modules
    monkeypatch.setattr(model, "modules", lambda: walks.append(1) or modules(), raising = False)
    for sync in (1, 2):
        rl_replacements._unsloth_vllm_sync_peft_merged(trainer)
        assert len(walks) == 5 * sync  # nothing is kept for the next sync
    assert rl_replacements._unsloth_vllm_sync_walks is None
    monkeypatch.setattr(trainer.engine, "load_weights", lambda weights: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        rl_replacements._unsloth_vllm_sync_peft_merged(trainer)
    assert rl_replacements._unsloth_vllm_sync_walks is None
