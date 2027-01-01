# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import re
import subprocess
import sys

import pytest
import torch

pytest.importorskip("transformers.modeling_layers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unsloth  # noqa: E402,F401
import _nemochonk_reference as reference  # noqa: E402
from real_accelerator import has_real_cuda  # noqa: E402

from unsloth.models.nemochonk import register_nemochonk  # noqa: E402
from unsloth.models.nemochonk.convert import convert_checkpoint, is_released_dir  # noqa: E402

TOKENS = 40


@pytest.fixture(scope = "module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("nemochonk")
    params = reference.params()
    params["vocab_size"] = 256
    released, converted = str(root / "released"), str(root / "converted")
    reference.make(released, params)
    assert is_released_dir(released)
    convert_checkpoint(released, converted)
    register_nemochonk()
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (1, TOKENS))
    return released, converted, ids, reference.run(released, ids[0].tolist())


def load(
    path,
    dtype = torch.float64,
    **kwargs,
):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        path, dtype = dtype, output_loading_info = True, **kwargs
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    return model.eval()


@pytest.mark.parametrize("dtype,tolerance", [(torch.float64, 1e-12), (torch.float32, 2e-5)])
def test_logits_match_the_reference(checkpoint, dtype, tolerance):
    _, converted, ids, expected = checkpoint
    model = load(converted, dtype)
    with torch.no_grad():
        full = model(ids, use_cache = False).logits[0].double()
        assert (full - expected).abs().max() < tolerance
        out = model(ids[:, :15], use_cache = True)
        parts, cache = [out.logits], out.past_key_values
        for t in range(15, TOKENS):
            parts.append(model(ids[:, t : t + 1], past_key_values = cache, use_cache = True).logits)
        assert (torch.cat(parts, 1)[0].double() - expected).abs().max() < tolerance


def test_left_padding_and_packed_rows_match_plain_rows(checkpoint):
    _, converted, ids, expected = checkpoint
    model = load(converted)
    padded = torch.cat([torch.zeros(1, 5, dtype = torch.long), ids], 1)
    mask = torch.ones_like(padded)
    mask[:, :5] = 0
    packed = torch.cat([ids[:, :23], ids], 1)
    positions = torch.cat([torch.arange(23), torch.arange(TOKENS)])[None]
    with torch.no_grad():
        left = model(padded, attention_mask = mask, use_cache = False).logits[0, 5:]
        rows = model(packed, position_ids = positions, use_cache = False).logits[0]
    assert (left - expected).abs().max() < 1e-12
    assert (rows[:23] - expected[:23]).abs().max() < 1e-12
    assert (rows[23:] - expected).abs().max() < 1e-12


def test_mixed_padding_in_one_batch(checkpoint):
    released, converted, ids, expected = checkpoint
    other = ids.flip(1)[:, :31]
    alone = reference.run(released, other[0].tolist())
    model = load(converted)
    batch = torch.zeros(2, 47, dtype = torch.long)
    mask = torch.zeros_like(batch)
    batch[0, 7:], mask[0, 7:] = ids[0], 1
    batch[1, :31], mask[1, :31] = other[0], 1
    packed = torch.cat([other, ids, other], 1)
    positions = torch.cat([torch.arange(31), torch.arange(TOKENS), torch.arange(31)])[None]
    with torch.no_grad():
        out = model(batch, attention_mask = mask, use_cache = False).logits
        rows = model(packed, position_ids = positions, use_cache = False).logits[0]
    assert (out[0, 7:] - expected).abs().max() < 1e-12
    assert (out[1, :31] - alone).abs().max() < 1e-12
    want = torch.cat([alone, expected, alone])
    assert (rows - want).abs().max() < 1e-12


@pytest.mark.skipif(not has_real_cuda() or torch.cuda.device_count() < 2, reason = "needs two GPUs")
@pytest.mark.parametrize("lengths", [[31, 30, 29], [31] + [2] * 20], ids = ["padded", "compact"])
def test_packed_rows_train_with_the_layers_split_over_two_gpus(checkpoint, lengths):
    """The last hidden state is on another GPU than the embeddings, whose index picks the real tokens."""
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    ids = (positions * 7 + 5) % 100 + 4
    with open(os.path.join(checkpoint[1], "config.json")) as f:
        layers = json.load(f)["num_hidden_layers"]
    places = {"model.embed_tokens": 0, "model.streams_read": 1, "model.norm": 1, "lm_head": 1}
    places |= {f"model.layers.{i}": int(i >= layers // 2) for i in range(layers)}

    def run(split):
        # Loaded in place: moving a loaded model would drop the scales of the packed experts.
        model = load(checkpoint[1], torch.float32, device_map = places if split else {"": 0}).train()
        assert {p.device.index for p in model.parameters()} == ({0, 1} if split else {0})
        out = model(
            ids.cuda(), position_ids = positions.cuda(), use_cache = False, output_hidden_states = True
        )
        out.logits.square().mean().backward()
        grads = [p.grad.cpu() for p in model.parameters() if p.grad is not None]
        return [out.logits.detach().cpu(), *(h.detach().cpu() for h in out.hidden_states), *grads]

    one, two = run(False), run(True)
    assert len(one) == len(two)
    for a, b in zip(one, two):
        assert (a - b).norm() <= 1e-4 * a.norm() + 1e-6


def test_packed_rows_report_the_tokens_their_layers_get(checkpoint):
    """Gradient checkpointing sizes the layers it keeps from this count."""
    from unsloth.models._utils import find_decoder_layers

    model, told, seen = load(checkpoint[1]), [], []
    model.model._unsloth_on_relayout = told.append
    find_decoder_layers(model)[0].register_forward_pre_hook(
        lambda module, args: seen.append(args[0].shape[0] * args[0].shape[1])
    )
    positions = torch.cat([torch.arange(n) for n in [31] + [2] * 20])[None]
    with torch.no_grad():
        model(torch.ones_like(positions), position_ids = positions, use_cache = False)
    assert len(seen) == 2 and told == [sum(seen)]


def test_router_reads_the_streams_from_before_the_attention_write(checkpoint, monkeypatch):
    from unsloth.models.nemochonk import modeling

    _, converted, ids, expected = checkpoint

    def late_shortcut(
        self,
        hidden_states,
        attention_mask = None,
        cache = None,
        **kwargs,
    ):
        streams = hidden_states
        x = self.input_layernorm(self.attn_streams(streams))
        streams = self.attn_streams.write(streams, self.self_attn(x, attention_mask, cache))
        if self.has_mlp:
            x = self.post_attention_layernorm(self.mlp_streams(streams))
            update = self.mlp(x, self.mlp.shortcut(streams)) if self.is_moe else self.mlp(x)
            streams = self.mlp_streams.write(streams, update)
        return streams

    model = load(converted)
    with torch.no_grad():
        right = model(ids, use_cache = False).logits[0]
        monkeypatch.setattr(modeling.NemoChonkDecoderLayer, "forward", late_shortcut)
        late = model(ids, use_cache = False).logits[0]
    assert (right - expected).abs().max() < 1e-12
    assert (late - expected).abs().max() > 1e-2


def test_images_are_refused(checkpoint):
    _, converted, ids, _ = checkpoint
    with pytest.raises(NotImplementedError, match = "text only"):
        load(converted)(ids, pixel_values = torch.zeros(1, 3, 28, 28))


def _lora_model(converted, checkpointing = False):
    from peft import LoraConfig, get_peft_model

    model = load(converted)
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "output_gate", "up_proj", "down_proj"]
    names += ["latent_down_proj", "latent_up_proj", "decay_proj", "beta_proj"]
    model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = names), autocast_adapter_dtype = False
    )
    generator = torch.Generator().manual_seed(7)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data = torch.randn(param.shape, generator = generator, dtype = torch.float64) * 0.05
    if checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
        model.enable_input_require_grads()
    return model.train()


def _loss(model, ids):
    logits = model(ids, use_cache = False).logits
    return torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())


def test_lora_gradients_match_finite_differences(checkpoint):
    _, converted, ids, _ = checkpoint
    model = _lora_model(converted)
    _loss(model, ids).backward()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    grads = {n: p.grad.clone() for n, p in params.items()}
    assert all(g.abs().max() > 0 for g in grads.values())
    checked = 0
    for name, grad in grads.items():
        if "layers.2." not in name and "layers.0.self_attn" not in name:
            continue
        step = grad / grad.norm() * 1e-5
        with torch.no_grad():
            params[name].add_(step)
            up = _loss(model, ids)
            params[name].sub_(2 * step)
            down = _loss(model, ids)
            params[name].add_(step)
        assert abs((up - down) / 2e-5 - grad.norm()) < 1e-5 * grad.norm() + 1e-9, name
        checked += 1
    assert checked > 20
    again = _lora_model(converted, checkpointing = True)
    _loss(again, ids).backward()
    for name, param in again.named_parameters():
        if param.requires_grad:
            assert torch.equal(param.grad, grads[name]), name


def test_gguf_adapter_reorders_the_householder_rows(checkpoint, tmp_path):
    gguf = pytest.importorskip("gguf")
    from unsloth.models.nemochonk.gguf_adapter import adapter_to_gguf, updates_first

    _, converted, _, _ = checkpoint
    model = _lora_model(converted)
    model.save_pretrained(str(tmp_path / "adapter"))
    config = model.base_model.model.config
    path = str(tmp_path / "adapter.gguf")
    adapter_to_gguf(str(tmp_path / "adapter"), path, config)
    tensors = {t.name: torch.from_numpy(t.data.copy()) for t in gguf.GGUFReader(path).tensors}
    attention = model.base_model.model.model.layers[0].self_attn
    heads, updates, width = (
        config.linear_num_heads,
        config.linear_num_householder,
        config.linear_key_head_dim,
    )
    ours = attention.k_proj.lora_B["default"].weight.detach().float()
    stored = tensors["blk.0.attn_k.weight.lora_b"].view(updates, heads, width, -1)
    assert torch.equal(stored.transpose(0, 1).reshape_as(ours), ours)
    assert torch.equal(
        torch.sort(updates_first(ours.shape[0], config))[0], torch.arange(ours.shape[0])
    )
    # full attention keeps its order
    full = model.base_model.model.model.layers[2].self_attn.k_proj.lora_B["default"].weight
    assert torch.equal(tensors["blk.2.attn_k.weight.lora_b"], full.detach().float())


@pytest.mark.parametrize("outtype", ["f16", "bf16", "q8_0", "auto"])
def test_gguf_adapter_is_written_in_every_lora_outtype(checkpoint, tmp_path, outtype):
    gguf = pytest.importorskip("gguf")
    from unsloth.models.nemochonk.gguf_adapter import adapter_to_gguf

    _, converted, _, _ = checkpoint
    model = _lora_model(converted)
    model.save_pretrained(str(tmp_path / "adapter"))
    read = {}
    for kind in ("f32", outtype):
        path = str(tmp_path / f"{kind}.gguf")
        adapter_to_gguf(
            str(tmp_path / "adapter"), path, model.base_model.model.config, outtype = kind
        )
        read[kind] = {t.name: t for t in gguf.GGUFReader(path).tensors}
    assert read["f32"].keys() == read[outtype].keys()
    kinds = {t.tensor_type.name for t in read[outtype].values()}
    assert {"auto": "F16"}.get(outtype, outtype.upper()) in kinds
    for name, tensor in read[outtype].items():
        got = torch.from_numpy(gguf.quants.dequantize(tensor.data, tensor.tensor_type).copy())
        want = torch.from_numpy(read["f32"][name].data.copy())
        assert (got - want).abs().max() <= want.abs().max() / 100, name


def test_config_refuses_what_the_model_does_not_implement():
    from unsloth.models.nemochonk.configuration import config_from_params

    params = json.loads(json.dumps(reference.PARAMS))
    assert config_from_params(params).num_hidden_layers == 40
    params["gdp"]["output_gate"] = "other"
    with pytest.raises(ValueError, match = "output_gate"):
        config_from_params(params)


@pytest.mark.parametrize("route", ["cpu", "gpu"])
def test_routed_experts_train_only_when_named(checkpoint, monkeypatch, capsys, route):
    import unsloth.models.vision as vision
    from unsloth_zoo.cpu import loader as cpu_loader

    if "unsloth_frozen_experts_note" not in open(cpu_loader.__file__).read():
        pytest.skip("this unsloth_zoo does not read it")
    monkeypatch.setattr(vision, "clean_gpu_cache", lambda: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    fast = cpu_loader.FastCPUModel if route == "cpu" else vision.FastBaseModel

    def adapters(**kwargs):
        model = load(checkpoint[1], torch.float32)
        model.max_seq_length = 64
        if route == "gpu":
            kwargs["finetune_vision_layers"] = False
        model = fast.get_peft_model(model, r = 4, use_gradient_checkpointing = False, **kwargs)
        lora = {name: p.numel() for name, p in model.named_parameters() if ".lora_" in name}
        return lora, capsys.readouterr().out

    names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    usual, printed = adapters(target_modules = names)
    assert not any(".mlp.experts." in name for name in usual)
    for part in (".self_attn.q_proj.", ".mlp.up_proj.", ".shared_experts.up_proj."):
        assert any(part in name for name in usual), part
    assert adapters(target_modules = None) == (usual, printed)
    named, silent = adapters(
        target_modules = names,
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    cost = sum(count for name, count in named.items() if ".mlp.experts." in name)
    assert cost and set(usual) < set(named)
    assert f"at rank 4 that adds {cost:,} LoRA parameters" in printed
    assert printed.count("routed experts stay frozen") == 1 and "stay frozen" not in silent
    assert "stay frozen" not in adapters(target_modules = names[:4])[1]


def test_packed_experts_take_a_lora_without_the_patches_of_a_gpu_load(checkpoint):
    """The CPU loader runs none of them: PEFT refused the packed experts."""
    code = """
import sys, torch, unsloth
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from unsloth._cpu_init import _import_without_triton
_import_without_triton("models.nemochonk").register_nemochonk()
assert not hasattr(sys.modules["unsloth.models"], "FastLanguageModel")
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype = torch.float32)
names = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], target_parameters = names))
ids = torch.arange(24)[None]
model(input_ids = ids, labels = ids).loss.backward()
grads = [p.grad for n, p in model.named_parameters() if ".experts." in n and "lora_B" in n]
assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1")
    for name in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK"):
        env.pop(name, None)
    root = os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__)))
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    command = [sys.executable, "-c", code, checkpoint[1]]
    run = subprocess.run(command, env = env, capture_output = True, text = True)
    assert run.returncode == 0, run.stderr[-2000:]


def test_a_merged_expert_stack_reloads_next_to_packed_ones(checkpoint, tmp_path):
    """A merged stack is saved as a plain tensor while the config still says MXFP4: it must be read, not left random."""
    import shutil

    from safetensors.torch import load_file, save_file
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize

    _, converted, ids, _ = checkpoint
    folder = tmp_path / "merged"
    shutil.copytree(converted, folder)
    (file,) = folder.glob("*.safetensors")
    tensors = load_file(file)
    stem = next(k for k in tensors if k.endswith(".experts.down_blocks"))[: -len("_blocks")]
    dense = mxfp4_dequantize(tensors.pop(f"{stem}_blocks"), tensors.pop(f"{stem}_scales"))
    # One file without an index, as a small save writes it (transformers 4.x trusts the index over the file).
    file.unlink()
    (folder / "model.safetensors.index.json").unlink(missing_ok = True)
    tensors[f"{stem}_proj"] = dense.contiguous()
    save_file(tensors, folder / "model.safetensors", metadata = {"format": "pt"})
    model, packed = load(str(folder)), load(converted)
    assert model.config.unsloth_dense_expert_stacks == [f"{stem}_proj"]
    with torch.no_grad():
        got, want = model(ids).logits, packed(ids).logits
    assert (got - want).norm() / want.norm() < 1e-12


@pytest.mark.parametrize("method", ["merged_4bit_forced", "gguf"])
def test_merged_saves_are_refused_before_anything_is_written(checkpoint, tmp_path, method):
    import unsloth.save as save

    from peft import LoraConfig, get_peft_model

    model, target = load(checkpoint[1], torch.float32), tmp_path / "merged"
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"]))
    with pytest.raises(NotImplementedError, match = "NemoChonk"):
        if method == "gguf":
            save.unsloth_save_pretrained_gguf(model, str(target), tokenizer = None)
        else:
            save.unsloth_generic_save(model, None, str(target), save_method = method)
    assert not target.exists()


def test_cpu_merged_16bit_keeps_the_router_bias_in_fp32(checkpoint, tmp_path):
    from safetensors.torch import load_file
    from unsloth_zoo.cpu import loader as cpu_loader

    if not hasattr(cpu_loader, "_kept_fp32"):
        pytest.skip("this unsloth_zoo saves it in 16 bits")
    model = cpu_loader.FastCPUModel.get_peft_model(
        load(checkpoint[1], torch.float32), r = 4, target_modules = ["q_proj", "up_proj"]
    )
    cpu_loader.save_pretrained_merged(model, str(tmp_path / "merged"))
    (file,) = (tmp_path / "merged").glob("*.safetensors")
    kinds = {k: v.dtype for k, v in load_file(file).items()}
    assert {v for k, v in kinds.items() if "e_score_correction_bias" in k} == {torch.float32}
    assert kinds["model.layers.0.self_attn.o_proj.weight"] in (torch.bfloat16, torch.float16)


def test_generate_feeds_one_token_per_step(checkpoint):
    """transformers renamed `past_key_values` to `cache`: a class that reads one name recomputes the text silently."""
    model, seen = load(checkpoint[1]), []
    ids = checkpoint[2][:, :20].expand(2, -1).clone()
    mask = torch.ones_like(ids)
    mask[1, :6] = 0
    kwargs = dict(
        attention_mask = mask, max_new_tokens = 6, do_sample = False, eos_token_id = None, pad_token_id = 0
    )
    hook = model.model.layers[0].register_forward_pre_hook(
        lambda module, args: seen.append(args[0].shape[1])
    )
    cached = model.generate(ids, **kwargs)
    hook.remove()
    assert seen == [20, 1, 1, 1, 1, 1]
    assert torch.equal(cached, model.generate(ids, use_cache = False, **kwargs))


def test_the_activation_keeps_its_dtype_under_autocast():
    """square() is pow, which autocast runs in float32 on CUDA: `down` then got float32 rows and a 2.4x slower step."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth.models.nemochonk.modeling import clamped_relu2

    class Ops(TorchDispatchMode):
        names = ()

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            self.names += (func.overloadpacket.__name__,)
            return func(*args, **(kwargs or {}))

    x = torch.linspace(-40, 40, 64)
    with Ops() as ops:
        out = clamped_relu2(x, 16.0)
    assert ops.names and "pow" not in ops.names
    torch.testing.assert_close(out, torch.relu(16 * torch.tanh(x / 16)) ** 2)
    if torch.cuda.is_available():
        with torch.autocast("cuda", torch.bfloat16):
            assert clamped_relu2(x.cuda().bfloat16(), 16.0).dtype == torch.bfloat16


def test_offloading_can_read_the_routed_experts(checkpoint):
    """offload_layers finds the expert ids by the argument's name; without it every generated token copies whole layers."""
    offloaded = pytest.importorskip("unsloth_zoo.offloaded_experts")
    from unsloth.models.nemochonk.modeling import NemoChonkExperts

    experts = next(m for m in load(checkpoint[1]).modules() if isinstance(m, NemoChonkExperts))
    assert offloaded._id_argument(experts)[1] == 1


def _expert_step(
    experts,
    wanted = (True, True),
    dtype = torch.float32,
    tokens = 48,
):
    """Output, input gradient and routing weight gradient of one experts module on fixed rows."""
    generator = torch.Generator().manual_seed(0)
    x = (
        (3 * torch.randn(tokens, experts.hidden_dim, generator = generator))
        .to(dtype)
        .requires_grad_(wanted[0])
    )
    index = torch.rand(tokens, experts.num_experts, generator = generator).topk(3, dim = -1)[1]
    weights = torch.rand(tokens, 3, generator = generator).add(0.1).requires_grad_(wanted[1])
    out = experts(x, index, weights)
    out.backward(torch.randn(out.shape, generator = generator).to(dtype))
    return out.detach(), x.grad, weights.grad


@pytest.mark.parametrize("kept", [False, True])
def test_frozen_experts_run_as_one_step_with_the_same_gradients(checkpoint, monkeypatch, kept):
    """`kept`: the replay of a checkpoint takes the output from RAM, backward then computes gate_up by itself."""
    kept_outputs = pytest.importorskip("unsloth_zoo.kept_outputs")
    from unsloth.models.nemochonk import modeling

    experts = next(
        m for m in load(checkpoint[1]).modules() if isinstance(m, modeling.NemoChonkExperts)
    )
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_FROZEN_EXPERTS", "0")
    whole = modeling.NEMOCHONK_STATS["experts_whole"]
    want = _expert_step(experts)
    assert modeling.NEMOCHONK_STATS["experts_whole"] == whole
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_FROZEN_EXPERTS", "1")
    if kept:
        saved = type("Saved", (), {"read": lambda self: want[0].clone()})()
        monkeypatch.setattr(
            kept_outputs, "take", lambda kind, shapes, dtype: [saved] if kind == "experts" else None
        )
    got = _expert_step(experts)
    assert modeling.NEMOCHONK_STATS["experts_whole"] == whole + 1
    for a, b in zip(got, want):
        assert (a - b).norm() <= 1e-6 * b.norm()


@pytest.mark.parametrize("wanted", [(True, False), (False, True)])
def test_frozen_experts_give_one_gradient_alone(checkpoint, wanted):
    from unsloth.models.nemochonk import modeling

    experts = next(
        m for m in load(checkpoint[1]).modules() if isinstance(m, modeling.NemoChonkExperts)
    )
    want = _expert_step(experts)[1:]
    got = _expert_step(experts, wanted)[1:]
    for a, b, on in zip(got, want, wanted):
        assert torch.equal(a, b) if on else a is None


def test_the_backward_kernel_also_gives_each_rows_product(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interpret.py"
    script.write_text(_INTERPRETED)
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "UNSLOTH_ALLOW_CPU": "1",
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
    }
    done = subprocess.run(
        [sys.executable, str(script)], env = env, capture_output = True, text = True, timeout = 600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


_INTERPRETED = """
import contextlib
import types
import torch
import triton.language as tl
from unsloth.models.nemochonk import frozen_experts as fe
torch.cuda.device = lambda *a, **k: contextlib.nullcontext()
fe.libdevice = types.SimpleNamespace(tanh = lambda x: 1 - 2 / (tl.exp(2 * x) + 1))  # the interpreter has no libdevice
torch.manual_seed(0)
for rows, n in ((3, 64), (2, 100), (1, 5000)):
    x, dy = (torch.randn(rows, n) * 20).half(), torch.randn(rows, n).half()
    dx, dot = fe._launch_dot(x, dy, 16.0)
    a = fe._forward_reference(x, 16.0)
    assert torch.allclose(dx.float(), fe._backward_reference(dy, x, 16.0).float(), rtol = 2e-3, atol = 1e-6), n
    assert torch.allclose(dot, (a.float() * dy.float()).sum(-1), rtol = 1e-4), n
"""


class _HostRam:
    """kept_outputs' device on a machine without a card."""

    usable = staticmethod(lambda t: True)
    capturing = staticmethod(lambda: False)
    take = staticmethod(
        lambda t: (torch.empty(t.numel() * t.element_size(), dtype = torch.uint8), None, 0)
    )
    to_host = staticmethod(lambda t, host, ready: (host.copy_(t), None)[1])
    to_card = staticmethod(lambda host, device, after: (host.clone(), None))
    give = wait = staticmethod(lambda *args: None)
    free_vram = staticmethod(lambda device: 1 << 40)
    peak_over_now = staticmethod(lambda device: 0)
    free_ram = staticmethod(lambda: 1 << 40)
    idle_pool = staticmethod(lambda: 0)


@pytest.mark.parametrize("own", [True, False])
def test_every_expert_layer_takes_its_kept_output_under_unsloths_checkpoint(
    checkpoint, monkeypatch, own
):
    """torch's non-reentrant checkpoint (`own` False) raised: the replay saved fewer tensors than the first pass."""
    kept_outputs = pytest.importorskip("unsloth_zoo.kept_outputs")
    from unsloth.models.nemochonk import modeling
    from unsloth_zoo.gradient_checkpointing import unsloth_gradient_checkpoint

    def run_checkpoint(function, *args, **kwargs):
        if own:
            return unsloth_gradient_checkpoint(function, *args, use_reentrant = True, **kwargs)
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant = False, **kwargs)

    _, converted, ids, _ = checkpoint
    plain, model = _lora_model(converted), _lora_model(converted, checkpointing = True)
    layers = [m for m in model.modules() if isinstance(m, modeling.NemoChonkDecoderLayer)]
    for layer in layers:
        layer._gradient_checkpointing_func = run_checkpoint
    experts = sum(layer.is_moe for layer in layers)
    assert experts > 1
    _loss(plain, ids).backward()
    want = [p.grad for p in plain.parameters() if p.requires_grad]

    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    monkeypatch.setattr(kept_outputs, "_DEVICE", _HostRam)
    kept_outputs.reset_kept_outputs()
    try:
        for _ in range(4):
            kept_outputs.step_begin(TOKENS)
            before = kept_outputs.KEPT_OUTPUT_STATS["taken_experts"]
            whole = modeling.NEMOCHONK_STATS["experts_whole"]
            model.zero_grad()
            _loss(model, ids).backward()
            got = [p.grad for p in model.parameters() if p.requires_grad]
            assert all((a - b).norm() <= 1e-9 * b.norm() for a, b in zip(got, want))
        assert modeling.NEMOCHONK_STATS["experts_whole"] - whole == 2 * experts
        taken = kept_outputs.KEPT_OUTPUT_STATS["taken_experts"] - before
        assert taken == (experts if own else 0)
    finally:
        kept_outputs.reset_kept_outputs()


def test_generate_stops_at_the_end_token(checkpoint):
    model = load(checkpoint[1])
    generation = model.generation_config
    assert (generation.bos_token_id, generation.eos_token_id, generation.pad_token_id) == (1, 2, 11)
    head = model.lm_head.forward

    def ends_now(hidden):
        logits = head(hidden)
        logits[..., 2] = logits.max() + 1
        return logits

    model.lm_head.forward = ends_now
    out = model.generate(torch.tensor([[1, 5, 6]]), max_new_tokens = 8, do_sample = False)
    assert out[0].tolist() == [1, 5, 6, 2]


def test_sft_packing_stays_on(checkpoint, monkeypatch):
    from types import SimpleNamespace

    import unsloth.trainer as trainer

    class SFTTrainer:
        def __init__(
            self,
            model = None,
            args = None,
            **kwargs,
        ):
            pass

    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer, name, lambda model, trainer: None)
    module = SimpleNamespace(SFTTrainer = SFTTrainer)
    trainer._patch_sft_trainer_auto_packing(module)
    args = SimpleNamespace(packing = True, padding_free = None, max_length = 64, eval_packing = None)
    model = load(checkpoint[1], torch.float32)
    assert trainer._is_hybrid_linear_attention_model(model)
    module.SFTTrainer(model = model, args = args, processing_class = SimpleNamespace(pad_token_id = 0))
    assert args.packing is True


def test_scoring_gets_the_head_input_for_packed_rows_too(checkpoint, monkeypatch):
    model, ids = load(checkpoint[1]), checkpoint[2][:, :20]
    positions = torch.cat([torch.arange(12), torch.arange(8)]).unsqueeze(0)
    for kwargs in ({}, {"position_ids": positions}, {"logits_to_keep": 5}):
        with torch.no_grad():
            want = model(ids, **kwargs).logits
            monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
            hidden = model(ids, **kwargs).logits
            loss = model(ids, labels = ids).loss
            monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES")
            assert loss == model(ids, labels = ids).loss
        assert hidden.shape == (*want.shape[:2], model.config.hidden_size)
        assert torch.equal(model.lm_head(hidden), want)


def test_packed_rows_do_not_mix_in_eval_mode(checkpoint):
    """Scoring without labels leaves use_cache unset: the default cache used to run the documents as one sequence."""
    model, ids, expected = load(checkpoint[1]), checkpoint[2], checkpoint[3]
    positions = torch.cat([torch.arange(12), torch.arange(TOKENS)])[None]
    packed = torch.cat([ids[:, :12], ids], 1)
    padded = torch.cat([ids[:, :5], ids], 1)
    mask = torch.ones_like(padded)
    mask[:, :5] = 0
    left = torch.cat([torch.ones(5, dtype = torch.long), torch.arange(TOKENS)])[None]
    with torch.no_grad():
        for kwargs in ({}, {"use_cache": True}):
            rows = model(packed, position_ids = positions, **kwargs).logits[0]
            assert (rows - torch.cat([expected[:12], expected])).abs().max() < 1e-12
        out = model(padded, attention_mask = mask, position_ids = left, use_cache = True)
    assert (out.logits[0, 5:] - expected).abs().max() < 1e-12
    assert out.past_key_values.get_seq_length() == TOKENS + 5


@pytest.mark.parametrize("masked", [False, True])
def test_a_one_token_document_is_split_off(checkpoint, masked):
    model, ids, expected = load(checkpoint[1]), checkpoint[2], checkpoint[3]
    packed = torch.cat([ids[:, :1], ids], 1)
    positions = torch.cat([torch.zeros(1, dtype = torch.long), torch.arange(TOKENS)])[None]
    mask = torch.ones_like(packed) if masked else None
    with torch.no_grad():
        rows = model(packed, attention_mask = mask, position_ids = positions, use_cache = False).logits[0]
    assert (rows - torch.cat([expected[:1], expected])).abs().max() < 1e-12


def test_packed_rows_return_their_hidden_states(checkpoint):
    model, ids = load(checkpoint[1]), checkpoint[2]
    positions = torch.cat([torch.arange(12), torch.arange(TOKENS - 12)])[None]
    kwargs = dict(output_hidden_states = True, use_cache = False)
    with torch.no_grad():
        got = model(ids, position_ids = positions, **kwargs).hidden_states
        alone = [model(part, **kwargs).hidden_states for part in (ids[:, :12], ids[:, 12:])]
    assert len(got) == len(alone[0]) == len(model.model.layers) + 1
    for rows, first, second in zip(got, *alone):
        assert (rows - torch.cat([first, second], 1)).abs().max() < 1e-12


def test_generate_from_embeddings_and_from_an_earlier_cache(checkpoint):
    model, ids = load(checkpoint[1]), checkpoint[2][:, :20]
    kwargs = dict(max_new_tokens = 6, do_sample = False, eos_token_id = None, pad_token_id = 0)
    want = model.generate(ids, **kwargs)
    embeds = model.get_input_embeddings()(ids)
    assert torch.equal(model.generate(inputs_embeds = embeds, **kwargs)[:, -6:], want[:, 20:])
    with torch.no_grad():
        cache = model(ids[:, :15], use_cache = True).past_key_values
    assert torch.equal(model.generate(ids, past_key_values = cache, **kwargs), want)


def test_generate_on_a_mac_can_return_the_cache(checkpoint, monkeypatch):
    from transformers.generation import utils

    if not hasattr(utils, "DeferredStopCheck"):
        pytest.skip("this transformers never defers the stop check")
    supported, answers = utils.DeferredStopCheck.is_supported, []

    def on_mps(device, *args, **kwargs):
        answers.append(supported(torch.device("mps"), *args, **kwargs))
        return answers[-1]

    monkeypatch.setattr(utils.DeferredStopCheck, "is_supported", staticmethod(on_mps))
    model, ids = load(checkpoint[1]), checkpoint[2][:, :20]
    kwargs = dict(max_new_tokens = 3, do_sample = False, eos_token_id = None, pad_token_id = 0)
    out = model.generate(ids, return_dict_in_generate = True, **kwargs)
    assert out.sequences.shape[1] == 23 and answers == [False]


def test_checkpointing_ignores_use_cache(checkpoint):
    _, converted, ids, _ = checkpoint
    model = _lora_model(converted, checkpointing = True)
    grads = []
    for use_cache in (False, True):
        model.zero_grad()
        model(ids, labels = ids, use_cache = use_cache).loss.backward()
        grads.append([p.grad.clone() for p in model.parameters() if p.requires_grad])
    assert all(torch.equal(a, b) for a, b in zip(*grads))


def test_only_the_converted_copy_is_named_after_the_release(checkpoint, tmp_path):
    """A merged save that kept the name made its next adapters load on top of the untrained release."""
    import shutil

    folder, merged = tmp_path / "converted", tmp_path / "merged"
    shutil.copytree(checkpoint[1], folder)
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "unsloth_source": "unsloth/release"}))
    model = load(str(folder), torch.float32)
    assert model.name_or_path == "unsloth/release"
    model.save_pretrained(merged)
    assert load(str(merged), torch.float32).name_or_path == str(merged)


def test_the_release_name_loads_its_tokenizer(checkpoint, tmp_path, monkeypatch):
    import base64
    import shutil

    from transformers import AutoTokenizer

    released = tmp_path / "released"
    shutil.copytree(checkpoint[0], released)
    names = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 11: "<pad>"}
    tokens = [bytes([i]) for i in range(256)] + [b"he", b"ll", b"hell", b"hello"]
    config = dict(
        pattern = r"\p{L}+|\s+|[^\s\p{L}]+",
        default_vocab_size = 20 + len(tokens),
        default_num_special_tokens = 20,
    )
    tekken = dict(
        config = config,
        special_tokens = [{"rank": i, "token_str": s} for i, s in names.items()],
        vocab = [
            {"rank": i, "token_bytes": base64.b64encode(t).decode()} for i, t in enumerate(tokens)
        ],
    )
    (released / "tekken.json").write_text(json.dumps(tekken))
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_CACHE", str(tmp_path / "cache"))
    tokenizer = AutoTokenizer.from_pretrained(str(released))
    (folder,) = (tmp_path / "cache").iterdir()
    assert not list(folder.glob("*.safetensors"))
    ids = tokenizer("hello é").input_ids
    assert ids == [1, 20 + 259, 20 + 32, 20 + 0xC3, 20 + 0xA9]
    assert tokenizer.decode(ids[1:]) == "hello é"
    chat = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "he"}]
    text = tokenizer.apply_chat_template(chat, tokenize = False)
    assert text.startswith("<s>") and text.endswith("[INST]hello[/INST]he</s>")


def test_full_finetuning_is_refused_before_the_weights_are_read(checkpoint, monkeypatch):
    from unsloth.models import vision
    from unsloth.models.loader import FastLanguageModel, FastModel
    from unsloth.models.nemochonk import convert, modeling

    monkeypatch.setattr(convert, "convert_checkpoint", lambda *a, **k: pytest.fail("converted"))
    released, converted = checkpoint[:2]
    refused = pytest.raises(NotImplementedError, match = "NemoChonk cannot be fully finetuned")
    with monkeypatch.context() as patch:
        patch.setattr(modeling.NemoChonkModel, "__init__", lambda *a: pytest.fail("built"))
        patch.setattr(vision, "get_device_stats", lambda *a, **k: ("GPU", "GPU", 24.0))
        for loader in (FastLanguageModel, FastModel):
            for path in (released, converted):
                with refused:
                    loader.from_pretrained(
                        path,
                        load_in_4bit = False,
                        full_finetuning = True,
                        use_gradient_checkpointing = False,
                    )
    # An earlier full finetuning load of another model leaves this set.
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "1")
    load(converted)


def _fake_vllm(monkeypatch, architectures):
    from unsloth.models import _vllm_registry
    monkeypatch.setattr(_vllm_registry, "_vllm_architectures", lambda plugins = False: architectures)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.36.0")


def test_fast_inference_is_refused_before_converting_while_vllm_lacks_the_model(
    checkpoint, monkeypatch
):
    from unsloth.models.nemochonk import convert, resolve_nemochonk

    converted = []
    monkeypatch.setattr(
        convert, "ensure_converted", lambda name, **k: converted.append(name) or name
    )
    _fake_vllm(monkeypatch, {"LlamaForCausalLM"})
    with pytest.raises(NotImplementedError, match = "has no NemoChonk; set fast_inference = False"):
        resolve_nemochonk(checkpoint[0], fast_inference = True)
    assert converted == []
    resolve_nemochonk(checkpoint[0])
    _fake_vllm(monkeypatch, {"NemoChonkForCausalLM"})
    resolve_nemochonk(checkpoint[0], fast_inference = True)
    _fake_vllm(monkeypatch, None)
    resolve_nemochonk(checkpoint[0], fast_inference = True)
    assert len(converted) == 3


@pytest.mark.parametrize("pin", [None, "v2"])
def test_an_adapter_asks_about_the_revision_of_its_base(monkeypatch, pin):
    """On the default branch the early refusal found no release, and the pinned one was converted first."""
    from types import SimpleNamespace

    from unsloth.models import loader as loaders
    from unsloth.models.nemochonk import convert

    monkeypatch.setattr(
        convert,
        "_released_folder",
        lambda name, files, revision, **k: "here" if revision == pin else None,
    )
    monkeypatch.setattr(
        loaders, "_adapter_base_config", lambda *a: pytest.fail("converted the release")
    )
    monkeypatch.setattr(loaders, "_refuse_network_share_adapter_base", lambda *a: None)
    monkeypatch.setattr(loaders, "_adapter_fp8_source", lambda *a, **k: None)
    adapter = SimpleNamespace(base_model_name_or_path = "someone/NemoChonk", revision = pin)
    probe = lambda load, *a, **k: adapter if "Peft" in load.__qualname__ else 1 / 0
    monkeypatch.setattr(loaders, "_memo_config_probe", probe)
    _fake_vllm(monkeypatch, {"LlamaForCausalLM"})
    with pytest.raises(NotImplementedError, match = "has no NemoChonk"):
        loaders._probe_checkpoint_configs(
            "an/adapter", None, None, None, False, {}, None, None, None, False, fast_inference = True
        )


@pytest.mark.parametrize("loader", ["FastLanguageModel", "FastModel"])
def test_the_loaders_ask_vllm_only_when_it_will_be_used(checkpoint, tmp_path, monkeypatch, loader):
    import importlib.util
    from unsloth.models import loader as loaders
    from unsloth.models.nemochonk import convert

    class Converting(Exception):
        pass

    def ensure_converted(name, **kwargs):
        raise Converting

    monkeypatch.setattr(convert, "ensure_converted", ensure_converted)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            dict(peft_type = "LORA", base_model_name_or_path = checkpoint[0], task_type = "CAUSAL_LM")
        )
    )
    _fake_vllm(monkeypatch, {"LlamaForCausalLM"})
    find_spec, installed = importlib.util.find_spec, [True]
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: installed[0] or None if name == "vllm" else find_spec(name, *a),
    )
    card = ["NVIDIA A100"]
    monkeypatch.setattr(loaders, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(loaders, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(loaders, "DEVICE_COUNT", 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: card[0])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 0))
    monkeypatch.setattr(loaders, "bnb_shim_vllm_blocked", lambda *a: False)

    def load_it(path):
        getattr(loaders, loader).from_pretrained(path, load_in_4bit = False, fast_inference = True)

    for path in (checkpoint[0], str(adapter)):
        with pytest.raises(NotImplementedError, match = "has no NemoChonk; set fast_inference"):
            load_it(path)
    card[0] = "NVIDIA GB10"  # DGX Spark falls back to Unsloth inference
    with pytest.raises(Converting):
        load_it(checkpoint[0])
    card[0], installed[0] = "NVIDIA A100", False
    with pytest.raises(ImportError, match = "vLLM"):
        load_it(checkpoint[0])


def test_a_model_that_a_vllm_plugin_registers_is_not_refused(monkeypatch):
    from types import ModuleType, SimpleNamespace
    from unsloth.models._vllm_registry import raise_if_vllm_lacks

    known, loads = {"LlamaForCausalLM"}, []
    registry = ModuleType("vllm.model_executor.models.registry")
    registry.ModelRegistry = SimpleNamespace(get_supported_archs = known.copy)
    plugins = ModuleType("vllm.plugins")
    plugins.load_general_plugins = lambda: (loads.append(1), known.add("Mine"))
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.models"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    zoo = ModuleType("unsloth_zoo.vllm_utils")
    for module in (registry, plugins, zoo):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.36.0")
    raise_if_vllm_lacks(["LlamaForCausalLM"])
    assert loads == []
    raise_if_vllm_lacks(["Mine"])
    assert loads == [1]
    with pytest.raises(NotImplementedError, match = "has no Theirs"):
        raise_if_vllm_lacks(["Theirs"])


def test_fast_inference_is_refused_for_a_class_neither_vllm_nor_transformers_has(
    checkpoint, monkeypatch
):
    from types import SimpleNamespace
    from transformers import AutoConfig, LlamaConfig, OlmoeConfig
    from unsloth.models._vllm_registry import raise_if_vllm_cannot_load

    _fake_vllm(monkeypatch, {"LlamaForCausalLM"})
    with pytest.raises(NotImplementedError, match = "has no NemoChonkForCausalLM"):
        raise_if_vllm_cannot_load(AutoConfig.from_pretrained(checkpoint[1]))
    raise_if_vllm_cannot_load(LlamaConfig(architectures = ["LlamaForCausalLM"]))
    raise_if_vllm_cannot_load(
        OlmoeConfig(architectures = ["OlmoeForCausalLM"])
    )  # Transformers backend
    raise_if_vllm_cannot_load(LlamaConfig(architectures = ["MyLlama"]))
    raise_if_vllm_cannot_load(
        SimpleNamespace(model_type = "x", architectures = ["X"], auto_map = {"AutoModel": "a.X"})
    )
    raise_if_vllm_cannot_load(SimpleNamespace(model_type = "x", architectures = None))
    _fake_vllm(monkeypatch, {"X"})
    raise_if_vllm_cannot_load(SimpleNamespace(model_type = "x", architectures = ["X"]))


def test_the_cpu_loader_refuses_full_finetuning_before_converting(checkpoint, tmp_path):
    code = """
import sys, unsloth
try:
    unsloth.FastLanguageModel.from_pretrained(sys.argv[1], full_finetuning = True)
except NotImplementedError as error:
    assert "NemoChonk cannot be fully finetuned" in str(error)
else:
    raise SystemExit("loaded")
"""
    cache = tmp_path / "cache"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_NEMOCHONK_CACHE = str(cache),
    )
    for name in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK"):
        env.pop(name, None)
    root = os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__)))
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    import shutil

    renamed = shutil.copytree(
        checkpoint[1], tmp_path / "my_model"
    )  # only its config says what it is
    for path in (checkpoint[0], str(renamed)):
        command = [sys.executable, "-c", code, path]
        run = subprocess.run(command, env = env, capture_output = True, text = True)
        assert run.returncode == 0, run.stderr[-2000:]
        assert not cache.exists()


def test_a_loaded_model_takes_its_own_state_dict(checkpoint):
    policy, copy = load(checkpoint[1], torch.float32), load(checkpoint[1], torch.float32)
    own = {name: value.clone() for name, value in policy.state_dict().items()}
    assert any(name.endswith("experts.down_scales") for name in own)
    with torch.no_grad():
        for name, param in copy.named_parameters():
            param.zero_()
            if getattr(param, "mxfp4_scales", None) is not None:
                param.mxfp4_scales.zero_()
    copy.load_state_dict(own)
    ids = checkpoint[2]
    with torch.no_grad():
        assert torch.equal(copy(ids, use_cache = False).logits, policy(ids, use_cache = False).logits)
        own_memory = {p.data_ptr() for p in policy.parameters()}
        for value in own.values():
            value.zero_()
        assert torch.equal(copy(ids, use_cache = False).logits, policy(ids, use_cache = False).logits)
    assert not own_memory & {p.data_ptr() for p in copy.parameters()}
    for kind in ("blocks", "scales"):
        odd = next(name for name in own if name.endswith(f"experts.down_{kind}"))
        for strict in (True, False):
            with pytest.raises(RuntimeError, match = "Error.* in loading state_dict(.|\n)*down_proj"):
                copy.load_state_dict({**own, odd: own[odd][:1]}, strict = strict)
        rest = {name: value for name, value in own.items() if name != odd}
        with pytest.raises(RuntimeError, match = "Missing key.*down_proj"):
            copy.load_state_dict(rest)
        assert any("down_proj" in name for name in copy.load_state_dict(rest, strict = False)[0])


def test_a_model_without_memory_takes_a_state_dict_with_assign(checkpoint):
    policy, empty = load(checkpoint[1], torch.float32), load(checkpoint[1], torch.float32)
    empty.to("meta").load_state_dict(policy.state_dict(), assign = True)
    assert not any(param.is_meta for param in empty.parameters())
    ids = checkpoint[2]
    with torch.no_grad():
        assert torch.equal(empty(ids, use_cache = False).logits, policy(ids, use_cache = False).logits)


def test_full_finetuning_takes_a_copy_without_packed_experts(checkpoint, monkeypatch):
    from transformers import AutoConfig

    from unsloth.models.nemochonk import convert

    config = AutoConfig.from_pretrained(checkpoint[1])
    stacks = [
        f"model.layers.{i}.mlp.experts.{name}_proj"
        for i, block in enumerate(config.blocks)
        if block.endswith("E")
        for name in ("gate_up", "down")
    ]
    dense = list(stacks)
    monkeypatch.setattr(convert, "dense_expert_stacks", lambda name, **hub: dense)
    convert.refuse_full_finetuning("merged", config)
    dense.pop()
    with pytest.raises(NotImplementedError, match = "cannot be fully finetuned"):
        convert.refuse_full_finetuning("merged", config)
    del config.unsloth_experts_format
    convert.refuse_full_finetuning("merged", config)


def test_the_download_options_reach_the_hub(monkeypatch):
    from unsloth.models.nemochonk import convert, resolve_nemochonk

    seen = {}
    monkeypatch.setattr(convert, "_released_folder", lambda name, files, **hub: seen.update(hub))
    assert resolve_nemochonk("a/NemoChonk", "t", "r", "/big", None) == "a/NemoChonk"
    assert seen == dict(token = "t", revision = "r", cache_dir = "/big", local_files_only = False)


def _static(
    model,
    slots,
    growable = False,
):
    from transformers import StaticCache

    cache = StaticCache(config = model.config, max_cache_len = slots)
    if growable:
        from unsloth.models import _kv_cache as KV
        KV.make_growable(cache)
    return cache


def test_a_cache_whose_layers_do_not_count_is_not_used(monkeypatch):
    # transformers 5.18: StaticCache has linear attention layers, but they do not count their tokens.
    from transformers import cache_utils
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    monkeypatch.delattr(cache_utils.LinearAttentionCacheLayerMixin, "increase_count")
    assert not static_supported()


@pytest.mark.parametrize("growable", [False, True])
@pytest.mark.parametrize("slots", [TOKENS, 64, 2048])
def test_a_cache_of_fixed_size_gives_the_reference_logits(checkpoint, slots, growable):
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    _, converted, ids, expected = checkpoint
    model = load(converted)
    cache = _static(model, slots, growable)
    with torch.no_grad():
        for _ in range(2):
            parts, at = [], 0
            for size in (15, 1, 1, 4, 1, *[1] * (TOKENS - 22)):
                step = ids[:, at : at + size]
                parts.append(model(step, past_key_values = cache, use_cache = True).logits)
                at += size
                if at == 15:
                    places = [
                        t.data_ptr()
                        for l in cache.layers
                        for t in (
                            [l.conv_states[0], l.recurrent_states[0]]
                            if hasattr(l, "conv_states")
                            else [l.keys, l.values]
                        )
                    ]
            assert at == TOKENS and int(cache.get_seq_length()) == TOKENS
            assert (torch.cat(parts, 1)[0].double() - expected).abs().max() < 1e-12
            assert places[0] == cache.layers[0].conv_states[0].data_ptr()
            cache.reset()


def test_generate_over_a_fixed_cache_with_padded_rows(checkpoint):
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    _, converted, ids, _ = checkpoint
    model = load(converted)
    rows = torch.zeros(3, 30, dtype = torch.long)
    mask = torch.zeros_like(rows)
    for row, size in enumerate((30, 9, 14)):
        rows[row, 30 - size :], mask[row, 30 - size :] = ids[0, row : row + size], 1
    seen = []
    forward = model.model.forward

    def watched(*args, **kwargs):
        seen.append({k: tuple(v.shape) for k, v in kwargs.items() if isinstance(v, torch.Tensor)})
        return forward(*args, **kwargs)

    kwargs = dict(max_new_tokens = 12, do_sample = False, eos_token_id = None, pad_token_id = 0)
    with torch.no_grad():
        for batch, hides in ((rows, mask), (ids[:, :20], None)):
            hides = torch.ones_like(batch) if hides is None else hides
            want = model.generate(batch, attention_mask = hides, **kwargs)
            model.model.forward = watched
            got = model.generate(
                batch, attention_mask = hides, cache_implementation = "static", **kwargs
            )
            del model.model.forward
            assert torch.equal(got, want)
            assert len(seen) == 12 and len({tuple(s.items()) for s in seen[1:]}) == 1
            assert ("attention_mask" in seen[1]) == (not hides.all())
            seen.clear()


def test_generate_over_a_fixed_cache_from_embeddings(checkpoint):
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    model, ids = load(checkpoint[1]), checkpoint[2][:, :20]
    embeds = model.get_input_embeddings()(ids)
    kwargs = dict(max_new_tokens = 8, do_sample = False, eos_token_id = None, pad_token_id = 0)
    with torch.no_grad():
        want = model.generate(ids, **kwargs)[:, 20:]
        for extra in ({}, {"cache_implementation": "static"}):
            assert torch.equal(model.generate(inputs_embeds = embeds, **extra, **kwargs), want)


@pytest.mark.parametrize("padded", [False, True])
def test_decode_steps_are_recorded_once_and_replayed(checkpoint, monkeypatch, padded):
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    from test_generic_decode_graphs import _Host
    from unsloth.models import _generic_decode_graphs as GG, vision

    monkeypatch.setattr(GG, "_BACKEND", type("Host", (_Host,), {"graphs": []}))
    # The CPU's torch path for packed experts builds a table no real recording builds.
    from unsloth_zoo import mxfp4_dequant

    decode, tensor = mxfp4_dequant._mxfp4_dequantize_torch, torch.tensor

    def decoded(*args, **kwargs):
        with monkeypatch.context() as patched:
            patched.setattr(torch, "tensor", tensor)
            return decode(*args, **kwargs)

    monkeypatch.setattr(mxfp4_dequant, "_mxfp4_dequantize_torch", decoded)
    _, converted, ids, _ = checkpoint
    model = load(converted, torch.float32)
    rows = torch.cat([ids[:, :20], ids[:, 5:25]])
    mask = torch.ones_like(rows)
    if padded:
        rows[1, :7], mask[1, :7] = 0, 0
    kwargs = dict(attention_mask = mask, max_new_tokens = 30, do_sample = False)
    kwargs.update(eos_token_id = None, pad_token_id = 0, disable_compile = True)
    with torch.no_grad():
        want = model.generate(rows, **kwargs)
        with vision._GraphDecodeSteps(model, {"attention_mask": mask}):
            got = model.generate(rows, cache_implementation = "static", **kwargs)
            stats = GG.stats(model)
    assert torch.equal(got, want)
    assert not stats["refusals"] and stats["captures"] == 1 and stats["replays"] == 28


def _routed_experts(self, x, top_k_index, weights):
    """Stands in for the CPU path, which splits rows by counts read on the host."""
    from unsloth.models.nemochonk.modeling import clamped_relu2

    up, down = self.gate_up_proj[top_k_index], self.down_proj[top_k_index]
    hidden = clamped_relu2((up @ x[:, None, :, None]).squeeze(-1), self.clamp_scale)
    return ((down @ hidden.unsqueeze(-1)).squeeze(-1) * weights.unsqueeze(-1)).sum(1)


@pytest.mark.parametrize("slots", [8, 64])
@pytest.mark.parametrize("split", [0, 0.5])
def test_a_model_split_over_devices_decodes_over_a_fixed_cache(
    checkpoint, monkeypatch, slots, split
):
    """The meta device stands in for the second card: torch refuses to mix its tensors with the CPU's."""
    import contextlib

    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    from unsloth.models.deepseek_v41 import indexer_score as indexer
    from unsloth.models.nemochonk import modeling
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    config = modeling.NemoChonkConfig.from_pretrained(checkpoint[1])
    config.unsloth_experts_format = None
    monkeypatch.setattr(modeling.NemoChonkExperts, "forward", _routed_experts)
    monkeypatch.setattr(modeling, "indexer_score", indexer.indexer_score_reference)
    monkeypatch.setattr(
        torch, "autocast", lambda **_: contextlib.nullcontext()
    )  # no autocast for meta
    model = modeling.NemoChonkForCausalLM(config).float().eval()
    layers, core = model.model.layers, model.model
    parts = [(core.embed_tokens, "cpu")]
    parts += [(l, "cpu" if i < len(layers) * split else "meta") for i, l in enumerate(layers)]
    parts += [(m, "meta") for m in (core.streams_read, core.norm, model.lm_head)]
    for module, device in parts:
        skip = model._skip_keys_device_placement
        add_hook_to_module(module.to(device), AlignDevicesHook(device, skip_keys = skip))
    cache = _static(model, slots)
    ids, mask = torch.zeros(2, 5, dtype = torch.long), torch.ones(2, slots, dtype = torch.long)
    with torch.no_grad():
        model(ids, past_key_values = cache, use_cache = True)
        for hides in (None, mask):
            out = model(ids[:, :1], attention_mask = hides, past_key_values = cache, use_cache = True)
            assert out.logits.device.type == "meta"


@pytest.mark.parametrize("padded", [False, True])
def test_a_decode_step_reads_no_value_on_the_host(checkpoint, monkeypatch, padded):
    from torch.fx.experimental.proxy_tensor import make_fx

    from unsloth.models.deepseek_v41 import indexer_score as indexer
    from unsloth.models.nemochonk import modeling
    from unsloth.models.nemochonk.static_cache import static_supported

    if not static_supported():
        pytest.skip("this transformers has no fixed linear attention cache")
    _, converted, ids, _ = checkpoint
    config = modeling.NemoChonkConfig.from_pretrained(converted)
    config.unsloth_experts_format = None  # packed stacks cannot be traced
    torch.manual_seed(0)
    model = modeling.NemoChonkForCausalLM(config).float().eval()

    monkeypatch.setattr(modeling.NemoChonkExperts, "forward", _routed_experts)
    monkeypatch.setattr(modeling, "indexer_score", indexer.indexer_score_reference)
    rows = torch.cat([ids[:, :20], ids[:, 5:25]])
    mask = torch.ones_like(rows)
    if padded:
        rows[1, :7], mask[1, :7] = 0, 0
    steps = ids[0, :TOKENS].repeat(2, 1)
    with torch.no_grad():
        plain = model(rows, attention_mask = mask, use_cache = True)
        cache, old = _static(model, 64), plain.past_key_values
        model(rows, attention_mask = mask, past_key_values = cache, use_cache = True)
        mask = modeling.full_width(cache, mask)
        token, full = steps[:, :1].clone(), torch.ones(2, 20, dtype = torch.long)
        full = full if mask is None else mask[:, :20]

        def step():
            return model(token, attention_mask = mask, past_key_values = cache, use_cache = True).logits

        traced = make_fx(step)()  # runs the first step too
        for t in range(12):
            token.copy_(steps[:, t : t + 1])
            full = torch.cat([full, torch.ones(2, 1, dtype = torch.long)], 1)
            want = model(token, attention_mask = full, past_key_values = old, use_cache = True)
            if t:
                assert (traced() - want.logits).abs().max() < 2e-5


def test_lora_gguf_export_needs_no_llama_cpp(checkpoint, tmp_path, monkeypatch):
    """The adapter is written with the installed gguf package, so an offline machine can export it."""
    gguf = pytest.importorskip("gguf")
    import tokenizers
    import unsloth.save as save
    from transformers import PreTrainedTokenizerFast
    from unsloth.models.nemochonk.gguf_adapter import adapter_to_gguf

    def clone(*args, **kwargs):
        raise AssertionError("llama.cpp was cloned")

    vocab = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = vocab, unk_token = "<unk>")
    monkeypatch.setattr(save, "install_llama_cpp", clone)
    _, converted, _, _ = checkpoint
    model = _lora_model(converted)
    path = save._unsloth_save_lora_gguf(model, tokenizer, str(tmp_path / "out"), outtype = "f32")
    model.save_pretrained(str(tmp_path / "adapter"))
    want = str(tmp_path / "want.gguf")
    adapter_to_gguf(str(tmp_path / "adapter"), want, model.base_model.model.config, model = model)
    got, want = ({t.name: t.data.copy() for t in gguf.GGUFReader(p).tensors} for p in (path, want))
    assert got.keys() == want.keys() and len(got) > 20
    for name in want:
        assert (got[name] == want[name]).all(), name


@pytest.mark.parametrize("lengths", [(23, 5, 1), (10, 3), (31,) + (2,) * 20, (23, 22)])
def test_compact_document_training(checkpoint, monkeypatch, lengths):
    _, converted, tokens, _ = checkpoint
    model = _lora_model(converted, checkpointing = True)
    ids = torch.cat([tokens[:, :n] for n in lengths], dim = 1)
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    experts = next(m for m in model.modules() if type(m).__name__ == "NemoChonkExperts")
    layers = [m for m in model.modules() if type(m).__name__ == "NemoChonkDecoderLayer"]

    def run(flag):
        monkeypatch.setenv("UNSLOTH_NEMOCHONK_COMPACT", flag)
        model.zero_grad(set_to_none = True)
        rows, cells = [], dict.fromkeys(layers, 0)

        def count(layer, args):
            cells[layer] += args[0].shape[0] * args[0].shape[1]

        hooks = [experts.register_forward_pre_hook(lambda m, args: rows.append(args[0].size(0)))]
        hooks += [layer.register_forward_pre_hook(count) for layer in layers]
        try:
            out = model(ids, position_ids = positions, use_cache = False, output_hidden_states = True)
        finally:
            for hook in hooks:
                hook.remove()
        assert set(cells.values()) == {sum(rows)}
        out.logits.square().mean().backward()
        grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        assert grads
        return sum(rows), (out.logits, out.hidden_states, grads)

    before, padded = run("0")
    after, compact = run("1")
    torch.testing.assert_close(compact, padded, rtol = 1e-8, atol = 1e-10)
    if lengths == (23, 22):
        assert before == after == 46
    else:
        assert after == sum(lengths) < before


def test_pipeline_parallel_finds_the_layer_loop(checkpoint):
    """Pipeline parallelism reads the loop from the source of the model's forward."""
    from unsloth.models.pp_native import _layer_call_format
    assert _layer_call_format(load(checkpoint[1]).model, "layers") == "tensor"


@pytest.mark.parametrize("use_rslora", [False, True])
@pytest.mark.parametrize("mode", ["auto_expert_cap", "heterogeneous_patterns"])
def test_lora_gguf_export_preserves_capped_expert_and_pattern_deltas(
    checkpoint, tmp_path, monkeypatch, mode, use_rslora
):
    gguf = pytest.importorskip("gguf")
    import tokenizers
    import unsloth.save as save
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora.layer import LoraLayer, ParamWrapper
    from transformers import PreTrainedTokenizerFast
    from unsloth.models._utils import EXPERT_LORA_RANK_ATTR, cap_expert_lora_rank
    from unsloth.models.nemochonk.gguf_adapter import (
        adapter_to_gguf,
        gguf_tensor_name,
        updates_first,
    )

    monkeypatch.setattr(
        save,
        "install_llama_cpp",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("llama.cpp was cloned")),
    )
    vocab = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = vocab, unk_token = "<unk>")

    base = load(checkpoint[1], torch.float32)
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "output_gate",
        "up_proj",
        "down_proj",
        "latent_down_proj",
        "latent_up_proj",
        "decay_proj",
        "beta_proj",
    ]
    target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    if mode == "auto_expert_cap":
        setattr(base, EXPERT_LORA_RANK_ATTR, 2)
        rank_pattern, alpha_pattern = cap_expert_lora_rank(
            base, 8, 16, target_parameters, use_rslora = use_rslora
        )
        assert rank_pattern and alpha_pattern
    else:
        rank_pattern = {
            "q_proj": 2,
            "mlp.experts.gate_up_proj": 2,
            "mlp.experts.down_proj": 4,
        }
        alpha_pattern = {
            "q_proj": 6,
            "layers.0.self_attn.q_proj": 48,  # never used: q_proj matches first
            "mlp.experts.gate_up_proj": 6,
            "mlp.experts.down_proj": 12,
        }

    model = get_peft_model(
        base,
        LoraConfig(
            r = 8,
            lora_alpha = 16,
            use_rslora = use_rslora,
            rank_pattern = rank_pattern,
            alpha_pattern = alpha_pattern,
            target_modules = target_modules,
            target_parameters = target_parameters,
        ),
    )
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = generator, dtype = param.dtype) * 0.1)

    saved_gguf = save._unsloth_save_lora_gguf(
        model, tokenizer, str(tmp_path / "saved"), outtype = "f32"
    )
    raw_dir = tmp_path / "raw_adapter"
    model.save_pretrained(str(raw_dir))
    written = raw_dir / "adapter_config.json"
    # simulate PEFT before 0.22, which saves the patterns sorted
    written.write_text(json.dumps(json.loads(written.read_text()), sort_keys = True))
    direct_gguf = str(tmp_path / "direct.gguf")
    adapter_to_gguf(str(raw_dir), direct_gguf, model.base_model.model.config, model = model)

    config = model.base_model.model.config
    expected = {}
    for mod_name, module in model.named_modules():
        if isinstance(module, ParamWrapper):
            block = re.search(r"\.layers\.(\d+)\.mlp\.experts(\.|$)", mod_name)
            assert block is not None
            kind = "up" if module.parameter_name == "gate_up_proj" else "down"
            expected[f"blk.{block[1]}.ffn_{kind}_exps.weight"] = (
                module.get_delta_weight("default").detach().float()
            )
        elif isinstance(module, LoraLayer) and "default" in getattr(module, "lora_A", {}):
            clean = mod_name.removeprefix("base_model.model.")
            gguf_name, block, leaf = gguf_tensor_name(clean)
            delta = module.get_delta_weight("default").detach().float()
            if leaf in ("k_proj", "v_proj", "beta_proj") and config.blocks[block][0] == "M":
                delta = delta[updates_first(delta.shape[0], config)]
            expected[gguf_name] = delta

    assert len(expected) > 25
    for gguf_path in (saved_gguf, direct_gguf):
        reader = gguf.GGUFReader(gguf_path)
        gguf_alpha = float(reader.fields["adapter.lora.alpha"].contents())
        tensors = {t.name: torch.from_numpy(t.data.copy()).float() for t in reader.tensors}
        for tensor_name, want in expected.items():
            a = tensors[f"{tensor_name}.lora_a"]
            b = tensors[f"{tensor_name}.lora_b"]
            scale = (gguf_alpha / b.shape[-1]) if gguf_alpha else 1.0
            got = (b @ a) * scale
            assert want.abs().max() > 1e-4, tensor_name
            is_bf16_exps = tensor_name.endswith("_exps.weight")
            torch.testing.assert_close(
                got,
                want,
                rtol = 1e-2 if is_bf16_exps else 1e-5,
                atol = 2e-3 if is_bf16_exps else 1e-6,
                msg = tensor_name,
            )


def _one_rank_model(converted, **kwargs):
    from peft import LoraConfig, get_peft_model

    options = dict(
        r = 8,
        lora_alpha = 16,
        target_modules = ["q_proj", "k_proj", "o_proj"],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    model = get_peft_model(load(converted, torch.float32), LoraConfig(**{**options, **kwargs}))
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = generator) * 0.1)
    return model


def _export(
    model,
    tmp_path,
    outtype = "f32",
):
    gguf = pytest.importorskip("gguf")
    from unsloth.models.nemochonk.gguf_adapter import adapter_to_gguf

    model.save_pretrained(str(tmp_path / "adapter"))
    path = str(tmp_path / f"{outtype}.gguf")
    config = model.base_model.model.config
    adapter_to_gguf(str(tmp_path / "adapter"), path, config, model = model, outtype = outtype)
    reader = gguf.GGUFReader(path)
    tensors = {
        t.name: torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy())
        for t in reader.tensors
    }
    return float(reader.fields["adapter.lora.alpha"].contents()), tensors


@pytest.mark.parametrize("use_rslora", [False, True])
def test_lora_gguf_with_one_rank_stores_the_factors_unscaled(checkpoint, tmp_path, use_rslora):
    from unsloth_zoo.temporary_patches.moe_utils import _extract_lora_from_wrapper

    model = _one_rank_model(checkpoint[1], use_rslora = use_rslora)
    alpha, tensors = _export(model, tmp_path)
    assert alpha == pytest.approx(16 * 8**0.5 if use_rslora else 16)
    compared = 0
    for name, module in model.named_modules():
        block = re.search(r"layers\.(\d+)\.", name)
        if name.endswith("self_attn.o_proj"):
            want = module.lora_B["default"].weight
            stored = "attn_output"
        elif getattr(module, "parameter_name", None) in ("gate_up_proj", "down_proj"):
            want = _extract_lora_from_wrapper(module)[1].transpose(1, 2)
            stored = "ffn_up_exps" if module.parameter_name == "gate_up_proj" else "ffn_down_exps"
        else:
            continue
        assert torch.equal(tensors[f"blk.{block[1]}.{stored}.weight.lora_b"], want.detach().float())
        compared += 1
    assert compared > 4


def test_lora_gguf_with_alpha_zero_changes_nothing(checkpoint, tmp_path):
    alpha, tensors = _export(_one_rank_model(checkpoint[1], lora_alpha = 0), tmp_path)
    assert alpha == 1.0
    ups = [t for name, t in tensors.items() if name.endswith(".lora_b")]
    assert ups and not any(t.any() for t in ups)


@pytest.mark.parametrize("outtype", ["f16", "bf16", "q8_0"])
def test_lora_gguf_outtypes_keep_the_scale_of_each_rank(checkpoint, tmp_path, outtype):
    patterns = dict(
        rank_pattern = {"o_proj": 32, "mlp.experts.down_proj": 2},
        alpha_pattern = {"o_proj": 24, "mlp.experts.down_proj": 6},
    )
    model = _one_rank_model(checkpoint[1], **patterns)
    _, want = _export(model, tmp_path)
    _, got = _export(model, tmp_path, outtype)
    assert want.keys() == got.keys()
    for name, tensor in want.items():
        assert (got[name] - tensor).abs().max() <= tensor.abs().max() / 100, name


@pytest.mark.parametrize("name", ["use_dora", "modules_to_save", "fan_in_fan_out"])
def test_lora_gguf_still_refuses_what_it_cannot_hold(checkpoint, tmp_path, name):
    pytest.importorskip("gguf")
    model = _one_rank_model(checkpoint[1], rank_pattern = {"q_proj": 2})
    model.save_pretrained(str(tmp_path))
    from unsloth.models.nemochonk.gguf_adapter import adapter_to_gguf

    path = tmp_path / "adapter_config.json"
    value = ["lm_head"] if name == "modules_to_save" else True
    path.write_text(json.dumps({**json.loads(path.read_text()), name: value}))
    with pytest.raises(ValueError, match = name):
        adapter_to_gguf(str(tmp_path), str(tmp_path / "out.gguf"), model.config, model = model)
    assert not (tmp_path / "out.gguf").exists()
