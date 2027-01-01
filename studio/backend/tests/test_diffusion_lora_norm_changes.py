# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
diffusers = pytest.importorskip("diffusers")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import diffusion_lora_changes as lc  # noqa: E402
from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference import diffusion_lora_quant_merge as qm  # noqa: E402
from core.inference.diffusion_lora import LoraSelectionError  # noqa: E402
from test_diffusion_lora_loader_correctness import (  # noqa: E402
    RANK,
    _adapters,
    _model,
    _pair,
    _pipe,
    _save,
    qwen21,
)


def krea2():
    return _pipe(
        "Krea2LoraLoaderMixin",
        _model(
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
        ),
    )


def klein():
    return _pipe(
        "Flux2LoraLoaderMixin",
        _model(
            "Flux2Transformer2DModel",
            in_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 16,
            timestep_guidance_channels = 16,
            axes_dims_rope = (4, 4, 4, 4),
        ),
    )


FAMILIES = {
    "qwen-image-2.1": (
        qwen21,
        {
            "transformer_blocks.0.attn.to_q": "transformer_blocks.0.attn.to_q",
            "img_in": "img_in",
            "transformer_blocks.0.img_mlp.gate_up": (
                "transformer_blocks.0.img_mlp.gate_layer",
                "transformer_blocks.0.img_mlp.proj",
            ),
        },
        {
            "transformer_blocks.0.attn.norm_q.diff": "transformer_blocks.0.attn.norm_q.weight",
            "transformer_blocks.0.attn.norm_k.diff": "transformer_blocks.0.attn.norm_k.weight",
            "txt_in.text_norm.diff": "txt_in.text_norm.weight",
        },
    ),
    "krea-2": (
        krea2,
        {
            "blocks.0.attn.wq": "transformer_blocks.0.attn.to_q",
            "blocks.0.mlp.down": "transformer_blocks.0.ff.down",
            "last.linear": "final_layer.linear",
        },
        {
            "first.diff_b": "img_in.bias",
            "last.linear.diff_b": "final_layer.linear.bias",
            "tmlp.0.diff_b": "time_embed.linear_1.bias",
            "tmlp.2.diff_b": "time_embed.linear_2.bias",
            "tproj.1.diff_b": "time_mod_proj.bias",
            "txtmlp.1.diff_b": "txt_in.linear_1.bias",
            "txtmlp.3.diff_b": "txt_in.linear_2.bias",
        },
    ),
    "flux.2-klein": (
        klein,
        {
            "double_blocks.0.img_attn.proj": "transformer_blocks.0.attn.to_out.0",
            "single_blocks.0.linear2": "single_transformer_blocks.0.attn.to_out",
        },
        {
            "double_blocks.0.img_attn.norm.query_norm.diff": "transformer_blocks.0.attn.norm_q.weight",
            "double_blocks.0.img_attn.norm.key_norm.diff": "transformer_blocks.0.attn.norm_k.weight",
            "double_blocks.0.txt_attn.norm.query_norm.diff": "transformer_blocks.0.attn.norm_added_q.weight",
            "double_blocks.0.txt_attn.norm.key_norm.diff": "transformer_blocks.0.attn.norm_added_k.weight",
            "single_blocks.0.norm.query_norm.diff": "single_transformer_blocks.0.attn.norm_q.weight",
            "single_blocks.0.norm.key_norm.diff": "single_transformer_blocks.0.attn.norm_k.weight",
        },
    ),
}
each_family = pytest.mark.parametrize("family", list(FAMILIES))


def _params(pipe, family):
    names = FAMILIES[family][2].values()
    return {n: lc.shared._parameter(pipe.transformer, n) for n in names}


def _copies(params):
    return {n: p.detach().clone() for n, p in params.items()}


def _state(
    pipe,
    family,
    seed = 0,
    scale = 0.2,
    dtype = torch.bfloat16,
):
    """Alpha is half the rank, for the layers only; their deltas are scaled by 0.5."""
    _factory, layers, changed = FAMILIES[family]
    g = torch.Generator().manual_seed(100 + seed)
    state, changes, deltas = {}, {}, {}
    for key, name in changed.items():
        shape = lc.shared._parameter(pipe.transformer, name).shape
        change = (torch.randn(shape, generator = g) * scale).to(dtype)
        state[f"diffusion_model.{key}"] = changes[name] = change
    for i, (key, modules) in enumerate(layers.items()):
        modules = modules if isinstance(modules, tuple) else (modules,)
        found = [lf._base_layer(pipe.transformer.get_submodule(m)) for m in modules]
        a, b = _pair(found[0].in_features, sum(m.out_features for m in found), seed * 50 + i)
        state[f"diffusion_model.{key}.lora_down.weight"] = a
        state[f"diffusion_model.{key}.lora_up.weight"] = b
        state[f"diffusion_model.{key}.alpha"] = torch.tensor(RANK / 2)
        rows = torch.split(b, [m.out_features for m in found])
        deltas |= {m: 0.5 * part @ a for m, part in zip(modules, rows)}
    return state, changes, deltas


@each_family
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_layers_get_alpha_and_the_changes_only_the_strength(tmp_path, family, dtype):
    pipe = FAMILIES[family][0]()
    pipe.transformer.to(dtype)
    params = _params(pipe, family)
    plain = _copies(params)
    state, changes, deltas = _state(pipe, family)
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    where = {n: p.data_ptr() for n, p in params.items()}
    got = {m: s * (b @ a) for m, (a, b, s) in _adapters(pipe).items()}
    assert sorted(got) == sorted(deltas)
    for module, delta in deltas.items():
        torch.testing.assert_close(got[module].float(), delta, rtol = 0.02, atol = 0.02)
    for strength in (1.0, 0.35, -0.5):
        lf.set_adapter_weights(pipe, ["x"], [strength])
        for name, param in params.items():
            want = plain[name].float() + strength * changes[name].float()
            step = 1e-6 if dtype == torch.float32 else want.abs().clamp_min(1e-3) * 2**-7
            assert ((param.float() - want).abs() <= step).all(), name
    lf.set_adapter_weights(pipe, ["x"], [0.0])
    assert all(torch.equal(p, plain[n]) for n, p in params.items())
    lf.set_adapter_weights(pipe, ["x"], [1.0])
    lf.unload_adapters(pipe)
    now = _params(pipe, family)
    assert all(torch.equal(p, plain[n]) and p.data_ptr() == where[n] for n, p in now.items())
    assert not lc.held(pipe)


@each_family
def test_layers_spelled_two_ways_load_beside_the_changes(tmp_path, family):
    want, got = {}, {}
    for out, second in ((want, ".lora_down."), (got, ".lora.down.")):
        pipe = FAMILIES[family][0]()
        state, _changes, _deltas = _state(pipe, family)
        downs = [k for k in state if ".lora_down." in k]
        for key in downs[1:]:
            up = key.replace(".lora_down.", ".lora_up.")
            state[key.replace(".lora_down.", second)] = state.pop(key)
            state[up.replace(".lora_up.", second.replace("down", "up"))] = state.pop(up)
        lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
        out |= _adapters(pipe)
        assert lc.held(pipe)
    assert want.keys() == got.keys() and len(want) > 1
    assert all(torch.equal(w, g) for m in want for w, g in zip(want[m][:2], got[m][:2]))


@each_family
def test_two_loras_add_up_in_any_order_of_changes(tmp_path, family):
    pipe = FAMILIES[family][0]()
    params = _params(pipe, family)
    plain = _copies(params)
    one, first, _ = _state(pipe, family, 1)
    two, second, _ = _state(pipe, family, 2)
    for name, state in (("one", one), ("two", two)):
        lf.load_adapter(pipe, _save(tmp_path, state, f"{name}.safetensors"), name, family)
    seen = {}
    for a, b in ((1.0, 0.5), (0.2, 0.0), (0.0, -1.0), (1.0, 0.5)):
        lf.set_adapter_weights(pipe, ["one", "two"], [a, b])
        for name, param in params.items():
            want = plain[name] + a * first[name].float() + b * second[name].float()
            torch.testing.assert_close(param, want, rtol = 1e-6, atol = 1e-6)
        now = _copies(params)
        assert all(torch.equal(now[n], v) for n, v in seen.get((a, b), {}).items())
        seen[a, b] = now


def test_the_picture_model_answers_as_with_the_changes_merged(tmp_path):
    pipe, merged = krea2(), krea2().transformer
    merged.load_state_dict(pipe.transformer.state_dict())
    state, changes, deltas = _state(pipe, "krea-2")
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "krea-2")
    lf.set_adapter_weights(pipe, ["x"], [0.8])
    params = dict(merged.named_parameters())
    g = torch.Generator().manual_seed(5)
    inputs = dict(
        hidden_states = torch.randn(1, 4, 4, generator = g),
        encoder_hidden_states = torch.randn(1, 3, 2, 24, generator = g),
        timestep = torch.tensor([0.5]),
        position_ids = torch.zeros(7, 3),
        return_dict = False,
    )
    with torch.no_grad():
        plain = merged(**inputs)[0]
        for module, delta in deltas.items():
            params[f"{module}.weight"].add_(0.8 * delta)
        partly = merged(**inputs)[0]
        for name, change in changes.items():
            params[name].add_(0.8 * change.float())
        want, got = merged(**inputs)[0], pipe.transformer(**inputs)[0]
    assert (want - partly).abs().max() > 1e-2 and (want - plain).abs().max() > 1e-2
    torch.testing.assert_close(got, want, rtol = 1e-3, atol = 1e-4)


def test_every_copy_in_ram_and_the_unpacked_layers_follow(tmp_path, monkeypatch):
    from core.inference import diffusion_gguf_dense_cache, diffusion_memory

    pipe = krea2()
    state, _changes, _deltas = _state(pipe, "krea-2")
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "krea-2")
    params = _params(pipe, "krea-2")
    group = types.SimpleNamespace(cpu_param_dict = {p: p.data.clone() for p in params.values()})
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [group])
    dropped = []
    monkeypatch.setattr(diffusion_gguf_dense_cache, "invalidate", dropped.append)
    before = _copies(params)
    lf.set_adapter_weights(pipe, ["x"], [0.6])
    for name, param in params.items():
        assert not torch.equal(param, before[name])
        assert torch.equal(group.cpu_param_dict[param], param)
    assert dropped == [pipe.transformer]


def test_layers_merged_into_a_quantized_model_leave_the_changes_applied(tmp_path, monkeypatch):
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
    family = "krea-2"
    pipe = krea2()
    params = _params(pipe, family)
    plain = _copies(params)
    state, changes, deltas = _state(pipe, family)
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    lf.set_adapter_weights(pipe, ["x"], [0.5])
    layer = pipe.transformer.transformer_blocks[0].attn
    weight = lf._base_layer(layer.to_q).weight.detach().clone()
    assert qm.merge(pipe, [pipe.transformer], {"x": 0.5}, torch.device("cpu"))
    assert not _adapters(pipe)

    def check(strength):
        for name, param in _params(pipe, family).items():
            want = plain[name] + strength * changes[name].float()
            torch.testing.assert_close(param, want, rtol = 1e-6, atol = 1e-6)
        want = weight + strength * deltas["transformer_blocks.0.attn.to_q"]
        torch.testing.assert_close(layer.to_q.weight, want, rtol = 1e-4, atol = 1e-4)

    check(0.5)
    assert qm.set_weights(pipe, {"x": 1.25})
    check(1.25)
    assert qm.set_weights(pipe, {"x": 0.0})
    assert all(torch.equal(p, plain[n]) for n, p in _params(pipe, family).items())

    monkeypatch.setattr(qm, "_requant_", _out_of_memory)
    with pytest.raises(RuntimeError, match = "out of memory"):
        qm.set_weights(pipe, {"x": 1.0})
    assert torch.equal(layer.to_q.weight, weight)
    assert all(torch.equal(p, plain[n]) for n, p in _params(pipe, family).items())


@each_family
def test_another_lora_on_a_merged_model_brings_its_own_changes(tmp_path, monkeypatch, family):
    """In place or loaded afresh, there and back, and after a change that failed: the same weights bit for bit."""
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
    files = {}
    for seed, name in enumerate(("x", "y")):
        (tmp_path / name).mkdir()
        state = _state(FAMILIES[family][0](), family, seed = seed)[0]
        if name == "y":  # one norm that only x changes
            state.pop(next(k for k in state if ".diff" in k))
        files[name] = _save(tmp_path / name, state)

    def load(name, strength):
        pipe = FAMILIES[family][0]()
        lf.load_adapter(pipe, files[name], name, family)
        lf.set_adapter_weights(pipe, [name], [strength])
        assert qm.merge(pipe, [pipe.transformer], {name: strength}, torch.device("cpu"))
        return pipe

    def same(pipe, want):
        got, want = pipe.transformer.state_dict(), want.transformer.state_dict()
        return got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)

    def change(name, strength):
        return qm.replace(
            pipe,
            [pipe.transformer],
            {name: strength},
            lambda: lf.load_adapter(pipe, files[name], name, family),
        )

    pipe, x, y = load("x", 0.5), load("x", 0.5), load("y", 0.8)
    assert same(pipe, x) and not same(pipe, y)
    real, calls = qm._requant_, []

    def once(*args, **kwargs):
        calls.append(1)
        return _out_of_memory() if len(calls) == 1 else real(*args, **kwargs)

    monkeypatch.setattr(qm, "_requant_", once)
    with pytest.raises(RuntimeError, match = "out of memory"):
        change("y", 0.8)
    assert same(pipe, x)
    assert change("y", 0.8) and same(pipe, y)
    assert change("x", 0.5) and same(pipe, x)
    assert qm.set_weights(pipe, {"x": 0.0}) and same(pipe, FAMILIES[family][0]())


def _out_of_memory(*_args, **_kwargs):
    raise RuntimeError("CUDA out of memory")


@each_family
def test_a_new_strength_and_removal_work_after_a_streamed_picture(tmp_path, family):
    pipe = FAMILIES[family][0]()
    plain = _copies(_params(pipe, family))
    state, changes, deltas = _state(pipe, family)
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    lf.set_adapter_weights(pipe, ["x"], [1.0])
    with torch.inference_mode():
        for param in pipe.transformer.parameters():
            param.data = param.data.clone()
    assert all(p.is_inference() for p in _params(pipe, family).values())
    lf.set_adapter_weights(pipe, ["x"], [0.5])
    got = {m: s * (b @ a) for m, (a, b, s) in _adapters(pipe).items()}
    for module, delta in deltas.items():
        torch.testing.assert_close(got[module], 0.5 * delta)
    for name, param in _params(pipe, family).items():
        torch.testing.assert_close(param, plain[name] + 0.5 * changes[name].float())
    lf.unload_adapters(pipe)
    assert all(torch.equal(p, plain[n]) for n, p in _params(pipe, family).items())


def test_a_new_strength_reaches_the_norms_cached_for_mac_kernels(tmp_path):
    from core.inference.diffusion_mps_glue import _rmsnorm_weight

    pipe = qwen21()
    pipe.transformer.to(torch.bfloat16)
    state, _changes, _deltas = _state(pipe, "qwen-image-2.1")
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "qwen-image-2.1")
    norm = pipe.transformer.transformer_blocks[0].attn.norm_q
    x = torch.ones(1, norm.weight.shape[0])
    for strength in (0.0, 1.0, 0.4, 0.0):
        lf.set_adapter_weights(pipe, ["x"], [strength])
        assert torch.equal(_rmsnorm_weight(norm, x)[1], norm.weight.float())


def test_model_weights_read_from_the_file_can_be_changed(tmp_path, monkeypatch):
    """Radeon on Linux: a write into the read-only file mapping would end the process."""
    from core.inference import rocm_shared_mapping as rsm
    from safetensors.torch import load_file, save_file

    monkeypatch.setenv(rsm.SHARED_MAPPING_ENV, "1")
    if not rsm.shared_mapping_wanted():
        pytest.skip("Linux only")
    pipe = krea2()
    file = str(tmp_path / "model.safetensors")
    save_file({k: v.contiguous() for k, v in pipe.transformer.state_dict().items()}, file)
    pipe.transformer.load_state_dict(load_file(file), assign = True)
    names = FAMILIES["krea-2"][2].values()
    where = {n: p.data_ptr() for n, p in _params(pipe, "krea-2").items()}
    loaded = types.SimpleNamespace(
        transformer = pipe.transformer, components = {"transformer": pipe.transformer}
    )
    assert rsm.share_pipeline_mapped_weights(loaded)[0] > 0
    assert where == {n: lc.shared._parameter(pipe.transformer, n).data_ptr() for n in names}
    state, _changes, _deltas = _state(pipe, "krea-2")
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "krea-2")
    lf.set_adapter_weights(pipe, ["x"], [0.5])


@each_family
@pytest.mark.parametrize("bad", ["shape", "whole", "unknown"])
def test_an_entry_that_does_not_fit_leaves_the_model_as_it_was(tmp_path, family, bad):
    pipe = FAMILIES[family][0]()
    before = {k: v.clone() for k, v in pipe.transformer.state_dict().items()}
    state, _changes, _deltas = _state(pipe, family)
    if bad == "shape":
        state[next(k for k in state if lc.is_change(k))] = torch.zeros(5)
    elif bad == "whole":
        first = next(iter(FAMILIES[family][1]))
        state[f"diffusion_model.{first}.diff"] = torch.zeros(4, 4)
    else:
        state["diffusion_model.nothing.norm_x.diff"] = torch.zeros(4)
    says = {
        "shape": "The LoRA's change of",
        "whole": "changes whole weights of the model",
        "unknown": "nothing.norm_x",
    }
    with pytest.raises(LoraSelectionError, match = says[bad]):
        lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    after = pipe.transformer.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


def test_krea2_factors_for_norms_and_tables_are_named_and_left_out(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(lc.logger, "warning", lambda text, *args: said.append(text % args))
    state, _changes, _deltas = _state(krea2(), "krea-2")
    layers = {k: v for k, v in state.items() if not lc.is_change(k)}
    odd = {
        "diffusion_model.blocks.0.attn.qknorm.qnorm": 8,
        "diffusion_model.txtfusion.refiner_blocks.0.attn.qknorm.knorm": 8,
        "diffusion_model.blocks.0.mod": 6 * 64,
    }
    extra = {}
    for stem, width in odd.items():
        extra |= {
            f"{stem}.lora_down.weight": torch.ones(1, 1),
            f"{stem}.lora_up.weight": torch.ones(width, 1),
            f"{stem}.alpha": torch.tensor([1.0]),
        }
    plain, pipe = krea2(), krea2()
    lf.load_adapter(plain, _save(tmp_path, layers), "x", "krea-2")
    assert not said
    lf.load_adapter(pipe, _save(tmp_path, {**layers, **extra}, "odd.safetensors"), "x", "krea-2")
    want, got = _adapters(plain), _adapters(pipe)
    assert want.keys() == got.keys() and len(want) == 3
    assert all(torch.equal(w, g) for m in want for w, g in zip(want[m][:2], got[m][:2]))
    assert len(said) == 1 and "3 norm" in said[0] and "blocks.0.mod" in said[0]


@pytest.mark.parametrize("family", ["flux.2-klein", "flux.2-dev"])
@pytest.mark.parametrize(
    "names", [("lora_A", "lora_B"), ("lora_down", "lora_up"), ("lora.down", "lora.up")]
)
def test_a_flux2_file_with_two_prefixes_reaches_every_layer(tmp_path, family, names):
    pipe = klein()
    layers = {
        "diffusion_model.single_blocks.0.linear2": "single_transformer_blocks.0.attn.to_out",
        "transformer.transformer_blocks.0.attn.to_q": "transformer_blocks.0.attn.to_q",
        "transformer.proj_out": "proj_out",
    }
    state, want = {}, {}
    for i, (stem, module) in enumerate(layers.items()):
        layer = pipe.transformer.get_submodule(module)
        a, b = _pair(layer.in_features, layer.out_features, i)
        state |= {f"{stem}.{names[0]}.weight": a, f"{stem}.{names[1]}.weight": b}
        want[module] = b @ a
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    got = {m: s * (b @ a) for m, (a, b, s) in _adapters(pipe).items()}
    assert got.keys() == want.keys()
    for module in want:
        torch.testing.assert_close(got[module], want[module])


def test_a_flux2_file_with_two_prefixes_and_norm_changes_loads_whole(tmp_path):
    pipe = klein()
    state, changes, deltas = _state(pipe, "flux.2-klein")
    a, b = _pair(pipe.transformer.proj_out.in_features, pipe.transformer.proj_out.out_features, 9)
    state |= {"transformer.proj_out.lora_down.weight": a, "transformer.proj_out.lora_up.weight": b}
    plain = _copies(_params(pipe, "flux.2-klein"))
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "flux.2-klein")
    lf.set_adapter_weights(pipe, ["x"], [1.0])
    assert sorted(_adapters(pipe)) == sorted([*deltas, "proj_out"])
    for name, param in _params(pipe, "flux.2-klein").items():
        torch.testing.assert_close(param, plain[name] + changes[name].float())


def test_the_flux2_norm_names_are_the_checkpoint_converters():
    from diffusers.loaders.single_file_utils import (
        convert_flux2_transformer_checkpoint_to_diffusers as convert,
    )

    keys = list(FAMILIES["flux.2-klein"][2])
    stored = {
        k.removesuffix(".diff") + ".scale": torch.tensor(float(i)) for i, k in enumerate(keys)
    }
    for name, value in convert(stored).items():
        assert lc.parameter_name(f"diffusion_model.{keys[int(value)]}", "flux.2-klein") == name


def test_a_file_without_changes_loads_by_its_path_as_before(tmp_path, monkeypatch):
    pipe = krea2()
    state, _changes, _deltas = _state(pipe, "krea-2")
    names = {".lora_down.": ".lora_A.", ".lora_up.": ".lora_B."}
    plain = {}
    for key, value in state.items():
        if lc.is_change(key) or key.endswith(".alpha"):
            continue
        for old, new in names.items():
            key = key.replace(old, new)
        plain[key] = value
    path, seen = _save(tmp_path, plain), []
    real = lf._load_lora_weights
    monkeypatch.setattr(
        lf, "_load_lora_weights", lambda p, source, n: (seen.append(source), real(p, source, n))
    )
    lf.load_adapter(pipe, path, "x", "krea-2")
    assert seen == [path] and not lc.held(pipe)
    lf.set_adapter_weights(pipe, ["x"], [0.5])
    lf.unload_adapters(pipe)


def test_two_cards_running_one_model_refuse_the_file(tmp_path):
    from core.inference.diffusion_tp2 import adapter_file_refusal
    state, _changes, _deltas = _state(krea2(), "krea-2")
    assert "norms or biases" in adapter_file_refusal(_save(tmp_path, state))


def test_a_first_loads_cache_never_keeps_the_changes_of_a_lora(tmp_path, monkeypatch):
    """The cache is written from the live weights while the first pictures run."""
    import json
    import threading

    import test_diffusion_cast_cache as cast
    from core.inference import diffusion as D
    from core.inference import diffusion_cast_cache as CC

    cast.cache_root.__wrapped__(tmp_path, monkeypatch)
    family = "qwen-image-2.1"
    pipe = qwen21()
    pipe.transformer.float().save_pretrained(tmp_path / "transformer")
    index = {"transformer": ["diffusers", type(pipe.transformer).__name__]}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    (cand,) = D._image_cast_candidates(
        types.SimpleNamespace(name = family), str(tmp_path), dtype = torch.bfloat16, base = None
    )
    pipe.transformer = cast._dense(cand)
    state, changes, _deltas = _state(pipe, family)
    # layers the writer has not reached stop it by their new names, so take the ones it is past or never reads
    late = {k: v for k, v in state.items() if "img_in." in k or lc.is_change(k)}
    plain = {k: v.clone() for k, v in pipe.transformer.state_dict().items()}
    name = next(iter(changes))
    reached, go_on, real = threading.Event(), threading.Event(), CC._write

    def slow(path, cand, metadata, hasher, reader):
        read = reader.tensor

        def tensor(key):
            if key == name:
                reached.set()
                assert go_on.wait(60)
            return read(key)

        reader.tensor = tensor
        return real(path, cand, metadata, hasher, reader)

    monkeypatch.setattr(CC, "_write", slow)
    writes = CC.defer_writes(pipe, [cand])
    assert writes.start() and reached.wait(60)
    # the change waits for the writer to stop, so let it run on once it was told to
    threading.Thread(target = lambda: (writes._cancel.wait(5), go_on.set()), daemon = True).start()
    lf.load_adapter(pipe, _save(tmp_path, late), "x", family)
    lf.set_adapter_weights(pipe, ["x"], [1.0])
    assert writes.wait(60)
    assert not torch.equal(_params(pipe, family)[name], plain[name])
    kept = CC.read(cand)
    assert kept is None or torch.equal(kept.state_dict()[name], plain[name])
