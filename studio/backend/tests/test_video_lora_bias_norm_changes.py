# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("gguf")
pytest.importorskip("peft")
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_video_batch_ltx25 as ltx  # noqa: E402
import test_video_gguf_lora as packed  # noqa: E402
from core.inference import diffusion_lora, video_lora, video_lora_diffs  # noqa: E402
from test_video_batch_ltx25 import saved  # noqa: E402, F401

WAN = "wan2.2-ti2v-5b"
_ATTN = [f"{a}.{p}" for a in ("self_attn", "cross_attn") for p in ("q", "k", "v", "o")]
LINEAR = [f"blocks.{i}.{m}" for i in range(2) for m in (*_ATTN, "ffn.0", "ffn.2")] + [
    "head.head",
    "text_embedding.0",
    "text_embedding.2",
    "time_embedding.0",
    "time_embedding.2",
    "time_projection.1",
]
NORM = [
    f"blocks.{i}.{m}"
    for i in range(2)
    for m in (
        "self_attn.norm_q",
        "self_attn.norm_k",
        "cross_attn.norm_q",
        "cross_attn.norm_k",
        "norm3",
    )
]
CHANGED = {f"{m}.bias": f"{m}.diff_b" for m in LINEAR}
CHANGED |= {f"{m}.weight": f"{m}.diff" for m in NORM}
CHANGED |= {f"blocks.{i}.norm3.bias": f"blocks.{i}.norm3.diff_b" for i in range(2)}
CHANGED |= {"patch_embedding.bias": "patch_embedding.diff_b"}
CHANGED |= {f"blocks.{i}.modulation": f"blocks.{i}.modulation.diff" for i in range(2)}
CHANGED |= {"head.modulation": "head.modulation.diff"}


def _diffusers_names():
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    names = list(CHANGED)
    marked = {n: torch.tensor(float(i)) for i, n in enumerate(names)}
    return {names[int(v)]: k for k, v in convert_wan_transformer_to_diffusers(marked).items()}


def _file(
    tmp_path,
    name,
    seed,
    dtype = torch.float16,
    scale = 0.1,
    lora = True,
    leave_out = (),
):
    g = torch.Generator().manual_seed(seed)
    dit = packed._tiny_wan_dit()
    params, real = dict(dit.named_parameters()), _diffusers_names()
    st = {}
    for raw, key in CHANGED.items():
        if raw not in leave_out:
            shape = params[real[raw]].shape
            st[f"diffusion_model.{key}"] = (torch.randn(shape, generator = g) * scale).to(dtype)
    for raw in LINEAR if lora else LINEAR[:1]:
        out, wide = params[real[f"{raw}.bias"].replace(".bias", ".weight")].shape
        st[f"diffusion_model.{raw}.lora_down.weight"] = torch.randn(4, wide, generator = g) * scale
        st[f"diffusion_model.{raw}.lora_up.weight"] = torch.randn(out, 4, generator = g) * scale
    path = str(tmp_path / f"{name}.safetensors")
    save_file(st, path)
    return path


def _base(seed = 0, dtype = torch.float32):
    torch.manual_seed(seed)
    return packed._tiny_wan_dit().to(dtype)


def _values(dit):
    out = {}
    for name in _diffusers_names().values():
        out[name] = video_lora_diffs._parameter(dit, name)
        assert out[name] is not None, name
    return out


def _expected(
    dit,
    files,
    dtype = torch.float32,
):
    from safetensors.torch import load_file

    want, real = (
        {n: p.detach().float().clone() for n, p in _values(dit).items()},
        _diffusers_names(),
    )
    for path, strength in files:
        state = load_file(path)
        for raw, key in CHANGED.items():
            change = state.get(f"diffusion_model.{key}")
            if change is not None:
                want[real[raw]] += strength * change.float()
    return want


def _same(got, want):
    assert got.keys() == want.keys()
    for k, w in want.items():
        assert got[k].dtype == w.dtype and torch.equal(got[k], w), k


def test_every_entry_lands_on_the_parameter_diffusers_converter_names():
    for raw, want in _diffusers_names().items():
        assert video_lora_diffs.parameter_name(f"diffusion_model.{CHANGED[raw]}") == want
    assert (
        video_lora_diffs.parameter_name("lora_unet_blocks_1_norm3.diff_b") == "blocks.1.norm2.bias"
    )
    assert (
        video_lora_diffs.parameter_name("lora_unet_blocks_1_cross_attn_norm_q.diff")
        == "blocks.1.attn2.norm_q.weight"
    )
    assert (
        video_lora_diffs.parameter_name("lora_unet_blocks_1_self_attn_q.diff_b")
        == "blocks.1.attn1.to_q.bias"
    )


@pytest.mark.parametrize("strength", [1.0, 0.35, -0.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("beside", [False, True])
def test_the_change_is_added_at_the_users_strength_without_alpha_or_rank(
    tmp_path, dtype, strength, beside
):
    files = [
        (_file(tmp_path, "one", 1), strength),
        (_file(tmp_path, "two", 2, torch.bfloat16), 0.6),
    ]
    dit = _base(dtype = dtype)
    want = _expected(dit, files)
    if beside:
        packed._pack(dit, dtype)
    video_lora.bake_into_module_(dit, files, family = WAN, packed = beside)
    for name, param in _values(dit).items():
        assert param.dtype == dtype
        if dtype == torch.float32:
            torch.testing.assert_close(param, want[name], rtol = 1e-6, atol = 1e-6)
        else:
            step = want[name].abs().clamp_min(1e-3) * 2**-7
            assert ((param.float() - want[name]).abs() <= step).all(), name


def test_the_packed_model_gives_the_merged_models_output(tmp_path):
    files = [(_file(tmp_path, "speed", 1), 0.8)]
    dit, merged = _base(), _base()
    packed._pack(dit)
    with torch.no_grad():
        for name, layer in dit.named_modules():
            if isinstance(layer, packed.gguf_utils.GGUFLinear):
                merged.get_submodule(name).weight.copy_(packed._dense(layer))
    g = torch.Generator().manual_seed(3)
    x, enc = torch.randn(1, 4, 1, 8, 8, generator = g), torch.randn(1, 6, 32, generator = g)
    run = lambda m: m(x, torch.tensor([500]), enc).sample  # noqa: E731
    with torch.no_grad():
        plain = run(merged)
        video_lora.bake_into_module_(dit, files, family = WAN, packed = True)
        factors_only = _file(tmp_path, "factors", 1, leave_out = tuple(CHANGED))
        from safetensors.torch import load_file

        save_file({k: v for k, v in load_file(files[0][0]).items() if "lora" in k}, factors_only)
        without = _base()
        without.load_state_dict(merged.state_dict())
        video_lora.bake_into_module_(without, [(factors_only, 0.8)], family = WAN)
        video_lora.bake_into_module_(merged, files, family = WAN)
        got, want, partly = run(dit), run(merged), run(without)
    assert (want - plain).abs().max() > 0.05
    assert (want - partly).abs().max() > 0.05
    torch.testing.assert_close(got, want, rtol = 1e-3, atol = 3e-3)


def _held(files, dtype, monkeypatch):
    dit = packed._pack(_base(dtype = dtype), dtype)
    pipe = types.SimpleNamespace(transformer = dit)
    specs, baked = packed._asked(files)
    fam = packed._family(WAN)
    packed.video_mod.VideoBackend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
    request = packed.REQUEST
    assert video_lora.record_packed_source(pipe, request, specs, [e[1] for e in baked])
    backend = packed.video_mod.VideoBackend()
    backend._state = types.SimpleNamespace(pipe = pipe, h3_task = None, family = fam)
    return backend, dit


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_a_new_strength_is_the_fresh_load_and_0_is_the_model_bit_for_bit(
    monkeypatch, tmp_path, dtype
):
    one, two = _file(tmp_path, "one", 1), _file(tmp_path, "two", 2, leave_out = ("head.head.bias",))
    plain = {n: p.detach().clone() for n, p in _values(_base(dtype = dtype)).items()}
    backend, dit = _held([(one, 1.0), (two, 0.7)], dtype, monkeypatch)
    held = _values(dit)
    where = {n: p.data_ptr() for n, p in held.items()}
    first = {n: p.clone() for n, p in held.items()}

    def change(a, b):
        assert packed._change(monkeypatch, backend, [(one, a), (two, b)])
        now = _values(dit)
        assert all(now[n] is held[n] and now[n].data_ptr() == where[n] for n in held)
        return now

    for a, b in ((0.3, 0.7), (0.3, -1.2), (1.7, 0.01)):
        _same(change(a, b), _values(_held([(one, a), (two, b)], dtype, monkeypatch)[1]))
    _same(change(0.0, 0.5), _values(_held([(two, 0.5)], dtype, monkeypatch)[1]))
    _same(change(0.0, 0.0), plain)
    _same(change(1.0, 0.7), first)
    assert packed._change(monkeypatch, backend, [])
    _same(_values(dit), plain)


def test_a_copy_in_ram_or_of_the_unpacked_layer_does_not_keep_the_old_bias(monkeypatch, tmp_path):
    from core.inference import diffusion_gguf_dense_cache, diffusion_memory

    path = _file(tmp_path, "one", 1)
    backend, dit = _held([(path, 1.0)], torch.float32, monkeypatch)
    held = _values(dit)
    group = types.SimpleNamespace(cpu_param_dict = {p: p.data.clone() for p in held.values()})
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [group])
    dropped = []
    monkeypatch.setattr(diffusion_gguf_dense_cache, "invalidate", dropped.append)
    assert packed._change(monkeypatch, backend, [(path, 0.4)])
    want = _values(_held([(path, 0.4)], torch.float32, monkeypatch)[1])
    for name, param in held.items():
        assert torch.equal(param, want[name]) and torch.equal(group.cpu_param_dict[param], param)
    assert dropped == [dit]


def test_a_new_strength_drops_the_recorded_steps(monkeypatch, tmp_path):
    from core.inference import diffusion_cuda_graph

    path = _file(tmp_path, "one", 1)
    backend, _dit = _held([(path, 1.0)], torch.float32, monkeypatch)
    backend._state.pipe._unsloth_cuda_graphs = graphs = (object(),)
    dropped = []
    monkeypatch.setattr(diffusion_cuda_graph, "reset_all", dropped.append)
    assert packed._change(monkeypatch, backend, [(path, 0.4)])
    assert dropped == [graphs]


def test_a_denoiser_cast_since_the_load_is_loaded_again(monkeypatch, tmp_path):
    path = _file(tmp_path, "one", 1)
    backend, dit = _held([(path, 1.0)], torch.bfloat16, monkeypatch)
    dit.blocks[0].norm2.to(torch.float32)
    before = {n: p.clone() for n, p in _values(dit).items()}
    factors = {k: v.clone() for k, v in packed._factors(dit).items()}
    assert not packed._change(monkeypatch, backend, [(path, 0.4)])
    _same(_values(dit), before)
    packed._same_bits(packed._factors(dit), factors)


@pytest.mark.parametrize("kind", ["gguf", "pipeline"])
def test_a_clip_without_the_lora_is_the_clip_at_strength_0(monkeypatch, saved, tmp_path, kind):  # noqa: F811
    import numpy as np

    fam, path = packed._family(WAN), _file(tmp_path, "speed", 1)

    def loaded(strength):
        backend = packed._tiny_wan_backend(monkeypatch, kind = kind)
        pipe = backend._state.pipe
        if kind == "gguf":
            packed._pack(pipe.transformer.blocks)
        if strength:
            specs, baked = packed._asked([(path, strength)])
            backend._bake_video_loras(pipe, baked, specs, fam = fam, packed = kind == "gguf")
            if kind == "gguf":
                assert video_lora.record_packed_source(pipe, packed.REQUEST, specs, [path])
        return backend

    def clip(backend, name):
        shape = dict(width = 32, height = 32, num_frames = 5, steps = 3, guidance = 1.0, fps = 24)
        backend.begin_generate(prompt = "a red fox in snow", seed = 7, video_id = name, **shape)
        ltx._wait_idle(backend)
        return np.asarray(saved[name][0][0])

    backend = loaded(1.0)
    first, plain = clip(backend, "first"), clip(loaded(0.0), "plain")
    assert not np.array_equal(first, plain)
    if kind == "pipeline":
        assert not video_lora.strength_in_place(backend._state.pipe)
        return
    assert packed._change(monkeypatch, backend, [(path, 0.4)])
    assert np.array_equal(clip(backend, "changed"), clip(loaded(0.4), "fresh"))
    assert packed._change(monkeypatch, backend, [(path, 0.0)])
    assert np.array_equal(clip(backend, "zero"), plain)
    assert packed._change(monkeypatch, backend, [(path, 1.0)])
    assert np.array_equal(clip(backend, "back"), first)


def _resolve(
    monkeypatch,
    path,
    family = WAN,
):
    lora = types.SimpleNamespace(id = "a/b", alias = "b", path = path, path_2 = None, weight = 1.0)
    lora.fmt = "safetensors"
    monkeypatch.setattr(diffusion_lora, "resolve_specs", lambda *a, **k: [lora])
    return video_lora.resolve([("a/b", 1.0)], family = family, hf_token = None)


@pytest.mark.parametrize(
    "extra, says",
    [
        ({"diffusion_model.head.head.diff": (4, 4)}, "changes whole weights of the model"),
        (
            {"diffusion_model.blocks.0.ffn.0.diff": (4, 4)},
            r"\(diffusion_model\.blocks\.0\.ffn\.0\.diff\)",
        ),
        ({"dwpose_embedding.0.weight": (4,)}, r"cannot use \(dwpose_embedding\.0\.weight\)"),
        ({"diffusion_model.blocks.0.diff_m": (1, 6, 4)}, "cannot use"),
        ({"blocks.0.self_attn.q_loras.up.weight": (4, 4)}, "cannot use"),
    ],
)
def test_other_entries_are_named_and_refused(monkeypatch, tmp_path, extra, says):
    from safetensors.torch import load_file

    good = _file(tmp_path, "good", 1)
    assert _resolve(monkeypatch, good) == (("b", good, 1.0, None),)
    bad = str(tmp_path / "bad.safetensors")
    save_file(load_file(good) | {k: torch.zeros(s) for k, s in extra.items()}, bad)
    with pytest.raises(diffusion_lora.LoraSelectionError, match = says):
        _resolve(monkeypatch, bad)


def test_other_video_families_refuse_the_file_as_before(monkeypatch, tmp_path):
    good = _file(tmp_path, "good", 1)
    for family in ("ltx-2", "ltx-2.5", "minimax-h3", "hunyuanvideo-1.5"):
        with pytest.raises(diffusion_lora.LoraSelectionError, match = "full-weight"):
            _resolve(monkeypatch, good, family)


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("bad", ["shape", "layer"])
def test_a_change_that_does_not_fit_stops_the_load_before_anything_is_written(
    tmp_path, beside, bad
):
    from safetensors.torch import load_file

    path = _file(tmp_path, "one", 1)
    st = load_file(path)
    if bad == "shape":
        st["diffusion_model.blocks.1.norm3.diff"] = torch.zeros(7)
    else:
        st["diffusion_model.blocks.1.cross_attn.norm_k_img.diff"] = torch.zeros(32)
    save_file(st, path)
    dit = _base()
    if beside:
        packed._pack(dit)
    before = {k: v.clone() for k, v in dit.state_dict().items()}
    with pytest.raises(ValueError, match = "norm2.weight is" if bad == "shape" else "norm_added_k"):
        video_lora.bake_into_module_(dit, [(path, 1.0)], family = WAN, packed = beside)
    after = dit.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


@pytest.mark.filterwarnings("ignore:The given NumPy array is not writable")
def test_a_read_only_page_of_the_model_file_is_not_written(tmp_path):
    import numpy as np

    dit = packed._pack(_base())
    file = tmp_path / "bias.bin"
    bias = dit.blocks[0].attn1.to_q.bias
    bias.detach().numpy().tofile(file)
    pages = np.memmap(file, dtype = np.float32, mode = "r")
    bias.data = torch.from_numpy(pages)
    before = pages.copy()
    video_lora.bake_into_module_(dit, [(_file(tmp_path, "one", 1), 1.0)], family = WAN, packed = True)
    assert not np.array_equal(_values(dit)["blocks.0.attn1.to_q.bias"].detach().numpy(), before)
    assert np.array_equal(pages, before)
