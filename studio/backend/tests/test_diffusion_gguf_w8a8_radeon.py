# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU stands in for the Radeon; reference maths replaces RDNA kernels."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("diffusers.quantizers.gguf.utils")

from .test_diffusion_gguf_w8a8 import (  # noqa: F401
    T,
    _dit,
    _packed,
    _x,
    gguf,
    gguf_utils,
    pytestmark,
    w8,
)
from .test_video_batch_ltx25 import _SHAPE, _clip, _solo, saved  # noqa: F401
from . import test_video_batch_ltx25 as ltx

from core.inference import diffusion_gguf_rotq_triton as rotq
from core.inference import diffusion_native_w8a8_cuda as cuda_rotq
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference import rocm_bf16

LTX = types.SimpleNamespace(name = "ltx-2.5")
LTX23 = types.SimpleNamespace(name = "ltx-2")


@pytest.fixture
def radeon(w8, monkeypatch):  # noqa: F811
    from core.inference import diffusion_gguf_w8a8 as mod

    card = types.SimpleNamespace(arch = "gfx1201", ready = True, probed = [], mib = 16304)
    monkeypatch.undo()  # the real _card_ready
    monkeypatch.delenv(mod.GGUF_W8A8_ENV, raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda t, i: card.arch)
    monkeypatch.setattr(rdna, "prepare", lambda d: card.probed.append(d.index) or card.ready)
    state = dict(
        rdna._STATE,
        on = {None: True},
        rotq = rdna.reference_rotq,
        mm = rdna.reference_mm_stock,
        broken = None,
    )
    monkeypatch.setattr(rdna, "_STATE", state)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index = None: types.SimpleNamespace(total_memory = card.mib << 20),
    )

    def nvidia(*_a, **_k):
        raise AssertionError("an NVIDIA kernel was asked for")

    for name in ("_launch", "_gemm_launch", "eager_route_ready", "eager_gemm_tile", "eager_ready"):
        monkeypatch.setattr(cuda_rotq, name, nvidia)
    for name in (
        "start_builds",
        "prepare",
        "_launch",
    ):  # its converter is slower than unpacking there
        monkeypatch.setattr(rotq, name, nvidia)
    card.target = types.SimpleNamespace(
        device = "cuda", backend = "rocm", dtype = torch.bfloat16, torch_device = "cuda:0"
    )
    return card


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201", "gfx1151"])
def test_the_measured_chips_take_the_int8_multiply(w8, radeon, arch):  # noqa: F811
    radeon.arch = arch
    dit = _dit()
    assert w8.install(dit, LTX, radeon.target) == 2
    assert radeon.probed == [0] and len(w8._marked(dit)) == 2


@pytest.mark.parametrize(
    "case",
    [
        dict(arch = "gfx1101"),
        dict(arch = "gfx1150"),
        dict(arch = "gfx1100"),
        dict(arch = ""),
        dict(ready = False),
        dict(broken = "a launch failed in an earlier model"),
        dict(requested = "off"),
        dict(env = "0"),
    ],
)
def test_other_radeon_loads_keep_the_bf16_multiply(w8, radeon, monkeypatch, case):  # noqa: F811
    vars(radeon).update({k: v for k, v in case.items() if k in ("arch", "ready")})
    rdna._STATE["broken"] = case.get("broken")
    if "env" in case:
        monkeypatch.setenv(w8.GGUF_W8A8_ENV, case["env"])
    dit = _dit()
    assert w8.install(dit, LTX, radeon.target, requested = case.get("requested")) == 0
    assert w8._marked(dit) == []


@pytest.mark.parametrize(
    "arch, family, mib, taken",
    [
        ("gfx1200", LTX, 16304, True),
        ("gfx1200", LTX, 8176, False),  # the RX 9060 XT with 8 GB
        ("gfx1200", LTX23, 16304, False),
        ("gfx1201", LTX23, 16304, True),
        ("gfx1151", LTX23, 16304, True),
    ],
)
def test_the_rx_9060_xt_takes_it_only_where_clips_were_rendered(
    w8,
    radeon,
    monkeypatch,
    arch,
    family,
    mib,
    taken,  # noqa: F811
):
    radeon.arch, radeon.mib = arch, mib
    assert (w8.early_build_spec(family, radeon.target) is not None) is taken
    assert w8.install(_dit(), family, radeon.target) == (2 if taken else 0)
    monkeypatch.setenv(w8.GGUF_W8A8_ENV, "1")
    assert w8.install(_dit(), family, radeon.target) == 2


def _wan_dit():
    from diffusers import WanTransformer3DModel
    return WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 256,
        in_channels = 4,
        out_channels = 4,
        text_dim = 32,
        freq_dim = 16,
        ffn_dim = 1024,
        num_layers = 2,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        rope_max_seq_len = 32,
    ).eval()


def _pack_wan(
    dit,
    kind = "Q4_0",
    wide = (),
):
    import gguf
    from diffusers.quantizers.gguf import utils as gguf_utils
    from .test_video_gguf_lora import _pack

    dense = {
        n: m.weight.detach().float().numpy()
        for n, m in dit.named_modules()
        if n and type(m) is torch.nn.Linear
    }
    _pack(dit, torch.bfloat16)
    for name, weight in dense.items():
        if weight.shape[1] % 256:
            continue
        quant = gguf.GGMLQuantizationType["Q8_0" if name.endswith(tuple(wide) or ("-",)) else kind]
        dit.get_submodule(name).weight = gguf_utils.GGUFParameter(
            torch.from_numpy(gguf.quants.quantize(weight, quant).copy()),
            requires_grad = False,
            quant_type = quant,
        )
    return dit


@pytest.mark.parametrize("name", ["wan2.2-ti2v-5b", "wan2.2-t2v-a14b"])
@pytest.mark.parametrize(
    "backend, arch, taken",
    [
        ("rocm", "gfx1151", True),
        ("rocm", "gfx1201", False),
        ("rocm", "gfx1200", False),
        ("cuda", "gfx1151", False),
    ],
)
def test_a_wan_gguf_takes_it_on_ryzen_ai_max_only(w8, radeon, name, backend, arch, taken):  # noqa: F811
    radeon.arch, radeon.target.backend = arch, backend
    family = types.SimpleNamespace(name = name)
    assert w8.early_build_spec(family, radeon.target) is None
    pytest.importorskip("peft")
    dit = _pack_wan(_wan_dit())
    # Q, K, V and out of both attentions, two feed-forward layers, in each of two blocks
    assert w8.install(dit, family, radeon.target) == (20 if taken else 0)
    assert len(w8._marked(dit)) == (20 if taken else 0)


@pytest.mark.parametrize(
    "kind, wide, taken",
    [
        ("Q4_0", (), 20),
        ("Q4_0", ("to_v",), 20),  # as Q4_K_M: some layers are wider
        ("Q5_0", (), 0),
        ("Q8_0", (), 0),
    ],
)
def test_the_weights_of_a_wan_file_decide_not_its_name(w8, radeon, kind, wide, taken):  # noqa: F811
    pytest.importorskip("peft")
    radeon.arch = "gfx1151"
    dit = _pack_wan(_wan_dit(), kind, wide)
    family = types.SimpleNamespace(name = "wan2.2-ti2v-5b")
    assert w8.install(dit, family, radeon.target) == taken == len(w8._marked(dit))


@pytest.mark.parametrize("fault", ["wide", "raises"])
@pytest.mark.parametrize("bad", [0, 1])
def test_two_denoisers_multiply_in_int8_together_or_not_at_all(
    w8,  # noqa: F811
    radeon,
    monkeypatch,
    fault,
    bad,
):
    pytest.importorskip("peft")
    radeon.arch = "gfx1151"
    family = types.SimpleNamespace(name = "wan2.2-t2v-a14b")
    pair = [_pack_wan(_wan_dit()) for _ in range(2)]
    assert w8.install_all(pair, family, radeon.target) == 40
    pair = [
        _pack_wan(_wan_dit(), "Q8_0" if fault == "wide" and i == bad else "Q4_0") for i in range(2)
    ]
    if fault == "raises":
        real = w8.mark

        def mark(dit, *args, **kwargs):
            count = real(dit, *args, **kwargs)
            if dit is pair[bad]:
                raise RuntimeError("half way")
            return count

        monkeypatch.setattr(w8, "mark", mark)
    assert w8.install_all(pair, family, radeon.target) == 0
    assert not any(w8._marked(dit) for dit in pair)


@pytest.mark.parametrize("arch", ["gfx1101", "gfx1100"])
def test_the_switch_tries_the_other_chips(w8, radeon, monkeypatch, arch):  # noqa: F811
    radeon.arch = arch
    monkeypatch.setenv(w8.GGUF_W8A8_ENV, "1")
    assert w8.install(_dit(), LTX, radeon.target) == 2


@pytest.mark.parametrize("bias", [True, False])
def test_the_forward_equals_the_radeon_int8_linear_of_the_unpacked_weight(w8, radeon, bias):  # noqa: F811
    lin, dense = _packed(1024, 512, bias)
    x = _x(1100, 512, batch = 2)
    with torch.no_grad():
        stock = lin(x)
        setattr(lin, w8._MARK, w8.MIN_ROWS)
        out = lin(x)
        assert w8.call_count() == 1
        wq, ws = rdna.reference_rotq(dense, 256)
        xq, xs = rdna.reference_rotq(x.reshape(-1, 512), 256)
        b = lin.bias.to(torch.bfloat16) if bias else None
        want = rdna.reference_mm_stock(xq, xs, wq, ws, b, torch.bfloat16)
        assert out.dtype == torch.bfloat16 and torch.equal(out.reshape(-1, 1024), want)
        assert 0 < float((out.float() - stock.float()).norm() / stock.float().norm()) < 0.02
        rdna._STATE["broken"] = "a launch failed"  # slow stock INT8 is never used here
        assert torch.equal(lin(x), stock) and w8.call_count() == 1


def test_the_gelu_runs_after_the_multiply(w8, radeon):  # noqa: F811
    from diffusers.models.activations import GELU

    act, x = GELU(8, 8, approximate = "tanh"), _x(1100, 512)
    act.proj = _packed(1024, 512)[0]
    setattr(act.proj, w8._MARK, w8.MIN_ROWS)
    with torch.no_grad():
        want = act(x)
        w8._fold_gelu(act)
        assert type(act) is not GELU and torch.equal(act(x), want)
    assert w8._STATE["gelu"] == 0


def test_a_full_card_is_not_a_broken_kernel(w8, radeon, monkeypatch):  # noqa: F811
    lin, _ = _packed(1024, 512)
    setattr(lin, w8._MARK, w8.MIN_ROWS)

    def full(*_a):
        raise RuntimeError("HIP error: hipErrorOutOfMemory")

    monkeypatch.setitem(rdna._STATE, "mm", rdna._mm_launch)
    monkeypatch.setattr(rdna, "_launch_mm", full)
    with torch.no_grad(), pytest.raises(torch.cuda.OutOfMemoryError):
        lin(_x(300, 512))
    assert rdna._STATE["broken"] is None


def test_a_small_ltx25_clip_rendered_by_the_backend_multiplies_in_int8(
    w8,  # noqa: F811
    radeon,
    monkeypatch,
    saved,  # noqa: F811
):
    import numpy as np
    from core.inference import video_ltx25

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    real = ltx._ltx2_modules()
    wide = dict(attention_head_dim = 256, cross_attention_dim = 512)

    def modules():
        got = types.SimpleNamespace(**vars(real))
        got.transformer = lambda **k: real.transformer(**{**k, **wide})
        return got

    monkeypatch.setattr(ltx, "_ltx2_modules", modules)
    backend = ltx._backend(monkeypatch, [])
    pipe = backend._state.pipe
    dit = pipe.transformer.to(torch.bfloat16)
    # the tiny outer pipe stays float32
    half = lambda k, v: v.to(torch.bfloat16) if k.endswith("hidden_states") else v  # noqa: E731
    dit.register_forward_pre_hook(
        lambda _m, args, kwargs: (args, {k: half(k, v) for k, v in kwargs.items()}),
        with_kwargs = True,
    )
    for name, lin in list(dit.transformer_blocks.named_modules()):
        if type(lin) is not torch.nn.Linear or lin.in_features % 32:
            continue
        raw = gguf.quants.quantize(lin.weight.detach().float().numpy(), T.Q8_0)
        packed = gguf_utils.GGUFLinear(
            lin.in_features,
            lin.out_features,
            bias = lin.bias is not None,
            compute_dtype = torch.bfloat16,
        )
        packed.weight = gguf_utils.GGUFParameter(torch.from_numpy(raw.copy()), quant_type = T.Q8_0)
        packed.bias = lin.bias
        parent, _, leaf = name.rpartition(".")
        setattr(dit.transformer_blocks.get_submodule(parent), leaf, packed)
    _solo(backend, "a cat on a sofa", 11, "stored")
    assert w8.call_count() == 0
    assert w8.install(dit, LTX, radeon.target, min_rows = 1) == 20
    _solo(backend, "a cat on a sofa", 11, "int8")
    assert w8.call_count() == 20 * 11  # 8 steps, then 3 at the full size
    (before, _), (after, _) = _clip(saved, "stored"), _clip(saved, "int8")
    apart = np.abs(before.astype(np.int16) - after.astype(np.int16))
    assert before.shape == after.shape and apart.max() > 0 and apart.mean() < 3


_WAN_CLIP = dict(width = 32, height = 32, num_frames = 5, steps = 3, guidance = 1.0, fps = 24)


def _wan_clip(backend, saved, name):  # noqa: F811
    import numpy as np

    backend.begin_generate(prompt = "a red fox in snow", seed = 7, video_id = name, **_WAN_CLIP)
    ltx._wait_idle(backend)
    return np.asarray(saved[name][0][0], dtype = np.int16)


def _wan_backend(monkeypatch):
    from . import test_video_gguf_lora as wan

    monkeypatch.setattr(wan, "_tiny_wan_dit", _wan_dit)
    backend = wan._tiny_wan_backend(monkeypatch)
    dit = backend._state.pipe.transformer.to(torch.bfloat16)
    half = lambda v: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v  # noqa: E731
    dit.register_forward_pre_hook(
        lambda _m, args, kwargs: (args, {k: half(v) for k, v in kwargs.items()}),
        with_kwargs = True,
    )
    _pack_wan(dit.blocks)
    return backend, dit


def test_a_small_wan_clip_rendered_by_the_backend_multiplies_in_int8(
    w8,  # noqa: F811
    radeon,
    monkeypatch,
    saved,  # noqa: F811
):
    import numpy as np

    pytest.importorskip("peft")
    radeon.arch = "gfx1151"
    backend, dit = _wan_backend(monkeypatch)
    before = _wan_clip(backend, saved, "stored")
    assert w8.call_count() == 0
    assert w8.install(dit, backend._state.family, radeon.target, min_rows = 1) == 20
    after = _wan_clip(backend, saved, "int8")
    assert w8.call_count() == 20 * 3
    apart = np.abs(before - after)
    assert before.shape == after.shape and apart.max() > 0 and apart.mean() < 3
    w8.unmark(dit)
    assert np.array_equal(_wan_clip(backend, saved, "again"), before)


def test_a_wan_lora_changes_strength_beside_the_int8_multiply(
    w8,  # noqa: F811
    radeon,
    monkeypatch,
    saved,  # noqa: F811
    tmp_path,
):
    import numpy as np

    pytest.importorskip("peft")
    from core.inference import diffusion_int8_attention_dispatch as dispatch
    from core.inference import video_lora
    from . import test_video_gguf_lora as wan

    radeon.arch = "gfx1151"
    monkeypatch.setattr(dispatch, "_ltx2_gguf_card", lambda index: True)
    path = wan._wan_file(tmp_path, _wan_dit(), "style", 9)

    def loaded(strength):
        backend, dit = _wan_backend(monkeypatch)
        if strength:
            specs, baked = wan._asked([(path, strength)])
            fam = backend._state.family
            backend._bake_video_loras(backend._state.pipe, baked, specs, fam = fam, packed = True)
            assert w8._mean_bits(dit) == 4.5  # the LoRA's own weights do not count
        assert w8.install(dit, backend._state.family, radeon.target, min_rows = 1) == 20
        if strength:
            assert video_lora.record_packed_source(
                backend._state.pipe, wan.REQUEST, specs, [path], target = radeon.target
            )
        return backend

    backend = loaded(1.0)
    first = _wan_clip(backend, saved, "first")
    for strength in (0.4, 0.0):
        assert wan._change(monkeypatch, backend, [(path, strength)])
        calls = w8.call_count()
        got = _wan_clip(backend, saved, f"changed{strength}")
        assert w8.call_count() == calls + 20 * 3
        assert np.array_equal(got, _wan_clip(loaded(strength), saved, f"fresh{strength}"))
        assert not np.array_equal(got, first)
    # Off again without a new load: Wan gains no INT8 attention from that, unlike LTX.
    assert wan._change(monkeypatch, backend, [])
