# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image speed levers on a tiny random H3-Image DiT (CPU)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import types

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_speed as S  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402


@pytest.fixture(autouse = True)
def _picture_one_at_its_own_size(monkeypatch):
    """Picture 1 keeps its own size here (the reference edit workflow's 4 MP rescale would make every CPU edit render
    a 4 MP reference); the tests of that rescale turn it back on."""
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")


@pytest.fixture(autouse = True)
def _restore_backend():
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    active = _AttentionBackendRegistry._active_backend
    yield
    _AttentionBackendRegistry.set_active_backend(active)


def _model(dtype = torch.float32):
    import _minimax_h3_image_tiny as tiny

    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(0)
    model = h3i.transformer_class()(**cfg).eval()
    tiny.randomize(model, 0)
    return model.to(dtype)


def _inputs(
    model,
    dtype = torch.float32,
    n_text = 5,
    lh = 8,
    lw = 8,
):
    g = torch.Generator().manual_seed(1)
    patch = tuple(model.config.patch_size)
    tags = torch.full((n_text,), h3i.H3_IMAGE_TEXT_TAG, dtype = torch.long)
    pos, tags, image_idx, text_idx, _n_ref = h3i.build_packed_layout(tags, [], lh, lw, patch)
    seq = int(image_idx.numel() + text_idx.numel())
    unique, index = h3i.row_timestep_plan(torch.tensor([0.75]), seq, image_idx[:0])[0]
    noise = torch.randn((1, 24, 1, lh, lw), generator = g)
    text_dim = int(model.context_embedder.in_features)
    return dict(
        hidden_states = h3i.patchify(noise, patch)[None].to(dtype),
        encoder_hidden_states = torch.randn(1, n_text, text_dim, generator = g).to(dtype),
        timestep = unique,
        timestep_indices = index,
        token_tags = tags,
        position_ids = pos,
        image_indices = image_idx,
        text_indices = text_idx,
        pdd_step_index = 0,
        return_dict = False,
    )


def _run(model, inputs):
    with torch.no_grad():
        return model(**inputs)[0]


def _quantized_padded(model):
    pytest.importorskip("torchao")
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    model = model.to(torch.bfloat16)
    quantize_(
        model,
        _make_quant_config("int8"),
        filter_fn = lambda m, fqn: isinstance(m, torch.nn.Linear)
        and fqn.startswith("transformer_blocks.")
        and fqn.endswith(h3i.QUANT_LINEAR_SUFFIXES),
    )
    wrapped = sum(
        h3i.wrap_row_multiple(b, h3i.QUANT_LINEAR_SUFFIXES) for b in model.transformer_blocks
    )
    if not wrapped:
        pytest.skip("this torchao gives no per-row int8 Linears")
    return model


def test_the_vendored_attention_is_recognised_by_structure():
    model = _model()
    mods = A._h3_attention_modules(model)
    assert len(mods) == 4
    base = A.h3_processor_base(mods[0])
    assert base is type(model.transformer_blocks[0].attn.processor)
    cls = A.strided_processor_class(base)
    assert issubclass(cls, base) and cls is A.strided_processor_class(base)
    assert A.h3_processor_base(model.transformer_blocks[0].ff) is None
    assert A.h3_processor_base(torch.nn.Linear(2, 2)) is None


@pytest.mark.parametrize("qk_rope", ["1", "0"])
def test_strided_processor_matches_stock_bit_for_bit(monkeypatch, qk_rope):
    monkeypatch.setenv("UNSLOTH_H3_QK_ROPE", qk_rope)
    model = _model()
    model.set_attention_backend("_native_math")
    stock = copy.deepcopy(model)
    assert A.install_strided_attention(model) == 4
    assert A.strided_attention_count(model) == 4
    proc = model.transformer_blocks[0].attn.processor
    assert A._backend_value(proc._attention_backend) == "_native_math"
    assert proc._unsloth_qk_rope is (qk_rope == "1")
    inputs = _inputs(model)
    assert torch.equal(_run(stock, inputs), _run(model, inputs))


@pytest.mark.parametrize(
    "resident, image_env, video_env, want",
    [
        (False, None, None, True),
        (True, None, None, True),
        (False, "1", None, True),
        (True, "0", None, False),
        (True, None, "0", False),
        (False, "1", "0", False),
    ],
)
def test_fused_qk_rope_is_on_for_every_tier(monkeypatch, resident, image_env, video_env, want):
    for env, value in ((S.QK_ROPE_ENV, image_env), ("UNSLOTH_H3_QK_ROPE", video_env)):
        if value is None:
            monkeypatch.delenv(env, raising = False)
        else:
            monkeypatch.setenv(env, value)
    monkeypatch.setattr(
        "core.inference.video_minimax_h3_qknorm.qk_norm_rope_op", lambda: None, raising = False
    )
    model = _model()
    assert A.install_strided_attention(model, qk_rope = S.image_qk_rope_enabled(resident)) == 4
    assert model.transformer_blocks[0].attn.processor._unsloth_qk_rope is want


def test_strided_processor_defers_to_stock_for_an_unpinned_backend():
    model = _model()
    stock = copy.deepcopy(model)
    A.install_strided_attention(model)
    for m in A._h3_attention_modules(model):
        m.processor._attention_backend = None
    inputs = _inputs(model)
    assert torch.equal(_run(stock, inputs), _run(model, inputs))


def test_strided_kill_switch(monkeypatch):
    monkeypatch.setenv(A.STRIDED_ATTN_ENV, "0")
    model = _model()
    assert A.install_strided_attention(model) == 0
    assert A.strided_attention_count(model) == 0


def test_int8_qkv_fuses_through_the_row_pads_exactly():
    model = _quantized_padded(_model())
    stock = copy.deepcopy(model)
    fused = S._fuse_qkv(model, None)
    assert fused == 2
    attn = model.transformer_blocks[0].attn
    assert attn.fused_projections and not hasattr(attn, "to_q")
    assert type(attn.to_qkv).__name__ == "H3ImageRowPad"
    assert type(attn.to_out[0]).__name__ == "H3ImageRowPad"
    assert not model.token_refiner.refiner_blocks[0].attn.fused_projections
    inputs = _inputs(model, torch.bfloat16)
    assert torch.equal(_run(stock, inputs), _run(model, inputs))


def test_fused_qkv_kill_switch_keeps_the_pads(monkeypatch):
    monkeypatch.setenv(A.FUSED_QKV_ENV, "0")
    model = _quantized_padded(_model())
    assert S._fuse_qkv(model, None) == 0
    attn = model.transformer_blocks[0].attn
    assert not attn.fused_projections
    assert all(type(getattr(attn, n)).__name__ == "H3ImageRowPad" for n in ("to_q", "to_k", "to_v"))


def test_shared_qkv_needs_the_int8_swap():
    model = _quantized_padded(_model())
    A.install_strided_attention(model)
    assert A.shared_qkv_count(model) == 0


def test_install_is_off_off_cuda_and_under_the_umbrella_switch(monkeypatch):
    model = _model()
    pipe = type("P", (), {})()
    pipe.transformer = model
    plan = type("Plan", (), {"placement": "dit_resident"})()
    assert S.install_h3_image_speed(pipe, plan, "cpu") == ()
    assert pipe._unsloth_h3_speed_levers == ()
    monkeypatch.setenv(S.SPEED_ENV, "0")
    assert not S.speed_enabled()
    assert S.install_h3_image_speed(pipe, plan, "cuda") == ()
    assert A.strided_attention_count(model) == 0


@pytest.mark.parametrize(
    "placement, env, streamer, want",
    [
        ("stream", None, "pinned", True),
        ("stream", "0", "pinned", False),
        ("stream", None, "pageable", False),
        ("stream", None, None, False),
        ("resident", None, None, False),
    ],
)
def test_the_streamed_tier_installs_the_int8_gemm_with_the_device(
    monkeypatch, placement, env, streamer, want
):
    """The streamed tier asks the int8 GEMM for its call-time (device) mode, only behind the pinned streamer (the
    pageable one swaps in new parameters per call, so the GEMM could never serve and the row pads must stay); the
    resident tiers keep the resident install; UNSLOTH_H3_IMAGE_INT8_GEMM_STREAMED=0 skips it."""
    from core.inference import diffusion_int8_gemm as G
    from core.inference.diffusion_minimax_h3_image import ModuleListStreamer

    calls = []
    monkeypatch.setattr(
        G,
        "install",
        lambda t, logger = None, offload_active = False, device = None: calls.append(device) or 0,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if env is None:
        monkeypatch.delenv(S.STREAMED_GEMM_ENV, raising = False)
    else:
        monkeypatch.setenv(S.STREAMED_GEMM_ENV, env)
    pipe = type("P", (), {})()
    pipe.transformer = _model()
    pipe._unsloth_h3_streamers = []
    if streamer is not None:
        s = (
            ModuleListStreamer.__new__(ModuleListStreamer)
            if streamer == "pageable"
            else types.SimpleNamespace()
        )
        s._unsloth_role = "transformer"
        pipe._unsloth_h3_streamers.append(s)
    plan = type("Plan", (), {"placement": placement})()
    try:
        S._install(pipe, plan, "cuda", None)
    except Exception:  # noqa: BLE001 - the attention pick needs a real card; the GEMM install ran before it
        pass
    streamed = [d for d in calls if d is not None]
    assert bool(streamed) == want
    if want:
        assert str(streamed[0]) == "cuda"


@pytest.mark.parametrize(
    "placement, streamer, gemm_env, ffn_env, want",
    [
        ("stream", "pinned", None, None, True),
        ("stream", "pinned", None, "0", False),
        ("stream", "pinned", "0", None, False),
        ("stream", "pageable", None, None, False),
        ("resident", None, None, None, True),
    ],
)
def test_the_fused_swiglu_installs_on_every_int8_gemm_route(
    monkeypatch, placement, streamer, gemm_env, ffn_env, want
):
    """The fused SwiGLU follows the int8 GEMM: resident and streamed (the pinned streamer keeps the swapped Linears'
    parameters); no GEMM, the pageable streamer or UNSLOTH_H3_FUSED_SWIGLU=0 keep the stock MLP."""
    from core.inference import diffusion_attention as D
    from core.inference import diffusion_int8_gemm as G
    from core.inference import video_minimax_h3_ffn as F
    from core.inference.diffusion_minimax_h3_image import ModuleListStreamer

    monkeypatch.setattr(G, "install", lambda t, logger = None, offload_active = False, device = None: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(D, "select_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(D, "apply_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(A, "h3_attention_backend", lambda backend, **k: backend)
    monkeypatch.setattr(S, "_fuse_qkv", lambda t, logger = None: False)
    seen = []
    real = F.install
    monkeypatch.setattr(
        F, "install", lambda t, device = None, logger = None: seen.append(device) or real(t)
    )
    for env, value in ((S.STREAMED_GEMM_ENV, gemm_env), (F.FUSED_SWIGLU_ENV, ffn_env)):
        if value is None:
            monkeypatch.delenv(env, raising = False)
        else:
            monkeypatch.setenv(env, value)
    pipe = type("P", (), {})()
    pipe.transformer = _model()
    pipe._unsloth_h3_streamers = []
    if streamer is not None:
        s = (
            ModuleListStreamer.__new__(ModuleListStreamer)
            if streamer == "pageable"
            else types.SimpleNamespace()
        )
        s._unsloth_role = "transformer"
        pipe._unsloth_h3_streamers.append(s)
    plan = type("Plan", (), {"placement": placement})()
    levers = S._install(pipe, plan, "cuda", None)
    gemm = "h3_int8_gemm" if placement == "resident" else "h3_int8_gemm_streamed"
    assert (gemm in levers) == (gemm_env != "0" and streamer != "pageable")
    assert ("h3_fused_swiglu" in levers) == want


@pytest.mark.parametrize("placement", ["resident", "stream"])
@pytest.mark.parametrize("compile_env, want", [(None, True), ("0", True), ("1", False)])
def test_fp8_row_quant_installs_after_the_qkv_merge_and_never_under_compile(
    monkeypatch, placement, compile_env, want
):
    from core.inference import diffusion_attention as D
    from core.inference import diffusion_fp8_row_quant as R

    order = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(D, "select_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(D, "apply_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(A, "h3_attention_backend", lambda backend, **k: backend)
    monkeypatch.setattr(S, "_fuse_qkv", lambda t, logger = None: order.append("qkv") or True)
    monkeypatch.setattr(
        R, "install", lambda t, device = None, logger = None: order.append(("rowq", str(device))) or 3
    )
    if compile_env is None:
        monkeypatch.delenv(S.COMPILE_ENV, raising = False)
    else:
        monkeypatch.setenv(S.COMPILE_ENV, compile_env)
    pipe = type("P", (), {})()
    pipe.transformer = _model()
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": placement})()
    levers = S._install(pipe, plan, "cuda", None)
    assert ("fp8_row_quant" in levers) == want
    calls = [o for o in order if o != "qkv"]
    assert calls == ([("rowq", "cuda")] if want else [])
    if want and placement == "resident":
        assert order.index("qkv") < order.index(calls[0])


@pytest.mark.parametrize("env, want", [("1", True), (None, False), ("0", False)])
def test_forced_int8_attention_installs_over_a_default_sdpa_pick(monkeypatch, env, want):
    """sm75 / gfx1151 keep default SDPA (no cuDNN / flash pick): the INT8 env switch still installs the strided
    processors (stock q/k norm + RoPE) and engages the kernel on them; without the switch nothing changes there."""
    from core.inference import diffusion_attention as D
    from core.inference import diffusion_int8_attention as I

    if env is None:
        monkeypatch.delenv(I.INT8_ATTENTION_ENV, raising = False)
    else:
        monkeypatch.setenv(I.INT8_ATTENTION_ENV, env)
    monkeypatch.setenv(S.STREAMED_GEMM_ENV, "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    from core.inference import video_minimax_h3_qknorm as Q

    monkeypatch.setattr(Q, "rocm_qk_rope_enabled", lambda: False)
    monkeypatch.setattr(D, "select_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(D, "apply_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(A, "h3_attention_backend", lambda backend, **k: backend)
    engaged = []
    monkeypatch.setattr(
        I,
        "install_int8_attention",
        lambda t, device = None, dtype = None, force = False, logger = None: engaged.append(force) or 1,
    )
    pipe = type("P", (), {})()
    pipe.transformer = _model()
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": "stream"})()
    levers = S._install(pipe, plan, "cuda", None)
    assert ("h3_strided_attn" in levers) == want and ("h3_int8_attention" in levers) == want
    assert A.strided_attention_count(pipe.transformer) == (4 if want else 0)
    assert engaged == ([True] if want else [])
    procs = [getattr(m, "processor", None) for m in pipe.transformer.modules()]
    assert not any(getattr(p, "_unsloth_qk_rope", False) for p in procs)


def test_compile_is_opt_in(monkeypatch):
    monkeypatch.delenv(S.COMPILE_ENV, raising = False)
    assert not S.compile_enabled()
    monkeypatch.setenv(S.COMPILE_ENV, "1")
    assert S.compile_enabled()


def test_the_loader_installs_the_levers_once_and_reports_them():
    import ast
    import inspect

    src = inspect.getsource(h3i.load_minimax_h3_image_pipeline)
    calls = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "install_h3_image_speed"
    ]
    assert len(calls) == 1
    assert src.index("install_h3_image_speed(") > src.rindex("early_streamer.remove()")
    assert src.index("install_h3_image_speed(") < src.index("H3ImageLoadReport(")
    assert "speed_levers" in h3i.H3ImageLoadReport.__dataclass_fields__


@pytest.mark.parametrize(
    "env, want", [(None, "once"), ("once", "once"), ("eager", "eager"), ("bogus", "once")]
)
def test_fused_qk_rope_rounds_once_as_the_video_denoiser(monkeypatch, env, want):
    """The image denoiser's fused q/k norm + RoPE takes the same rotation rounding as the video one (the reference
    kernel's single rounding); UNSLOTH_H3_QK_ROPE_ROUNDING=eager restores diffusers' chain on both."""
    from core.inference import diffusion_attention as D
    from core.inference import video_minimax_h3_qknorm as Q

    if env is None:
        monkeypatch.delenv(Q.QK_ROPE_ROUNDING_ENV, raising = False)
    else:
        monkeypatch.setenv(Q.QK_ROPE_ROUNDING_ENV, env)
    monkeypatch.delenv(S.QK_ROPE_ENV, raising = False)
    monkeypatch.delenv(Q.QK_ROPE_ENV, raising = False)
    monkeypatch.setenv(S.STREAMED_GEMM_ENV, "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(Q, "qk_norm_rope_op", lambda: None)
    monkeypatch.setattr(D, "select_attention_backend", lambda *a, **k: "_native_cudnn")
    monkeypatch.setattr(D, "apply_attention_backend", lambda *a, **k: "_native_cudnn")
    monkeypatch.setattr(D, "explicit_pick_fallback", lambda *a, **k: None)
    monkeypatch.setattr(A, "h3_attention_backend", lambda backend, **k: backend)
    pipe = type("P", (), {})()
    pipe.transformer = _model()
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": "dit_resident"})()
    levers = S.install_h3_image_speed(pipe, plan, "cuda")
    assert Q.video_qk_rope_rounding() == want
    procs = [m.processor for m in A._h3_attention_modules(pipe.transformer)]
    assert len(procs) == 4 and all(p._unsloth_qk_rope for p in procs)
    assert all(p._unsloth_qk_rope_once is (want == "once") for p in procs)
    assert "h3_qk_rope" in levers and ("h3_qk_rope_once" in levers) == (want == "once")


def test_int8_qkv_fusion_frees_each_block_before_the_next():
    """At most one block's extra QKV is alive while fusing: a 32 GB card ran out of memory after ~40 of 50 blocks
    when the row pads kept every source projection until the pass ended."""
    import gc
    import weakref

    model = _quantized_padded(_model())
    sources = []
    for block in model.transformer_blocks:
        attn = block.attn
        sources.append(
            [
                weakref.ref(getattr(attn, n)._modules["inner"].weight)
                for n in ("to_q", "to_k", "to_v")
            ]
        )
    alive = []
    orig = A._self_check

    def check(parts, fused):
        gc.collect()
        alive.append(sum(1 for refs in sources if any(r() is not None for r in refs)))
        return orig(parts, fused)

    A._self_check = check
    try:
        assert S._fuse_qkv(model, None) == 2
    finally:
        A._self_check = orig
    del check
    gc.collect()
    # checking block i's fused weight: only blocks i.. still hold their sources
    assert alive == [2, 1]
    assert all(r() is None for refs in sources for r in refs)


def test_a_block_left_unfused_keeps_its_row_pads(monkeypatch):
    model = _quantized_padded(_model())
    calls = []
    orig = A._self_check

    def refuse_first(parts, fused):
        calls.append(1)
        return False if len(calls) == 1 else orig(parts, fused)

    monkeypatch.setattr(A, "_self_check", refuse_first)
    assert S._fuse_qkv(model, None) == 1
    first, second = (b.attn for b in model.transformer_blocks)
    assert not first.fused_projections
    for n in ("to_q", "to_k", "to_v"):
        pad = getattr(first, n)
        assert type(pad).__name__ == "H3ImageRowPad" and "inner" in pad._modules
    assert second.fused_projections and type(second.to_qkv).__name__ == "H3ImageRowPad"


def test_int8_qkv_fusion_returns_each_blocks_cache(monkeypatch):
    model = _quantized_padded(_model())
    calls = []
    monkeypatch.setattr(A, "_empty_cuda_cache", lambda: calls.append(1))
    assert S._fuse_qkv(model, None) == 2
    # once per fused block, then once at the end of the pass
    assert len(calls) == 3


@pytest.mark.parametrize("error, fused", [("oom", 2), ("other", 1)])
def test_a_fuse_oom_is_retried_once(monkeypatch, error, fused):
    model = _quantized_padded(_model())
    calls, emptied = [], []
    orig = A._fuse_parts

    def fail_first(*args):
        calls.append(1)
        if len(calls) == 1:
            raise (
                torch.OutOfMemoryError("CUDA out of memory")
                if error == "oom"
                else ValueError("bad")
            )
        return orig(*args)

    monkeypatch.setattr(A, "_fuse_parts", fail_first)
    monkeypatch.setattr(A, "_empty_cuda_cache", lambda: emptied.append(1))
    assert S._fuse_qkv(model, None) == fused
    assert len(calls) == (3 if error == "oom" else 2)
    # oom: one empty before the retry, then one per fused block and one at the end
    assert len(emptied) == (4 if error == "oom" else 2)
