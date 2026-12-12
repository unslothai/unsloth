# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import types

import pytest

from core.inference import diffusion_qwenimage21 as q
from core.inference import diffusion_qwenimage21_eager as e

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_diffusion_qwenimage21 import _inputs, _model, _render  # noqa: E402


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(e.EAGER_FAST_ENV, raising = False)
    monkeypatch.delenv(q.FAST_STEP_ENV, raising = False)
    # Wiring tests on CPU tensors posing as an NVIDIA host; the ROCm host has its own tests below.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(e, "is_rocm_torch", lambda _torch: False)
    q.uninstall()
    e.uninstall()
    yield
    q.uninstall()
    e.uninstall()


def _valid(inp):
    inp["encoder_hidden_states_mask"] = torch.ones(
        inp["encoder_hidden_states"].shape[:2], dtype = torch.long
    )
    return inp


def _armed(m):
    assert q.install()
    assert e.install_for_pipe(types.SimpleNamespace(transformer = m))
    return m


@pytest.mark.parametrize(
    "case", [{}, {"cond": (4, 4)}, {"batch": 2, "pad": 3}, {"batch": 2, "cond": (4, 8), "pad": 2}]
)
def test_broadcast_modulation_and_the_eager_qkv_are_bit_identical(case, monkeypatch):
    # Stock lays padded rows out from row 0; the kill switch keeps that layout for the stock comparison.
    monkeypatch.setenv(q.ROW_LAYOUT_ENV, "0")
    m = _model()
    inp = _valid(_inputs(**case)) if not case.get("pad") else _inputs(**case)
    ref = _render(m, inp)
    _armed(m)
    before = dict(e.STATS)
    got = _render(m, inp)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
    assert e.STATS["mod_broadcast"] > before["mod_broadcast"]


@pytest.mark.parametrize("case", [{"batch": 2, "pad": 3}, {"batch": 2, "cond": (4, 8), "pad": 2}])
def test_the_eager_qkv_takes_per_row_rope_bit_identically(case):
    """Rows padded differently carry per-row RoPE tables, which the fused kernel leaves to the stock pair."""
    m = _model()
    assert q.install()
    ref = _render(m, _inputs(**case))
    assert e.install_for_pipe(types.SimpleNamespace(transformer = m))
    got = _render(m, _inputs(**case))
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


def test_a_demoted_load_runs_stock_outside_a_pending_background_compile():
    m = _model()
    _armed(m)
    inp = _inputs()
    before = e.STATS["mod_broadcast"]
    e.demote(types.SimpleNamespace(transformer = m))
    _render(m, inp)
    assert e.STATS["mod_broadcast"] == before


def test_state_rules(monkeypatch):
    m = _model()
    attn = m.transformer_blocks[0].attn
    with torch.inference_mode():
        assert not e.active(attn)
        _armed(m)
        assert e.active(m) and e.active(attn)
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not e.active(attn)
        monkeypatch.undo()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        e.demote(types.SimpleNamespace(transformer = m))
        assert not e.active(attn)
        from core.inference import diffusion_bg_compile as bg

        token = bg._FORCE_EAGER.set(True)
        try:
            assert e.active(attn) and e.active(m)
        finally:
            bg._FORCE_EAGER.reset(token)
    with torch.enable_grad():
        e.set_state(m, e.EAGER)
        assert not e.active(attn)


def test_demote_leaves_an_unarmed_load_stock():
    m = _model()
    e.demote(types.SimpleNamespace(transformer = m))
    assert e._ATTR not in m.__dict__


def test_kill_switch_and_other_models_stay_stock(monkeypatch):
    m = _model()
    monkeypatch.setenv(e.EAGER_FAST_ENV, "0")
    assert not e.install_for_pipe(types.SimpleNamespace(transformer = m))
    assert e._ATTR not in m.__dict__
    monkeypatch.delenv(e.EAGER_FAST_ENV)
    other = torch.nn.Linear(2, 2)
    assert not e.install_for_pipe(types.SimpleNamespace(transformer = other))


def test_a_drifted_function_keeps_the_stock_step(monkeypatch):
    monkeypatch.setitem(e._FINGERPRINTS, "_qwenimage21_prepare_qkv", frozenset({"0" * 16}))
    stock = qmod._qwenimage21_prepare_qkv
    assert not e.install()
    assert qmod._qwenimage21_prepare_qkv is stock


def test_install_is_idempotent_and_uninstall_restores():
    stock = qmod._qwenimage21_prepare_qkv
    assert e.install() and e.install()
    wrapped = qmod._qwenimage21_prepare_qkv
    assert wrapped is not stock and wrapped.__wrapped__ is stock
    from core.inference.diffusion_autoopt.patches import source_digest

    assert source_digest(wrapped) == source_digest(stock)
    e.uninstall()
    assert qmod._qwenimage21_prepare_qkv is stock


def test_rocm_torch_takes_the_eager_step(monkeypatch):
    monkeypatch.setattr(e, "is_rocm_torch", lambda _torch: True)
    m = _model()
    assert e.install()
    assert e.install_for_pipe(types.SimpleNamespace(transformer = m))
    assert getattr(qmod._qwenimage21_prepare_qkv, "__unsloth_q21_eager__", False)
    assert m.__dict__[e._ATTR] == e.EAGER
    inp = _valid(_inputs())
    e.uninstall()
    ref = _render(_model(), inp)
    got = _render(_armed(_model()), inp)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


def test_rocm_launches_without_fp_contraction(monkeypatch):
    monkeypatch.setattr(e, "is_rocm_torch", lambda _torch: True)
    assert e._launch_options() == {"enable_fp_fusion": False}
    monkeypatch.setattr(e, "is_rocm_torch", lambda _torch: False)
    assert e._launch_options() == {}


def test_installed_diffusers_matches_the_fingerprints():
    assert e.why_unsupported(qmod) is None


def test_cpu_tensors_never_reach_the_kernel():
    norm = qmod.RMSNorm(16, eps = 1e-6)
    x = torch.randn(1, 4, 2, 16)
    freqs = torch.polar(torch.ones(4, 8), torch.rand(4, 8))
    assert e.install()
    assert e._norm_rope(x, norm, freqs) is None


def test_the_eager_tier_rmsnorm_patch_still_takes_the_kernel(monkeypatch):
    from core.inference import diffusion_eager_patches as ep

    assert e.install()
    norm = qmod.RMSNorm(16, eps = 1e-6)
    assert e._stock_norm(norm)
    monkeypatch.setattr(qmod.RMSNorm, "forward", ep._rmsnorm_forward)
    assert e._stock_norm(norm)
    monkeypatch.setattr(qmod.RMSNorm, "forward", lambda self, x: x)
    assert not e._stock_norm(norm)


# Which loads arm the eager step: every load whose renders run eager, never an explicit `off`.
_ROCM = types.SimpleNamespace(backend = "rocm", device = "cuda", ordinal = 0)
_CUDA = types.SimpleNamespace(backend = "cuda", device = "cuda", ordinal = 0)


@pytest.mark.parametrize(
    "speed_mode, effective, target, deferred, want",
    [
        (None, "off", _CUDA, True, True),  # the deferred profile's first renders (unchanged)
        ("eager", "eager", _CUDA, False, True),  # explicit eager tier
        ("eager", "eager", _ROCM, False, True),
        (None, "off", _ROCM, False, True),  # unset speed that never compiles on ROCm (RDNA W8A8)
        ("off", "off", _ROCM, False, False),  # explicit off stays stock
        ("off", "off", _CUDA, False, False),
        (None, "off", _CUDA, False, False),
        ("default", "default", _ROCM, False, False),  # compiled tiers keep their compiled kernels
        (None, "default", _CUDA, False, False),
        ("max", "max", _CUDA, False, False),
    ],
)
def test_eager_loads_arm_the_eager_step(speed_mode, effective, target, deferred, want):
    assert e.wanted_on_load(speed_mode, effective, target, deferred = deferred) is want


def test_the_rocm_auto_eager_promotion_arms_the_eager_step(monkeypatch):
    from core.inference import diffusion_speed as ds

    monkeypatch.setattr(ds, "rocm_auto_eager", lambda target: True)
    promoted = ds.unset_speed_on_rocm(None, ds.SPEED_OFF, _ROCM, deferred = False, quantized = False)
    assert promoted == ds.SPEED_EAGER
    assert e.wanted_on_load(None, promoted, _ROCM, deferred = False)


def test_the_load_site_arms_the_eager_step_on_every_eager_load():
    import ast
    import inspect

    from core.inference import diffusion

    tree = ast.parse(inspect.getsource(diffusion))
    gates = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        calls = {
            n.func.id
            for n in ast.walk(ast.Module(body = node.body, type_ignores = []))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        if "q21_eager" in calls:
            gates.append(ast.unparse(node.test))
    assert gates == [
        "q21_eager_wanted(speed_mode, effective_speed, target, deferred=speed_deferred)"
    ]


def test_the_kill_switch_keeps_an_eager_load_stock(monkeypatch):
    monkeypatch.setenv(e.EAGER_FAST_ENV, "0")
    m = _model()
    assert e.wanted_on_load("eager", "eager", _ROCM, deferred = False)
    assert not e.install_for_pipe(types.SimpleNamespace(transformer = m))
    assert e._ATTR not in m.__dict__
    assert not getattr(qmod._qwenimage21_prepare_qkv, "__unsloth_q21_eager__", False)


@pytest.mark.parametrize("rocm", [False, True])
def test_installs_after_the_eager_tier_compile_safe_patches(rocm, monkeypatch):
    """STAGE_LOAD_EAGER swaps RMSNorm.forward before this installs; the stock digest is read through it."""
    from core.inference import diffusion_eager_patches as ep

    monkeypatch.setattr(e, "is_rocm_torch", lambda _torch: rocm)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_EAGER_PATCHES", raising = False)
    stock_forward = qmod.RMSNorm.forward
    ep.uninstall_patches()
    try:
        assert ep.install_compile_safe_patches() > 0
        patched = qmod.RMSNorm.forward
        assert patched is not stock_forward
        inp = _valid(_inputs())
        ref = _render(_model(), inp)
        assert e.why_unsupported(qmod) is None
        m = _model()
        before = e.STATS["mod_broadcast"]
        assert q.install()
        assert e.install_for_pipe(types.SimpleNamespace(transformer = m))
        assert e._STOCK["rmsnorm_forward"] is stock_forward
        assert qmod.RMSNorm.forward is patched  # the eager tier's patch stays in place
        assert e._stock_norm(m.transformer_blocks[0].attn.norm_q)
        got = _render(m, inp)
        for a, b in zip(ref, got):
            assert torch.equal(a, b)
        assert e.STATS["mod_broadcast"] > before
    finally:
        ep.uninstall_patches()
    assert qmod.RMSNorm.forward is stock_forward


def test_a_foreign_rmsnorm_forward_still_refuses(monkeypatch):
    monkeypatch.setattr(qmod.RMSNorm, "forward", lambda self, x: x)
    assert e.why_unsupported(qmod) is not None
    assert not e.install()


def test_the_qkrope_mark_name_matches():
    from core.inference import diffusion_qwenimage21_qkrope as qk
    assert e._QKROPE_MARK == qk._MARK


def _bare_helper(monkeypatch):
    """Start from diffusers' own QKV helper and an empty fused-helper state, whatever earlier tests left wrapped."""
    import inspect

    from core.inference import diffusion_qwenimage21_fused as q21f

    e.uninstall()
    monkeypatch.setattr(q21f, "_STATE", {})
    monkeypatch.setattr(
        qmod, "_qwenimage21_prepare_qkv", inspect.unwrap(qmod._qwenimage21_prepare_qkv)
    )
    return qmod._qwenimage21_prepare_qkv


@pytest.mark.parametrize("eager_first", [True, False])
def test_a_qkrope_claimed_attention_never_stacks_the_eager_prologue(eager_first, monkeypatch):
    """A deferred load installs this step, its background compile then the Q/K-RoPE fusion; a later eager load in the
    same process installs this step over it. In either wrapping order an attention the fusion claims runs only its
    kernel; an unclaimed one keeps this one."""
    from core.inference import diffusion_qwenimage21_fused as q21f
    from core.inference import diffusion_qwenimage21_qkrope as qk

    stock = _bare_helper(monkeypatch)
    inp = _valid(_inputs())
    ref = _render(_model(), inp)
    took = {"qkrope": 0, "eager": 0}

    def eager_kernel(x, norm, freqs):
        took["eager"] += 1
        return None  # the stock pair runs: same values

    def qk_kernel(*args):
        took["qkrope"] += 1
        return None  # the helper's stock body runs: same values

    monkeypatch.setattr(e, "_norm_rope", eager_kernel)
    monkeypatch.setattr(qk, "prepare", qk_kernel)
    monkeypatch.setattr(qk, "wants", lambda attn, hs, rope: bool(attn.__dict__.get(qk._MARK)))
    try:
        if eager_first:
            assert e.install()
            assert q21f._patch_prepare(None, "qkrope")
        else:
            assert q21f._patch_prepare(None, "qkrope")
            assert e.install()
        m = _model()
        assert e.install_for_pipe(types.SimpleNamespace(transformer = m))
        attns = qk._attention_modules(m)
        assert len(attns) == 2
        for attn in attns:
            attn.__dict__[qk._MARK] = True
        got = _render(m, inp)
        for a, b in zip(ref, got):
            torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-5)
        assert took["qkrope"] > 0 and took["eager"] == 0
        attns[0].__dict__.pop(qk._MARK)
        took.update(qkrope = 0, eager = 0)
        _render(m, inp)
        assert took["qkrope"] > 0 and took["eager"] > 0
    finally:
        # undo outermost first
        undo = [e.uninstall, lambda: q21f.release_prepare("qkrope")]
        for fn in undo if not eager_first else reversed(undo):
            fn()
        with q21f._LOCK:
            q21f._restore_prepare()
    assert qmod._qwenimage21_prepare_qkv is stock


def test_a_later_load_does_not_rewrap_under_the_fused_qkv_helper(monkeypatch):
    """The fused-QKV helper wrapped ours (a background compile): the next load's install finds ours in the
    chain and wraps nothing; uninstall from under the other wrapper leaves both in place."""
    from core.inference import diffusion_qwenimage21_fused as q21f

    stock = _bare_helper(monkeypatch)
    try:
        assert e.install()
        assert q21f._patch_prepare(None, "qkrope")
        outer = qmod._qwenimage21_prepare_qkv
        assert e.install_for_pipe(types.SimpleNamespace(transformer = _model()))
        assert qmod._qwenimage21_prepare_qkv is outer
        e.uninstall()
        assert qmod._qwenimage21_prepare_qkv is outer
    finally:
        q21f.release_prepare("qkrope")
        e.uninstall()
        with q21f._LOCK:
            q21f._restore_prepare()
    assert qmod._qwenimage21_prepare_qkv is stock


def test_ours_over_the_fused_qkv_helper_never_poses_as_it_and_unwinds_after_its_teardown(
    monkeypatch,
):
    """Ours wrapping the fused-QKV helper copies none of its markers (else the helper would take ours for itself),
    and a helper torn down while ours sat on it is dropped with ours, back to the stock helper."""
    from core.inference import diffusion_qwenimage21_fused as q21f

    stock = _bare_helper(monkeypatch)
    try:
        assert q21f._patch_prepare(None, "qkrope")
        fused = qmod._qwenimage21_prepare_qkv
        assert e.install()
        ours = qmod._qwenimage21_prepare_qkv
        assert ours is not fused and ours.__wrapped__ is fused
        assert not getattr(ours, "__unsloth_q21_fused__", False)
        q21f.release_prepare("qkrope")  # torn down under ours: it cannot remove itself
        assert qmod._qwenimage21_prepare_qkv is ours
        e.uninstall()
        assert qmod._qwenimage21_prepare_qkv is stock
    finally:
        e.uninstall()
        q21f.release_prepare("qkrope")
        with q21f._LOCK:
            q21f._restore_prepare()
    assert qmod._qwenimage21_prepare_qkv is stock


def test_a_second_fused_owner_under_ours_never_rewraps_nor_drops_the_first(monkeypatch):
    """Fused helper, ours on it, then another fused owner: it finds its helper in the chain, wraps nothing and keeps
    both owners, so one release leaves the helper live; the last release tears it down and ours stops calling it."""
    from core.inference import diffusion_qwenimage21_fused as q21f

    stock = _bare_helper(monkeypatch)
    try:
        assert q21f._patch_prepare(None, "fused")
        fused = qmod._qwenimage21_prepare_qkv
        assert e.install()
        ours = qmod._qwenimage21_prepare_qkv
        assert q21f._patch_prepare(None, "qkrope")
        assert qmod._qwenimage21_prepare_qkv is ours
        assert q21f._STATE["owners"] == {"fused", "qkrope"} and q21f._STATE["installed"] is fused
        q21f.release_prepare("qkrope")
        assert q21f._STATE.get("installed") is fused and e._live_stock(fused) is fused
        q21f.release_prepare("fused")
        assert e._live_stock(fused) is stock  # ours' fallback now skips the torn-down helper
    finally:
        e.uninstall()
        for owner in ("fused", "qkrope"):
            q21f.release_prepare(owner)
        with q21f._LOCK:
            q21f._restore_prepare()
    assert qmod._qwenimage21_prepare_qkv is stock


def test_the_load_site_installs_before_tp2_placement():
    """Studio's order on an eager TP-2 load: this step at the load site, then TP-2 placement, whose shard copies
    carry the per-attention state set here (shard_attentions covers a later set_state / demote)."""
    import inspect

    from core.inference import diffusion

    src = inspect.getsource(diffusion)
    site = src.index("q21_eager(pipe, logger)")
    place = src.index("_tp2_place(", site)
    engage = src.index("_tp2_engage(", site)
    assert site < min(place, engage)
    assert src.count("q21_eager(pipe, logger)") == 1
