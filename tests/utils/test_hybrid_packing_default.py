# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import inspect
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import unsloth.utils.packing as packing_module
from unsloth.utils.packing import patch_hybrid_linear_attention_varlen

ENV = "UNSLOTH_EXPERIMENTAL_HYBRID_PACKING"


def _segments(T, seq_idx):
    if seq_idx is None:
        return [(0, T)]
    ids = seq_idx.reshape(-1)
    cuts = (torch.nonzero(ids[1:] != ids[:-1]).flatten() + 1).tolist()
    bounds = [0] + cuts + [T]
    return list(zip(bounds[:-1], bounds[1:]))


def conv_exact(
    x,
    weight,
    bias = None,
    activation = None,
    seq_idx = None,
    **kwargs,
):
    import torch.nn.functional as F

    outs = []
    for s, e in _segments(x.shape[-1], seq_idx):
        seg = x[:, :, s:e]
        y = F.conv1d(
            seg, weight.unsqueeze(1), bias, padding = weight.shape[-1] - 1, groups = x.shape[1]
        )
        outs.append(y[:, :, : e - s])
    out = torch.cat(outs, dim = -1)
    return F.silu(out) if activation else out


def conv_leaky(
    x,
    weight,
    bias = None,
    activation = None,
    seq_idx = None,
    **kwargs,
):
    # Names seq_idx (passes the static check) but ignores it.
    return conv_exact(x, weight, bias, activation, None)


def scan_exact(
    x,
    cu_seqlens = None,
    **kwargs,
):
    T = x.shape[1]
    starts = set(cu_seqlens.tolist()[:-1]) if cu_seqlens is not None else {0}
    out, state = [], torch.zeros_like(x[:, 0])
    for t in range(T):
        if t in starts:
            state = torch.zeros_like(state)
        state = 0.7 * state + x[:, t]
        out.append(state)
    return torch.stack(out, dim = 1)


def scan_leaky(
    x,
    cu_seqlens = None,
    **kwargs,
):
    return scan_exact(x, None)


class FakeGatedDeltaNet(torch.nn.Module):
    """transformers < 5.16 shape: instance kernels, the conv called with seq_idx=None."""

    def __init__(
        self,
        conv = conv_exact,
        scan = scan_exact,
        hidden = 8,
        width = 4,
    ):
        super().__init__()
        if hidden is not None:
            self.hidden_size = hidden
        self.conv1d = torch.nn.Conv1d(8, 8, width, groups = 8, bias = False)
        self.causal_conv1d_fn = conv
        self.chunk_gated_delta_rule = scan

    def forward(
        self,
        hidden_states,
        cache_params = None,
        attention_mask = None,
    ):
        x = hidden_states.transpose(1, 2)
        x = self.causal_conv1d_fn(
            x = x, weight = self.conv1d.weight.squeeze(1), bias = None, activation = "silu", seq_idx = None
        )
        return self.chunk_gated_delta_rule(x.transpose(1, 2), cu_seqlens = None)


class FakeHybrid(torch.nn.Module):
    def __init__(self, mixer):
        super().__init__()
        layers = ["linear_attention", "full_attention"]
        # PEFT 0.18 reads a config through to_dict.
        self.config = SimpleNamespace(layer_types = layers, to_dict = lambda: {"layer_types": layers})
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(32, 8)
        self.linear_attn = mixer

    def forward(
        self,
        input_ids = None,
        position_ids = None,
        packed_seq_lengths = None,
        use_cache = None,
        **kw,
    ):
        return self.linear_attn(self.embed(input_ids))


@pytest.fixture(autouse = True)
def _fresh_warnings(monkeypatch):
    packing_module._HYBRID_WARNED.clear()
    monkeypatch.setattr(packing_module, "_auto_hybrid_device_ok", lambda module: True)
    yield
    packing_module._HYBRID_WARNED.clear()


def _untouched(model, conv, scan):
    mixer = model.linear_attn
    return (
        mixer.causal_conv1d_fn is conv
        and mixer.chunk_gated_delta_rule is scan
        and "forward" not in mixer.__dict__
        and not getattr(mixer, "_unsloth_varlen_wrapped", False)
        and not getattr(model, "_unsloth_varlen_forward_wrapped", False)
    )


@pytest.mark.parametrize(
    "value,mode",
    [
        (None, "auto"),
        ("", "auto"),
        ("maybe", "auto"),
        ("1", "on"),
        ("TRUE", "on"),
        ("yes", "on"),
        ("on", "on"),
        ("0", "off"),
        ("false", "off"),
        ("No", "off"),
        (" off ", "off"),
    ],
)
def test_mode_parsing(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv(ENV, raising = False)
    else:
        monkeypatch.setenv(ENV, value)
    assert packing_module._hybrid_packing_mode() == mode
    assert packing_module._hybrid_packing_enabled() is (mode == "on")


def test_default_packs_exact_gated_delta(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    model = FakeHybrid(FakeGatedDeltaNet())
    rng = torch.get_rng_state()
    assert patch_hybrid_linear_attention_varlen(model) is True
    assert torch.equal(rng, torch.get_rng_state())  # the probe uses its own generator
    assert not packing_module._HYBRID_WARNED
    ids = torch.randint(0, 32, (1, 9), generator = torch.Generator().manual_seed(1))
    lengths = [4, 1, 4]
    packed = model(
        input_ids = ids, packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32), use_cache = False
    )
    assert model._unsloth_varlen_handshake_done
    alone = torch.cat(
        [model(input_ids = ids[:, s : s + n]) for s, n in zip((0, 4, 5), lengths)], dim = 1
    )
    torch.testing.assert_close(packed, alone)
    plain = model(input_ids = ids, use_cache = True)
    assert not torch.allclose(plain, packed)


@pytest.mark.parametrize("value", ["0", "false", "no", "off"])
def test_kill_switch_keeps_padded_path(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    model = FakeHybrid(FakeGatedDeltaNet())
    assert patch_hybrid_linear_attention_varlen(model) is False
    assert _untouched(model, conv_exact, scan_exact)


@pytest.mark.parametrize("mode", [None, "1"])
@pytest.mark.parametrize("conv,scan", [(conv_leaky, scan_exact), (conv_exact, scan_leaky)])
def test_probe_rejects_a_leaky_kernel_and_rolls_back(monkeypatch, caplog, mode, conv, scan):
    if mode is None:
        monkeypatch.delenv(ENV, raising = False)
    else:
        monkeypatch.setenv(ENV, mode)
    model = FakeHybrid(FakeGatedDeltaNet(conv = conv, scan = scan))
    with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
        assert patch_hybrid_linear_attention_varlen(model) is False
    assert "exactness probe" in caplog.text and "differs" in caplog.text
    assert _untouched(model, conv, scan)


def test_a_failed_probe_restores_the_modeling_namespace(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)

    def create_causal_mask(*args, **kwargs):
        return None

    monkeypatch.setattr(
        sys.modules[__name__], "create_causal_mask", create_causal_mask, raising = False
    )
    model = FakeHybrid(FakeGatedDeltaNet(conv = conv_leaky))
    assert patch_hybrid_linear_attention_varlen(model) is False
    assert sys.modules[__name__].create_causal_mask is create_causal_mask


class DropoutGatedDeltaNet(FakeGatedDeltaNet):
    """Input dropout makes the packed and per-document passes differ in train mode."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dropout = torch.nn.Dropout(0.5)

    def forward(
        self,
        hidden_states,
        cache_params = None,
        attention_mask = None,
    ):
        return super().forward(self.dropout(hidden_states), cache_params, attention_mask)


def test_probe_runs_in_eval_mode_and_keeps_the_rng(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    mixer = DropoutGatedDeltaNet()
    model = FakeHybrid(mixer)
    model.train()
    rng = torch.get_rng_state()
    assert patch_hybrid_linear_attention_varlen(model) is True
    assert torch.equal(rng, torch.get_rng_state())
    assert mixer.training and mixer.dropout.training


class SideStateLinear(torch.nn.Module):
    """Mimics Int4PackedLinear: train() caches the mode outside the training flag."""

    def __init__(self):
        super().__init__()
        self.cached_training = False

    def train(self, mode = True):
        self.cached_training = bool(mode)
        return super().train(mode)

    def forward(self, x):
        return x


class SideStateGatedDeltaNet(FakeGatedDeltaNet):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.proj = SideStateLinear()

    def forward(
        self,
        hidden_states,
        cache_params = None,
        attention_mask = None,
    ):
        return super().forward(self.proj(hidden_states), cache_params, attention_mask)


@pytest.mark.parametrize("conv,accepted", [(conv_exact, True), (conv_leaky, False)])
def test_probe_restores_train_side_state_on_every_exit(monkeypatch, conv, accepted):
    monkeypatch.delenv(ENV, raising = False)
    mixer = SideStateGatedDeltaNet(conv = conv)
    model = FakeHybrid(mixer)
    model.train()
    assert mixer.proj.cached_training is True
    assert patch_hybrid_linear_attention_varlen(model) is accepted
    assert mixer.proj.training is True
    # The mode-synced state must follow the restored flag, accepted or rejected.
    assert mixer.proj.cached_training is True


def test_probe_failure_to_run_is_a_rejection(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising = False)

    def conv_raises(
        x,
        weight,
        bias = None,
        activation = None,
        seq_idx = None,
        **kwargs,
    ):
        raise RuntimeError("kernel exploded")

    model = FakeHybrid(FakeGatedDeltaNet(conv = conv_raises))
    with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
        assert patch_hybrid_linear_attention_varlen(model) is False
    assert "kernel exploded" in caplog.text
    assert _untouched(model, conv_raises, scan_exact)


def test_probe_requires_dispatch(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising = False)

    class BypassGatedDeltaNet(FakeGatedDeltaNet):
        def forward(
            self,
            hidden_states,
            cache_params = None,
            attention_mask = None,
        ):
            return conv_exact(
                hidden_states.transpose(1, 2), self.conv1d.weight.squeeze(1)
            ).transpose(1, 2)

    mixer = BypassGatedDeltaNet()
    model = FakeHybrid(mixer)
    with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
        assert patch_hybrid_linear_attention_varlen(model) is False
    assert "not dispatched" in caplog.text


def test_default_needs_a_probeable_mixer(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising = False)
    model = FakeHybrid(FakeGatedDeltaNet(hidden = None))
    with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
        assert patch_hybrid_linear_attention_varlen(model) is False
    assert "probe" in caplog.text
    assert _untouched(model, conv_exact, scan_exact)
    monkeypatch.setenv(ENV, "1")
    assert patch_hybrid_linear_attention_varlen(FakeHybrid(FakeGatedDeltaNet(hidden = None))) is True


def test_default_rejects_torch_fallback(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)

    def torch_chunk_gated_delta_rule(
        x,
        cu_seqlens = None,
        **kwargs,
    ):
        return scan_exact(x, cu_seqlens)

    model = FakeHybrid(FakeGatedDeltaNet(scan = torch_chunk_gated_delta_rule))
    assert patch_hybrid_linear_attention_varlen(model) is False


# transformers >= 5.16: forward(**kwargs) splats into module-level hub kernels.


def _hub_wrapped(torch_function, implementation):
    applicable_params = tuple(inspect.signature(implementation).parameters)

    @functools.wraps(torch_function)
    def wrapped(*args, **kwargs):
        if implementation is None:
            return torch_function(*args, **kwargs)
        kwargs = {k: v for k, v in kwargs.items() if k in applicable_params}
        return implementation(*args, **kwargs)

    return wrapped


def _zoo_style_dispatch(torch_function, name_seq_idx = True):
    # Mimics unsloth-zoo's _make_hub_dispatch: marked, with its own signature.
    if name_seq_idx:

        @functools.wraps(torch_function)
        def causal_conv1d_fn(
            hidden_states,
            weight,
            bias = None,
            activation = None,
            seq_idx = None,
            **kwargs,
        ):
            return conv_exact(hidden_states, weight, bias, activation, seq_idx)
    else:

        @functools.wraps(torch_function)
        def causal_conv1d_fn(
            hidden_states,
            weight,
            bias = None,
            activation = None,
            **kwargs,
        ):
            return conv_exact(hidden_states, weight, bias, activation)

    causal_conv1d_fn._unsloth_triton_causal_conv1d = True
    causal_conv1d_fn.__signature__ = inspect.signature(causal_conv1d_fn, follow_wrapped = False)
    return causal_conv1d_fn


def scan_fast(
    x,
    cu_seqlens = None,
    **kwargs,
):
    return scan_exact(x, cu_seqlens)


def _kwargs_model(name, conv_impl):
    modeling = types.ModuleType(name)
    _install_kwargs_mixer(modeling.__dict__, conv_impl)
    modeling.FakeKwargsGatedDeltaNet.__module__ = name
    sys.modules[name] = modeling
    return FakeHybrid(modeling.FakeKwargsGatedDeltaNet())


def _install_kwargs_mixer(
    namespace,
    conv_impl,
    scan_impl = scan_fast,
):
    def conv_ref(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        **kwargs,
    ):
        return conv_exact(hidden_states, weight, bias, activation)

    def scan_ref(x, **kwargs):
        return scan_exact(x)

    impl = conv_impl(conv_ref)
    namespace["causal_conv1d_fn"] = _hub_wrapped(impl, impl)
    namespace["torch_chunk_gated_delta_rule"] = _hub_wrapped(scan_ref, scan_impl)
    exec(
        "import torch\n"
        "class FakeKwargsGatedDeltaNet(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.hidden_size = 8\n"
        "        self.conv1d = torch.nn.Conv1d(8, 8, 4, groups = 8, bias = False)\n"
        "    def forward(self, hidden_states, cache_params = None, attention_mask = None, **kwargs):\n"
        "        x = causal_conv1d_fn(hidden_states.transpose(1, 2), self.conv1d.weight.squeeze(1), None,\n"
        "                             activation = 'silu', **kwargs).transpose(1, 2)\n"
        "        return torch_chunk_gated_delta_rule(x, cu_seqlens = kwargs.pop('cu_seq_lens_q', None), **kwargs)\n",
        namespace,
    )


@pytest.mark.parametrize("mode", [None, "1"])
def test_zoo_triton_conv_is_accepted(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv(ENV, raising = False)
    else:
        monkeypatch.setenv(ENV, mode)
    name = "fake_modeling_zoo_conv_gdn"
    try:
        model = _kwargs_model(name, _zoo_style_dispatch)
        assert patch_hybrid_linear_attention_varlen(model) is True
        ids = torch.randint(0, 32, (1, 9), generator = torch.Generator().manual_seed(2))
        packed = model(
            input_ids = ids,
            packed_seq_lengths = torch.tensor([4, 1, 4], dtype = torch.int32),
            use_cache = False,
        )
        alone = torch.cat(
            [model(input_ids = ids[:, s:e]) for s, e in ((0, 4), (4, 5), (5, 9))], dim = 1
        )
        torch.testing.assert_close(packed, alone)
        assert model.linear_attn._unsloth_varlen_kwargs_hit
    finally:
        sys.modules.pop(name, None)


def _kernels_func(func, zoo = False):
    # `kernels` installed: hub functions are Func() modules whose class forward holds the closure.
    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    layer = Func()
    if zoo:

        class Func(type(layer)):
            def forward(self, *args, **kwargs):
                return super().forward(*args, **kwargs)

        layer.__class__ = Func
        layer._unsloth_triton_causal_conv1d = True
    return layer


def test_kernels_hub_func_modules_are_accepted(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    name = "fake_modeling_kernels_func_gdn"
    try:
        model = _kwargs_model(name, _zoo_style_dispatch)
        modeling = sys.modules[name]
        modeling.causal_conv1d_fn = _kernels_func(modeling.causal_conv1d_fn, zoo = True)
        modeling.torch_chunk_gated_delta_rule = _kernels_func(modeling.torch_chunk_gated_delta_rule)
        assert patch_hybrid_linear_attention_varlen(model) is True
        ids = torch.randint(0, 32, (1, 9), generator = torch.Generator().manual_seed(2))
        packed = model(
            input_ids = ids,
            packed_seq_lengths = torch.tensor([4, 1, 4], dtype = torch.int32),
            use_cache = False,
        )
        alone = torch.cat(
            [model(input_ids = ids[:, s:e]) for s, e in ((0, 4), (4, 5), (5, 9))], dim = 1
        )
        torch.testing.assert_close(packed, alone)
        assert model.linear_attn._unsloth_varlen_kwargs_hit
    finally:
        sys.modules.pop(name, None)


def test_zoo_triton_conv_without_seq_idx_is_rejected(monkeypatch, caplog):
    # An older unsloth-zoo dispatch (marked, no seq_idx) would be filtered by the hub wrapper.
    monkeypatch.delenv(ENV, raising = False)
    name = "fake_modeling_zoo_conv_old"
    try:
        model = _kwargs_model(name, functools.partial(_zoo_style_dispatch, name_seq_idx = False))
        with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
            assert patch_hybrid_linear_attention_varlen(model) is False
        assert "causal_conv1d_fn" in caplog.text
    finally:
        sys.modules.pop(name, None)


def test_unmarked_torch_conv_is_rejected(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising = False)
    name = "fake_modeling_torch_conv"
    try:
        model = _kwargs_model(name, lambda fn: fn)
        with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
            assert patch_hybrid_linear_attention_varlen(model) is False
        assert "has no accelerated kernel" in caplog.text
    finally:
        sys.modules.pop(name, None)


def test_real_zoo_dispatch_is_recognised():
    gcc = pytest.importorskip("unsloth_zoo.temporary_patches.gdn_causal_conv1d")
    if "seq_idx" not in inspect.signature(gcc._legacy_causal_conv1d_fn).parameters:
        pytest.skip("unsloth-zoo without the seq_idx Triton conv")

    def causal_conv1d_fn(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        **kwargs,
    ):
        return hidden_states

    assert packing_module._is_unsloth_seq_idx_conv(gcc._make_hub_dispatch(causal_conv1d_fn))
    assert packing_module._is_unsloth_seq_idx_conv(gcc._legacy_causal_conv1d_fn)
    assert not packing_module._is_unsloth_seq_idx_conv(causal_conv1d_fn)


def test_default_on_is_cuda_only(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.undo()  # the real device check
    monkeypatch.delenv(ENV, raising = False)
    mixer = FakeGatedDeltaNet()
    assert not packing_module._auto_hybrid_device_ok(mixer)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert not packing_module._auto_hybrid_device_ok(mixer)
    monkeypatch.setattr(torch.version, "hip", None)
    model = FakeHybrid(mixer)
    with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
        assert patch_hybrid_linear_attention_varlen(model) is False
    assert "default-on only on CUDA" in caplog.text
    assert _untouched(model, conv_exact, scan_exact)
    monkeypatch.setenv(ENV, "1")
    assert patch_hybrid_linear_attention_varlen(FakeHybrid(FakeGatedDeltaNet())) is True


def test_opt_in_records_the_device_outside_the_default_on_set(monkeypatch):
    monkeypatch.undo()  # the real device check
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(torch.version, "hip", None)
    cpu_model = FakeHybrid(FakeGatedDeltaNet())
    assert patch_hybrid_linear_attention_varlen(cpu_model) is True
    assert packing_module.hybrid_packing_opt_in_device(cpu_model) == "cpu"
    monkeypatch.setattr(torch.version, "hip", "6.4")
    rocm_model = FakeHybrid(FakeGatedDeltaNet())
    assert patch_hybrid_linear_attention_varlen(rocm_model) is True
    assert packing_module.hybrid_packing_opt_in_device(rocm_model) == "ROCm"


def test_default_on_device_records_no_opt_in(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    model = FakeHybrid(FakeGatedDeltaNet())
    assert patch_hybrid_linear_attention_varlen(model) is True
    assert packing_module.hybrid_packing_opt_in_device(model) is None
    assert packing_module.hybrid_packing_opt_in_device(object()) is None


def test_default_on_is_cuda_only_for_kwargs_mixers(monkeypatch, caplog):
    # transformers 5.16+ kwargs-mode Qwen mixers leave gated_delta_modules; default must cover them.
    monkeypatch.undo()
    monkeypatch.delenv(ENV, raising = False)
    name = "fake_modeling_kwargs_cpu_gdn"
    try:
        model = _kwargs_model(name, _zoo_style_dispatch)
        with caplog.at_level(logging.WARNING, logger = "unsloth.hybrid_packing"):
            assert patch_hybrid_linear_attention_varlen(model) is False
        assert "only on CUDA" in caplog.text
        monkeypatch.setenv(ENV, "1")
        assert (
            patch_hybrid_linear_attention_varlen(_kwargs_model(name, _zoo_style_dispatch)) is True
        )
    finally:
        sys.modules.pop(name, None)


def test_engagement_counters(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    stats = dict(packing_module.HYBRID_PACKING_STATS)
    assert patch_hybrid_linear_attention_varlen(FakeHybrid(FakeGatedDeltaNet())) is True
    assert (
        patch_hybrid_linear_attention_varlen(FakeHybrid(FakeGatedDeltaNet(conv = conv_leaky)))
        is False
    )
    now = packing_module.HYBRID_PACKING_STATS
    assert now["probe_runs"] == stats["probe_runs"] + 2
    assert now["probe_passed"] == stats["probe_passed"] + 1
    assert now["probe_failed"] == stats["probe_failed"] + 1
    assert now["patched"] == stats["patched"] + 1


def test_hub_kernel_behind_compile_disable_wrapper(monkeypatch):
    # The gate must look through torch_compiler_disable_unless_decode to the hub closure.
    monkeypatch.delenv(ENV, raising = False)
    name = "fake_unsloth_compiled_module_gdn"

    def disable_unless_decode(func):
        @functools.wraps(func)
        def forward(*args, **kwargs):
            return func(*args, **kwargs)

        forward._unsloth_undisabled = func
        return forward

    try:
        model = _kwargs_model(name, _zoo_style_dispatch)
        modeling = sys.modules[name]
        modeling.torch_chunk_gated_delta_rule = disable_unless_decode(
            modeling.torch_chunk_gated_delta_rule
        )
        assert "implementation" in packing_module._hub_closure(
            modeling.torch_chunk_gated_delta_rule
        )
        assert patch_hybrid_linear_attention_varlen(model) is True
    finally:
        sys.modules.pop(name, None)


def test_boundaries_follow_the_call_onto_its_device():
    varlen = (
        torch.tensor([0, 4, 9], dtype = torch.int32),
        torch.tensor([[0] * 4 + [1] * 5], dtype = torch.int32),
    )
    x = torch.empty(1, 8, 9, device = "meta")
    cu, seq_idx = packing_module._varlen_on(varlen, (), {"x": x})
    assert cu.device.type == "meta" and seq_idx.device.type == "meta"
    assert packing_module._varlen_on(varlen, (torch.zeros(1, 8, 9),), {}) is varlen


def test_a_stale_stash_never_reaches_a_call_of_another_length(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    model = FakeHybrid(FakeGatedDeltaNet())
    assert patch_hybrid_linear_attention_varlen(model) is True
    ids = torch.randint(0, 32, (1, 9), generator = torch.Generator().manual_seed(2))
    model(
        input_ids = ids,
        packed_seq_lengths = torch.tensor([4, 1, 4], dtype = torch.int32),
        use_cache = False,
    )
    mixer = model.linear_attn
    stale = mixer._unsloth_varlen
    hidden = model.embed(ids[:, :5])
    mixer._unsloth_varlen = None
    plain = mixer(hidden)
    mixer._unsloth_varlen = stale
    mixer._unsloth_varlen_conv_hit = mixer._unsloth_varlen_scan_hit = False
    torch.testing.assert_close(mixer(hidden), plain)
    assert not mixer._unsloth_varlen_conv_hit and not mixer._unsloth_varlen_scan_hit


def test_boundary_check_holds_after_a_dynamic_recompile():
    # Traced, `total in (dim, dim)` was False after a dynamic-shape recompile.
    seen = []

    def check(seq_idx, x):
        seen.append(packing_module._varlen_seq_idx_applies(seq_idx, (x,), {}))
        return x + 1

    seq_idx = torch.zeros(1, 300, dtype = torch.int32)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(check, backend = "eager")
        compiled(seq_idx, torch.zeros(1, 300, 8))
        compiled(seq_idx, torch.zeros(1, 8, 300))  # causal_conv1d_fn: (batch, dim, seqlen)
    finally:
        torch._dynamo.reset()
    assert seen == [True, True]


@pytest.mark.parametrize("folds", [True, False])
def test_a_packed_mixer_runs_outside_a_compiled_block(monkeypatch, folds):
    # On torch 2.10/2.11, traced transformers hub wrappers run a torch reference ignoring seq_idx/cu_seqlens.
    monkeypatch.setattr(packing_module, "_FOLDS_IS_EXPORTING", [folds])
    traced = []

    class Mixer(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            traced.append(torch.compiler.is_compiling())
            return hidden_states * 2

    mixer = Mixer()
    packing_module._wrap_kwargs_mixer_forward(mixer)
    mixer._unsloth_varlen = (
        torch.tensor([0, 4, 9], dtype = torch.int32),
        torch.tensor([[0] * 4 + [1] * 5], dtype = torch.int32),
    )
    hidden = torch.randn(1, 9, 8)
    torch._dynamo.reset()
    try:
        block = torch.compile(lambda h: mixer(h), backend = "eager")
        block(hidden)
        mixer._unsloth_varlen = None
        block(hidden)
    finally:
        torch._dynamo.reset()
    assert traced == ([False, True] if folds else [True, True])


def test_is_exporting_fold_probe_matches_this_torch():
    from packaging.version import Version
    folds = packing_module._dynamo_folds_is_exporting()
    assert folds == (Version(torch.__version__.split("+")[0]).release[:2] in ((2, 10), (2, 11)))


def test_probes_and_block_adapters_match_the_namespace_dynamo_reads(monkeypatch):
    # Unsloth's compiled modules import __name__ from the modeling module, so Dynamo reads globals from it.
    from unsloth.models import _block_compile as block

    monkeypatch.delenv(ENV, raising = False)
    names = (
        "fake_alias.fla.ops.gated_delta_rule.chunk",
        "fake_modeling_kwargs_alias_gdn",
        "fake_unsloth_compiled_module_alias_gdn",
    )
    fla, modeling, compiled = (types.ModuleType(n) for n in names)

    def chunk_gated_delta_rule(
        x,
        cu_seqlens = None,
        **kwargs,
    ):
        return scan_exact(x, cu_seqlens)

    fla.chunk_gated_delta_rule = chunk_gated_delta_rule
    compiled.__name__ = modeling.__name__
    for module in (modeling, compiled):
        _install_kwargs_mixer(vars(module), _zoo_style_dispatch, scan_impl = chunk_gated_delta_rule)
    for n, module in zip(names, (fla, modeling, compiled)):
        monkeypatch.setitem(sys.modules, n, module)
    model = FakeHybrid(compiled.FakeKwargsGatedDeltaNet())
    assert patch_hybrid_linear_attention_varlen(model) is True
    # Route only these modules: routing a real fla import would outlive this test.
    monkeypatch.setattr(block, "sys", SimpleNamespace(modules = {n: sys.modules[n] for n in names}))
    block._route_fla_kernel()
    block._route_causal_conv(model.linear_attn)
    for kernel in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        probe = vars(compiled)[kernel]
        assert vars(modeling)[kernel] is probe, kernel
        assert probe._unsloth_varlen_probe_of is not None, kernel
        assert getattr(probe.__kwdefaults__["_fn"], "_unsloth_block_adapter", False), kernel


def test_a_failed_probe_restores_the_mirrored_alias_namespace(monkeypatch):
    # A failed probe must roll back both the stale compiled module and the modeling module it mirrors into.
    monkeypatch.delenv(ENV, raising = False)
    names = (
        "fake_modeling_rollback_gdn",
        "fake_other_family_modeling",
        "fake_unsloth_compiled_module_stale",
    )
    modeling, other, stale = (types.ModuleType(n) for n in names)
    for module in (modeling, other, stale):
        _install_kwargs_mixer(vars(module), _zoo_style_dispatch)
    stale.__name__ = other.__name__
    modeling.FakeKwargsGatedDeltaNet.__module__ = modeling.__name__
    for n, module in zip(names, (modeling, other, stale)):
        monkeypatch.setitem(sys.modules, n, module)
    before = {
        n: {k: vars(m)[k] for k in packing_module._KWARGS_KERNELS if k in vars(m)}
        for n, m in zip(names, (modeling, other, stale))
    }
    monkeypatch.setattr(packing_module, "_hybrid_exactness_probe", lambda target: "forced failure")
    assert (
        patch_hybrid_linear_attention_varlen(FakeHybrid(modeling.FakeKwargsGatedDeltaNet()))
        is False
    )
    for n, m in zip(names, (modeling, other, stale)):
        for k, fn in before[n].items():
            assert vars(m)[k] is fn, (n, k)


@pytest.mark.parametrize("varlen", [True, False])
def test_rocm_default_on_follows_the_varlen_self_check(monkeypatch, varlen):
    from unsloth.utils import hf_packed_attention as hpa

    monkeypatch.undo()
    mixer = FakeGatedDeltaNet()
    monkeypatch.setattr(
        mixer, "parameters", lambda: iter([types.SimpleNamespace(device = torch.device("cuda", 0))])
    )
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(hpa, "_torch_varlen", lambda device: (lambda *a: None) if varlen else None)
    assert packing_module._auto_hybrid_device_ok(mixer) is varlen
    assert packing_module._hybrid_opt_in_device([mixer]) == (None if varlen else "ROCm")
    monkeypatch.setattr(torch.version, "hip", None)
    assert packing_module._auto_hybrid_device_ok(mixer)


class _CheckpointedHybrid(FakeHybrid):
    def __init__(self, mixer, reentrant):
        super().__init__(mixer)
        self.proj = torch.nn.Linear(8, 8)
        self.reentrant = reentrant

    def forward(
        self,
        input_ids = None,
        **kw,
    ):
        from torch.utils.checkpoint import checkpoint

        hidden = self.proj(self.embed(input_ids))
        if torch.is_grad_enabled():
            return checkpoint(self.linear_attn, hidden, use_reentrant = self.reentrant)
        return self.linear_attn(hidden)


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("no_grad", ["no_grad", "inference_mode"])
def test_checkpoint_replay_keeps_boundaries_across_a_no_grad_forward(
    monkeypatch, no_grad, reentrant
):
    """GRPO runs no-grad forwards before backward; checkpoint replay must still see packed boundaries."""
    monkeypatch.delenv(ENV, raising = False)
    model = _CheckpointedHybrid(FakeGatedDeltaNet(), reentrant)
    assert patch_hybrid_linear_attention_varlen(model) is True
    ids = torch.randint(0, 32, (1, 8), generator = torch.Generator().manual_seed(3))
    lengths = torch.tensor([4, 4], dtype = torch.int32)
    seen = []

    def record(mixer, args):
        meta = mixer._unsloth_varlen
        seen.append(None if meta is None else meta[0].tolist())

    def grads(between):
        model.zero_grad()
        out = model(input_ids = ids, packed_seq_lengths = lengths, use_cache = False)
        between()
        out.square().sum().backward()
        return torch.cat([p.grad.flatten().clone() for p in model.proj.parameters()])

    def row_forward():
        with getattr(torch, no_grad)():
            model(input_ids = ids[:, :4], use_cache = False)

    expected = grads(lambda: None)
    with model.linear_attn.register_forward_pre_hook(record):
        got = grads(row_forward)
    assert seen == [[0, 4, 8], None, [0, 4, 8]]
    torch.testing.assert_close(got, expected, rtol = 0, atol = 0)
    model(input_ids = ids[:, :4], use_cache = False)
    assert model.linear_attn._unsloth_varlen is None


class ProjectedGatedDeltaNet(FakeGatedDeltaNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.in_proj = torch.nn.Linear(8, 8, bias = False)
        self.out_proj = torch.nn.Linear(8, 8, bias = False)

    def forward(
        self,
        hidden_states,
        cache_params = None,
        attention_mask = None,
    ):
        x = self.in_proj(hidden_states).transpose(1, 2)
        x = self.causal_conv1d_fn(
            x = x, weight = self.conv1d.weight.squeeze(1), bias = None, activation = "silu", seq_idx = None
        )
        return self.out_proj(self.chunk_gated_delta_rule(x.transpose(1, 2), cu_seqlens = None))


def _as_fsdp2_sharded_loading_leaves_it(
    model,
    rank = 0,
    world = 2,
):
    from unsloth.models import fsdp2_load

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            rows = module.weight.shape[0]
            start, stop = fsdp2_load._chunk_rows(rows, world, rank)
            weight = torch.nn.Parameter(module.weight.data[start:stop].clone(), requires_grad = False)
            setattr(
                weight,
                fsdp2_load._PRELOAD,
                {"shape": (rows, 8), "world": world, "rank": rank, "ranks": list(range(world))},
            )
            module.weight = weight
            module.register_forward_pre_hook(fsdp2_load._refuse_unsharded_forward)
    model.register_forward_pre_hook(fsdp2_load._refuse_unsharded_forward)
    return model


def test_model_from_fsdp2_sharded_loading_packs():
    model = _as_fsdp2_sharded_loading_leaves_it(FakeHybrid(ProjectedGatedDeltaNet()))
    held = [(m, m.weight, m.training) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    draws = torch.random.get_rng_state()
    assert patch_hybrid_linear_attention_varlen(model) is True
    now = [(m, m.weight, m.training) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    assert all(
        a[0] is b[0] and a[1] is b[1] and a[2] == b[2] for a, b in zip(held, now, strict = True)
    )
    assert torch.equal(draws, torch.random.get_rng_state())


@pytest.mark.parametrize("kernels", [{"conv": conv_leaky}, {"scan": scan_leaky}])
def test_leaky_kernels_are_still_found_after_fsdp2_sharded_loading(kernels):
    model = _as_fsdp2_sharded_loading_leaves_it(FakeHybrid(ProjectedGatedDeltaNet(**kernels)))
    assert patch_hybrid_linear_attention_varlen(model) is False
    assert type(model.linear_attn.in_proj) is torch.nn.Linear
    assert model.linear_attn.in_proj.weight.shape[0] == 4


def _sharded_model(**kernels):
    return _as_fsdp2_sharded_loading_leaves_it(FakeHybrid(ProjectedGatedDeltaNet(**kernels)))


def _tree(model):
    modules = {n: id(m) for n, m in model.named_modules(remove_duplicate = False)}
    return modules, {n: id(p) for n, p in model.named_parameters(remove_duplicate = False)}


def _out_of_memory_at(monkeypatch, call):
    made, skip_init = [], torch.nn.utils.skip_init

    def limited(*args, **kwargs):
        made.append(args)
        if len(made) == call:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return skip_init(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "skip_init", limited)
    return made


@pytest.mark.parametrize("call", [1, 2, 3])
def test_running_out_of_memory_mid_swap_puts_every_real_layer_back(monkeypatch, call):
    peft = pytest.importorskip("peft")
    model = _sharded_model()
    mixer = model.linear_attn
    mixer.gate = mixer.in_proj
    lora = peft.LoraConfig(r = 2, target_modules = ["in_proj", "out_proj"])
    peft.inject_adapter_in_model(lora, model)
    mixer.tied = torch.nn.Linear(8, 8, bias = False)
    mixer.tied.weight = mixer.in_proj.base_layer.weight
    before = _tree(model)
    made = _out_of_memory_at(monkeypatch, call)
    assert patch_hybrid_linear_attention_varlen(model) is False
    assert len(made) == call
    assert _tree(model) == before


def test_lora_wrapped_and_shared_layers_pack_and_come_back():
    peft = pytest.importorskip("peft")
    model = _sharded_model()
    model.linear_attn.gate = model.linear_attn.in_proj
    lora = peft.LoraConfig(r = 2, target_modules = ["in_proj", "out_proj"])
    peft.inject_adapter_in_model(lora, model)
    before = _tree(model)
    assert patch_hybrid_linear_attention_varlen(model) is True
    assert _tree(model) == before


class PackedLinear(torch.nn.Module):
    def __init__(self, tagged):
        super().__init__()
        self.in_features = self.out_features = 8
        self.weight_packed = torch.nn.Parameter(
            torch.zeros(4, 8, dtype = torch.uint8), requires_grad = False
        )
        tag = {"world": 2, "rank": 0, "ranks": [0, 1], "rows": (0, 4)}
        if tagged == "parameter":
            self.weight_packed._unsloth_fsdp2_preload = tag
        else:
            self._unsloth_fsdp2_ct_chunk = tag

    def forward(self, x):
        raise RuntimeError("holds a part of the rows")


@pytest.mark.parametrize("tagged", ["parameter", "module"])
@pytest.mark.parametrize("kernels, packs", [({}, True), ({"scan": scan_leaky}, False)])
def test_packed_formats_are_probed_with_whole_layers(tagged, kernels, packs):
    model = FakeHybrid(ProjectedGatedDeltaNet(**kernels))
    model.linear_attn.in_proj = packed = PackedLinear(tagged)
    assert patch_hybrid_linear_attention_varlen(model) is packs
    assert model.linear_attn.in_proj is packed


def test_every_rank_probes_with_the_same_weights(monkeypatch):
    drawn = []
    swap = packing_module._swap_sharded_linears

    def spy(module, swapped):
        swap(module, swapped)
        drawn.append([parent._modules[name].weight.clone() for parent, name, _ in swapped])

    monkeypatch.setattr(packing_module, "_swap_sharded_linears", spy)
    for rank in range(2):
        model = _as_fsdp2_sharded_loading_leaves_it(FakeHybrid(ProjectedGatedDeltaNet()), rank)
        torch.manual_seed(rank)
        assert patch_hybrid_linear_attention_varlen(model) is True
    assert len(drawn[0]) == 2 and all(torch.equal(a, b) for a, b in zip(*drawn, strict = True))


@pytest.fixture
def ranks(monkeypatch):
    from unsloth.models import _jit_checkpoint

    state = SimpleNamespace(votes = [], groups = [], other_fails = False, world = 2)
    dist = SimpleNamespace(
        get_world_size = lambda: state.world, new_group = lambda ranks, **kwargs: tuple(ranks)
    )

    def any_rank(dist, flag, group):
        state.votes.append(flag)
        state.groups.append(group)
        return flag or state.other_fails

    monkeypatch.setattr(_jit_checkpoint, "_world", lambda: dist)
    monkeypatch.setattr(_jit_checkpoint, "_any_rank", any_rank)
    return state


def test_a_rank_that_cannot_pack_makes_every_rank_pad(ranks):
    ranks.other_fails = True
    model = _sharded_model()
    mixer = model.linear_attn
    conv, scan = mixer.causal_conv1d_fn, mixer.chunk_gated_delta_rule
    assert patch_hybrid_linear_attention_varlen(model) is False
    assert ranks.votes == [False]
    assert _untouched(model, conv, scan)


def test_only_the_ranks_that_loaded_the_model_vote(ranks):
    patch_hybrid_linear_attention_varlen(_sharded_model())
    ranks.world = 4
    patch_hybrid_linear_attention_varlen(_sharded_model())
    assert ranks.groups == [None, (0, 1)]


def test_every_path_votes_once(monkeypatch, ranks):
    model = _sharded_model()
    assert patch_hybrid_linear_attention_varlen(model) is True
    assert patch_hybrid_linear_attention_varlen(model) is True
    assert ranks.votes == [False]

    ranks.votes.clear()
    assert patch_hybrid_linear_attention_varlen(_sharded_model(scan = scan_leaky)) is False
    monkeypatch.setenv(ENV, "0")
    assert patch_hybrid_linear_attention_varlen(_sharded_model()) is False
    monkeypatch.delenv(ENV)
    monkeypatch.setattr(packing_module, "_hybrid_varlen_kernels_available", lambda m: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        patch_hybrid_linear_attention_varlen(_sharded_model())
    assert ranks.votes == [True, True, True]


def test_without_sharded_loading_no_rank_votes(ranks):
    assert patch_hybrid_linear_attention_varlen(FakeHybrid(ProjectedGatedDeltaNet())) is True
    whole = _as_fsdp2_sharded_loading_leaves_it(FakeHybrid(ProjectedGatedDeltaNet()), world = 1)
    patch_hybrid_linear_attention_varlen(whole)
    assert ranks.votes == []


def test_layer_tag_goes_only_once_its_parameters_are_tagged():
    from unsloth.models import fsdp2_load

    layer = torch.nn.Linear(4, 8, bias = False)
    layer.weight = torch.nn.Parameter(torch.zeros(4, 4), requires_grad = False)
    layer.register_parameter("lost", torch.nn.Parameter(torch.zeros(3)))
    chunk = {"rows": (0, 4), "world": 2, "rank": 0, "ranks": [0, 1]}
    layer.__dict__[fsdp2_load._CT_CHUNK] = chunk
    for _ in range(2):
        with pytest.raises(RuntimeError, match = "lost the row tag"):
            fsdp2_load._tag_decompressed_chunks(layer)
    del layer.lost
    fsdp2_load._tag_decompressed_chunks(layer)
    assert layer.weight._unsloth_fsdp2_preload["shape"] == (8, 4)
    assert fsdp2_load._CT_CHUNK not in layer.__dict__


def test_every_layer_of_a_chain_packs_after_fsdp2_sharded_loading():
    chain = torch.nn.Sequential(*(ProjectedGatedDeltaNet() for _ in range(6)))
    model = FakeHybrid(chain)
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    whole = [m.weight for m in linears]
    _as_fsdp2_sharded_loading_leaves_it(model)
    assert patch_hybrid_linear_attention_varlen(model) is True

    for module in model.modules():  # as shard_model does
        module._forward_pre_hooks.clear()
    for linear, weight in zip(linears, whole, strict = True):
        linear.weight = weight
    ids = torch.randint(0, 32, (1, 9), generator = torch.Generator().manual_seed(0))
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 4]])
    with torch.no_grad():
        packed = model(input_ids = ids, position_ids = positions)
        assert all(m._unsloth_varlen_conv_hit and m._unsloth_varlen_scan_hit for m in chain)
        alone = [model(input_ids = part) for part in (ids[:, :4], ids[:, 4:])]
    torch.testing.assert_close(packed, torch.cat(alone, dim = 1))
