# SPDX-License-Identifier: AGPL-3.0-only
"""Mixed-generation multi-GPU hosts: the attention backend follows the device Q lives on, not
device 0, and homogeneous hosts never consult the per-device table."""

from types import SimpleNamespace

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.models import _utils as mu
from unsloth.utils import attention_dispatch as ad

AMPERE, TURING, PASCAL, HOPPER, B200, RTX50 = (8, 6), (7, 5), (6, 1), (9, 0), (10, 0), (12, 0)


def _cuda(index):
    return SimpleNamespace(type = "cuda", index = index)


def _table(
    monkeypatch,
    capabilities,
    flash = True,
    xformers = True,
    probe = lambda *a, **k: True,
):
    monkeypatch.setattr(ad, "HAS_FLASH_ATTENTION", flash)
    monkeypatch.setattr(ad, "HAS_XFORMERS", xformers)
    monkeypatch.setattr(ad, "_xformers_runs_on_device", probe)
    monkeypatch.setattr(ad, "_XFORMERS_PROBED", {})
    return ad._per_device_backends(capabilities)


@pytest.mark.parametrize(
    "capabilities",
    [(), (AMPERE,), (AMPERE, AMPERE), (TURING, TURING), (B200,) * 8, (AMPERE, HOPPER)],
)
def test_homogeneous_hosts_skip_the_table(monkeypatch, capabilities):
    assert _table(monkeypatch, capabilities) is None


def test_flash_is_kept_on_ampere_and_dropped_on_turing(monkeypatch):
    table = _table(monkeypatch, (AMPERE, TURING))
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    for backend in (ad.FLASH_DENSE, ad.FLASH_VARLEN):
        assert ad._backend_for_device(backend, _cuda(0)) == backend
        assert ad._backend_for_device(backend, _cuda(1)) == ad.SDPA


def test_turing_at_device_0_keeps_flash_off_and_sdpa_untouched(monkeypatch):
    # HAS_FLASH_ATTENTION is device-0 based, so a Turing device 0 leaves flash off everywhere.
    table = _table(monkeypatch, (TURING, AMPERE), flash = False)
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    assert ad._backend_for_device(ad.XFORMERS, _cuda(0), torch.float16) == ad.XFORMERS
    assert ad._backend_for_device(ad.SDPA, _cuda(1)) == ad.SDPA


def test_xformers_bf16_on_pre_ampere_goes_to_sdpa(monkeypatch):
    table = _table(monkeypatch, (AMPERE, PASCAL), flash = False)
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    assert ad._backend_for_device(ad.XFORMERS, _cuda(0), torch.bfloat16) == ad.XFORMERS
    assert ad._backend_for_device(ad.XFORMERS, _cuda(1), torch.float16) == ad.XFORMERS
    assert ad._backend_for_device(ad.XFORMERS, _cuda(1), torch.bfloat16) == ad.SDPA


def test_rtx50_beyond_device_0_is_probed_only_without_flash(monkeypatch):
    probed = []

    def probe(device, supports_bf16 = None):
        probed.append(device)
        return False

    table = _table(monkeypatch, (AMPERE, RTX50), flash = False, probe = probe)
    assert probed == []  # lazy: import never touches another rank's card
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    assert ad._backend_for_device(ad.XFORMERS, _cuda(0), torch.bfloat16) == ad.XFORMERS
    assert ad._backend_for_device(ad.XFORMERS, _cuda(1), torch.bfloat16) == ad.SDPA
    assert ad._backend_for_device(ad.XFORMERS, _cuda(1), torch.bfloat16) == ad.SDPA
    assert probed == ["cuda:1"]  # probed once, on first dispatch there

    probed.clear()
    _table(monkeypatch, (AMPERE, RTX50), flash = True, probe = probe)
    assert probed == []


def test_fp32_downcast_follows_the_device(monkeypatch):
    table = _table(monkeypatch, (AMPERE, B200), flash = False)
    assert [row[2] for row in table] == [False, True]


def test_non_cuda_and_out_of_range_devices_are_left_alone(monkeypatch):
    table = _table(monkeypatch, (AMPERE, TURING))
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    assert ad._backend_for_device(ad.FLASH_DENSE, SimpleNamespace(type = "cpu", index = None)) == (
        ad.FLASH_DENSE
    )
    assert ad._backend_for_device(ad.FLASH_DENSE, _cuda(5)) == ad.FLASH_DENSE


def _run(
    monkeypatch,
    table,
    config_kwargs = None,
):
    calls = []

    def fake_flash(Q, K, V, **kwargs):
        calls.append("flash")
        return torch.zeros_like(Q)

    real_sdpa = ad.scaled_dot_product_attention

    def fake_sdpa(*args, **kwargs):
        calls.append("sdpa")
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(ad, "flash_attn_func", fake_flash, raising = False)
    monkeypatch.setattr(ad, "scaled_dot_product_attention", fake_sdpa)
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    Q = torch.randn(1, 2, 4, 8, dtype = torch.float16, device = "cuda:0")
    config = ad.AttentionConfig(
        backend = ad.FLASH_DENSE,
        n_kv_heads = 2,
        n_groups = 1,
        flash_dense_kwargs = {"causal": True, **(config_kwargs or {})},
    )
    context = ad.AttentionContext(
        bsz = 1,
        q_len = 4,
        kv_seq_len = 4,
        n_heads = 2,
        head_dim = 8,
        requires_grad = False,
        seq_info = None,
        attention_mask = None,
        causal_mask = None,
    )
    ad.run_attention(config = config, context = context, Q = Q, K = Q, V = Q)
    return calls


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA tensor")


@requires_cuda
def test_run_attention_reroutes_only_the_incapable_device(monkeypatch):
    capable = ((True, True, False, True), (False, True, False, False))
    assert _run(monkeypatch, capable) == ["flash"]
    incapable = ((False, True, False, False), (True, True, False, True))
    assert _run(monkeypatch, incapable) == ["sdpa"]
    assert _run(monkeypatch, None) == ["flash"]


@requires_cuda
def test_run_attention_refuses_to_drop_a_softcap(monkeypatch):
    incapable = ((False, True, False, False), (True, True, False, True))
    with pytest.raises(RuntimeError, match = "softcaps"):
        _run(monkeypatch, incapable, {"softcap": 50.0})


class _Model(torch.nn.Module):
    _supports_sdpa = True

    def __init__(
        self,
        device_map,
        impl = "flash_attention_2",
        model_type = "llama",
    ):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation = impl, model_type = model_type)
        self.hf_device_map = device_map


def _capability(monkeypatch, capabilities):
    monkeypatch.setattr(mu, "HAS_FLASH_ATTENTION", True)
    monkeypatch.setattr(mu, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: capabilities[i or 0])


@pytest.mark.parametrize(
    "device_map, expected",
    [
        ({"": 0}, "flash_attention_2"),
        ({"model.layers.0": 0, "model.layers.1": "cuda:2"}, "flash_attention_2"),
        ({"model.layers.0": 0, "model.layers.1": 1}, "sdpa"),
        ({"model.layers.0": "cuda:0", "model.layers.1": "cuda:1"}, "sdpa"),
        ({"model.layers.0": 0, "lm_head": "cpu", "model.norm": "disk"}, "flash_attention_2"),
        (None, "flash_attention_2"),
    ],
)
def test_hf_flash_falls_back_only_when_layers_reach_pre_ampere(monkeypatch, device_map, expected):
    _capability(monkeypatch, {0: AMPERE, 1: TURING, 2: HOPPER})
    model = _Model(device_map)
    mu.fall_back_from_flash_attention_on_pre_ampere(model)
    assert model.config._attn_implementation == expected


def test_hf_non_flash_models_are_untouched(monkeypatch):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"a": 0, "b": 1}, impl = "eager")
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is False
    assert model.config._attn_implementation == "eager"


class _SelfAttention(torch.nn.Module):
    pass


class _Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _SelfAttention()


def test_hf_flash_stays_when_only_non_attention_modules_reach_pre_ampere(monkeypatch):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"layers.0": 0, "lm_head": 1, "embed": "cuda:1"})
    model.layers = torch.nn.ModuleList([_Decoder()])
    model.lm_head = torch.nn.Linear(2, 2)
    model.embed = torch.nn.Embedding(2, 2)
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is False
    assert model.config._attn_implementation == "flash_attention_2"
    model.hf_device_map = {"layers.0": 1, "lm_head": 0}
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "sdpa"


def test_hf_fallback_keeps_known_broken_sdpa_models_on_eager(monkeypatch):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"a": 0, "b": 1}, model_type = "gpt_oss")
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "eager"


def test_hf_fine_grained_projection_placements_count_as_attention(monkeypatch):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"layers.0.self_attn.q_proj": 1, "layers.0": 0})
    model.layers = torch.nn.ModuleList([_Decoder()])
    model.layers[0].self_attn.q_proj = torch.nn.Linear(2, 2)
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "sdpa"


def test_hf_fallback_keeps_softcapped_models_on_eager(monkeypatch):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"a": 0, "b": 1}, model_type = "gemma2")
    model.config.attn_logit_softcapping = 50.0
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "eager"


def test_same_class_secondary_cards_are_never_probed(monkeypatch):
    calls = []

    def probe(device, supports_bf16 = None):
        calls.append(device)
        return True

    assert _table(monkeypatch, ((12, 0), (12, 0), (12, 0)), flash = False, probe = probe) is None
    assert calls == []


def test_no_probe_inside_a_traced_region(monkeypatch):
    calls = []
    table = _table(monkeypatch, (AMPERE, RTX50), flash = False, probe = lambda *a, **k: calls.append(1))
    monkeypatch.setattr(ad, "_DEVICE_BACKENDS", table)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert ad._backend_for_device(ad.XFORMERS, _cuda(1), torch.float16) == ad.SDPA
    assert calls == []


def test_hf_fallback_reads_child_configs_before_rewriting_the_composite(monkeypatch):
    # T5Gemma shape: only the encoder config softcaps, and a composite write would recurse into it.
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"a": 0, "b": 1}, model_type = "t5gemma")
    encoder = SimpleNamespace(
        _attn_implementation = "flash_attention_2",
        model_type = "t5gemma_module",
        attn_logit_softcapping = 50.0,
    )
    model.config.sub_configs = {"encoder": None}
    model.config.encoder = encoder
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "eager"
    assert encoder._attn_implementation == "eager"


@pytest.mark.parametrize("current, expected", [(0, "flash_attention_2"), (1, "sdpa")])
def test_bare_cuda_placement_reads_the_current_device(monkeypatch, current, expected):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    model = _Model({"": "cuda"})
    model.layers = torch.nn.ModuleList([_Decoder()])
    mu.fall_back_from_flash_attention_on_pre_ampere(model)
    assert model.config._attn_implementation == expected


def test_hierarchical_maps_follow_the_most_specific_entry(monkeypatch):
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"": 1, "layers": 0})
    model.layers = torch.nn.ModuleList([_Decoder()])
    model.lm_head = torch.nn.Linear(2, 2)
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is False
    assert model.config._attn_implementation == "flash_attention_2"
    model.hf_device_map = {"": 1, "lm_head": 0}
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "sdpa"


def test_hf_fallback_keeps_an_eager_only_tower_on_eager(monkeypatch):
    # Donut shape: the root runs flash, its DonutSwin encoder was put on eager (no SDPA).
    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"a": 0, "b": 1}, model_type = "vision-encoder-decoder")
    encoder = SimpleNamespace(_attn_implementation = "eager", model_type = "donut-swin")
    model.config.sub_configs = {"encoder": None}
    model.config.encoder = encoder
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "eager"
    assert encoder._attn_implementation == "eager"


def test_hf_fallback_reads_sdpa_support_of_every_tower(monkeypatch):
    from transformers import PretrainedConfig, PreTrainedModel

    class _Tower(PreTrainedModel):
        config_class = PretrainedConfig
        _supports_sdpa = False

    _capability(monkeypatch, {0: AMPERE, 1: TURING})
    model = _Model({"a": 0, "b": 1})
    model.tower = _Tower(PretrainedConfig())
    assert mu.fall_back_from_flash_attention_on_pre_ampere(model) is True
    assert model.config._attn_implementation == "eager"


def _fake_xformers(monkeypatch, errors):
    """xformers stand-in: each call pops the next error (None = runs); returns the call log."""
    mask = SimpleNamespace(from_seqlens = lambda seqlens: None)
    monkeypatch.setattr(
        ad, "xformers", SimpleNamespace(attn_bias = SimpleNamespace(BlockDiagonalCausalMask = mask))
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    calls = []

    def attention(q, k, v, **kwargs):
        calls.append(1)
        error = errors.pop(0) if errors else None
        if error is not None:
            raise error
        return q * 1.0

    monkeypatch.setattr(ad, "xformers_attention", attention)
    return calls


def _lazy_probe_on_cpu(monkeypatch):
    # The secondary card's lazy probe, run on CPU tensors so the injected error is what it sees.
    probe = ad._xformers_runs_on_device
    monkeypatch.setattr(ad, "_xformers_runs_on_device", lambda device, **kw: probe("cpu", **kw))
    monkeypatch.setattr(ad, "_XFORMERS_PROBED", {})
    monkeypatch.setattr(ad, "_compiling", lambda: False)


_OOM = (
    torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB"),
    RuntimeError("CUDA error: out of memory"),
)


@pytest.mark.parametrize("oom", _OOM, ids = ["OutOfMemoryError", "RuntimeError"])
def test_xformers_probe_out_of_memory_latches_off(monkeypatch, oom):
    _fake_xformers(monkeypatch, [oom])
    assert ad._xformers_runs_on_device("cpu", supports_bf16 = True) is False
    _fake_xformers(monkeypatch, [])
    assert ad._xformers_runs_on_device("cpu", supports_bf16 = True) is True


@pytest.mark.parametrize("oom", _OOM, ids = ["OutOfMemoryError", "RuntimeError"])
def test_backend_stays_put_after_a_probe_out_of_memory(monkeypatch, oom):
    """After one OOM the card keeps SDPA even once memory frees up: a checkpointed forward and its recompute
    must pick the same backend, and a traced block guarding on the verdict must not recompile."""
    _lazy_probe_on_cpu(monkeypatch)
    calls = _fake_xformers(monkeypatch, [oom])  # later calls would succeed
    assert ad._xformers_runs_on(1) is False  # forward
    assert ad._XFORMERS_PROBED == {1: False}
    assert ad._xformers_runs_on(1) is False  # recompute in backward
    assert ad._XFORMERS_PROBED == {1: False} and len(calls) == 1


def test_persistent_probe_out_of_memory_probes_once(monkeypatch):
    """No probe (with its synchronize, invalid during CUDA graph capture) on every call while memory stays short."""
    _lazy_probe_on_cpu(monkeypatch)
    calls = _fake_xformers(monkeypatch, [_OOM[0]] * 4)
    assert [ad._xformers_runs_on(1) for _ in range(4)] == [False] * 4
    assert len(calls) == 1
