# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import math
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_auto import (  # noqa: E402
    _GiB,
    _MOE_CONFIGS,
    _ep_env,
    _ep_load,
    clean,  # noqa: F401  (fixture)
)

QWEN = "Qwen/Qwen3-30B-A3B"
C = _MOE_CONFIGS[QWEN]
L, E, H, I = C["layers"], C["experts"], C["hidden"], C["inter"]
PROJS = (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I))


def _header(expert):
    q, kv = C["heads"] * C["head_dim"], C["kv"] * C["head_dim"]
    out = [
        ("model.embed_tokens.weight", "BF16", (C["vocab"], H)),
        ("lm_head.weight", "BF16", (C["vocab"], H)),
        ("model.norm.weight", "BF16", (H,)),
    ]
    for i in range(L):
        p = f"model.layers.{i}"
        out += [
            (f"{p}.self_attn.q_proj.weight", "BF16", (q, H)),
            (f"{p}.self_attn.k_proj.weight", "BF16", (kv, H)),
            (f"{p}.self_attn.v_proj.weight", "BF16", (kv, H)),
            (f"{p}.self_attn.o_proj.weight", "BF16", (H, q)),
            (f"{p}.input_layernorm.weight", "BF16", (H,)),
            (f"{p}.post_attention_layernorm.weight", "BF16", (H,)),
            (f"{p}.mlp.gate.weight", "BF16", (E, H)),
        ]
        for e in range(E):
            for proj, n, k in PROJS:
                out += expert(f"{p}.mlp.experts.{e}.{proj}", n, k)
    return out


def _fp8(prefix, n, k):
    return [
        (f"{prefix}.weight", "F8_E4M3", (n, k)),
        (f"{prefix}.weight_scale_inv", "F32", (math.ceil(n / 128), math.ceil(k / 128))),
    ]


def _nvfp4(prefix, n, k):  # input_global_scale is never loaded, so not in _KEPT
    return [
        (f"{prefix}.weight_packed", "U8", (n, k // 2)),
        (f"{prefix}.weight_scale", "F8_E4M3", (n, k // 16)),
        (f"{prefix}.weight_global_scale", "F32", (1,)),
        (f"{prefix}.input_global_scale", "F32", (1,)),
    ]


def _modelopt(prefix, n, k):
    return [
        (f"{prefix}.weight", "U8", (n, k // 2)),
        (f"{prefix}.weight_scale", "F8_E4M3", (n, k // 16)),
        (f"{prefix}.weight_scale_2", "F32", ()),
        (f"{prefix}.input_scale", "F32", ()),
    ]


def _mxfp8(prefix, n, k):
    return [(f"{prefix}.weight", "F8_E4M3", (n, k)), (f"{prefix}.weight_scale", "U8", (n, k // 32))]


def _int4(prefix, n, k):
    return [
        (f"{prefix}.weight_packed", "I32", (n, k // 8)),
        (f"{prefix}.weight_scale", "BF16", (n, k // 128)),
    ]


# Kept bytes per expert: codes + block scales, plus one fp32 global scale per nvfp4 projection.
_KEPT = {
    "fp8": sum(n * k + 4 * math.ceil(n / 128) * math.ceil(k / 128) for _, n, k in PROJS),
    "nvfp4": sum(n * k // 2 + n * k // 16 + 4 for _, n, k in PROJS),
    "mxfp8": sum(n * k + n * k // 32 for _, n, k in PROJS),
}
# One rank's widest bf16 stack (fused gate_up), which the dequant fallback decodes.
_WORKSPACE = (E // 2) * 2 * I * H * 2

_QUANT = {
    "fp8": {"quant_method": "fp8", "weight_block_size": [128, 128], "fmt": "e4m3"},
    "nvfp4": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
    "modelopt": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
    "mxfp8": {"quant_method": "compressed-tensors", "format": "mxfp8-quantized"},
    "int4": {"quant_method": "compressed-tensors", "format": "pack-quantized"},
}
_EXPERT = {"fp8": _fp8, "nvfp4": _nvfp4, "modelopt": _modelopt, "mxfp8": _mxfp8, "int4": _int4}


def _setup(
    mp,
    auto,
    kind,
    budget_gib = 24,
    packed_ready = True,
    fp8_kept = True,
):
    _ep_env(mp, auto, QWEN, budget_gib = budget_gib)
    header = _header(_EXPERT[kind])
    config = types.SimpleNamespace(num_experts = E, quantization_config = dict(_QUANT[kind]))
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: header)
    mp.setattr(auto, "_config", lambda name, call, revision: config, raising = False)
    mp.setattr(auto, "_fp8_kept_on_load", lambda: fp8_kept, raising = False)
    # Host independent: don't let fp8 -> NF4 arm from the host's setup.
    mp.setattr(auto, "_fp8_to_nf4_armed", lambda explicit_4bit, config: False, raising = False)
    mp.delenv("UNSLOTH_PACKED_EXPERTS", raising = False)
    if hasattr(auto, "_packed_expert_loading_missing"):
        missing = None if packed_ready else "this unsloth_zoo has no packed expert stacks"
        mp.setattr(auto, "_packed_expert_loading_missing", lambda: missing)
    return header


def _probe(
    auto,
    header,
    load_in_4bit = True,
    fp8 = "kept",
):
    sizing = dict(load_in_4bit = load_in_4bit, load_in_8bit = False, full_finetuning = False, dtype_bytes = 2,
                  skip_modules = [], hidden_size = H, fp8 = fp8)  # fmt: skip
    weights, trainable = auto.checkpoint_estimate(header, **sizing)
    probe = {}
    auto._ep_probe(probe, {}, QWEN, None, header, ["qwen3_moe"], None, sizing, weights, trainable)
    routed = [t for t in header if auto._is_routed_expert(t[0])]
    expert_weights, expert_lora = auto.checkpoint_estimate(routed, **sizing)
    # Rank weights minus all non-expert bytes (and the dropped LoRA) give its expert bytes.
    rest = weights - expert_weights - 4 * (expert_lora - expert_lora // 2)
    return probe, (probe["ep"]["weights"] - rest if "ep" in probe else None)


@pytest.mark.parametrize(
    "kind, fmt", [("nvfp4", "nvfp4"), ("modelopt", "nvfp4"), ("mxfp8", "mxfp8")]
)
def test_packed_per_expert_checkpoint_is_admitted_and_priced_as_stored(clean, kind, fmt):
    mp, _, auto = clean
    header = _setup(mp, auto, kind)
    probe, local = _probe(auto, header)
    assert "ep" in probe, probe.get("ep_why")
    assert probe["ep"]["size"] == 2
    assert local == L * (E // 2) * _KEPT[fmt] + _WORKSPACE, (local, L * (E // 2) * _KEPT[fmt])


def test_modelopt_format_declared_only_in_hf_quant_config(clean, tmp_path):
    mp, _, auto = clean
    real_config = auto._config
    header = _setup(mp, auto, "modelopt")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
    block = {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8", "group_size": 16}
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": block})
    )
    mp.setattr(auto, "_config", lambda name, call, rev: real_config(str(tmp_path), call, rev))
    assert auto._checkpoint_quant_method(QWEN, {}, None) == "modelopt"
    probe, _ = _probe(auto, header)
    assert "ep" in probe, probe.get("ep_why")


def test_block_fp8_checkpoint_is_admitted_and_priced_as_stored(clean):
    mp, _, auto = clean
    header = _setup(mp, auto, "fp8")
    probe, local = _probe(auto, header, fp8 = "kept")
    assert "ep" in probe, probe.get("ep_why")
    assert local == L * (E // 2) * _KEPT["fp8"] + _WORKSPACE, local
    probe, local = _probe(auto, header, fp8 = "dequantized")
    assert "ep" in probe and local >= L * (E // 2) * sum(2 * n * k for _, n, k in PROJS), local


def test_packed_experts_kill_switch_prices_the_16_bit_stacks(clean):
    mp, _, auto = clean
    header = _setup(mp, auto, "nvfp4")
    mp.setenv("UNSLOTH_PACKED_EXPERTS", "0")
    probe, local = _probe(auto, header)
    assert local == L * (E // 2) * sum(2 * n * k for _, n, k in PROJS), local


@pytest.mark.parametrize("kind", ["fp8", "nvfp4", "mxfp8"])
def test_auto_picks_expert_parallel_for_quantized_qwen3_moe(clean, kind):
    mp, _, auto = clean
    _setup(mp, auto, kind, budget_gib = 36)
    got, reason = _ep_load(auto, QWEN)
    assert got == "ep", reason
    assert os.environ["UNSLOTH_EP_SIZE"] == "2" and "64 of the 128 routed experts" in reason, reason


@pytest.mark.parametrize(
    "kind, setup, why",
    [
        (
            "int4",
            {},
            "compressed-tensors routed experts are not one per-expert NVFP4 / MXFP8 format",
        ),
        ("nvfp4", {"packed_ready": False}, "this unsloth_zoo has no packed expert stacks"),
    ],
)
def test_formats_the_loader_does_not_keep_per_rank_stay_refused(clean, kind, setup, why):
    mp, _, auto = clean
    header = _setup(mp, auto, kind, **setup)
    probe, _ = _probe(auto, header)
    assert "ep" not in probe and why in probe["ep_why"], probe


def test_mixed_packed_and_fused_16_bit_experts_are_refused(clean):
    mp, _, auto = clean
    header = _setup(mp, auto, "nvfp4")
    fused = "model.layers.0.mlp.experts."
    header[:] = [t for t in header if not t[0].startswith(fused)] + [
        (fused + "gate_up_proj", "BF16", (E, 2 * I, H)),
        (fused + "down_proj", "BF16", (E, H, I)),
    ]
    probe, _ = _probe(auto, header)
    assert "ep" not in probe, probe["ep"]
    assert "fused expert stacks (model.layers.0.mlp.experts.down_proj)" in probe["ep_why"], probe


def test_fp8_to_nf4_and_non_block_fp8_stay_refused(clean):
    mp, _, auto = clean
    header = _setup(mp, auto, "fp8")
    probe, _ = _probe(auto, header, fp8 = "nf4")
    assert "fp8 -> NF4 on load is not sized" in probe["ep_why"], probe
    config = types.SimpleNamespace(
        num_experts = E, quantization_config = {"quant_method": "fp8", "expert_dtype": "fp4"}
    )
    mp.setattr(auto, "_config", lambda name, call, revision: config)
    probe, _ = _probe(auto, header)
    assert "not block FP8" in probe["ep_why"], probe


def test_gpt_oss_mxfp4_stays_refused(clean):
    mp, _, auto = clean
    _setup(mp, auto, "nvfp4")
    header = [("model.layers.0.mlp.experts.gate_up_proj_blocks", "U8", (32, 5760, 90, 16)),
              ("model.layers.0.mlp.experts.gate_up_proj_scales", "U8", (32, 5760, 90))]  # fmt: skip
    config = types.SimpleNamespace(
        num_local_experts = 32, quantization_config = {"quant_method": "mxfp4"}
    )
    mp.setattr(auto, "_config", lambda name, call, revision: config)
    probe, _ = _probe(auto, header)
    assert "MXFP4 experts may keep transformers' kernel layout" in probe["ep_why"], probe


def test_unquantized_and_bitsandbytes_pricing_is_unchanged(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, QWEN, budget_gib = 24)
    header = auto._checkpoint_tensors(QWEN)
    probe, local = _probe(auto, header)
    routed = [t for t in header if auto._is_routed_expert(t[0])]
    expert_weights, _ = auto.checkpoint_estimate(
        routed, load_in_4bit = True, skip_modules = [], hidden_size = H
    )
    assert local == expert_weights // 2, (local, expert_weights)
    assert probe["ep"]["weights"] < 10 * _GiB


def test_a_bitsandbytes_repo_may_keep_another_table_in_fp8():
    from unsloth import parallel_auto as pa

    routed = [("model.layers.0.mlp.experts.gate_up_proj", "U8", (8, 64))]
    table = ("model.ple.ple_embedding.ngram_embedding.weight", "F8_E4M3", (128, 64))
    refuse = pa._ep_checkpoint_refusal
    assert refuse("bitsandbytes", "x", {}, None, [*routed, table], routed, {}) == (None, None)
    assert refuse(None, "x", {}, None, [*routed, table], routed, {})[0]
    fp8 = [("model.layers.0.mlp.experts.gate_up_proj", "F8_E4M3", (8, 64))]
    assert refuse("bitsandbytes", "x", {}, None, fp8, fp8, {})[0]


_QWEN4 = (
    lambda: (int(23.48 * _GiB), int(1.24 * _GiB), 0),
    dict(size = 2, experts = 256, weights = int(14.95 * _GiB), state = int(1.03 * _GiB), layers = 40, layer = int(0.27 * _GiB)),
)  # fmt: skip


@pytest.mark.parametrize("free, room", [(23.28, True), (22.0, False), (21.0, False)])
def test_expert_parallel_leaves_room_for_what_it_reserves(clean, free, room):
    monkeypatch, _, auto = clean
    monkeypatch.setenv("UNSLOTH_PARALLEL", "auto")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(auto, "_gather", lambda entry: [entry, dict(entry)])
    monkeypatch.setattr(auto, "_budget", lambda *a: (int(free * _GiB), int(23.55 * _GiB)))
    choice = auto._resolve(
        _QWEN4[0], False, dict(ep = dict(_QWEN4[1], refusal = "a test"), refusal = "a test")
    )
    assert (choice == "ep") is room, auto._STATE["reason"]
    if not room:
        assert "expert parallel ep=2 would still need 22.3" in auto._STATE["reason"]
        assert os.environ["UNSLOTH_FSDP2"] == "1" and "UNSLOTH_EP_SIZE" not in os.environ


def _tight(
    mp,
    auto,
    *free,
    ddp_streams = False,
    host = 64,
    **ep,
):
    mp.setenv("UNSLOTH_PARALLEL", "auto")
    mp.setenv("WORLD_SIZE", "2")
    mp.setattr(auto, "_local_world", lambda: 2)
    mp.setattr(auto, "_gpu_link", lambda: (False, "NVLink", "NVML"))
    mp.setattr(auto, "_host_share", lambda: host * _GiB)
    facts = dict(ep = {**_QWEN4[1], "refusal": None, **ep}, refusal = None if ddp_streams else "a test")
    entries = []

    class Sized(BaseException):
        pass

    def sized(entry):
        entries.append(entry)
        raise Sized

    for i, gib in enumerate(free):
        mp.setattr(auto, "_budget", lambda *a, g = gib: (int(g * _GiB), int(23.55 * _GiB)))
        last = i == len(free) - 1
        mp.setattr(auto, "_gather", (lambda e: [*entries, e]) if last else sized)
        try:
            return auto._resolve(_QWEN4[0], False, facts), auto._STATE["reason"]
        except Sized:
            pass


@pytest.mark.parametrize(
    "free, layers", [((22.0, 22.0), 5), ((20.0, 20.0), 12), ((23.28, 20.0), 12)]
)
def test_expert_parallel_streams_layers_when_the_card_has_less_free(clean, free, layers):
    """Measured on two RTX 3090: ep=2 with offload_layers = 12 took 3.05 s per step, FSDP2 12.6 s."""
    mp, env, auto = clean
    got, reason = _tight(mp, auto, *free)
    assert got == "ep" and f"with offload_layers = {layers} fits" in reason, reason
    assert os.environ["UNSLOTH_FSDP2"] == "0" and os.environ["UNSLOTH_EP_SIZE"] == "2"
    assert auto._STATE["offload"] == layers
    environ = {k: os.environ[k] for k in ("UNSLOTH_PARALLEL", "UNSLOTH_FSDP2", "UNSLOTH_EP_SIZE", "WORLD_SIZE",
               "UNSLOTH_PARALLEL_AUTO_RESOLVED", "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED")}  # fmt: skip
    auto._STATE.update(choice = None, reason = None, offload = False)
    env.apply_parallel_env(environ)
    for want in (layers, None):
        kwargs = {}
        assert auto.resolve_for_load(lambda **k: None, (), kwargs) == "ep"
        assert kwargs.get("offload_layers") == want


@pytest.mark.parametrize(
    "free, change, why",
    [
        (20.0, dict(refusal = "gradient checkpointing is off"), "gradient checkpointing is off"),
        (15.0, {}, "does not fit while it loads"),
        (20.0, dict(layers = 12), "it would take 12 of the 12 layers"),
    ],
)
def test_expert_parallel_does_not_stream_what_it_cannot(clean, free, change, why):
    mp, _, auto = clean
    got, reason = _tight(mp, auto, free, free, **change)
    assert got == "fsdp2" and why in reason, reason
    assert "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED" not in os.environ


def test_streaming_switched_off_or_ddp_that_streams_keeps_the_old_choice(clean):
    mp, _, auto = clean
    assert _tight(mp, auto, 20.0, 20.0, ddp_streams = True)[0] == "ddp"
    auto._STATE.update(choice = None, reason = None, offload = False)
    mp.setenv("UNSLOTH_PARALLEL_AUTO_OFFLOAD", "0")
    got, reason = _tight(mp, auto, 20.0, 20.0)
    assert got == "fsdp2" and "UNSLOTH_PARALLEL_AUTO_OFFLOAD=0" in reason, reason


def test_a_load_that_picks_streamed_expert_parallel_asks_for_the_layers(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, QWEN, budget_gib = 20)
    mp.setattr(auto, "_block_swap_refusal", lambda call: None)
    mp.setattr(auto, "_checkpoint_block_swap_refusal", lambda *a: "DDP cannot stream it")
    mp.setattr(auto, "_host_share", lambda: 64 * _GiB)
    mp.setattr(auto, "_gpu_link", lambda: (False, "NVLink", "NVML"))
    header = auto._checkpoint_tensors(QWEN)
    probe, _ = _probe(auto, header)
    ep = probe["ep"]
    assert ep["layers"] == L and ep["refusal"] is None

    def size(experts):
        part = [t for t in header if ".layers." in t[0] and auto._is_routed_expert(t[0]) is experts]
        return auto.checkpoint_estimate(part, load_in_4bit = True, skip_modules = [], hidden_size = H)[0]

    assert abs(L * ep["layer"] - size(False) - size(True) // 2) <= L, ep
    kwargs = {"load_in_4bit": True}
    got = auto.resolve_for_load(lambda model_name, load_in_4bit = True, **k: None, (QWEN,), kwargs)
    assert got == "ep" and 0 < kwargs["offload_layers"] < L, auto._STATE["reason"]


@pytest.mark.parametrize(
    "asked, more",
    [
        ({}, 0),
        ({"prefetch_depth": 1}, 0),
        ({"prefetch_depth": "auto"}, 0),
        ({"prefetch_depth": 8}, 6),
        ({"device_map_planner_kwargs": {"prefetch_depth": 8}}, 6),
    ],
)
def test_a_deeper_prefetch_offloads_more_layers(clean, asked, more):
    mp, _, auto = clean
    _ep_env(mp, auto, QWEN, budget_gib = 20)
    mp.setattr(auto, "_block_swap_refusal", lambda call: None)
    mp.setattr(auto, "_checkpoint_block_swap_refusal", lambda *a: "DDP cannot stream it")
    mp.setattr(auto, "_host_share", lambda: 64 * _GiB)
    mp.setattr(auto, "_gpu_link", lambda: (False, "NVLink", "NVML"))
    counts = []
    for extra in ({}, asked):
        auto._STATE.update(choice = None, reason = None, offload = False)
        for key in ("UNSLOTH_FSDP2", "UNSLOTH_EP_SIZE", "UNSLOTH_PARALLEL_AUTO_RESOLVED"):
            os.environ.pop(key, None)
        kwargs = {"load_in_4bit": True, **extra}
        loader = lambda model_name, load_in_4bit = True, **kwargs: None
        assert auto.resolve_for_load(loader, (QWEN,), kwargs) == "ep", auto._STATE["reason"]
        counts.append(kwargs["offload_layers"])
    assert counts[1] - counts[0] == more


def test_too_little_system_ram_keeps_fsdp2_and_says_what_to_free(clean, capsys):
    mp, _, auto = clean
    mp.setenv("RANK", "0")
    got, reason = _tight(mp, auto, 20.0, 20.0, host = 6)
    assert got == "fsdp2" and "host RAM per local rank is 6.00 GiB" in reason, reason
    said = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "would train this model faster" in line
    ]
    assert len(said) == 1 and "free 2.34 GiB more on each GPU" in said[0], said
    assert "or 5.7" in said[0] and "of system RAM" in said[0], said


def test_no_advice_where_expert_parallel_is_ruled_out(clean, capsys):
    mp, _, auto = clean
    mp.setenv("RANK", "0")
    assert auto._ep_advice([dict(need = 1, capacity = 0, ep_why = "vLLM is on")]) is None
    assert _tight(mp, auto, 20.0, 20.0)[0] == "ep"
    assert "would train this model faster" not in capsys.readouterr().out


@pytest.mark.parametrize("choice, offload", [("ep", 12), ("ddp", "auto")])
def test_a_child_streams_when_its_script_passes_offload_layers_none(clean, choice, offload):
    _, _, auto = clean
    for kwargs, want in (
        ({"offload_layers": None}, offload),
        ({"block_swap_layers": None}, offload),
        ({"offload_layers": 4}, 4),
        ({"offload_layers": 0}, 0),
        ({"block_swap_layers": 4}, None),
    ):
        pending = True if choice == "ddp" else offload
        auto._STATE.update(choice = choice, offload = pending, offload_pending = pending)
        assert auto.resolve_for_load(lambda **k: None, (), kwargs) == choice
        assert kwargs.get("offload_layers") == want


def _lora_model(experts, rank = 16):
    """Qwen3-30B-A3B's LoRA parameters by name and size, on the meta device: attention only, or the experts too."""
    import torch

    class Lora(torch.nn.Module):
        peft_config = {"default": None}

        def named_parameters(self, *args, **kwargs):
            for layer in range(48):
                for name, side in (
                    ("q_proj", 4096),
                    ("k_proj", 512),
                    ("v_proj", 512),
                    ("o_proj", 4096),
                ):
                    at = f"base_model.model.model.layers.{layer}.self_attn.{name}"
                    for leaf, shape in (("lora_A", (rank, 2048)), ("lora_B", (side, rank))):
                        yield (
                            f"{at}.{leaf}.default.weight",
                            torch.nn.Parameter(torch.empty(shape, device = "meta")),
                        )
                if experts:
                    for i in range(6):
                        yield (
                            f"base_model.model.model.layers.{layer}.mlp.experts.lora_{i}.default.weight",
                            torch.nn.Parameter(torch.empty(128, rank, 1408, device = "meta")),
                        )

        def parameters(self, *args, **kwargs):
            return (p for _, p in self.named_parameters())

    return Lora()


@pytest.mark.parametrize(
    "experts, rank, says", [(False, "0", True), (True, "0", False), (False, "1", False)]
)
def test_the_trainer_says_when_ep_would_have_fit_the_real_lora(clean, capsys, experts, rank, says):
    # Two 16 GB cards: LoRA on every layer does not fit with ep=2, on the attention layers alone it does.
    mp, _, auto = clean
    _ep_env(mp, auto, QWEN, budget_gib = 14.5)
    mp.setenv("RANK", "0")
    loader = lambda model_name, load_in_4bit = True, **kwargs: None
    assert auto.resolve_for_load(loader, (QWEN,), {"load_in_4bit": True}) == "fsdp2"
    at_load = capsys.readouterr().out
    assert (
        "ep=2 would still need" in at_load and "would train this model faster" not in at_load
    ), at_load
    args = types.SimpleNamespace(optim = "adamw_8bit", optim_args = None)
    model = _lora_model(experts)
    mp.setenv("RANK", rank)
    assert auto.resolve_for_trainer(model, args) == "fsdp2"
    said = capsys.readouterr().out
    assert ('UNSLOTH_PARALLEL="ep=2"' in said) is says, said
    if says:
        assert "13.4M LoRA parameters, none of them on the experts" in said, said
    auto.resolve_for_trainer(model, args)
    assert capsys.readouterr().out == ""  # once
