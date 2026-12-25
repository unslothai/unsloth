# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan2.2-T2V-A14B int8 on an fp16-only NVIDIA card (T4, sm75): the hosted int8 pickle pair is read as float16 native
W8A8 Linears, so the load never converts the two float32 experts (2 x 57 GB) in host RAM. Before, the route refused
an explicit int8 pick there, and a load that reached the dense path converted both experts, which the cast cache
budget priced as one, until the OOM killer ended it on a 51 GB host. Every other card and family keeps its route."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference import diffusion_native_hosted as NH  # noqa: E402
from core.inference import diffusion_cast_cache as cc  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference import video_small_host as vsh  # noqa: E402
from core.inference import prequant_legacy_int8 as li  # noqa: E402
from core.inference.diffusion_native_quant import is_native_linear  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

A14B = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
OTHER_FAMILIES = (
    ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan2.2-ti2v-5b"),
    ("Lightricks/LTX-2.5-Diffusers", "ltx-2.5"),
)


def _a14b():
    return detect_video_family(A14B, override = "wan2.2-t2v-a14b")


def _target(dtype, ordinal = 0):
    return types.SimpleNamespace(device = "cuda", dtype = dtype, ordinal = ordinal)


T4 = _target(torch.float16)


@pytest.fixture
def card(monkeypatch):
    """An NVIDIA host with a real torchao; ``card.cap`` is the capability every ordinal reports."""
    state = types.SimpleNamespace(cap = (7, 5))
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: state.cap)
    for env in (
        "UNSLOTH_VIDEO_FP16_CARD_HOSTED_INT8",
        NH.NATIVE_HOSTED_ENV,
        V.OFFLOAD_HOSTED_READ_ENV,
        tq.FP16_CARD_INT8_ENV,
        "UNSLOTH_NATIVE_INT8_ACT",
        "UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK",
    ):
        monkeypatch.delenv(env, raising = False)
    return state


# ------------------------------------------------------------------------------------------------ resolver / route


def test_explicit_int8_on_a_t4_is_honoured_for_a14b(card):
    fam = _a14b()
    # main refused this before any weight moved: "this device cannot run a dense torchao quant"
    V._assert_video_precision_for_target(fam, T4, model_kind = "pipeline", transformer_quant = "int8")
    V._assert_video_precision_for_target(
        fam, T4, model_kind = "pipeline", transformer_quant = "int8", memory_mode = "low_vram"
    )
    assert V._video_native_hosted_scheme(fam, "int8", T4) == "int8"
    assert V._video_int8_act(T4, fam, "int8") is True
    # offloaded native int8 on the fp16 card, only for this family
    assert V.native_quant_scheme(T4, "int8", family = fam.name, offload = True) == "int8"
    assert V.native_quant_scheme(T4, "int8", family = fam.name) is None


@pytest.mark.parametrize("repo, name", OTHER_FAMILIES)
def test_other_families_keep_their_t4_answers(card, repo, name):
    fam = detect_video_family(repo, override = name)
    assert V._video_native_hosted_scheme(fam, "int8", T4) is None
    assert V._video_int8_act(T4, fam, "int8") is False
    assert V.native_quant_scheme(T4, "int8", family = name, offload = True) is None
    if name == "wan2.2-ti2v-5b":
        with pytest.raises(RuntimeError, match = "cannot run a dense torchao quant"):
            V._assert_video_precision_for_target(
                fam, T4, model_kind = "pipeline", transformer_quant = "int8"
            )


@pytest.mark.parametrize(
    "cap, dtype",
    [
        ((7, 0), torch.float16),  # V100: no int8 tensor cores
        ((8, 0), torch.float16),  # an Ampere card held at fp16 is not the Turing route
        ((8, 0), torch.bfloat16),
        ((8, 9), torch.bfloat16),
        ((9, 0), torch.bfloat16),
        ((12, 0), torch.bfloat16),
    ],
)
def test_other_cards_are_unchanged(card, cap, dtype):
    card.cap = cap
    fam = _a14b()
    target = _target(dtype)
    for q in ("int8", "auto", "fp8"):
        for offload in (False, True):
            assert V.native_quant_scheme(
                target, q, family = fam.name, offload = offload
            ) == tq.native_quant_scheme(target, q, fam.name, offload = offload)
    # bf16 cards read the pair at bf16 (as before); an fp16 card that is not Turing reads nothing
    expect = "int8" if dtype is torch.bfloat16 else None
    assert V._video_native_hosted_scheme(fam, "int8", target) == expect


def test_bf16_card_hosted_read_is_unchanged(card):
    card.cap = (8, 0)
    fam = _a14b()
    bf16 = _target(torch.bfloat16)
    assert V._video_native_hosted_scheme(fam, "int8", bf16) == "int8"
    V._assert_video_precision_for_target(
        fam, bf16, model_kind = "pipeline", transformer_quant = "int8", memory_mode = "low_vram"
    )


@pytest.mark.parametrize(
    "stub, rocm, env",
    [
        (True, False, None),
        (False, True, None),
        (False, False, "'UNSLOTH_VIDEO_FP16_CARD_HOSTED_INT8'"),
        (False, False, "tq.FP16_CARD_INT8_ENV"),
        (False, False, "NH.NATIVE_HOSTED_ENV"),
        (False, False, "V.OFFLOAD_HOSTED_READ_ENV"),
        (False, False, "'UNSLOTH_NATIVE_INT8_ACT'"),
    ],
)
def test_switches_and_hosts_that_keep_the_old_refusal(card, monkeypatch, stub, rocm, env):
    monkeypatch.setattr(tq, "is_stubbed", lambda name: stub)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: rocm)
    if env is not None:
        monkeypatch.setenv(eval(env), "0")
    fam = _a14b()
    assert V._video_native_hosted_scheme(fam, "int8", T4) is None
    with pytest.raises(RuntimeError):
        V._assert_video_precision_for_target(
            fam, T4, model_kind = "pipeline", transformer_quant = "int8"
        )


# ------------------------------------------------------------------------------------------------ planner


def _plan(
    monkeypatch,
    quant,
    *,
    speed_mode = None,
    dense_too_big = True,
):
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **k: T4)
    monkeypatch.setattr(
        V, "_auto_dense_load_exceeds_host_ram", lambda fam, scheme, *_a: dense_too_big
    )
    # main's path past the new branch: no torchao seed on an fp16 card
    monkeypatch.setattr(V, "_video_auto_denoiser_scheme", lambda fam, **k: None)
    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None
    out: list = []
    got = backend._video_planned_auto_denoiser_scheme(
        _a14b(),
        base = A14B,
        kind = "pipeline",
        transformer_quant = quant,
        speed_mode = speed_mode,
        native_hosted = out,
    )
    return got, out


@pytest.mark.parametrize(
    "quant, speed_mode, dense_too_big, hosted",
    [
        ("int8", None, True, True),
        ("int8", None, False, True),  # an explicit pick reads the pair on any host
        ("auto", None, True, True),
        (None, None, True, True),
        ("auto", None, False, False),  # a host that holds the dense load keeps AUTO's dense route
        ("auto", "off", True, False),  # Speed off keeps the dense experts
        ("off", None, True, False),
        ("fp8", None, True, False),
    ],
)
def test_planner_reads_the_hosted_pair_on_a_t4(
    card, monkeypatch, quant, speed_mode, dense_too_big, hosted
):
    got, out = _plan(monkeypatch, quant, speed_mode = speed_mode, dense_too_big = dense_too_big)
    if hosted:
        assert got == V.DENOISER_SEED_DECLINED and out == ["int8"]
    else:
        assert out == [] and got is None


# ------------------------------------------------------------------------------------------------ the float16 read

needs_decoder = pytest.mark.skipif(
    not (li.legacy_int8_classes_missing() and li.legacy_int8_decode_supported()),
    reason = "needs torchao >= 0.18 (the legacy int8 pickle decoder)",
)


@pytest.fixture
def hosted(tmp_path):
    pytest.importorskip("torchao")
    import test_video_hosted_int8_offload as H

    files, written, dense = {}, {}, {}
    cfg = tmp_path / "base"
    for seed, component in enumerate(H.COMPONENTS):
        dense[component] = H.dense_expert(seed)
        dense[component].save_config(str(cfg / component))
        path = tmp_path / f"{component}.pt"
        written[component] = H.write_hosted_v1(dense[component], path, component = component)
        files[component] = str(path)
    return types.SimpleNamespace(files = files, written = written, dense = dense, cfg = str(cfg), H = H)


def _read(hosted, component, compute_dtype):
    return NH.load_native_from_hosted(
        hosted.files[component],
        diffusers.WanTransformer3DModel,
        hosted.cfg,
        spec = hosted.H._spec(),
        family = hosted.H.FAMILY,
        component = component,
        base = A14B,
        compute_dtype = compute_dtype,
    )


@needs_decoder
@pytest.mark.parametrize("component", ("transformer", "transformer_2"))
def test_the_pickle_reads_in_float16(hosted, component):
    model = _read(hosted, component, torch.float16)
    # main returned None for any pickle with a compute dtype, so the dense experts loaded instead
    assert model is not None
    keep = set(diffusers.WanTransformer3DModel._keep_in_fp32_modules or ())
    layers = {n: m for n, m in model.named_modules() if is_native_linear(m)}
    assert set(layers) == set(hosted.written[component])
    for fqn, (codes, scale) in hosted.written[component].items():
        layer = layers[fqn]
        assert layer.act_int8 and layer.rot_group == 0
        assert torch.equal(layer.weight_q, codes)
        assert torch.equal(layer.weight_scale.view(torch.float32), scale.float())
        if layer.bias is not None:
            assert layer.bias.dtype == torch.float16
    dense = hosted.dense[component].state_dict()
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        want = torch.float32 if keep & set(name.split(".")) else torch.float16
        assert p.dtype == want, name
        if name in dense:
            # the float16 copy of the file's bf16 value, as from_pretrained(torch_dtype = float16) holds it
            assert torch.equal(p, dense[name].to(want)), name


@needs_decoder
def test_the_bf16_pickle_read_is_unchanged(hosted):
    model = _read(hosted, "transformer", None)
    dense = hosted.dense["transformer"].state_dict()
    for key, value in model.state_dict().items():
        if key in dense:
            assert torch.equal(value, dense[key]), key
            assert value.dtype == dense[key].dtype


# ------------------------------------------------------------------------------------------------ host RAM price

# The failing Colab T4 high-RAM load (main): one expert staged, the other unpriced; available / reserve as logged.
EXPERT_MIB = 27309
TE_MIB = 10836
AVAILABLE_MIB = 39879
RESERVE_MIB = 5221


def _cand(component, nbytes = EXPERT_MIB << 20):
    return types.SimpleNamespace(component = component, nbytes = nbytes)


def test_an_expert_left_out_by_the_cache_budget_is_priced_as_a_host_conversion(monkeypatch):
    every = [_cand("transformer"), _cand("transformer_2")]

    def candidates(
        source,
        *,
        narrow = False,
        budget = True,
        **kwargs,
    ):
        if narrow:
            return []
        return cc._fit_budget(list(every)) if budget else list(every)

    monkeypatch.setattr(cc, "candidates", candidates)
    monkeypatch.setattr(cc, "read_all", lambda cands, **k: {})
    monkeypatch.setattr(vsh, "fit_enabled", lambda: True)
    monkeypatch.setattr(vsh, "converted_others_mib", lambda source, cands, **k: TE_MIB)
    monkeypatch.setattr(vsh, "loaded_mib", lambda cand: EXPERT_MIB)
    seen: dict = {}

    def stage_misses(
        cands,
        device,
        *,
        others_mib = 0,
        **k,
    ):
        seen["cands"] = [c.component for c in cands]
        seen["others"] = others_mib
        return []

    monkeypatch.setattr(vsh, "stage_misses", stage_misses)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PREQUANT_CACHE_MAX_GB", raising = False)
    # 40 GiB default budget: one expert's 26.7 GiB float16 cast fits, the second does not
    assert [c.component for c in cc._fit_budget(list(every))] == ["transformer"]
    V._read_cast_cache(
        {"torch_dtype": torch.float16},
        source = "/nonexistent",
        revision = None,
        base = A14B,
        device = "cuda:0",
    )
    assert seen["cands"] == ["transformer"]
    # main passed 10836: the second expert's float16 conversion was not priced at all
    assert seen["others"] == TE_MIB + EXPERT_MIB
    plan = vsh.plan_stage(
        {"transformer": EXPERT_MIB},
        available_mib = AVAILABLE_MIB,
        reserve_mib = RESERVE_MIB,
        device_free_mib = 14000,
        others_mib = seen["others"],
        source_castable = {"transformer"},
        refuse = True,
        label = "Wan2.2-T2V-A14B",
    )
    assert plan.refusal is not None and "Not enough system RAM" in plan.refusal
    # what main computed: the same staging plan, no refusal, and the load was OOM-killed at ~50 GB
    old = vsh.plan_stage(
        {"transformer": EXPERT_MIB},
        available_mib = AVAILABLE_MIB,
        reserve_mib = RESERVE_MIB,
        device_free_mib = 14000,
        others_mib = TE_MIB,
        source_castable = {"transformer"},
        refuse = True,
        label = "Wan2.2-T2V-A14B",
    )
    assert old.refusal is None


def test_a_host_that_fits_both_conversions_is_not_refused(monkeypatch):
    # 83 GB A100 host: the second expert is priced, and it fits
    plan = vsh.plan_stage(
        {"transformer": EXPERT_MIB},
        available_mib = 80000,
        reserve_mib = 8000,
        device_free_mib = 39000,
        others_mib = TE_MIB + EXPERT_MIB,
        source_castable = {"transformer"},
        refuse = True,
    )
    assert plan.refusal is None


def test_the_fp16_route_never_reads_builds_or_writes_the_bf16_native_cache():
    # The native cache key has no compute dtype: an fp16 build written there would replay on a later bf16 load.
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(V.VideoBackend.load_pipeline)))
    guarded = {
        "_read_native_quant_from_cache": False,
        "_video_native_stream_build": False,
        "_save_native_quant_to_cache": False,
    }

    def mentions(node, name):
        return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
                fn = getattr(call.func, "id", None)
                if fn == "_video_native_stream_build" and mentions(node.test, "fp16_card_hosted"):
                    guarded[fn] = True
            if (
                mentions(node.test, "fp16_card_hosted")
                and not any(
                    isinstance(n, ast.Call)
                    and getattr(n.func, "id", None) == "_save_native_quant_to_cache"
                    for b in node.body
                    for n in ast.walk(b)
                )
                and any(
                    isinstance(n, ast.Call)
                    and getattr(n.func, "id", None) == "_save_native_quant_to_cache"
                    for n in ast.walk(node)
                )
            ):
                guarded["_save_native_quant_to_cache"] = True
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "_read_native_quant_from_cache"
        ):
            guarded["_read_native_quant_from_cache"] = mentions(node.args[1], "fp16_card_hosted")
    assert guarded == dict.fromkeys(guarded, True), guarded


def test_a_resident_int8_replan_never_takes_the_fp16_hosted_route(card):
    # A 48 GB Turing card fits the int8 DiT resident, but its float16 native build is offload-only.
    fam = _a14b()
    resident = types.SimpleNamespace(offload_policy = "none")
    grouped = types.SimpleNamespace(offload_policy = "group", stream_transformer = True)
    assert V.native_quant_scheme(T4, "int8", fam.name) is None
    assert V.native_quant_scheme(T4, "int8", fam.name, offload = True) == "int8"
    assert V._video_quant_replan_allowed(fam, T4, resident) is False
    assert V._video_quant_replan_allowed(fam, T4, grouped) is True
    card.cap = (8, 9)
    assert V._video_quant_replan_allowed(fam, _target(torch.bfloat16), resident) is True
