# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video LoRAs as an unmerged side branch: base weights untouched (bf16 or hosted int8 ConvRot codes), the
forward is base(x) + (x A^T) B^T with the files' scales folded into B, stacked adapters sum, nothing half-attached."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from safetensors.torch import save_file  # noqa: E402

from core.inference import video_lora  # noqa: E402

H3 = "minimax-h3"
D = 32


def _net(quantized: bool = False):
    torch.manual_seed(0)
    net = torch.nn.Module()
    net.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
    blk = net.transformer_blocks[0]
    blk.attn = torch.nn.Module()
    for name, (out, inp) in {"to_q": (48, D), "to_k": (48, D), "to_v": (48, D)}.items():
        lin = torch.nn.Linear(inp, out, bias = False)
        w = torch.randn(out, inp) * 0.05
        if quantized:
            from core.inference import prequant_legacy_int8 as li8
            from core.inference.diffusion_convrot import (
                _install_rotation,
                quantize_convrot_int8_weight,
            )

            codes, scale = quantize_convrot_int8_weight(w, 16)
            lin.weight = torch.nn.Parameter(
                li8._to_int8_tensor(codes, scale, torch.bfloat16, li8._int8_tensor_api()),
                requires_grad = False,
            )
            _install_rotation(lin, 16)
        else:
            lin.weight = torch.nn.Parameter(w.to(torch.bfloat16), requires_grad = False)
        setattr(blk.attn, name, lin)
    return net


def _community(
    tmp_path,
    name = "c",
    seed = 1,
    alpha = None,
):
    torch.manual_seed(seed)
    st = {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(4, D) * 0.1,
        "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": torch.randn(144, 4) * 0.1,
    }
    if alpha is not None:
        st["diffusion_model.blocks.0.attn.qkv_proj.alpha"] = torch.tensor(float(alpha))
    path = tmp_path / f"{name}.safetensors"
    save_file(st, str(path))
    return str(path), st


@pytest.mark.parametrize("quantized", [False, True])
def test_side_branch_forward_is_base_plus_low_rank(tmp_path, quantized):
    path, st = _community(tmp_path, alpha = 8.0)
    net = _net(quantized)
    x = torch.randn(5, D, dtype = torch.bfloat16)
    base = {
        n: getattr(net.transformer_blocks[0].attn, n)(x).float() for n in ("to_q", "to_k", "to_v")
    }
    codes = net.transformer_blocks[0].attn.to_k.weight.qdata.clone() if quantized else None
    assert video_lora.attach_side_branch_(net, [(path, 0.5)], family = H3) == 3
    a = st["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"]
    b = st["diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"]
    for i, n in enumerate(("to_q", "to_k", "to_v")):
        layer = getattr(net.transformer_blocks[0].attn, n)
        want = base[n] + (x.float() @ a.t()) @ b[48 * i : 48 * (i + 1)].t() * (8.0 / 4) * 0.5
        got = layer(x).float()
        assert torch.allclose(got, want, atol = 2e-2, rtol = 2e-2), n
        assert layer.lora_A[video_lora.SIDE_BRANCH_ADAPTER].weight.dtype == torch.bfloat16
    if quantized:
        # the hosted codes are never rewritten
        assert torch.equal(codes, net.transformer_blocks[0].attn.to_k.get_base_layer().weight.qdata)
    assert getattr(net, video_lora.LORAS_BAKED_ATTR) is True


def test_stacked_adapters_sum(tmp_path):
    p1, s1 = _community(tmp_path, "one", 1)
    p2, s2 = _community(tmp_path, "two", 2)
    net = _net()
    x = torch.randn(3, D, dtype = torch.bfloat16)
    base = net.transformer_blocks[0].attn.to_v(x).float()
    assert video_lora.attach_side_branch_(net, [(p1, 1.0), (p2, -0.5)], family = H3) == 3
    layer = net.transformer_blocks[0].attn.to_v
    assert layer.lora_A[video_lora.SIDE_BRANCH_ADAPTER].weight.shape == (8, D)
    want = base.clone()
    for st, w in ((s1, 1.0), (s2, -0.5)):
        a = st["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"]
        b = st["diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"][96:]
        want += (x.float() @ a.t()) @ b.t() * w
    assert torch.allclose(layer(x).float(), want, atol = 2e-2, rtol = 2e-2)


def test_side_branch_keeps_the_bf16_weight(tmp_path):
    path, _ = _community(tmp_path)
    net = _net()
    before = net.transformer_blocks[0].attn.to_q.weight.detach().clone()
    video_lora.attach_side_branch_(net, [(path, 1.0)], family = H3)
    assert torch.equal(before, net.transformer_blocks[0].attn.to_q.get_base_layer().weight)


def test_side_branch_refuses_before_attaching(tmp_path):
    path, _ = _community(tmp_path)
    net = _net()
    del net.transformer_blocks[0].attn.to_v
    with pytest.raises(ValueError, match = "does not have"):
        video_lora.attach_side_branch_(net, [(path, 1.0)], family = H3)
    assert type(net.transformer_blocks[0].attn.to_q) is torch.nn.Linear


def test_switch_is_h3_only_and_on_by_default(monkeypatch):
    class H3Fam:
        name, label, modular_workflow = "minimax-h3", "MiniMax-H3", "fl2va"

    class Wan:
        name = "wan2.2"

    loras = [("x", 1.0)]
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    assert video_lora.side_branch_enabled(H3Fam)
    assert not video_lora.side_branch_enabled(Wan)
    # the hosted codes are never rewritten, so an unset precision keeps the hosted pick and int8 is no longer refused
    assert video_lora.dense_transformer_quant(H3Fam, None, loras) is None
    assert video_lora.load_refusal(H3Fam, "pipeline", "int8", loras) is None
    monkeypatch.setenv(video_lora.SIDE_BRANCH_ENV, "0")
    assert "bfloat16" in video_lora.load_refusal(H3Fam, "pipeline", "fp8", loras)
    assert not video_lora.side_branch_enabled(H3Fam)
    assert video_lora.dense_transformer_quant(H3Fam, None, loras) == "none"
    assert video_lora.load_refusal(H3Fam, "pipeline", "int8", loras) is not None


def test_side_branch_reaches_through_the_small_m_pad_wrapper(tmp_path):
    from core.inference.diffusion_quant_pad import PadToMinM

    path, _ = _community(tmp_path)
    net = _net(True)
    attn = net.transformer_blocks[0].attn
    attn.to_k = PadToMinM(attn.to_k)
    assert video_lora.attach_side_branch_(net, [(path, 1.0)], family = H3) == 3
    assert type(attn.to_k) is PadToMinM and hasattr(attn.to_k.inner, "lora_A")


def test_hosted_fp8_is_refused_before_the_load(monkeypatch):
    # On Ampere the hosted fp8 denoiser becomes stored-fp8 native layers (not nn.Linear), which the side branch
    # cannot wrap, so the pick is refused up front instead of failing on every projection after the load.
    class H3Fam:
        name, label, modular_workflow = "minimax-h3", "MiniMax-H3", "fl2va"

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    loras = [("x", 1.0)]
    why = video_lora.load_refusal(H3Fam, "pipeline", "fp8", loras)
    assert why is not None and "'fp8'" in why and "int8" in why
    assert video_lora.load_refusal(H3Fam, "pipeline", "int8", loras) is None
    assert video_lora.load_refusal(H3Fam, "pipeline", "none", loras) is None
    assert video_lora.load_refusal(H3Fam, "pipeline", None, loras) is None


def test_side_branch_refuses_a_non_linear_layer(tmp_path):
    from core.inference.diffusion_native_quant import NATIVE_FP8, native_linear_class

    path, _ = _community(tmp_path)
    net = _net()
    attn = net.transformer_blocks[0].attn
    stand_in = torch.nn.Linear(D, 48, bias = False, device = "meta", dtype = torch.bfloat16)
    codes = torch.zeros(48, D).to(torch.float8_e4m3fn)
    attn.to_k = native_linear_class()(stand_in, NATIVE_FP8, codes = codes, scale = torch.ones(48, 1))
    with pytest.raises(ValueError, match = "not a Linear"):
        video_lora.attach_side_branch_(net, [(path, 1.0)], family = H3)
    assert type(attn.to_q) is torch.nn.Linear


@pytest.mark.parametrize(
    "key",
    [
        "diffusion_model.blocks.0.adaln_proj.linear",
        "transformer.transformer_blocks.0.adaln_proj.linear",
        "transformer.norm_out.linear",
        "transformer.time_embedder.linear_1",
        "lora_unet_blocks_0_adaln_proj_linear",
        "lora_unet_final_layer_adaln_proj_linear",
        "lora_unet_time_embedder_proj_in",
    ],
)
def test_modulation_lora_pins_the_released_denoiser(tmp_path, monkeypatch, key):
    # The hosted int8 H3 denoiser is the pruned-modulation (curve) form: adaln_proj / norm_out take 8 inputs, not
    # 2688, and the time embedder is replaced, so an adapter on those layers cannot ride on it.
    class H3Fam:
        name, label, modular_workflow = "minimax-h3", "MiniMax-H3", "fl2va"

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    path = tmp_path / "mod.safetensors"
    save_file(
        {f"{key}.lora_A.weight": torch.zeros(4, D), f"{key}.lora_B.weight": torch.zeros(8, 4)},
        str(path),
    )
    resolved = (("mod", str(path), 1.0, None),)
    assert video_lora.side_branch_transformer_quant(H3Fam, None, resolved) == "none"
    assert video_lora.side_branch_transformer_quant(H3Fam, "auto", resolved) == "none"
    assert video_lora.side_branch_transformer_quant(H3Fam, "none", resolved) == "none"
    with pytest.raises(ValueError, match = "pruned modulation"):
        video_lora.side_branch_transformer_quant(H3Fam, "int8", resolved)
    monkeypatch.setenv(video_lora.SIDE_BRANCH_ENV, "0")
    assert video_lora.side_branch_transformer_quant(H3Fam, None, resolved) is None


def test_attention_lora_keeps_the_hosted_int8_pick(tmp_path, monkeypatch):
    class H3Fam:
        name, label, modular_workflow = "minimax-h3", "MiniMax-H3", "fl2va"

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    path, _ = _community(tmp_path)
    resolved = (("c", str(path), 1.0, None),)
    assert video_lora.side_branch_transformer_quant(H3Fam, None, resolved) is None
    assert video_lora.side_branch_transformer_quant(H3Fam, "int8", resolved) == "int8"


def test_load_repins_after_resolving_the_loras():
    import inspect

    from core.inference import video

    src = inspect.getsource(video.VideoBackend)
    resolve_at = src.index("baked_loras = video_lora.resolve(")
    pin_at = src.index("video_lora.side_branch_transformer_quant(", resolve_at)
    assert pin_at < src.index("is_h3_native(fam, kind)", resolve_at)


class _H3PlanFam:
    name, label, modular_workflow = "minimax-h3", "MiniMax-H3", "fl2va"


def _modulation_file(tmp_path, key = "diffusion_model.blocks.0.adaln_proj.linear"):
    path = tmp_path / "mod.safetensors"
    save_file(
        {f"{key}.lora_A.weight": torch.zeros(4, D), f"{key}.lora_B.weight": torch.zeros(8, 4)},
        str(path),
    )
    return str(path)


def _hub(
    monkeypatch,
    headers,
    cached = None,
    *,
    offline = False,
):
    """A Hub whose repos hold one LoRA each: ``{repo: file or exception}``; ``cached``: ``{repo: older file on disk}``."""
    import types

    import huggingface_hub
    from safetensors import safe_open

    from core.inference import diffusion_lora
    from utils import hf_xet_fallback

    asked = []

    def answer(repo):
        found = headers[repo]
        if callable(found):
            found = found()
        if isinstance(found, Exception):
            raise found
        return found

    def listing(self, repo, **_k):
        asked.append(("list", repo, self.token))
        answer(repo)
        return ["README.md", "x.safetensors"]

    def header(
        _self,
        repo,
        name,
        *,
        token = None,
        **_k,
    ):
        asked.append(("header", f"{repo}/{name}", token))
        with safe_open(answer(repo), framework = "pt") as f:
            return types.SimpleNamespace(tensors = dict.fromkeys(f.keys()))

    def from_cache(
        repo,
        name,
        _token = None,
        *,
        local_files_only = False,
        **_k,
    ):
        assert local_files_only, "a plan downloads nothing"
        if repo not in (cached or {}):
            raise FileNotFoundError(f"{repo} is not cached")
        return cached[repo]

    real_pick = diffusion_lora._pick_repo_weight_file

    def pick(
        repo,
        token,
        local_files_only = False,
    ):
        if not local_files_only:
            return real_pick(repo, token)
        if repo not in (cached or {}):
            raise FileNotFoundError(f"{repo} is not cached")
        return "x.safetensors"

    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: offline)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", listing)
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", header)
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", from_cache)
    monkeypatch.setattr(diffusion_lora, "hf_hub_download_with_xet_fallback", from_cache)
    monkeypatch.setattr(diffusion_lora, "_pick_repo_weight_file", pick)
    return asked


def _hub_refusal(kind = "GatedRepoError"):
    import httpx
    from huggingface_hub import errors

    url = "https://huggingface.co/me/style/resolve/main/x.safetensors"
    response = httpx.Response(401, request = httpx.Request("GET", url))
    return getattr(errors, kind)(
        f"401 Client Error. Access is restricted. {url}", response = response
    )


def _resolve_to(monkeypatch, path):
    seen = {}

    def fake_resolve(specs, **kw):
        seen.update(kw)
        if path is None:
            raise FileNotFoundError("not cached")
        return (("x", path, 1.0, None),)

    monkeypatch.setattr(video_lora, "resolve", fake_resolve)
    return seen


def test_plan_pins_the_released_denoiser_for_a_modulation_lora(tmp_path, monkeypatch):
    # Planned before the denoiser shards: an adaln_proj LoRA with precision unset must stage the released bf16
    # shards, not the hosted int8 checkpoint the assembly would then abandon.
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    seen = _resolve_to(monkeypatch, _modulation_file(tmp_path))
    loras = [("x", 1.0)]
    assert video_lora.planned_side_branch_quant(_H3PlanFam, None, loras, hf_token = None) == "none"
    assert seen["local_files_only"] is True
    with pytest.raises(ValueError, match = "pruned modulation"):
        video_lora.planned_side_branch_quant(_H3PlanFam, "int8", loras, hf_token = None)


def test_plan_keeps_the_int8_pick_for_an_attention_lora(tmp_path, monkeypatch):
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    path, _ = _community(tmp_path)
    _resolve_to(monkeypatch, path)
    loras = [("x", 1.0)]
    assert video_lora.planned_side_branch_quant(_H3PlanFam, None, loras, hf_token = None) is None
    assert video_lora.planned_side_branch_quant(_H3PlanFam, "int8", loras, hf_token = None) == "int8"


def test_plan_without_a_hub_answer_stages_the_released_denoiser(monkeypatch):
    # Neither a header nor a cached copy: the targets are unknown, and the released denoiser takes them all.
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    _hub(monkeypatch, {"me/style": ConnectionError("no route")})
    loras = [("me/style", 1.0)]
    assert video_lora.planned_side_branch_quant(_H3PlanFam, None, loras, hf_token = None) == "none"
    assert video_lora.planned_side_branch_quant(_H3PlanFam, "int8", loras, hf_token = None) == "int8"
    assert video_lora.planned_side_branch_quant(_H3PlanFam, "fp8", loras, hf_token = None) == "fp8"


def test_download_planners_decide_before_planning_the_denoiser():
    import inspect

    from core.inference import video
    for fn, marker in (
        (video.VideoBackend.download_plan, "_h3_planned_auto_denoiser_scheme("),
        (video.VideoBackend._run_load, "_denoiser_prequant_verified("),
    ):
        src = inspect.getsource(fn)
        pin_at = src.index("video_lora.planned_side_branch_quant(")
        assert pin_at < src.index("is_h3_native(fam, kind)")
        assert pin_at < src.index(marker)


def test_lora_fuse_status_names_the_unmerged_side_branch(tmp_path, monkeypatch):
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    path, _ = _community(tmp_path)
    pipe = torch.nn.Module()
    pipe.transformer = _net()
    video_lora.attach_side_branch_(pipe.transformer, [(path, 1.0)], family = H3)
    video_lora.mark_baked(pipe, (("c", path, 1.0),), [{"id": "c", "weight": 1.0}])
    assert video_lora.lora_fuse_status(pipe) == "side_branch"
    assert getattr(pipe, video_lora.LORAS_BAKED_ATTR) is True
    assert getattr(pipe.transformer, video_lora.LORAS_BAKED_ATTR) is True

    merged = torch.nn.Module()
    merged.transformer = _net()
    video_lora.mark_baked(merged, (("c", path, 1.0),), [{"id": "c", "weight": 1.0}])
    assert video_lora.lora_fuse_status(merged) == "baked"
    video_lora.mark_baked(merged, (), [])
    assert video_lora.lora_fuse_status(merged) is None


def test_plan_reads_the_hub_header_of_a_lora_not_on_disk(tmp_path, monkeypatch):
    from models.inference import LoraSpec

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    attn, _ = _community(tmp_path)
    mod = _modulation_file(tmp_path)
    asked = _hub(monkeypatch, {"me/style": attn, "me/mod": mod})

    def plan(
        loras,
        quant = None,
        token = "tok",
    ):
        return video_lora.planned_side_branch_quant(_H3PlanFam, quant, loras, hf_token = token)

    assert plan([("me/style", 0.8)]) is None
    assert asked == [("list", "me/style", "tok"), ("header", "me/style/x.safetensors", "tok")]
    assert plan([LoraSpec(id = "me/style", weight = 0.8), LoraSpec(id = "me/mod", weight = 0)]) is None
    assert plan([("me/style:x.safetensors", 0.8)]) is None
    asked.clear()
    assert plan([("me/style", 0.8)], token = " ") is None
    assert [token for *_, token in asked] == [None, None]
    assert plan([("me/style", 0.8)], "int8") == "int8"
    assert plan([("me/mod", 0.8)]) == "none"
    assert plan([("me/style", 0.8), ("me/mod", 0.8)]) == "none"
    with pytest.raises(ValueError, match = "pruned modulation"):
        plan([("me/mod", 0.8)], "int8")
    asked.clear()
    assert plan([("me/mod", 0.8)], "none") == "none"
    assert plan([("me/mod", 0.8)], "fp8") == "fp8"
    assert asked == []


@pytest.mark.parametrize("now_modulates", [False, True])
def test_plan_judges_the_file_on_the_hub_not_an_older_copy(tmp_path, monkeypatch, now_modulates):
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    attn, _ = _community(tmp_path)
    mod = _modulation_file(tmp_path)
    new, old = (mod, attn) if now_modulates else (attn, mod)
    loras = [("me/style", 1.0)]
    _hub(monkeypatch, {"me/style": new}, cached = {"me/style": old})
    planned = video_lora.planned_side_branch_quant(_H3PlanFam, None, loras, hf_token = None)
    assert planned == ("none" if now_modulates else None)
    # No answer: the copy on disk is what the load takes too.
    _hub(monkeypatch, {"me/style": ConnectionError("no route")}, cached = {"me/style": old})
    planned = video_lora.planned_side_branch_quant(_H3PlanFam, None, loras, hf_token = None)
    assert planned == (None if now_modulates else "none")


def test_offline_plan_asks_no_hub(tmp_path, monkeypatch):
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    attn, _ = _community(tmp_path)
    asked = _hub(monkeypatch, {"me/style": attn}, cached = {"me/style": attn}, offline = True)
    loras = [("me/style", 1.0)]
    assert video_lora.planned_side_branch_quant(_H3PlanFam, None, loras, hf_token = None) is None
    assert asked == []


def test_plan_does_not_wait_for_a_stalled_hub(monkeypatch):
    import threading
    import time

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    monkeypatch.setattr(video_lora, "_HUB_PLAN_SECONDS", 0.2)
    release = threading.Event()
    _hub(monkeypatch, {"me/style": lambda: release.wait(60) and ConnectionError("late")})
    start = time.monotonic()
    try:
        planned = video_lora.planned_side_branch_quant(
            _H3PlanFam, None, [("me/style", 1.0)], hf_token = None
        )
    finally:
        release.set()
    assert planned == "none"
    assert time.monotonic() - start < 30


def test_repeated_plans_do_not_pile_up_readers_of_a_stalled_hub(monkeypatch):
    import threading

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    monkeypatch.setattr(video_lora, "_HUB_PLAN_SECONDS", 0.1)
    monkeypatch.setattr(video_lora, "_HUB_PLAN_READERS", threading.BoundedSemaphore(2))
    release = threading.Event()
    asked = _hub(monkeypatch, {"me/style": lambda: release.wait(60) and ConnectionError("late")})
    try:
        for _ in range(5):
            planned = video_lora.planned_side_branch_quant(
                _H3PlanFam, None, [("me/style", 1.0)], hf_token = None
            )
            assert planned == "none"
        assert len(asked) == 2
    finally:
        release.set()
    # The slots come back once the stalled readers end.
    assert video_lora._HUB_PLAN_READERS.acquire(timeout = 30)
    assert video_lora._HUB_PLAN_READERS.acquire(timeout = 30)


@pytest.mark.parametrize("quant", [None, "int8"])
@pytest.mark.parametrize("kind", ["GatedRepoError", "RepositoryNotFoundError"])
def test_plan_and_load_stop_at_a_lora_they_may_not_read(monkeypatch, kind, quant):
    # Before the denoiser's download, which such a load could never use.
    from core.inference.diffusion_lora import LoraSelectionError

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    _hub(monkeypatch, {"me/style": _hub_refusal(kind)})
    for extra in ({}, {"local_files_only": False}, {"local_files_only": True}):
        with pytest.raises(LoraSelectionError) as refused:
            video_lora.planned_side_branch_quant(
                _H3PlanFam, quant, [("me/style", 1.0)], hf_token = "hf_secret", **extra
            )
        assert "http" not in str(refused.value) and "hf_secret" not in str(refused.value)


def test_a_load_keeps_the_denoiser_it_planned_with_its_loras(tmp_path, monkeypatch):
    """The download already left the released shards out, so the load must not decide a second time."""
    pytest.importorskip("diffusers")
    from core.inference import video as video_mod

    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    attn, _ = _community(tmp_path)
    seen = {}

    class Reached(Exception):
        pass

    def modular(self, **kwargs):
        seen.update(kwargs)
        raise Reached

    backend = video_mod.VideoBackend()
    monkeypatch.setattr(video_mod.VideoBackend, "_load_h3_modular_pipeline", modular)
    for path, quant in ((attn, None), (_modulation_file(tmp_path), "none")):
        _resolve_to(monkeypatch, path)
        with pytest.raises(Reached):
            backend.load_pipeline(
                "MiniMaxAI/MiniMax-H3",
                model_kind = "pipeline",
                loras = [("me/style", 1.0)],
                _h3_auto_denoiser_planned = "int8",
            )
        assert seen["transformer_quant"] == quant
        if quant is None:
            assert seen["_h3_auto_denoiser_planned"] == "int8"
