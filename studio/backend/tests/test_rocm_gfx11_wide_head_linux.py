# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux ROCm on gfx11 (#25195): newer wheels compute a head of 512 wrong in fused kernels."""

import contextlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
attention = pytest.importorskip("torch.nn.attention")

from core.inference import diffusion_vae_attn_chunked as C  # noqa: E402

F = torch.nn.functional


class _Q:
    is_nested = requires_grad = False
    dtype = torch.float32

    def __init__(
        self,
        head_dim = 512,
        index = 0,
    ):
        self.shape = (1, 1, 4096, head_dim)
        self.device = torch.device("cuda", index)


def _one_current_card(monkeypatch, refusing):
    current = [0]

    @contextlib.contextmanager
    def device(card):
        before, current[0] = current[0], torch.device(card).index
        yield
        current[0] = before

    monkeypatch.setattr(torch.cuda, "device", device)
    for kernel in ("flash", "efficient"):
        monkeypatch.setattr(
            torch.backends.cuda,
            f"can_use_{kernel}_attention",
            lambda params, debug: current[0] != refusing,
        )
    return current


@pytest.fixture
def linux_rocm(monkeypatch):
    from utils.hardware import amd

    try:
        from core import _rocm_wide_head_sdpa as G
    except ImportError:
        G = None
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "hip", "7.15.26333", raising = False)
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising = False)

    def host(
        kfd,
        archs = None,
        takes = True,
    ):
        archs = archs or kfd
        monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda *a: kfd)

        def properties(d = 0):
            # torch.device(<int>) raises on a CPU-only torch; ints must not go through it.
            index = d if isinstance(d, int) else torch.device(d).index
            return types.SimpleNamespace(gcnArchName = archs[index])

        monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device", contextlib.nullcontext)
        empty = torch.empty
        monkeypatch.setattr(torch, "empty", lambda *a, device = None, **k: empty(*a, **k))
        monkeypatch.setattr(torch.backends.cuda, "SDPAParams", lambda *a: a)
        for kernel in ("flash", "efficient", "cudnn"):
            monkeypatch.setattr(
                torch.backends.cuda,
                f"can_use_{kernel}_attention",
                lambda params, debug, kernel = kernel: takes and kernel != "cudnn",
                raising = False,
            )
        if G is not None:
            monkeypatch.setattr(G, "_VERDICT", {})
            exists = G.os.path.exists
            monkeypatch.setattr(
                G.os.path,
                "exists",
                lambda p: False if p in ("/dev/dxg", "/dev/kfd") else exists(p),
            )
            G._linux_may_have_gfx11.cache_clear()
        return G

    yield host
    if G is not None:
        G._linux_may_have_gfx11.cache_clear()


@pytest.mark.parametrize("head_dim", [384, 512])
@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151"])
def test_gfx11_wide_head_is_not_a_fused_call(linux_rocm, arch, head_dim):
    linux_rocm([arch])
    q = _Q(head_dim)
    assert C.fused_sdpa_available(q, q, q) is False


@pytest.mark.parametrize(
    "arch, head_dim", [("gfx1151", 256), ("gfx1201", 512), ("gfx942", 512), ("gfx1030", 512)]
)
def test_other_heads_and_cards_keep_their_kernel(linux_rocm, arch, head_dim):
    linux_rocm([arch])
    q = _Q(head_dim)
    assert C.fused_sdpa_available(q, q, q) is True


def test_mixed_cards_are_judged_one_by_one(linux_rocm):
    linux_rocm(["gfx1201", "gfx1151"])
    assert [C.fused_sdpa_available(q, q, q) for q in (_Q(index = 0), _Q(index = 1))] == [True, False]


def test_fp32_vae_attention_never_reaches_the_stock_kernel(linux_rocm, monkeypatch):
    linux_rocm(["gfx1151"])
    monkeypatch.setattr(C, "fused_sdpa_available", lambda q, k, v: False)
    q, k, v = (torch.randn(1, 1, 64, 512) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v)

    class _OnCard(torch.Tensor):
        device = property(lambda self: torch.device("cuda", 0))

    explicit = []
    monkeypatch.setattr(C, "fp32_math_sdpa", lambda q, k, v, scale = None: explicit.append(1) or ref)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())
    with C.chunked_attention_mode(2**30):
        F.scaled_dot_product_attention(*(t.as_subclass(_OnCard) for t in (q, k, v)))
    assert explicit == [1]


class _UNet2DConditionModel:
    pass


@pytest.mark.parametrize(
    "arch, takes, allowed",
    [("gfx1151", True, False), ("gfx1151", False, True), ("gfx1201", True, True)],
)
def test_vae_decode_compiles_unless_its_head_would_be_wrong(
    linux_rocm, monkeypatch, arch, takes, allowed
):
    from core.inference import diffusion_speed as S

    linux_rocm([arch], takes = takes)
    monkeypatch.setattr(S, "_fused_vae_planned", lambda pipe: False)
    monkeypatch.setattr(S, "_rocm_fused_vae_planned", lambda pipe: False)
    monkeypatch.setattr(S, "_UNET_WHOLE_COMPILE", frozenset({"_UNet2DConditionModel"}))
    # A VAE that cannot be inspected counts as wide.
    pipe = types.SimpleNamespace(unet = _UNet2DConditionModel(), vae = object())
    assert S._vae_decode_compile_allowed(pipe, "default") is allowed


@pytest.mark.parametrize("by_probe, untrusted", [(True, False), (False, True)])
def test_kernels_the_probe_turned_off_do_not_count_as_wrong(
    linux_rocm, monkeypatch, by_probe, untrusted
):
    """Kernels off for good leave wide heads on math already; off for a moment says nothing."""
    from core.inference import diffusion_attention as A

    G = linux_rocm(["gfx1102"], takes = False)
    monkeypatch.setattr(
        A, "_ROCM_GUARD_DISABLED", {"flash", "mem_efficient"} if by_probe else set()
    )
    with attention.sdpa_kernel([attention.SDPBackend.MATH]):
        assert G.linux_wide_heads_untrusted(torch.device("cuda", 0)) is untrusted
    assert G._VERDICT == {}
    linux_rocm(["gfx1102"], takes = True)  # turned back on, and this torch takes the head
    assert G.linux_wide_heads_untrusted(torch.device("cuda", 0)) is True


@pytest.mark.parametrize(
    "arch, takes, apart",
    [("gfx1151", True, True), ("gfx1151", False, True), ("gfx1201", True, False)],
)
def test_latents_from_a_wrong_vae_are_not_reused(linux_rocm, arch, takes, apart):
    from core.training import diffusion_train_extras as X
    linux_rocm([arch], takes = takes)
    assert bool(X._latent_cache_salt()) is apart


@pytest.mark.parametrize(
    "arch, takes, apart",
    [("gfx1151", True, True), ("gfx1151", False, True), ("gfx1201", True, False)],
)
def test_captions_from_a_wrong_gemma_4_are_not_reused(
    linux_rocm, monkeypatch, tmp_path, arch, takes, apart
):
    import core.inference.video_ltx25 as v25
    from core.training import diffusion_dit_trainer as dit
    from core.training.diffusion_train_extras import PersistentConditioningCache

    cfg = types.SimpleNamespace(base_model = "Lightricks/LTX-2.5-Diffusers", hf_token = None)
    monkeypatch.setattr(v25, "ltx25_te_prequant_sources", lambda quant, base: {})
    monkeypatch.setenv(v25.LTX25_TE_QUANT_ENV, "0")
    monkeypatch.delenv("UNSLOTH_LTX25_TE_BOS", raising = False)
    linux_rocm([arch], takes = takes)
    assert (dit._ltx25_conditioning_key(cfg) != "te-bf16-pack-bos") is apart
    # No other trained family has a text encoder with such heads: their captions stay.
    cache = PersistentConditioningCache(str(tmp_path), "z-image", 64)
    assert cache.text_key("a cat").startswith("txt_v1_z-image_")


def test_a_card_is_judged_while_another_one_is_current(linux_rocm, monkeypatch):
    G = linux_rocm(["gfx1036", "gfx1100"])
    current = _one_current_card(monkeypatch, refusing = 0)
    assert G.linux_wide_heads_untrusted(torch.device("cuda", 1)) is True
    assert current == [0]


def _installed(G, monkeypatch):
    seen = []

    def stock(q, k, v, *args, **kwargs):
        seen.append(set(attention._cur_sdpa_kernel_backends()) == {attention.SDPBackend.MATH})
        return "out"

    monkeypatch.setattr(F, "scaled_dot_product_attention", stock)
    if G is not None:
        G.install_rocm_wide_head_sdpa_guard()
    return seen


def test_worker_guard_runs_wide_heads_on_math(linux_rocm, monkeypatch):
    seen = _installed(linux_rocm(["gfx1201", "gfx1151"]), monkeypatch)
    for q in (_Q(512, 1), _Q(256, 1), _Q(512, 0)):
        assert F.scaled_dot_product_attention(q, q, q) == "out"
    assert seen == [True, False, False]


def test_worker_guard_leaves_a_refusing_torch_alone(linux_rocm, monkeypatch):
    G = linux_rocm(["gfx1151"], takes = False)
    seen = _installed(G, monkeypatch)
    q = _Q()
    F.scaled_dot_product_attention(q, q, q)
    assert seen == [False]
    assert G.linux_wide_heads_untrusted(q.device) is False


@pytest.mark.parametrize("kfd", [["gfx1201"], ["gfx942", "gfx942"], ["gfx1030"], None])
def test_hosts_without_gfx11_are_not_wrapped(linux_rocm, monkeypatch, kfd):
    G = linux_rocm(kfd, ["unread"])
    stock = F.scaled_dot_product_attention
    monkeypatch.setattr(F, "scaled_dot_product_attention", stock)
    assert G.install_rocm_wide_head_sdpa_guard() is False
    assert F.scaled_dot_product_attention is stock
