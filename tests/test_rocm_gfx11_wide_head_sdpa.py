# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Linux ROCm gfx11 (#25195): newer wheels compute fused heads wider than 256 wrong."""

import contextlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
attention = pytest.importorskip("torch.nn.attention")

import unsloth.import_fixes as fixes  # noqa: E402

F = torch.nn.functional
FLAG = "_unsloth_windows_rocm_wide_head_guard"
# (gfx_target_version, gcnArchName)
GFX1100, GFX1151, GFX1201, GFX942, GFX1030 = 110000, 110501, 120001, 90402, 100300


class _CudaTensor(torch.Tensor):
    index = 0

    @property
    def device(self):
        return torch.device("cuda", self.index)


def _on_card(index = 0, head_dim = 512):
    cls = type(f"_Cuda{index}", (_CudaTensor,), {"index": index})
    return torch.zeros(1, 2, 4, head_dim).as_subclass(cls)


@pytest.fixture
def linux_rocm(monkeypatch, tmp_path):
    stock = F.scaled_dot_product_attention
    while getattr(stock, FLAG, False) and getattr(stock, "__wrapped__", None) is not None:
        stock = stock.__wrapped__
    monkeypatch.setattr(F, "scaled_dot_product_attention", stock)
    for name in ("UNSLOTH_ALLOW_ROCM_WIDE_HEAD_FUSED_SDPA", "HSA_OVERRIDE_GFX_VERSION"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "hip", "7.15.26333", raising = False)
    monkeypatch.setattr(fixes, "_ROCM_WIDE_HEAD_VERDICT", {}, raising = False)
    exists = fixes.os.path.exists
    monkeypatch.setattr(
        fixes.os.path, "exists", lambda p: False if p in ("/dev/dxg", "/dev/kfd") else exists(p)
    )
    queries = []

    def host(
        targets,
        archs = (),
        takes = True,
    ):
        for i, version in enumerate((0, *targets)):  # node 0 is the CPU
            (tmp_path / str(i)).mkdir()
            text = f"simd_count {64 if version else 0}\ngfx_target_version {version}\n"
            (tmp_path / str(i) / "properties").write_text(text, encoding = "utf-8")
        if hasattr(fixes, "_linux_may_have_gfx11"):
            monkeypatch.setattr(fixes._linux_may_have_gfx11, "__defaults__", (str(tmp_path),))
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda d: types.SimpleNamespace(gcnArchName = archs[torch.device(d).index]),
        )
        monkeypatch.setattr(torch.cuda, "device", contextlib.nullcontext)
        empty = torch.empty
        monkeypatch.setattr(
            torch, "empty", lambda *a, device = None, **k: queries.append(device) or empty(*a, **k)
        )
        for kernel in ("flash", "efficient"):
            monkeypatch.setattr(
                torch.backends.cuda, f"can_use_{kernel}_attention", lambda params, debug: takes
            )
        return queries

    return host


@pytest.fixture
def sdpa_log(monkeypatch):
    seen = []

    def stock(q, k, v, *args, **kwargs):
        seen.append(set(attention._cur_sdpa_kernel_backends()))
        return "out"

    monkeypatch.setattr(F, "scaled_dot_product_attention", stock)
    return seen


MATH_ONLY = {attention.SDPBackend.MATH}


@pytest.mark.parametrize("target, arch", [(GFX1151, "gfx1151"), (GFX1100, "gfx1100:xnack-")])
@pytest.mark.parametrize("head_dim", [384, 512])
def test_gfx11_wide_head_runs_on_math(linux_rocm, sdpa_log, target, arch, head_dim):
    linux_rocm([target], [arch])
    fixes.fix_rocm_wide_head_sdpa()
    q = _on_card(head_dim = head_dim)
    before = set(attention._cur_sdpa_kernel_backends())
    assert F.scaled_dot_product_attention(q, q, q, is_causal = True) == "out"
    assert sdpa_log == [MATH_ONLY]
    assert set(attention._cur_sdpa_kernel_backends()) == before


def test_gfx11_heads_up_to_256_keep_their_kernels(linux_rocm, sdpa_log):
    queries = linux_rocm([GFX1151], ["gfx1151"])
    assert fixes.fix_rocm_wide_head_sdpa() is True
    q = _on_card(head_dim = 256)
    F.scaled_dot_product_attention(q, q, q)
    assert sdpa_log != [MATH_ONLY] and queries == []


def test_a_torch_that_refuses_the_head_is_left_alone(linux_rocm, sdpa_log):
    """Not even process-wide flags move, so an overlapping narrow call keeps its kernel."""
    queries = linux_rocm([GFX1151], ["gfx1151"], takes = False)
    fixes.fix_rocm_wide_head_sdpa()
    q = _on_card()
    for _ in range(3):
        F.scaled_dot_product_attention(q, q, q)
    assert len(sdpa_log) == 3 and MATH_ONLY not in sdpa_log
    assert len(queries) == 1


def test_a_refusal_seen_while_the_fused_kernels_are_off_is_not_kept(linux_rocm, sdpa_log):
    """can_use_* also says no when the caller turned a backend off."""
    linux_rocm([GFX1151], ["gfx1151"], takes = False)
    fixes.fix_rocm_wide_head_sdpa()
    q = _on_card()
    with attention.sdpa_kernel([attention.SDPBackend.MATH]):
        F.scaled_dot_product_attention(q, q, q)
    assert fixes._ROCM_WIDE_HEAD_VERDICT == {}


@pytest.mark.parametrize("target", [GFX1201, GFX942, GFX1030])
def test_hosts_without_gfx11_are_not_wrapped(linux_rocm, target):
    linux_rocm([target], ["unread"])
    stock = F.scaled_dot_product_attention
    assert fixes.fix_rocm_wide_head_sdpa() is False
    assert F.scaled_dot_product_attention is stock


def test_mixed_cards_are_judged_one_by_one(linux_rocm, sdpa_log):
    linux_rocm([GFX1201, GFX1151], ["gfx1201", "gfx1151"])
    assert fixes.fix_rocm_wide_head_sdpa() is True
    for index in (0, 1, 0):
        q = _on_card(index)
        F.scaled_dot_product_attention(q, q, q)
    assert [s == MATH_ONLY for s in sdpa_log] == [False, True, False]


def test_a_card_is_judged_while_another_one_is_current(linux_rocm, sdpa_log, monkeypatch):
    """PyTorch's availability checks look at the current card, whatever card the tensor is on."""
    linux_rocm([GFX1201, GFX1151], ["gfx1036", "gfx1151"])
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
            lambda params, debug: current[0] == 1,
        )
    assert fixes.fix_rocm_wide_head_sdpa() is True
    q = _on_card(1)
    F.scaled_dot_product_attention(q, q, q)
    assert [s == MATH_ONLY for s in sdpa_log] == [True] and current == [0]


def test_an_override_to_gfx11_counts(linux_rocm, monkeypatch):
    linux_rocm([GFX1030], ["gfx1100"])
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    assert fixes.fix_rocm_wide_head_sdpa() is True


@pytest.mark.parametrize(
    "device, installed", [("/dev/dxg", True), ("/dev/kfd", True), (None, False)]
)
def test_without_a_topology_the_device_node_decides(linux_rocm, monkeypatch, device, installed):
    linux_rocm([], [])
    monkeypatch.setattr(fixes._linux_may_have_gfx11, "__defaults__", ("/nonexistent/nodes",))
    monkeypatch.setattr(fixes.os.path, "exists", lambda p: p == device)
    assert fixes.fix_rocm_wide_head_sdpa() is installed


def test_an_unreadable_card_runs_on_math(linux_rocm, sdpa_log):
    linux_rocm([GFX1151], [""])
    fixes.fix_rocm_wide_head_sdpa()
    q = _on_card()
    F.scaled_dot_product_attention(q, q, q)
    assert sdpa_log == [MATH_ONLY] and fixes._ROCM_WIDE_HEAD_VERDICT == {}


def test_install_opens_no_gpu(linux_rocm, monkeypatch):
    linux_rocm([GFX1151], ["gfx1151"])

    def boom(*args, **kwargs):
        raise AssertionError("the import-time install touched the GPU")

    for name in ("get_device_properties", "device_count", "current_device", "is_available"):
        monkeypatch.setattr(torch.cuda, name, boom)
    assert fixes.fix_rocm_wide_head_sdpa() is True


def test_opt_out_and_other_torch_builds(linux_rocm, monkeypatch):
    linux_rocm([GFX1151], ["gfx1151"])
    monkeypatch.setenv("UNSLOTH_ALLOW_ROCM_WIDE_HEAD_FUSED_SDPA", "1")
    assert fixes.fix_rocm_wide_head_sdpa() is False
    monkeypatch.delenv("UNSLOTH_ALLOW_ROCM_WIDE_HEAD_FUSED_SDPA")
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu128")
    assert fixes.fix_rocm_wide_head_sdpa() is False
