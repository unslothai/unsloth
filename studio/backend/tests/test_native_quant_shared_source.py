# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The on-card int8 build (``quantise_host_linears_on``) uploads each host Linear without a pinned staging copy on
an APU (gfx1151). On ROCm such an upload from the checkpoint's private mapping turns every copied page anonymous, so
it reads a read-only shared view of the same bytes instead; the view is only the copy source and never kept."""

from __future__ import annotations

import logging
import sys

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux /proc mappings")

SHARED_SOURCE_ENV = "UNSLOTH_NATIVE_QUANT_SHARED_SOURCE"
WIDTH = 512
SHAPES = {  # the Linears _keep quantises: (out, in)
    "blocks.0.q": (WIDTH, WIDTH),
    "blocks.0.ff": (2 * WIDTH, WIDTH),
    "blocks.0.out": (WIDTH, 2 * WIDTH),
    "blocks.1.q": (WIDTH, WIDTH),
    "blocks.1.ff": (2 * WIDTH, WIDTH),
    "blocks.1.out": (WIDTH, 2 * WIDTH),
    "head": (64, WIDTH),
}


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(WIDTH)
        self.q = torch.nn.Linear(WIDTH, WIDTH)
        self.ff = torch.nn.Linear(WIDTH, 2 * WIDTH, bias = False)
        self.out = torch.nn.Linear(2 * WIDTH, WIDTH)


class _Dit(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(2))
        self.head = torch.nn.Linear(WIDTH, 64)


def _keep(mod, name) -> bool:
    return isinstance(mod, torch.nn.Linear) and mod.in_features >= 512


def _mapping_perms(ptr: int) -> str:
    with open("/proc/self/maps") as fh:
        for line in fh:
            lo, _, hi = line.split()[0].partition("-")
            if int(lo, 16) <= ptr < int(hi, 16):
                return line.split()[1]
    return ""


_PR_GET_DUMPABLE, _PR_SET_DUMPABLE = 3, 4


def _prctl(*args):
    import ctypes
    return ctypes.CDLL(None, use_errno = True).prctl(*args, 0, 0, 0)


@pytest.fixture(autouse = True)
def dumpable():
    """A tool test clears PR_SET_DUMPABLE (pagemap turns root-owned); pin it so the per-page check runs."""
    before = _prctl(_PR_GET_DUMPABLE)
    _prctl(_PR_SET_DUMPABLE, 1)
    yield
    _prctl(_PR_SET_DUMPABLE, before)


@pytest.fixture
def rocm_mapping(monkeypatch):
    # what shared_mapping_wanted() answers on a ROCm torch; this host's torch is not one
    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    monkeypatch.delenv(SHARED_SOURCE_ENV, raising = False)


@pytest.fixture(autouse = True)
def unstaged(monkeypatch):
    # an APU: host_pinning_allowed() is False there, so the mover uploads without a pinned staging copy
    monkeypatch.setattr(nq._HostLinearMover, "_staging", lambda self, slot, nbytes: None)


def _mapped_dit(tmp_path, seed: int = 0):
    """A DiT whose quantised Linear weights are views of a MAP_PRIVATE file mapping, as safetensors loads them."""
    torch.manual_seed(seed)
    dit = _Dit().to(torch.bfloat16)
    total = sum(o * i for o, i in SHAPES.values())
    data = (torch.randn(total, dtype = torch.float32) * 0.05).to(torch.bfloat16)
    path = tmp_path / f"dit{seed}.bin"
    data.view(torch.int16).numpy().tofile(path)
    storage = torch.UntypedStorage.from_file(str(path), False, total * 2)
    whole = torch.tensor([], dtype = torch.bfloat16).set_(storage)
    at = 0
    for name, (o, i) in SHAPES.items():
        dit.get_submodule(name).weight = torch.nn.Parameter(
            whole[at : at + o * i].view(o, i), requires_grad = False
        )
        at += o * i
    return dit, whole


def _anon_copy(dit):
    """Same weights in anonymous memory: the reference host build."""
    ref = _Dit().to(torch.bfloat16)
    ref.load_state_dict({k: v.detach().clone() for k, v in dit.state_dict().items()})
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def _tensors(module) -> dict:
    out = {}
    for name, sub in module.named_modules():
        for key, buf in list(sub._buffers.items()) + list(sub._parameters.items()):
            if buf is not None:
                out[f"{name}.{key}"] = buf.detach()
    return out


def _assert_same_bytes(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        x, y = a[key], b[key]
        assert x.dtype == y.dtype and x.shape == y.shape, key
        assert torch.equal(
            x.contiguous().view(-1).view(torch.uint8), y.contiguous().view(-1).view(torch.uint8)
        ), key


def _build(
    dit,
    monkeypatch,
    device = "cpu",
    logger = None,
) -> list:
    """Quantise through the mover; returns the mapping perms each built Linear read its weight from."""
    seen: list = []
    real = nq.native_linear_class

    def spy_class():
        base = real()

        class Spy(base):
            def __init__(self, linear, *args, **kwargs):
                seen.append(_mapping_perms(linear.weight.data_ptr()))
                super().__init__(linear, *args, **kwargs)

        return Spy

    monkeypatch.setattr(nq, "native_linear_class", spy_class)
    ctx = nq.quantise_host_linears_on(device) if device is not None else None
    if ctx is None:
        assert nq.apply_native_weight_quant(
            dit, nq.NATIVE_INT8, filter_fn = _keep, act_int8 = True, logger = logger
        ) == len(SHAPES)
    else:
        with ctx:
            assert nq.apply_native_weight_quant(
                dit, nq.NATIVE_INT8, filter_fn = _keep, act_int8 = True, logger = logger
            ) == len(SHAPES)
    monkeypatch.setattr(nq, "native_linear_class", real)
    return seen


def test_unstaged_rocm_upload_reads_a_shared_mapping(tmp_path, monkeypatch, rocm_mapping, caplog):
    dit, _whole = _mapped_dit(tmp_path)
    ref = _anon_copy(dit)
    assert all(_mapping_perms(dit.get_submodule(n).weight.data_ptr())[3] == "p" for n in SHAPES)
    _build(ref, monkeypatch, device = None)
    log = logging.getLogger("nq-shared-test")
    with caplog.at_level(logging.INFO, logger = "nq-shared-test"):
        seen = _build(dit, monkeypatch, logger = log)
    # every upload read the read-only shared view, not the private mapping
    assert len(seen) == len(SHAPES) and all(
        p.startswith("r") and p[1] == "-" and p[3] == "s" for p in seen
    )
    _assert_same_bytes(_tensors(ref), _tensors(dit))
    assert f"built {len(SHAPES)} host linear(s) on cpu one at a time" in caplog.text
    assert (
        f"{len(SHAPES)} uploads" in caplog.text and "read a shared read-only mapping" in caplog.text
    )


def test_the_shared_view_never_stays_on_the_module(tmp_path, monkeypatch, rocm_mapping):
    dit, whole = _mapped_dit(tmp_path)
    _build(dit, monkeypatch)
    for key, t in _tensors(dit).items():
        if t.numel():
            assert (
                _mapping_perms(t.data_ptr())[3:4] != "s"
            ), key  # read-only: a later in-place write would fault
    # the source checkpoint view is untouched and still private
    assert _mapping_perms(whole.data_ptr())[3] == "p"


def test_kill_switch_uploads_from_the_private_mapping(tmp_path, monkeypatch, rocm_mapping, caplog):
    monkeypatch.setenv(SHARED_SOURCE_ENV, "0")
    dit, _whole = _mapped_dit(tmp_path)
    ref = _anon_copy(dit)
    _build(ref, monkeypatch, device = None)
    log = logging.getLogger("nq-shared-test")
    with caplog.at_level(logging.INFO, logger = "nq-shared-test"):
        seen = _build(dit, monkeypatch, logger = log)
    assert seen and all(p[3] == "p" for p in seen)
    _assert_same_bytes(_tensors(ref), _tensors(dit))
    assert "shared read-only mapping" not in caplog.text


def test_not_on_rocm_nothing_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_ROCM_SHARED_MAPPING", raising = False)
    monkeypatch.delenv(SHARED_SOURCE_ENV, raising = False)
    from core.inference.rocm_bf16 import is_rocm_torch

    if is_rocm_torch(torch):
        pytest.skip(reason = "a ROCm torch shares by default, so the not-ROCm path cannot run here")
    dit, _whole = _mapped_dit(tmp_path)
    seen = _build(dit, monkeypatch)
    assert seen and all(p[3] == "p" for p in seen)


def test_a_dirty_page_keeps_that_layers_private_source(tmp_path, monkeypatch, rocm_mapping):
    dit, whole = _mapped_dit(tmp_path)
    # write into the first weight: its pages turn anonymous and no longer equal the file
    first = dit.get_submodule("blocks.0.q").weight
    with torch.no_grad():
        first.data[0, 0] = 1.0
    ref = _anon_copy(dit)
    _build(ref, monkeypatch, device = None)
    seen = _build(dit, monkeypatch)
    assert seen[0][3] == "p"  # the written layer keeps its own (modified) bytes
    assert all(p[3] == "s" for p in seen[2:])  # layers whose pages are clean read the shared view
    _assert_same_bytes(_tensors(ref), _tensors(dit))


def test_a_staged_upload_still_reads_the_private_source(tmp_path, monkeypatch, rocm_mapping):
    # a discrete card stages through pinned memory: a CPU read, which leaves private pages clean
    monkeypatch.setattr(
        nq._HostLinearMover,
        "_staging",
        lambda self, slot, nbytes: torch.empty(nbytes, dtype = torch.uint8),
    )
    calls = {"n": 0}
    real = getattr(nq._HostLinearMover, "_shared_source", None)

    def counted(self, tensor):
        calls["n"] += 1
        return real(self, tensor)

    monkeypatch.setattr(nq._HostLinearMover, "_shared_source", counted, raising = False)
    dit, _whole = _mapped_dit(tmp_path)
    ref = _anon_copy(dit)
    _build(ref, monkeypatch, device = None)
    _build(dit, monkeypatch)
    assert calls["n"] == 0
    _assert_same_bytes(_tensors(ref), _tensors(dit))


def test_shared_copy_sources_never_raise_without_proc(monkeypatch, rocm_mapping):
    from core.inference import rocm_shared_mapping as rsm

    monkeypatch.setattr(rsm, "_private_file_maps", lambda *a, **k: [])
    src = rsm.SharedCopySources()
    assert src.view(torch.zeros(4)) is None
    src.close()
    monkeypatch.setattr(
        rsm, "_private_file_maps", lambda *a, **k: (_ for _ in ()).throw(OSError("no /proc"))
    )
    src = rsm.SharedCopySources()
    assert src.view(torch.zeros(4)) is None
    src.close()


def test_a_reused_window_address_reads_the_current_mapping(tmp_path, monkeypatch, rocm_mapping):
    # The per-tensor shard build maps and unmaps one window per weight; a later window can land on a freed address.
    import gc
    import mmap

    from core.inference.rocm_shared_mapping import SharedCopySources

    page = mmap.ALLOCATIONGRANULARITY
    path = tmp_path / "shard.bin"
    path.write_bytes(bytes([1]) * page + bytes([2]) * page)

    def window(offset):
        fh = open(path, "rb")
        try:
            mm = mmap.mmap(fh.fileno(), page, offset = offset, access = mmap.ACCESS_COPY)
        finally:
            fh.close()
        return torch.frombuffer(mm, dtype = torch.uint8, count = page)

    sources = SharedCopySources()
    first = window(0)
    address = first.data_ptr()
    assert torch.equal(sources.view(first), first)
    del first
    gc.collect()
    for _ in range(8):
        second = window(page)
        if second.data_ptr() == address:
            break
        del second
        gc.collect()
    else:
        pytest.skip(reason = "the kernel never reused the freed window address")
    got = sources.view(second)
    assert got is not None and torch.equal(got, second) and int(got[0]) == 2
    sources.close()
