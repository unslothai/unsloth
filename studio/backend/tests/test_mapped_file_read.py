# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The upload ring reads a mapped weight from its file on Windows, and every byte arrives as the copy would bring it."""

import contextlib
import ctypes
import os
import sys
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_fast_load as fl  # noqa: E402
from core.inference import mapped_file_read as mf  # noqa: E402

from ._sparse_file import extend_sparse  # noqa: E402

MIB = 1 << 20
SIZE = 6 * MIB + 1234  # ends inside a page and inside a chunk
WINDOWS = sys.platform == "win32"


def _open(path, size):
    """One storage per tensor inside one mapping, as safetensors hands a file out."""
    storage = torch.UntypedStorage.from_file(str(path), shared = False, nbytes = size)
    whole = torch.empty(0, dtype = torch.uint8).set_(storage, 0, (size,))
    return [whole[256 : 2 * MIB + 256].view(torch.bfloat16), whole[2 * MIB + 256 :]]


def _same(got, want):
    # as bytes: random bf16 weights hold NaN
    return all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(got, want))


@pytest.fixture
def mapped(tmp_path, monkeypatch):
    path = tmp_path / "weights.bin"
    path.write_bytes(os.urandom(SIZE))
    tensors = _open(path, SIZE)
    if not WINDOWS:
        base = tensors[0].data_ptr() - 256
        room = -(-SIZE // mf._PAGE) * mf._PAGE
        monkeypatch.setattr(mf, "mapped_file_read_enabled", lambda: True)
        monkeypatch.setattr(
            mf,
            "_windows_mapping",
            lambda at: mf.Mapping(base, room, str(path), written)
            if base <= at < base + room
            else None,
        )
    written: list = []
    return path, tensors, written


@pytest.fixture
def ring(monkeypatch):
    """The real ring without a card."""

    class Nothing:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: None

    real = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory = False, **k: real(*a, **k))
    monkeypatch.setattr(torch.cuda, "Stream", Nothing)
    monkeypatch.setattr(torch.cuda, "Event", Nothing)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: Nothing())
    monkeypatch.setattr(torch.cuda, "stream", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(fl, "_UPLOAD_CHUNK_BYTES", MIB)
    monkeypatch.setattr(fl, "_UPLOAD_BUFFERS", 3)
    return fl._ring_copy


def test_the_ring_takes_every_byte_from_the_file(mapped, ring):
    path, tensors, _ = mapped
    heap = torch.randn(300_000)
    want = path.read_bytes()
    reader = mf.mapped_file_reader([*tensors, heap])
    out = ring([*tensors, heap], "cpu", reader)
    assert reader.read_bytes == SIZE - 256  # all of the file's tensors, nothing of the heap one
    reader.close()
    assert bytes(out[0].view(torch.uint8).tolist()) == want[256 : 2 * MIB + 256]
    assert bytes(out[1].tolist()) == want[2 * MIB + 256 :]
    assert torch.equal(out[2], heap) and out[0].dtype == torch.bfloat16


def test_a_weight_that_was_changed_in_memory_keeps_its_change(mapped, ring):
    _path, tensors, written = mapped
    tensors[1][5000] ^= 0xFF
    if not WINDOWS:
        page = (tensors[1].data_ptr() + 5000) // mf._PAGE * mf._PAGE
        written.append((page, page + mf._PAGE))
    want = [t.clone() for t in tensors]
    reader = mf.mapped_file_reader(tensors)
    out = ring(tensors, "cpu", reader)
    assert reader.read_bytes == SIZE - 256 - MIB  # only the changed chunk came from memory
    reader.close()
    assert _same(out, want)


@pytest.mark.skipif(WINDOWS, reason = "Windows refuses to replace a mapped file")
def test_a_file_that_was_replaced_is_not_read(mapped, ring):
    path, tensors, _ = mapped
    want = [t.clone() for t in tensors]
    other = path.with_suffix(".new")
    other.write_bytes(os.urandom(SIZE))
    os.replace(other, path)
    reader = mf.mapped_file_reader(tensors)
    out = ring(tensors, "cpu", reader)
    assert reader.read_bytes == 0
    assert _same(out, want)
    path.write_bytes(b"short")
    reader = mf.mapped_file_reader(tensors)
    out = ring(tensors, "cpu", reader)
    assert reader.read_bytes == 0 and _same(out, want)


@pytest.mark.skipif(
    sys.platform == "darwin", reason = "macOS keeps a private mapping as it was when it was made"
)
def test_a_file_rewritten_in_place_reads_as_its_mapping_does(mapped, ring):
    path, tensors, _ = mapped
    old = [t.clone() for t in tensors]
    with open(path, "r+b") as handle:  # same size, and no chunk's edges move
        for at in range(MIB // 2, SIZE, MIB):
            handle.seek(at)
            handle.write(os.urandom(1000))
    want = [t.clone() for t in tensors]
    assert not _same(old, want)
    reader = mf.mapped_file_reader(tensors)
    out = ring(tensors, "cpu", reader)
    assert reader.read_bytes == SIZE - 256
    reader.close()
    assert _same(out, want)


def test_a_failing_read_falls_back_and_close_lets_go_of_the_file(mapped, ring, monkeypatch):
    path, tensors, _ = mapped
    want = [t.clone() for t in tensors]
    reader = mf.mapped_file_reader(tensors)
    ring(tensors, "cpu", reader)
    handles = list(reader._files)
    reader.close()
    assert handles and all(h.closed for h in handles)
    assert not reader.fill(memoryview(bytearray(64)), tensors[0].data_ptr(), 64)

    def refuse(*_a, **_k):
        raise PermissionError("share")

    monkeypatch.setattr("builtins.open", refuse)
    reader = mf.mapped_file_reader(tensors)
    out = ring(tensors, "cpu", reader)
    assert reader.read_bytes == 0 and _same(out, want)


def test_heap_weights_and_the_off_switch_make_no_reader(mapped, monkeypatch):
    _path, tensors, _ = mapped
    assert mf.mapped_file_reader([torch.zeros(4 * MIB)]) is None
    monkeypatch.undo()
    monkeypatch.setenv(mf.MAPPED_FILE_READ_ENV, "0")
    assert mf.mapped_file_reader(tensors) is None
    monkeypatch.delenv(mf.MAPPED_FILE_READ_ENV)
    assert mf.mapped_file_read_enabled() is WINDOWS


def test_fast_upload_hands_the_ring_a_reader_and_closes_it(mapped, monkeypatch):
    _path, tensors, _ = mapped
    seen: list = []
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(tensors[1], requires_grad = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda *_a: True)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)

    def fake(
        sources,
        _device,
        reader = None,
    ):
        seen.append((reader, bool(reader)))
        return [s.clone() for s in sources]

    monkeypatch.setattr(fl, "_ring_copy", fake)
    with fl.fast_upload([module], "cuda") as staged:
        assert staged == 1
    ((reader, live),) = seen
    assert live and not reader  # closed again


@pytest.mark.skipif(not WINDOWS, reason = "reads the Windows memory map")
def test_windows_untouched_pages_stay_out_of_the_process(tmp_path):
    from ctypes import wintypes

    size = 256 * MIB
    path = tmp_path / "big.bin"
    with open(path, "wb") as handle:
        extend_sparse(handle, size)
        handle.write(b"x" * 100)
    tensors = _open(path, size)
    address = tensors[0].data_ptr()
    found = mf._windows_mapping(address)
    assert found.size == size and found.base == address - 256 and found.written == []
    assert mf._windows_mapping(torch.zeros(64 * MIB).data_ptr()) is None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "e", "f")
        ]

    def working_set():
        lib = ctypes.WinDLL("kernel32")
        lib.GetCurrentProcess.restype = ctypes.c_void_p
        lib.K32GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD)
        c = Counters()
        c.cb = ctypes.sizeof(c)
        assert lib.K32GetProcessMemoryInfo(lib.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.ws

    reader = mf.mapped_file_reader(tensors)
    view = memoryview(bytearray(16 * MIB))
    before = working_set()
    for at in range(0, size - 256 - 16 * MIB, 16 * MIB):
        assert reader.fill(view, address + at, 16 * MIB)
    assert working_set() - before < 32 * MIB
    reader.close()


def test_resident_groups_of_a_mapped_file_go_up_together(mapped, ring, monkeypatch):
    path, tensors, _ = mapped
    want = path.read_bytes()
    heap = torch.zeros(2 * MIB)
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda *_a: True)
    assert fl.upload_mapped([*tensors, heap], "cpu") == {}  # too little to be worth a ring
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", MIB)
    got = fl.upload_mapped([*tensors, tensors[0], heap], "cpu")
    assert set(got) == {id(t) for t in tensors}  # the heap weight is left to its group
    assert bytes(got[id(tensors[1])].tolist()) == want[2 * MIB + 256 :]
    monkeypatch.setattr(fl, "_ring_copy", lambda *a: 1 / 0)
    assert fl.upload_mapped(tensors, "cpu") == {}
    monkeypatch.setenv(fl.FAST_UPLOAD_ENV, "0")
    assert fl.upload_mapped(tensors, "cpu") == {}


def test_a_radeon_that_shares_the_memory_takes_groups_only_when_asked(mapped, ring, monkeypatch):
    path, tensors, _ = mapped
    room = [True]
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda *_a: False)
    monkeypatch.setattr(fl, "_windows_rocm_igpu_ring", lambda device: True)
    monkeypatch.setattr(fl, "_host_room_for", lambda nbytes, *_device: (room[0], ""))
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", MIB)
    assert fl.upload_mapped(tensors, "cpu") == {}
    got = fl.upload_mapped(tensors, "cpu", windows_igpu = True)
    assert set(got) == {id(t) for t in tensors}
    assert bytes(got[id(tensors[1])].tolist()) == path.read_bytes()[2 * MIB + 256 :]
    room[0] = False
    assert fl.upload_mapped(tensors, "cpu", windows_igpu = True) == {}


def test_the_groups_take_the_uploaded_copies_and_copy_the_rest_themselves(monkeypatch):
    hooks = pytest.importorskip("diffusers.hooks")
    from core.inference import diffusion_cuda_graph, diffusion_memory as dm

    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)])
    host = {name: p.data for name, p in model.named_parameters()}
    hooks.apply_group_offloading(
        model,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    uploads: list = []

    def upload(
        sources,
        _device,
        _logger = None,
    ):
        sources = list(sources)
        # no bias: those are left to the group
        uploads.append({id(t): t.detach().clone() for t in sources if t.dim() == 2})
        return dict(uploads[-1])

    alone: list = []
    monkeypatch.setattr(fl, "upload_mapped", upload)
    monkeypatch.setattr(dm, "_placed_on", lambda *a, **k: False)
    monkeypatch.setattr(
        dm, "_resident_device_copy", lambda src, _d: alone.append(src) or src.clone()
    )
    monkeypatch.setattr(diffusion_cuda_graph, "synchronize_outside_capture", lambda *_a: None)
    assert dm._keep_groups_resident(model, 1 << 10, "cuda") >= 0
    assert all(getattr(g, "_unsloth_resident", False) for g in dm._offload_groups(model))
    (sent,) = uploads
    copies = {t.data_ptr() for t in sent.values()}
    for name, p in model.named_parameters():
        assert torch.equal(p.data, host[name]), name
        assert (p.data.data_ptr() in copies) is name.endswith("weight"), name
    assert len(sent) == 4 and len(alone) == 4


def test_a_copy_that_does_not_fit_beside_later_groups_goes_again_without_them():
    from core.inference import diffusion_memory as dm

    uploaded = {1: "later"}
    tries: list = []

    def copy():
        tries.append(len(uploaded))
        if uploaded:
            raise RuntimeError("out of memory")
        return "moved"

    assert dm._copy_with_room(copy, uploaded) == "moved" and tries == [1, 0]
    with pytest.raises(ZeroDivisionError):
        dm._copy_with_room(lambda: 1 / 0, {})


def test_only_weights_still_on_the_host_go_up():
    from types import SimpleNamespace

    from core.inference import diffusion_memory as dm

    here, there = torch.zeros(2), torch.zeros(3)
    group = SimpleNamespace(modules = [], parameters = [here, there], buffers = [])
    (host,) = dm._uncast_hosts([group], {}, lambda t: t is there)
    assert host is here


@pytest.fixture
def loaders():
    """Imported before the ``spark`` stubs: a module that copies a stubbed name at import would keep it."""
    pytest.importorskip("diffusers")
    from core.inference import diffusion_minimax_h3_image, video

    return diffusion_minimax_h3_image, video


@pytest.fixture
def rtx_spark(monkeypatch):
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda *_a: False)
    monkeypatch.setattr("core.inference.host_pinning.rocm_is_integrated", lambda *_a: False)
    monkeypatch.setattr("core.inference.host_pinning.cuda_is_integrated", lambda *_a: True)
    monkeypatch.delenv(fl.FAST_UPLOAD_ENV, raising = False)


@pytest.fixture
def spark(mapped, rtx_spark, monkeypatch):
    given: list = []

    def fake(
        sources,
        _device,
        reader = None,
    ):
        given.append([id(s) for s in sources])
        out = []
        for source in sources:
            copy = torch.empty_like(source)
            size = source.numel() * source.element_size()
            view = memoryview((ctypes.c_char * size).from_address(copy.data_ptr())).cast("B")
            if reader is None or not reader.fill(view, source.data_ptr(), size):
                copy.copy_(source)
            out.append(copy)
        return out

    monkeypatch.setattr(fl, "_ring_copy", fake)
    return given


def _module(*tensors):
    module = torch.nn.Module()
    for index, tensor in enumerate(tensors):
        module.register_buffer(f"w{index}", tensor)
    return module


def test_an_rtx_spark_reads_the_mapped_weights_from_the_file(mapped, spark):
    _path, tensors, _ = mapped
    heap = torch.zeros(2 * MIB)
    with fl.fast_upload([_module(*tensors, heap)], "cuda") as staged:
        assert staged == len(tensors)
    assert spark == [[id(t) for t in tensors]]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc/self/maps")
def test_a_dgx_spark_sends_only_mapped_weights_through_the_ring(tmp_path, spark, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    path = tmp_path / "weights.bin"
    path.write_bytes(os.urandom(SIZE))
    tensors = _open(path, SIZE)
    module = _module(*tensors, torch.zeros(2 * MIB))
    for upload in (fl.fast_upload, fl.mapped_upload):
        with upload([module], "cuda") as staged:
            assert staged == len(tensors)
    assert spark == [[id(t) for t in tensors]] * 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc/self/maps")
def test_linux_knows_which_weights_lie_in_a_file_and_keeps_their_changes(tmp_path, ring):
    path = tmp_path / "weights.bin"
    path.write_bytes(os.urandom(SIZE))
    tensors = _open(path, SIZE)
    heap = torch.zeros(2 * MIB)
    held = mf.file_mappings([])
    assert [held.holds(t) for t in (*tensors, heap)] == [True, True, False]
    held.close()
    assert not held.holds(tensors[0])
    tensors[1][5000] ^= 0xFF
    assert _same(ring(tensors, "cpu", None), [t.clone() for t in tensors])


def test_an_rtx_spark_without_mapped_weights_keeps_the_plain_copy(spark):
    with fl.fast_upload([_module(torch.zeros(2 * MIB))], "cuda") as staged:
        assert staged == 0
    assert spark == []


def test_the_spark_ring_has_its_own_switch(mapped, spark, monkeypatch):
    monkeypatch.setenv(fl.FAST_UPLOAD_SPARK_ENV, "0")
    with fl.fast_upload([_module(*mapped[1])], "cuda") as staged:
        assert staged == 0
    assert spark == []


def test_a_quantized_weight_goes_up_whole(mapped, spark):
    _path, tensors, _ = mapped
    scale, other = torch.zeros(4), torch.zeros(4)
    kept = fl._with_mapped_weights([tensors[1], scale, other], [[tensors[1], scale], [other]])
    assert [id(t) for t in kept] == [id(tensors[1]), id(scale)]


@pytest.mark.parametrize("why", ["discrete", "mac", "cpu"])
def test_loaders_with_a_plain_to_change_only_on_a_spark(mapped, spark, monkeypatch, why):
    module = _module(*mapped[1])
    with fl.mapped_upload([module], "cuda") as staged:
        assert staged == 2
    if why == "discrete":
        monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda *_a: True)
        monkeypatch.setattr("core.inference.host_pinning.cuda_is_integrated", lambda *_a: False)
    elif why == "mac":
        monkeypatch.setattr(sys, "platform", "darwin")
    with fl.mapped_upload([module], "cpu" if why == "cpu" else "cuda") as staged:
        assert staged == 0
    assert len(spark) == 1


def test_the_h3_video_pipeline_goes_up_through_the_ring_on_an_rtx_spark(loaders, mapped, spark):
    _h3, video = loaders
    module = _module(*mapped[1])
    seen: list = []

    class Pipe:
        components = {"text_encoder": module, "tokenizer": object(), "vae": None}

        def to(self, device):
            seen.append((device, len(spark)))

    video._h3_place_whole_set(Pipe(), "cuda")
    assert seen == [("cuda", 1)]


def test_the_h3_image_encoder_goes_up_through_the_ring_on_an_rtx_spark(
    loaders, mapped, spark, monkeypatch
):
    h3, _video = loaders
    module = _module(*mapped[1])
    monkeypatch.setattr(h3, "_share_h3_image_mapped_weights", lambda *a, **k: None)
    module.to = lambda device: spark.append(device)
    plan = type("Plan", (), {"placement": h3.PLACE_RESIDENT})()
    h3._place_text_encoder(None, module, plan, "cuda")
    assert spark == [[id(t) for t in mapped[1]], "cuda"]


def test_a_quantized_weight_with_a_mapped_part_is_staged_with_its_other_parts(mapped, spark):
    two = pytest.importorskip("torch.testing._internal.two_tensor")
    codes = mapped[1][1]
    at = codes.storage_offset()  # TwoTensor wants the same offset in both parts
    scale = torch.zeros(at + codes.numel(), dtype = codes.dtype)[at:]
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(two.TwoTensor(codes, scale), requires_grad = False)
    module.other = torch.nn.Parameter(
        two.TwoTensor(torch.zeros(8), torch.zeros(8)), requires_grad = False
    )
    with fl.fast_upload([module], "cuda") as staged:
        assert staged == 2
    assert spark == [[id(module.weight.a), id(module.weight.b)]]


@pytest.mark.parametrize("where", ["device copy", "buffer", "mid copy"])
def test_a_ring_without_memory_leaves_the_plain_copy_and_no_device_copies(
    mapped, ring, rtx_spark, monkeypatch, where
):
    _path, tensors, _ = mapped
    want = [t.clone() for t in tensors]
    copies: list = []
    calls = {"buffer": 0, "event": 0}
    real_like, real_empty = torch.empty_like, torch.empty

    def out_of_memory():
        raise torch.OutOfMemoryError("no memory (test)")

    def empty_like(src, **_k):
        if where == "device copy" and copies:
            out_of_memory()
        out = real_like(src)
        copies.append(weakref.ref(out))
        return out

    def empty(*a, **k):
        calls["buffer"] += 1
        if where == "buffer" and calls["buffer"] == 2:
            out_of_memory()
        return real_empty(*a, **k)

    class Event:
        def record(self, *_a):
            calls["event"] += 1
            if where == "mid copy" and calls["event"] == 4:
                out_of_memory()

        def synchronize(self):
            pass

    left: list = []
    monkeypatch.setattr(torch, "empty_like", empty_like)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: left.append(sum(c() is not None for c in copies))
    )
    module = _module(*tensors)
    with fl.fast_upload([module], "cuda") as staged:
        assert staged == 0
        assert not torch.overrides._get_current_function_mode_stack()
    assert copies and left == [0]
    if where == "mid copy":
        assert calls["event"] == 4
    assert [module.w0 is tensors[0], module.w1 is tensors[1]] == [True, True]
    assert _same(tensors, want)


@pytest.mark.parametrize("integrated", [True, False])
def test_the_resident_ltx25_encoder_goes_up_through_the_ring_on_an_rtx_spark(
    mapped, spark, monkeypatch, integrated
):
    transformers = pytest.importorskip("transformers")
    from core.inference import video_ltx25_te_worker as worker

    module = _module(*mapped[1])
    seen: list = []
    module.to = lambda device: seen.append((device, len(spark)))
    monkeypatch.setattr("core.inference.host_pinning.cuda_is_integrated", lambda *_a: integrated)
    for install in (
        "utils.lean_media_imports.install_lean_media_imports",
        "utils.torch_native_fallback.install",
        "core.inference.tokenizer_hub_probe.install",
    ):
        monkeypatch.setattr(install, lambda: None)
    # Through vars(): looking them up would import both here, where sys.platform says Windows.
    tokenizer = SimpleNamespace(from_pretrained = lambda *_a, **_k: object())
    monkeypatch.setitem(vars(transformers), "Gemma4UnifiedForConditionalGeneration", object())
    monkeypatch.setitem(vars(transformers), "AutoTokenizer", tokenizer)
    monkeypatch.setattr(worker, "_cached_tokenizer_dir", lambda *_a: "tokenizer")
    monkeypatch.setattr(worker, "_load_dense", lambda *_a: module)
    monkeypatch.setattr(worker, "_truncate_dead_tail", lambda *_a: None)
    monkeypatch.setattr(worker, "_widen_shared_table", lambda *_a: None)
    worker._load({"repo": "tiny", "device": "cuda", "resident": True, "min_transformers": "4.0"})
    assert seen == [("cuda", int(integrated))]


@pytest.fixture
def shared_radeon(spark, monkeypatch):
    """A Windows Radeon that shares the PC's memory; the number is the commit that is free."""
    from core.inference import windows_free_pages

    free = {"commit_mib": 200_000}
    monkeypatch.setattr("core.inference.host_pinning.cuda_is_integrated", lambda *_a: False)
    monkeypatch.setattr("core.inference.host_pinning.rocm_is_integrated", lambda *_a: True)
    monkeypatch.setattr(fl, "_host_room_for", lambda nbytes, *_device: (True, ""))
    monkeypatch.setattr(
        windows_free_pages, "_memory_status_mib", lambda: (100_000, free["commit_mib"])
    )
    return free


_SERVER = {"windows_free_mib": 124_000, "server_takes_mib": 74_000}


@pytest.mark.parametrize(
    "commit_mib, server, through_the_ring",
    [
        (200_000, _SERVER, True),
        (4_000, _SERVER, False),
        # Free now, but the server has not taken its share yet.
        (200_000, {**_SERVER, "windows_free_mib": 83_000}, False),
        (200_000, {}, False),  # a server that hands nothing over
        (200_000, {**_SERVER, "server_takes_mib": None}, False),
        (200_000, {**_SERVER, "windows_free_mib": "?"}, False),
    ],
)
def test_the_ltx25_encoder_process_takes_the_ring_on_a_radeon_that_shares_the_ram(
    tmp_path, spark, shared_radeon, monkeypatch, commit_mib, server, through_the_ring
):
    """The process from its start to its first answer, with a small hosted INT8 encoder."""
    import queue

    from core.inference import video_ltx25_te_worker as worker

    from . import test_video_ltx25_te_hosted as hosted

    pack, file = tmp_path / "pack", tmp_path / "hosted.safetensors"
    hosted._write_tiny_encoder(pack)
    hosted._fake_transformers(monkeypatch, pack)
    encoder = sys.modules["transformers"].Gemma4UnifiedForConditionalGeneration
    encoder.config = SimpleNamespace(model_type = "tiny", hidden_size = 256)
    hosted._build(pack, file)
    shared_radeon["commit_mib"] = commit_mib
    # Every weight of the small encoder is large enough: nothing is left for a card that is not there.
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TENSOR_BYTES", 0)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    # On a Windows Radeon the process wraps attention for good.
    functional = torch.nn.functional
    monkeypatch.setattr(
        functional, "scaled_dot_product_attention", functional.scaled_dot_product_attention
    )
    one_by_one: list = []
    plain_to = torch.nn.Module.to

    def to(self, *args, **kwargs):
        if args == ("cuda",) and not spark:
            one_by_one.append(type(self).__name__)
            return self
        return plain_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", to)
    asked, answers = queue.Queue(), queue.Queue()
    asked.put({"type": "shutdown"})
    worker.run_text_encoder_worker(
        cmd_queue = asked,
        resp_queue = answers,
        config = {
            "venv_dir": str(tmp_path),
            "repo": str(pack),
            "device": "cuda",
            "dtype": "bfloat16",
            "te_quant": "int8",
            "te_prequant": {
                "repo": "unsloth/LTX-2.5-FP8",
                "filename": "x",
                "mirror_path": str(file),
                "base": hosted.BASE,
            },
            "resident": True,
            **server,
        },
    )
    ready = answers.get_nowait()
    assert ready["type"] == "ready", ready
    assert ready["te_source"] == "hosted"
    assert (len(spark), bool(one_by_one)) == ((1, False) if through_the_ring else (0, True))
    assert ready.get("staged_tensors", 0) == (len(spark[0]) if through_the_ring else 0)


class _Holder(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        self.a = torch.nn.Parameter(tensors[0], requires_grad = False)
        self.register_buffer("b", tensors[1])


def _promised_mib():
    from core.inference.windows_free_pages import _memory_status_mib
    return -_memory_status_mib()[1]


def test_read_only_views_hold_the_same_bytes_and_free_the_private_view(tmp_path, mapped):
    path, tensors, _written = mapped
    want = [t.clone() for t in tensors]
    private = weakref.ref(tensors[1].untyped_storage())
    first = tensors[0].data_ptr()
    holder = _Holder(tensors)
    del tensors[:]
    with mf.read_only_file_views([holder, None]) as swapped:
        assert swapped == 2 and _same([holder.a, holder.b], want)
        assert holder.a.data_ptr() != first and private() is None
        copied = holder.b.data = holder.b.clone()
    assert holder.b.data_ptr() == copied.data_ptr()
    holder.a.zero_()
    assert _same(
        [torch.frombuffer(bytearray(path.read_bytes()[256 : 2 * MIB + 256]), dtype = torch.bfloat16)],
        want[:1],
    )


def test_a_stopped_upload_is_told_as_one(mapped, monkeypatch):
    opened = mf._file_bytes

    def no_room(path, writable = False):
        if writable:
            raise OSError(1455, "The paging file is too small for this operation to complete")
        return opened(path, writable)

    monkeypatch.setattr(mf, "_file_bytes", no_room)
    with pytest.raises(KeyError, match = "stopped"):
        with mf.read_only_file_views([_Holder(mapped[1])]) as swapped:
            assert swapped == 2
            raise KeyError("stopped")


def test_weights_that_start_at_the_same_byte_keep_their_own_shapes(mapped):
    _path, tensors, _written = mapped
    whole = tensors[0].reshape(-1)
    part = whole[: whole.numel() // 2]
    want = [whole.clone(), part.clone()]
    holder = _Holder([whole, part])
    holder.register_buffer("sparse", torch.eye(2).to_sparse())
    with mf.read_only_file_views([holder]) as swapped:
        assert swapped == 1 and _same([holder.a, holder.b], want)
    assert holder.b.shape == part.shape and _same([holder.a, holder.b], want)


def test_a_weight_changed_since_it_was_read_keeps_its_private_view(mapped):
    _path, tensors, written = mapped
    tensors[0][:8] = 1.0
    if not WINDOWS:
        written.append((tensors[0].data_ptr(), tensors[0].data_ptr() + mf._PAGE))
    want = [t.clone() for t in tensors]
    holder = _Holder(tensors)
    with mf.read_only_file_views([holder]) as swapped:
        assert swapped == 1 and _same([holder.a, holder.b], want)


@pytest.mark.skipif(not WINDOWS, reason = "reads what Windows has promised")
def test_windows_promises_nothing_for_a_read_only_view(tmp_path):
    size = 2048 * MIB
    path = tmp_path / "big.bin"
    with open(path, "wb") as handle:
        extend_sparse(handle, size)
    before = _promised_mib()
    tensors = _open(path, size)
    holder = _Holder(tensors)
    del tensors
    private = _promised_mib() - before
    with mf.read_only_file_views([holder]):
        shared = _promised_mib() - before
    assert private > 1500 and shared < 500, (private, shared)


@pytest.mark.parametrize("own_mib, swaps", [(100_000, True), (1, False), (None, False)])
def test_the_upload_swaps_the_views_where_the_gpu_has_its_own_memory(
    mapped, spark, shared_radeon, monkeypatch, own_mib, swaps
):
    own = None if own_mib is None else own_mib * MIB
    monkeypatch.setattr("utils.hardware.rocm_windows_apu_own_free_bytes", lambda *_a: own)
    holder = _Holder(mapped[1])
    first = holder.a.data_ptr()
    seen = []
    real = fl._upload_candidates

    def candidates(modules, device):
        seen.append(holder.a.data_ptr())
        return real(modules, device)

    monkeypatch.setattr(fl, "_upload_candidates", candidates)
    with fl.fast_upload([holder], "cuda") as staged:
        assert staged
    assert (seen[-1] != first) == swaps


def test_the_encoder_process_waits_until_the_server_has_its_weights(monkeypatch):
    import queue
    import threading

    from core.inference import video_ltx25_te_worker as worker
    from core.inference import windows_free_pages

    monkeypatch.setattr(windows_free_pages, "_memory_status_mib", lambda: (1, 30_000))
    commands, done = queue.Queue(), []
    config = {"_wait_on": commands, "windows_free_mib": 9, "server_takes_mib": 9}
    thread = threading.Thread(target = lambda: done.append(worker._wait_for_server(config)))
    thread.start()
    thread.join(0.2)
    assert thread.is_alive() and not done
    commands.put({"type": "load"})
    thread.join(10)
    assert done == [None] and config == {"windows_free_mib": 30_000, "server_takes_mib": 0}
    worker._wait_for_server(config)
    commands.put({"type": "shutdown"})
    with pytest.raises(RuntimeError, match = "stopped before"):
        worker._wait_for_server({"_wait_on": commands})


@pytest.mark.parametrize("commit_mib, staged_tensors", [(200_000, 2), (4_000, 0)])
def test_the_h3_video_placement_takes_the_ring_on_a_radeon_that_shares_the_ram(
    mapped, spark, monkeypatch, commit_mib, staged_tensors
):
    """All of the card's memory before the files are read; short of commit the plain copy, as before."""
    from core.inference import windows_free_pages

    module = _module(*mapped[1])
    monkeypatch.setattr(fl, "_mapped_only_ring", lambda device: False)
    monkeypatch.setattr(fl, "_windows_rocm_igpu_ring", lambda device: True)
    monkeypatch.setattr(fl, "_host_room_for", lambda nbytes, *_device: (True, ""))
    monkeypatch.setattr(windows_free_pages, "_memory_status_mib", lambda: (100_000, commit_mib))
    with fl.mapped_upload([module], "cuda") as staged:
        assert staged == 0  # the other loaders keep their copy
    with fl.mapped_upload([module], "cuda", shared_radeon = True) as staged:
        assert staged == staged_tensors
