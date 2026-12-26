# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import os
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

import core.inference.diffusion_memory as mem  # noqa: E402
import core.inference.pinned_file_read as pfr  # noqa: E402

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "the reader is Linux only"
)
SIZE = 3 << 20


def _pagemap_readable():
    # Another test in the process may have cleared the dumpable flag.
    try:
        os.close(os.open("/proc/self/pagemap", os.O_RDONLY))
        return True
    except OSError:
        return False


def _use_smaps(made):
    from core.inference.rocm_shared_mapping import _dirty_ranges
    if made._pagemap is not None:
        os.close(made._pagemap)
    made._pagemap, made._dirty = None, _dirty_ranges()


def _sha(tensor):
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


@pytest.fixture
def mapped(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(np.random.default_rng(3).integers(0, 256, 12 << 20, dtype = np.uint8).tobytes())
    return path, torch.from_numpy(np.memmap(path, dtype = np.uint8, mode = "c"))


@pytest.fixture
def reader(monkeypatch, mapped):
    monkeypatch.setattr(pfr.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    made = pfr.PinnedFileReader(pfr._Pace((1,)))
    yield made
    made.close()


def _weights(base):
    # Offsets as in real files: aligned, but never on a page.
    return {
        "int8": base[72 : 72 + SIZE].view(torch.int8).view(1536, 2048),
        "bf16": base[SIZE + 136 : 2 * SIZE + 136].view(torch.bfloat16).view(-1, 512),
        "fp32": base[2 * SIZE + 264 : 3 * SIZE + 264].view(torch.float32),
        "gguf": base[3 * SIZE + 288 : 3 * SIZE + 288 + (2 << 20) + 13],
    }


@pytest.mark.parametrize("smaps", [False, True], ids = ["pagemap", "smaps"])
def test_every_weight_has_the_files_bytes(mapped, monkeypatch, smaps):
    monkeypatch.setattr(pfr.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    monkeypatch.setattr(pfr, "_BLOCK_BYTES", 1 << 20)
    if smaps:
        # tools.py clears the dumpable flag, and pagemap is unreadable from then on
        real = os.open
        monkeypatch.setattr(
            pfr.os,
            "open",
            lambda p, *a, **k: (_ for _ in ()).throw(PermissionError())
            if p == "/proc/self/pagemap"
            else real(p, *a, **k),
        )
    made = pfr.PinnedFileReader(pfr._Pace((1,)))
    assert (made._pagemap is None) is (smaps or not _pagemap_readable())
    raw = mapped[0].read_bytes()
    for name, src in _weights(mapped[1]).items():
        dst = torch.empty_like(src)
        assert made.fill(dst, src), name
        assert _sha(dst) == _sha(src), name
        offset = src.data_ptr() - mapped[1].data_ptr()
        assert _sha(dst) == hashlib.sha256(raw[offset : offset + src.nbytes]).hexdigest(), name
        assert _sha(made.copy(src)) == _sha(src), name
    assert made.read_bytes == 2 * sum(t.nbytes for t in _weights(mapped[1]).values())
    files = list(made._files)
    made.close()
    assert files and all(handle.closed for handle in files)


@pytest.mark.parametrize("smaps", [False, True], ids = ["pagemap", "smaps"])
def test_a_weight_that_was_changed_keeps_its_changes(mapped, monkeypatch, smaps):
    monkeypatch.setattr(pfr.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    src = _weights(mapped[1])["int8"]
    src[700, 5] ^= 1
    made = pfr.PinnedFileReader(pfr._Pace((1,)))
    if smaps:
        _use_smaps(made)
    assert made.fill(torch.empty_like(src), src) is False
    assert made.copy(src) is None
    made.close()


@pytest.mark.parametrize("smaps", [False, True], ids = ["pagemap", "smaps"])
def test_a_weight_written_while_its_file_is_read_is_copied(mapped, monkeypatch, smaps):
    from core.inference import diffusion_fast_load as fast

    monkeypatch.setattr(pfr.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    src, real = _weights(mapped[1])["int8"], fast.read_exactly
    made = pfr.PinnedFileReader(pfr._Pace((1,)))
    if smaps:
        _use_smaps(made)

    def write_first(*args):
        src[700, 5] ^= 1
        real(*args)

    monkeypatch.setattr(fast, "read_exactly", write_first)
    assert made.fill(torch.empty_like(src), src) is False
    made.close()


def _room(src):
    raw = np.empty(src.nbytes + 3 * 4096, dtype = np.uint8)
    skip = -raw.ctypes.data % 4096
    return torch.from_numpy(raw)[skip : skip + src.nbytes + 2 * 4096]


@pytest.mark.parametrize("disk", ["direct", "no direct reads", "short direct reads"])
@pytest.mark.parametrize("smaps", [False, True], ids = ["pagemap", "smaps"])
def test_reads_past_the_page_cache_have_the_files_bytes(mapped, reader, monkeypatch, smaps, disk):
    if smaps:
        _use_smaps(reader)
        monkeypatch.setattr(torch, "equal", lambda *_a: pytest.fail("every page faulted in"))
    if disk == "short direct reads":
        monkeypatch.setattr(reader, "_read_direct", lambda *_a: False)
    if disk == "no direct reads":
        real = os.open

        def no_direct(path, flags, *a, **k):
            if flags & os.O_DIRECT:
                raise OSError(22, "Invalid argument")
            return real(path, flags, *a, **k)

        monkeypatch.setattr(pfr.os, "open", no_direct)
    weights = _weights(mapped[1])
    weights["the file's end"] = mapped[1][-SIZE:]
    for name, src in weights.items():
        room, flat = _room(src), src.reshape(-1).view(torch.uint8)
        skip = reader.fill_direct(room, flat)
        assert skip == (src.data_ptr() - mapped[1].data_ptr()) % 4096, name
        assert _sha(room[skip : skip + src.nbytes]) == _sha(src), name


def test_a_file_system_says_whether_it_takes_direct_reads(mapped, reader, monkeypatch):
    src = _weights(mapped[1])["gguf"]
    seen = []
    real = reader._read_direct
    monkeypatch.setattr(reader, "_read_direct", lambda *a: seen.append(a) or real(*a))
    try:
        os.close(os.open(mapped[0], os.O_RDONLY | os.O_DIRECT))
    except OSError:
        assert not reader.reads_direct(src)
    else:
        assert reader.reads_direct(src) and seen[0][2] % 4096 == 0
    monkeypatch.setattr(reader, "_read_direct", lambda *_a: False)
    assert not reader.reads_direct(src) and not reader.reads_direct(torch.zeros(SIZE))


@pytest.mark.parametrize(
    "how", ["written", "written, no pagemap", "written during the read", "replaced", "error"]
)
def test_reads_past_the_page_cache_leave_the_rest_to_the_mapping(mapped, reader, monkeypatch, how):
    if "during" in how and reader._pagemap is None:
        pytest.skip("pagemap is unreadable in this process")
    src = _weights(mapped[1])["gguf"]
    real = reader._read_direct
    if how in ("written", "written, no pagemap"):
        if "no pagemap" in how:
            _use_smaps(reader)
        src[700] ^= 1
        reader.look_again()
    elif how == "replaced":
        other = mapped[0].with_suffix(".new")
        other.write_bytes(b"\0" * mapped[0].stat().st_size)
        os.replace(other, mapped[0])
    else:

        def read(*args):
            if how == "error":
                raise MemoryError
            src[700] ^= 1
            return real(*args)

        monkeypatch.setattr(reader, "_read_direct", read)
    assert reader.fill_direct(_room(src), src) is None


def test_rocm_keeps_its_path(mapped, tmp_path, monkeypatch):
    from core.inference import diffusion_fast_load as fast
    from core.inference import rocm_bf16

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _t: True)
    monkeypatch.setattr(fast, "start_prefetch", lambda *_a, **_k: pytest.fail("read ahead"))
    assert pfr.pinned_file_reader(_weights(mapped[1]).values()) is None
    with fast.component_read_ahead(str(_snapshot(tmp_path)), {}):
        pass


def test_what_is_not_the_files_bytes_is_copied_as_before(mapped, reader):
    int8 = _weights(mapped[1])["int8"]
    for src in (
        int8[:, ::2],
        int8.t(),
        torch.randn(1024, 1024),
        mapped[1][:1000],
    ):
        assert reader.fill(torch.empty(src.shape, dtype = src.dtype), src) is False
    assert reader.read_bytes == 0


def test_a_file_replaced_on_disk_is_not_read(mapped, reader):
    path, base = mapped
    other = path.with_suffix(".new")
    other.write_bytes(bytes(12 << 20))
    os.replace(other, path)
    src = _weights(base)["int8"]
    assert reader.fill(torch.empty_like(src), src) is False


def test_a_read_that_fails_leaves_the_copy_to_the_mapping(mapped, reader, monkeypatch):
    src = _weights(mapped[1])["int8"]
    from core.inference import diffusion_fast_load as fast

    for error in (OSError("short read"), ValueError("anything")):
        monkeypatch.setattr(fast, "read_exactly", lambda *_a, e = error: (_ for _ in ()).throw(e))
        assert reader.fill(torch.empty_like(src), src) is False
    assert reader.pace._active == 0


def test_a_cached_file_is_copied_from_the_mapping(mapped):
    mapped[0].read_bytes()
    made = pfr.PinnedFileReader()
    src = _weights(mapped[1])["int8"]
    assert made._missing(src.data_ptr(), src.nbytes) == 0
    assert made.fill(torch.empty_like(src), src) is False and made.copy(src) is None
    assert made.pace.rates == {} and made.read_bytes == 0
    made.close()


def _run(
    pace,
    seconds,
    reads = 80,
    workers = 1,
):
    used, lock = [], threading.Lock()

    def work():
        while True:
            with lock:
                if len(used) >= reads:
                    return
                used.append(None)
                slot = len(used) - 1
            with pace.turn() as way:
                used[slot] = way
                with lock:
                    pace._clock.now += seconds[way]
                pace.count(64 << 20)

    threads = [threading.Thread(target = work) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert not any(t.is_alive() for t in threads)
    return used


class _Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize(
    "seconds, best",
    [
        (
            {0: 0.02, 1: 0.001, 4: 0.001},
            0,
        ),
        ({0: 0.55, 1: 0.13, 4: 0.18}, 1),  # the slow disk that was measured: 115, 490 and 355 MiB/s
        ({0: 0.55, 1: 0.5, 4: 0.13}, 4),
        ({0: 0.20, 1: 0.19, 4: 0.21}, 0),
    ],
)
def test_the_fastest_way_reads_the_rest(seconds, best, workers):
    pace = pfr._Pace(clock = _Clock())
    used = _run(pace, seconds, workers = workers)
    assert pace.way == best and used[-1] == best
    assert pace.keeps_mapping is (best == 0)
    assert set(used) == ({0} if seconds[0] < 0.0625 else {0, 1, 4})


def test_a_disk_that_turns_slow_is_measured_again():
    pace, seconds = pfr._Pace(clock = _Clock()), {0: 0.02, 1: 0.13, 4: 0.18}
    assert set(_run(pace, seconds, reads = 40)) == {0}
    seconds[0] = 0.55
    used = _run(pace, seconds, reads = 60)
    assert pace.way == used[-1] == 1 and used.count(0) < 20
    # and back: the mapping is fast again and is chosen once more.
    seconds.update({0: 0.02, 1: 0.5})
    assert _run(pace, seconds, reads = 60)[-1] == 0
    # a disk that never settles is not measured for ever
    for flip in range(20):
        seconds[pace.way] = 1.0
        _run(pace, seconds, reads = 30)
    assert pace._again == 0


def test_time_between_reads_is_not_the_disks():
    pace = pfr._Pace(clock = _Clock())
    for _ in range(12):
        _run(pace, {0: 0.02}, reads = 1)
        pace._clock.now += 5.0
    assert pace.way == 0 and pace.rates[0] > 2**31


def test_only_so_many_read_at_once():
    pace = pfr._Pace((1,), clock = _Clock())
    pace.rates[1] = 1.0
    inside, most, lock = [], [], threading.Lock()

    def work():
        for _ in range(20):
            with pace.turn():
                with lock:
                    inside.append(1)
                    most.append(len(inside))
                with lock:
                    inside.pop()

    threads = [threading.Thread(target = work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert max(most) == 1


class _Buffer:
    def __init__(self, nbytes):
        self.data = np.zeros(nbytes, dtype = np.uint8)
        self.__array_interface__ = self.data.__array_interface__

    def register(self):
        pass


def test_the_background_pin_reads_the_file_and_keeps_the_bytes(mapped, monkeypatch):
    monkeypatch.setattr(mem, "_RegisteredHostBuffer", _Buffer)
    monkeypatch.setattr(mem, "host_pinning_allowed", lambda *_a: True)
    monkeypatch.setattr(pfr.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    real = pfr.PinnedFileReader.__init__
    monkeypatch.setattr(
        pfr.PinnedFileReader, "__init__", lambda self, pace = None: real(self, pfr._Pace((1,)))
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    weights = _weights(mapped[1])
    changed = weights["bf16"]
    changed[1500, 3] = 7.0  # one written page makes the whole weight a copy, so none of it is read
    want = {name: _sha(t) for name, t in weights.items()}
    params = {name: torch.nn.Parameter(t, requires_grad = False) for name, t in weights.items()}
    group = types.SimpleNamespace(cpu_param_dict = {p: p.data for p in params.values()})
    pinner = mem._GroupPinner(torch.nn.Module(), [group], torch.device("cpu"), fast = True)
    pinner.start()
    assert pinner.join(30)
    for name, p in params.items():
        assert _sha(p.data) == _sha(group.cpu_param_dict[p]) == want[name], name
        assert p.data.data_ptr() != weights[name].data_ptr(), name
    # smaps knows only that something in the mapping was written
    read = sum(t.nbytes for t in weights.values()) - changed.nbytes if _pagemap_readable() else 0
    assert pinner.reader.read_bytes == read
    assert not pinner.reader._files


def test_the_switch_turns_it_off(monkeypatch, mapped):
    monkeypatch.setenv(pfr.PIN_FILE_READ_ENV, "0")
    weights = _weights(mapped[1]).values()
    assert pfr.pinned_file_reader(weights) is None
    monkeypatch.delenv(pfr.PIN_FILE_READ_ENV)
    made = pfr.pinned_file_reader(weights)
    assert made is not None
    made.close()
    assert pfr.pinned_file_reader([torch.randn(1024, 1024)]) is None
    monkeypatch.setattr(pfr.sys, "platform", "win32")
    assert pfr.pinned_file_reader(weights) is None


def test_read_exactly_fills_the_view_or_says_that_the_file_ended(mapped):
    from core.inference.diffusion_fast_load import read_exactly
    raw = mapped[0].read_bytes()
    with open(mapped[0], "rb", buffering = 0) as handle:
        got = bytearray(1 << 20)
        read_exactly(handle, 12345, memoryview(got))
        assert bytes(got) == raw[12345 : 12345 + (1 << 20)]
        with pytest.raises(OSError):
            read_exactly(handle, len(raw) - 10, memoryview(got))


def _snapshot(tmp_path):
    import json

    names = ("connectors", "text_encoder", "transformer", "transformer_2", "vae", "vocoder")
    index = {"_class_name": "X", **{n: ["diffusers", "Y"] for n in names}, "scheduler": ["a", "b"]}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    for name in names:
        (tmp_path / name).mkdir()
        file = (
            "model.safetensors" if name == "text_encoder" else "diffusion_pytorch_model.safetensors"
        )
        (tmp_path / name / file).write_bytes(bytes(1 << 20))
    return tmp_path


def test_a_video_load_reads_ahead_only_what_it_loads_itself(tmp_path, monkeypatch):
    from core.inference import diffusion_fast_load as fast

    calls, stopped = [], []
    monkeypatch.setattr(
        fast, "start_prefetch", lambda files, **kw: calls.append((files, kw)) or "h"
    )
    monkeypatch.setattr(fast, "stop_prefetch", stopped.append)
    monkeypatch.setattr(fast, "_wait_on_a_slow_disk", lambda *_a: None)
    root = _snapshot(tmp_path)
    with fast.component_read_ahead(str(root), {"text_encoder": None}):
        assert not stopped
    files, kw = calls.pop()
    assert [os.path.basename(os.path.dirname(f)) for f in files] == ["connectors", "vae", "vocoder"]
    assert kw["threads"] == 1 and stopped == ["h"]
    with pytest.raises(ValueError), fast.component_read_ahead(str(root), {}):
        raise ValueError("the load failed")
    assert stopped == ["h", "h"]
    calls.clear()
    monkeypatch.setenv(fast.PREFETCH_ENV, "0")
    with fast.component_read_ahead(str(root), {}), fast.component_read_ahead(None, {}):
        pass
    assert not calls


class _Reader:
    def __init__(
        self,
        rate,
        need = 8 << 30,
    ):
        self.rate, self.need, self.now = rate, need, 0.0

    @property
    def read_bytes(self):
        return min(self.need, int(self.rate * self.now))

    def join(self, timeout):
        self.now += timeout
        return self.read_bytes >= self.need


def test_a_slow_disk_is_left_to_the_reader_and_a_fast_one_is_not_waited_for():
    from core.inference import diffusion_fast_load as fast

    slow, quick, small = _Reader(400 << 20), _Reader(1 << 30), _Reader(400 << 20, need = 1 << 20)
    for reader in (slow, quick, small):
        fast._wait_on_a_slow_disk(reader, None, None, lambda r = reader: r.now)
    assert slow.read_bytes == slow.need
    assert quick.now < 0.3
    assert small.now < 0.1

    class Stopped(Exception):
        pass

    def check():
        if stopped.now > 3:
            raise Stopped

    stopped = _Reader(100 << 20)
    with pytest.raises(Stopped):
        fast._wait_on_a_slow_disk(stopped, check, None, lambda: stopped.now)
    assert stopped.now < 3.1


def test_the_encoder_worker_reads_a_cold_weight_from_the_file(mapped, monkeypatch):
    from core.inference import video_ltx25_te_worker as worker

    monkeypatch.setattr(pfr.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    monkeypatch.setitem(worker._FILE, "pace", pfr._Pace((1,)))
    src = _weights(mapped[1])["int8"]
    linear = torch.nn.Module()
    linear.weight = torch.nn.Parameter(src, requires_grad = False)
    with worker._file_reads(linear, True):
        reader = worker._FILE["reader"]
        monkeypatch.setattr(reader, "copy", lambda _t: pytest.fail("a whole second host copy"))
        monkeypatch.setattr(worker, "_BOUNCE_BYTES", 1 << 20)
        onload = worker._Onload("cpu")
        onload.add([linear])
        assert _sha(linear.weight) == _sha(src) and linear.weight.data_ptr() != src.data_ptr()
        assert reader.read_bytes == src.nbytes
        bounced = worker._bounced_to_device(src, "cpu", torch.empty(1 << 20, dtype = torch.uint8))
        assert _sha(bounced) == _sha(src) and reader.read_bytes == 2 * src.nbytes
        onload.restore()
        assert linear.weight.data_ptr() == src.data_ptr()
    assert worker._FILE["reader"] is None and not reader._files
    with worker._file_reads(linear, False):
        assert worker._file_copy(src) is None
