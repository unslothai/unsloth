# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image-load cold-start I/O: the page-cache prefetch and the pinned-ring upload (diffusion_fast_load)."""

import json
import threading
import types
from pathlib import Path

import pytest

from core.inference import diffusion_fast_load as fl


def _posix(path):
    """A path as the forward-slash string these assertions spell, on Windows too."""
    return Path(path).as_posix()


@pytest.fixture(autouse = True)
def _solid_state_disk(monkeypatch):
    # CI disks can report rotational=1; the rotational skip has its own test below.
    monkeypatch.setattr(fl, "_on_rotational_disk", lambda path: False)


def _join_prefetch(handle, timeout = 30.0):
    assert handle is not None
    assert handle.join(timeout), "prefetch threads never finished"
    assert not [t for t in threading.enumerate() if t.name.startswith(fl._PREFETCH_THREAD_PREFIX)]


def test_kill_switches(monkeypatch):
    for env, probe in (
        (fl.PREFETCH_ENV, fl.prefetch_enabled),
        (fl.FAST_UPLOAD_ENV, fl.fast_upload_enabled),
        (fl.FAST_UPLOAD_GGUF_ENV, lambda: fl._switch_on(fl.FAST_UPLOAD_GGUF_ENV)),
    ):
        monkeypatch.delenv(env, raising = False)
        assert probe()
        for off in ("0", "off", "false", "no", " OFF "):
            monkeypatch.setenv(env, off)
            assert not probe()


def test_slices_cover_the_file_contiguously_on_mib_boundaries():
    for size, parts in ((1, 8), ((5 << 20) + 3, 8), (64 << 20, 8), ((100 << 20) + 1, 3)):
        got = fl._slices(size, parts)
        assert got[0][0] == 0 and got[-1][1] == size
        assert all(a[1] == b[0] for a, b in zip(got, got[1:]))
        assert all(start % (1 << 20) == 0 for start, _ in got)
        assert len(got) <= parts


def test_prefetch_reads_every_uncached_byte_in_order(tmp_path, monkeypatch):
    files = []
    for name, size in (("dit.pt", (3 << 20) + 17), ("te.safetensors", 5 << 20)):
        path = tmp_path / name
        path.write_bytes(b"z" * size)
        files.append(str(path))
    read: list = []
    real_open = open

    class _Spy:
        def __init__(self, path, *args, **kwargs):
            self._handle = real_open(path, *args, **kwargs)
            self._path = path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()

        def seek(self, at):
            self._at = at
            return self._handle.seek(at)

        def readinto(self, view):
            got = self._handle.readinto(view)
            read.append((self._path, self._at, got))
            self._at += got
            return got

    monkeypatch.setattr(fl, "_uncached_bytes", lambda path: __import__("os").path.getsize(path))
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    monkeypatch.setattr(fl, "_residency_map", lambda path: None, raising = False)  # nothing cached
    monkeypatch.setattr("builtins.open", _Spy)
    handle = fl.start_prefetch(
        files + [files[0], str(tmp_path / "missing")], min_bytes = 0, threads = 4
    )
    _join_prefetch(handle)
    assert handle.files == files
    for path in files:
        size = __import__("os").path.getsize(path)
        covered = sorted((at, at + got) for p, at, got in read if p == path)
        assert covered[0][0] == 0 and covered[-1][1] == size
        assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))


def test_prefetch_declines_cached_small_or_ram_tight_loads(tmp_path, monkeypatch):
    path = tmp_path / "w.safetensors"
    path.write_bytes(b"y" * (2 << 20))
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    monkeypatch.setattr(fl, "_uncached_bytes", lambda p: 0)
    assert fl.start_prefetch([str(path)], min_bytes = 0) is None
    monkeypatch.setattr(fl, "_uncached_bytes", lambda p: 2 << 20)
    assert fl.start_prefetch([str(path)]) is None
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 3)  # 2 MiB needed > half of 3 MiB
    assert fl.start_prefetch([str(path)], min_bytes = 0) is None
    monkeypatch.setattr(fl, "_available_host_mib", lambda: None)
    assert fl.start_prefetch([str(path)], min_bytes = 0) is None
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    monkeypatch.setenv(fl.PREFETCH_ENV, "0")
    assert fl.start_prefetch([str(path)], min_bytes = 0) is None
    monkeypatch.delenv(fl.PREFETCH_ENV)
    _join_prefetch(fl.start_prefetch([str(path)], min_bytes = 0))
    monkeypatch.setattr(
        fl, "_on_rotational_disk", lambda p: True
    )  # parallel slices would seek-thrash a disk
    assert fl.start_prefetch([str(path)], min_bytes = 0) is None


def _fake_snapshot(tmp_path):
    snap = tmp_path / "snap"
    index = {
        "_class_name": "FluxPipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_2": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "image_encoder": [None, None],
    }
    snap.mkdir()
    (snap / "model_index.json").write_text(json.dumps(index))
    layout = {
        "text_encoder": ["model.safetensors", "model.fp16.safetensors"],
        "text_encoder_2": [
            "model-00002-of-00002.safetensors",
            "model-00001-of-00002.safetensors",
            "index.json",
        ],
        "transformer": [
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
        ],
        "vae": ["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"],
        "tokenizer": ["vocab.json"],
    }
    for folder, names in layout.items():
        (snap / folder).mkdir()
        for name in names:
            (snap / folder / name).write_bytes(b"w")
    return snap


def test_component_files_are_the_weights_from_pretrained_reads_text_encoders_first(tmp_path):
    snap = _fake_snapshot(tmp_path)
    rel = lambda paths: [Path(p).relative_to(snap).as_posix() for p in paths]  # noqa: E731
    assert rel(fl.pipeline_component_files(str(snap), skip_denoiser = False)) == [
        "text_encoder/model.safetensors",
        "text_encoder_2/model-00001-of-00002.safetensors",
        "text_encoder_2/model-00002-of-00002.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
    ]
    assert rel(
        fl.pipeline_component_files(
            str(snap), skip_denoiser = True, skip_components = {"text_encoder_2"}
        )
    ) == [
        "text_encoder/model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    assert fl.pipeline_component_files(None, skip_denoiser = False) == []
    assert fl.pipeline_component_files(str(tmp_path), skip_denoiser = False) == []


def test_load_prefetch_puts_the_seeded_checkpoint_first_and_skips_the_dense_denoiser(
    tmp_path, monkeypatch
):
    snap = _fake_snapshot(tmp_path)
    ckpt = tmp_path / "FLUX.1-schnell-INT8.pt"
    ckpt.write_bytes(b"q")
    seen = {}

    class _Source:
        kind = "repo"

    import core.inference.diffusion_denoiser_prequant as dp
    import core.inference.diffusion_prequant as pq

    monkeypatch.setattr(
        dp,
        "denoiser_prequant_source",
        lambda fam, scheme, **kw: _Source() if scheme == "int8" else None,
    )
    monkeypatch.setattr(pq, "cached_checkpoint_path", lambda source, cache_dir = None: str(ckpt))
    monkeypatch.setattr(
        fl, "start_prefetch", lambda paths, logger = None: seen.setdefault("paths", list(paths))
    )

    fl.start_load_prefetch(object(), str(snap), prequant_scheme = "int8")
    assert seen.pop("paths")[0] == str(ckpt)
    fl.start_load_prefetch(object(), str(snap), prequant_scheme = "int8")
    assert not any("transformer/" in _posix(p) for p in seen.pop("paths"))
    fl.start_load_prefetch(object(), str(snap), prequant_scheme = None)
    assert _posix(seen["paths"][-1]).endswith("transformer/diffusion_pytorch_model.safetensors")
    monkeypatch.setattr(pq, "cached_checkpoint_path", lambda source, cache_dir = None: None)
    seen.clear()
    fl.start_load_prefetch(
        object(),
        str(snap),
        prequant_scheme = "int8",
        text_encoders_replaced = {"text_encoder", "text_encoder_2"},
    )
    assert [_posix(p).split("/snap/")[-1] for p in seen["paths"]] == [
        "vae/diffusion_pytorch_model.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
    ]


def test_only_hosted_precast_encoders_leave_the_prefetch(monkeypatch):
    import types

    import torch
    import core.inference.diffusion_precision as prec
    from core.inference.diffusion_families import detect_family

    monkeypatch.setattr(prec, "te_quant_supported", lambda target, mode: True)
    fam = detect_family("black-forest-labs/FLUX.1-schnell")
    target = types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16)
    base = "black-forest-labs/FLUX.1-schnell"
    # A dense load keeps the dense shards in the prefetch.
    for mode in (None, "off"):
        assert fl.te_precast_components(fam, base, mode, target) == frozenset()
    # Both hosted schemes (fp8, and the int8 ConvRot T5) replace only the T5; CLIP-L stays dense.
    for mode in ("fp8", "int8"):
        replaced = fl.te_precast_components(fam, base, mode, target)
        assert replaced and replaced <= {"text_encoder_2"}
    assert fl.te_precast_components(object(), base, "fp8", target) == frozenset()


def test_load_prefetch_never_raises(monkeypatch):
    import core.inference.diffusion_denoiser_prequant as dp

    def _boom(*a, **k):
        raise RuntimeError("registry down")

    monkeypatch.setattr(dp, "denoiser_prequant_source", _boom)
    assert fl.start_load_prefetch(object(), "no/such-repo", prequant_scheme = "int8") is None
    fl.stop_prefetch(None)


def test_fast_upload_is_inert_off_cuda():
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(4, 4)
    with fl.fast_upload([module], "cpu") as staged:
        module.to("cpu")
    assert staged == 0


torch_cuda = pytest.mark.skipif(
    not (pytest.importorskip("torch").cuda.is_available()), reason = "needs a CUDA device"
)


def _model(torch):
    torch.manual_seed(0)

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(512, 1024).to(torch.bfloat16)
            self.b = torch.nn.Linear(1024, 512, bias = False).to(torch.bfloat16)
            self.c = torch.nn.Linear(512, 1024)
            self.c.weight = (
                self.a.weight
            )  # tied (a bf16 weight on an fp32 Linear is fine for .to())
            self.register_buffer("table", torch.randn(700, 1024))
            self.register_buffer("ids", torch.arange(300000, dtype = torch.int64))
            self.small = torch.nn.Parameter(torch.randn(3, 5), requires_grad = False)
            self.view_param = torch.nn.Parameter(
                torch.randn(1024, 600)[:, :512].clone().t(), requires_grad = False
            )

    return _M()


@torch_cuda
def test_fast_upload_matches_a_plain_to_byte_for_byte(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(fl, "_UPLOAD_CHUNK_BYTES", 1 << 20)  # many chunks per tensor, ring wraps
    ref = _model(torch).to("cuda")
    got = _model(torch)
    names_before = {n: type(p) for n, p in got.named_parameters()}
    with fl.fast_upload([got, None, "tokenizer"], "cuda") as staged:
        out = got.to("cuda")
    assert out is got and staged > 0
    assert got.c.weight is got.a.weight
    ref_state, got_state = ref.state_dict(keep_vars = True), got.state_dict(keep_vars = True)
    assert ref_state.keys() == got_state.keys()
    for name, want in ref_state.items():
        have = got_state[name]
        assert (
            have.device.type == "cuda" and have.dtype == want.dtype and have.shape == want.shape
        ), name
        assert have.stride() == want.stride(), name
        assert have.requires_grad == want.requires_grad, name
        assert torch.equal(have, want), name
    assert {n: type(p) for n, p in got.named_parameters()} == names_before


@torch_cuda
def test_the_ring_waits_for_work_queued_on_the_current_stream(monkeypatch):
    """A target block the allocator hands back while the current stream still has a queued write into it must not be
    written by the side stream first: the queued write would land on top of the uploaded bytes."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(fl, "_UPLOAD_CHUNK_BYTES", 1 << 20)
    src = torch.arange(1 << 20, dtype = torch.int32)  # 4 MiB, four ring chunks
    torch.cuda.synchronize()
    stale = torch.empty_like(src, device = "cuda")
    torch.cuda._sleep(1 << 28)  # the current stream is busy well past the upload
    stale.fill_(7)
    ptr = stale.data_ptr()
    del stale  # back to the current stream's pool, fill still queued
    (got,) = fl._ring_copy([src], "cuda")
    reused = got.data_ptr() == ptr
    torch.cuda.synchronize()
    assert reused, "the allocator did not reuse the block; the check would not exercise the hazard"
    assert torch.equal(got.cpu(), src)


@torch_cuda
def test_fast_upload_leaves_other_to_calls_alone(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    module = _model(torch)
    weight = module.a.weight
    with fl.fast_upload([module], "cuda") as staged:
        assert staged > 0
        assert weight.to("cuda", dtype = torch.float32).dtype == torch.float32
        assert weight.to("cuda", copy = True).data_ptr() != weight.to("cuda").data_ptr()
        assert weight.to("cpu").device.type == "cpu"
        module.to("cuda")
    assert module.a.weight.device.type == "cuda"


@torch_cuda
def test_fast_upload_kill_switch_and_failure_fall_back_to_the_stock_copy(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setenv(fl.FAST_UPLOAD_ENV, "0")
    module = _model(torch)
    with fl.fast_upload([module], "cuda") as staged:
        module.to("cuda")
    assert staged == 0 and module.a.weight.device.type == "cuda"
    monkeypatch.delenv(fl.FAST_UPLOAD_ENV)

    def _boom(*a, **k):
        raise RuntimeError("pinned memory exhausted")

    monkeypatch.setattr(fl, "_ring_copy", _boom)
    module = _model(torch)
    with fl.fast_upload([module], "cuda") as staged:
        module.to("cuda")
    assert staged == 0 and torch.equal(module.table, _model(torch).table.cuda())


@torch_cuda
def test_fast_upload_passes_tensor_subclasses_through(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)

    class _Tagged(torch.Tensor):
        pass

    module = torch.nn.Linear(1024, 1024)
    module.weight = torch.nn.Parameter(
        module.weight.detach().as_subclass(_Tagged), requires_grad = False
    )
    assert fl._upload_candidates([module], "cuda") == [] or all(
        type(t) in (torch.Tensor, torch.nn.Parameter)
        for t in fl._upload_candidates([module], "cuda")
    )
    with fl.fast_upload([module], "cuda"):
        module.to("cuda")
    assert module.weight.device.type == "cuda"


@torch_cuda
def test_fast_upload_stages_torchao_int8_weights_byte_for_byte(monkeypatch):
    """torchao ``Int8Tensor`` weights ride the ring; the device copy equals the stock ``.to``'s."""
    torch = pytest.importorskip("torch")
    int8 = pytest.importorskip("torchao.quantization.quantize_.workflows.int8.int8_tensor")
    from torchao.quantization.granularity import PerRow

    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(fl, "_UPLOAD_CHUNK_BYTES", 1 << 16)

    def _build():
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.Linear(512, 256)).to(
            torch.bfloat16
        )
        for lin in m:
            lin.weight = torch.nn.Parameter(
                int8.Int8Tensor.from_hp(lin.weight.detach(), PerRow()), requires_grad = False
            )
        return m

    ref = _build().to("cuda")
    got = _build()
    assert len(fl._subclass_candidates([got], set())) == 2
    copies = []
    ring = fl._ring_copy
    monkeypatch.setattr(fl, "_ring_copy", lambda *a, **k: copies.extend(ring(*a, **k)) or copies)
    with fl.fast_upload([got], "cuda") as staged:
        got.to("cuda")
    assert staged >= 6  # 2 biases + 2 x (qdata, scale)
    ring_ptrs = {c.data_ptr() for c in copies}
    assert all(lin.weight.qdata.data_ptr() in ring_ptrs for lin in got)
    for a, b in zip(ref, got):
        wa, wb = a.weight, b.weight
        assert type(wb) is type(wa) and wb.device == wa.device and wb.dtype == wa.dtype
        assert torch.equal(wb.qdata, wa.qdata) and torch.equal(wb.scale, wa.scale)
        assert wb.qdata.device.type == "cuda" and wb.block_size == wa.block_size
        assert wb.act_quant_kwargs == wa.act_quant_kwargs
    x = torch.randn(32, 256, dtype = torch.bfloat16, device = "cuda")
    assert torch.equal(got(x), ref(x))


def test_rotational_lookup_never_raises(tmp_path):
    path = tmp_path / "w.safetensors"
    path.write_bytes(b"z")
    assert fl._on_rotational_disk(str(path)) in (True, False)
    assert fl._on_rotational_disk(str(tmp_path / "missing")) is False


SKIP_CACHED_ENV = "UNSLOTH_DIFFUSION_PREFETCH_SKIP_CACHED"


def _spy_reads(monkeypatch):
    read: list = []
    real_open = open

    class _Counted:
        def __init__(self, path, *args, **kwargs):
            self._path = str(path)
            self._handle = real_open(path, *args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()

        def readinto(self, view):
            got = self._handle.readinto(view)
            read.append((self._path, got))
            return got

        def __getattr__(self, name):
            return getattr(self._handle, name)

    monkeypatch.setattr(fl, "open", _Counted, raising = False)
    return read


def test_a_mostly_cached_file_reads_only_its_uncached_chunks(tmp_path, monkeypatch):
    monkeypatch.delenv(SKIP_CACHED_ENV, raising = False)
    path = tmp_path / "dit.safetensors"
    size = 8 << 20
    path.write_bytes(b"q" * size)
    monkeypatch.setattr(fl, "_uncached_bytes", lambda p: 1 << 20)
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    # The residency probe is Linux-only (mincore); stand in a mapping so this case runs on every OS.
    monkeypatch.setattr(fl, "_residency_map", lambda p: types.SimpleNamespace(close = lambda: None))
    # the first 7 MiB sit in the page cache, the last MiB does not
    monkeypatch.setattr(
        fl,
        "_chunk_resident",
        lambda mapped, start, length: start + length <= 7 << 20,
        raising = False,
    )
    read = _spy_reads(monkeypatch)
    _join_prefetch(fl.start_prefetch([str(path)], min_bytes = 0, threads = 8))
    assert sum(got for name, got in read if name == str(path)) == 1 << 20


def test_the_skip_cached_switch_reads_whole_slices(tmp_path, monkeypatch):
    monkeypatch.setenv(SKIP_CACHED_ENV, "0")
    path = tmp_path / "dit.safetensors"
    path.write_bytes(b"q" * (8 << 20))
    monkeypatch.setattr(fl, "_uncached_bytes", lambda p: 1 << 20)
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    monkeypatch.setattr(fl, "_chunk_resident", lambda mapped, start, length: True, raising = False)
    read = _spy_reads(monkeypatch)
    _join_prefetch(fl.start_prefetch([str(path)], min_bytes = 0, threads = 8))
    assert sum(got for name, got in read if name == str(path)) == 8 << 20


@pytest.mark.skipif(
    not __import__("sys").platform.startswith("linux"), reason = "mincore is Linux only"
)
def test_the_residency_check_sees_a_file_just_written(tmp_path, monkeypatch):
    monkeypatch.delenv(SKIP_CACHED_ENV, raising = False)
    path = tmp_path / "w.bin"
    path.write_bytes(b"r" * (3 << 20))
    path.read_bytes()
    assert fl.PREFETCH_SKIP_CACHED_ENV == SKIP_CACHED_ENV
    mapped = fl._residency_map(str(path))
    assert mapped is not None
    try:
        assert fl._chunk_resident(mapped, 1 << 20, 1 << 20)
    finally:
        mapped.close()


def test_the_read_buffers_count_against_the_ram_check(tmp_path, monkeypatch):
    path = tmp_path / "big.safetensors"
    path.write_bytes(b"s" * (16 << 20))
    monkeypatch.setattr(fl, "_uncached_bytes", lambda p: 16 << 20)
    monkeypatch.setattr(fl, "_residency_map", lambda path: None, raising = False)
    # half of 40 MiB = 20 MiB: the 16 MiB warmed + two 2 MiB buffers fit, eight do not
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 40)
    handle = fl.start_prefetch([str(path)], min_bytes = 0, threads = 8)
    assert handle is not None and len(handle.threads) == 2
    _join_prefetch(handle)
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 34)  # 17 MiB: not even one buffer
    assert fl.start_prefetch([str(path)], min_bytes = 0, threads = 8) is None


def _gguf_module(torch):
    gguf_utils = pytest.importorskip("diffusers.quantizers.gguf.utils")
    gguf = pytest.importorskip("gguf")
    torch.manual_seed(0)
    q8 = gguf.GGMLQuantizationType.Q8_0
    module = torch.nn.Module()
    module.weight = gguf_utils.GGUFParameter(
        torch.randint(0, 256, (1024, 34 * 32), dtype = torch.uint8), quant_type = q8
    )
    module.bias = torch.nn.Parameter(torch.randn(1024).to(torch.bfloat16), requires_grad = False)
    return module, gguf_utils.GGUFParameter, q8


def test_gguf_weights_are_ring_sources_unless_switched_off(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TENSOR_BYTES", 1)
    module, cls, _q8 = _gguf_module(torch)
    monkeypatch.delenv(fl.FAST_UPLOAD_GGUF_ENV, raising = False)
    got = fl._upload_candidates([module], "cuda")
    assert any(t is module.weight for t in got) and any(t is module.bias for t in got)
    assert fl._subclass_candidates([module], {id(t) for t in got}) == []
    monkeypatch.setenv(fl.FAST_UPLOAD_GGUF_ENV, "0")
    got = fl._upload_candidates([module], "cuda")
    assert not any(type(t) is cls for t in got) and any(t is module.bias for t in got)


def test_a_staged_gguf_hit_is_what_ggufparameter_to_returns():
    torch = pytest.importorskip("torch")
    module, cls, q8 = _gguf_module(torch)
    src = module.weight
    stock = src.to("cpu", dtype = torch.uint8)
    dst = torch.Tensor._make_subclass(torch.Tensor, src, False).clone()
    shape, quant_shape = tuple(src.shape), tuple(src.quant_shape)
    mode = fl._StagedTo({id(src): (src, dst)}, torch.device("cpu"))
    with mode:
        out = src.to("cpu")
        module.to("cpu")
    assert type(out) is cls is type(stock)
    assert out.quant_type == q8 == stock.quant_type and not out.requires_grad
    assert tuple(out.quant_shape) == quant_shape == tuple(stock.quant_shape)
    assert out.data_ptr() == dst.data_ptr() and tuple(out.shape) == shape
    assert torch.equal(out.as_tensor(), src.as_tensor())
    assert module.weight is src and type(module.weight) is cls and module.weight.quant_type == q8
    assert module.weight.data_ptr() == dst.data_ptr()


def test_fast_upload_stages_gguf_and_both_switches_keep_the_stock_path(monkeypatch):
    torch = pytest.importorskip("torch")
    import core.inference.host_pinning as hp

    _gguf_module(torch)  # imports diffusers before torch.cuda is faked
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(hp, "host_pinning_allowed", lambda device = None: True)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TENSOR_BYTES", 1)
    rings = []

    def _fake_ring(sources, device):
        rings.append([type(t).__name__ for t in sources])
        return [
            torch.Tensor._make_subclass(torch.Tensor, t.detach(), False).clone() for t in sources
        ]

    monkeypatch.setattr(fl, "_ring_copy", _fake_ring)

    def _staged(**env):
        for k in (fl.FAST_UPLOAD_ENV, fl.FAST_UPLOAD_GGUF_ENV):
            monkeypatch.delenv(k, raising = False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        module, cls, q8 = _gguf_module(torch)
        before = module.weight
        with fl.fast_upload([module], "cuda") as staged:
            hit = staged == 2
            out = module.weight.to("cuda") if hit else None
        if hit:
            assert type(out) is cls and out.quant_type == q8
            assert torch.equal(out.as_tensor(), before.as_tensor())
        return staged

    assert _staged() == 2 and rings.pop() == ["GGUFParameter", "Parameter"]
    assert _staged(**{fl.FAST_UPLOAD_GGUF_ENV: "0"}) == 1 and rings.pop() == ["Parameter"]
    assert _staged(**{fl.FAST_UPLOAD_ENV: "0"}) == 0 and not rings


# Hosted pre-cast text-encoder read-ahead (start_te_prefetch): appended after the load prefetch, never beside it.


def _te_prefetch_env(monkeypatch):
    monkeypatch.setattr(fl, "_uncached_bytes", lambda path: __import__("os").path.getsize(path))
    monkeypatch.setattr(fl, "_residency_map", lambda path: None, raising = False)
    monkeypatch.delenv(fl.PREFETCH_ENV, raising = False)
    monkeypatch.delenv(fl.PREFETCH_TE_ENV, raising = False)


def test_te_prefetch_kill_switches(monkeypatch):
    monkeypatch.delenv(fl.PREFETCH_ENV, raising = False)
    monkeypatch.delenv(fl.PREFETCH_TE_ENV, raising = False)
    assert fl.te_prefetch_enabled()
    for off in ("0", "off", "false", "no", " OFF "):
        monkeypatch.setenv(fl.PREFETCH_TE_ENV, off)
        assert not fl.te_prefetch_enabled()
        assert fl.prefetch_enabled()  # the denoiser prefetch keeps running
    monkeypatch.delenv(fl.PREFETCH_TE_ENV)
    monkeypatch.setenv(fl.PREFETCH_ENV, "0")  # the master switch turns both off
    assert not fl.te_prefetch_enabled()


def test_te_prefetch_reads_only_after_the_load_prefetch_ends(tmp_path, monkeypatch):
    _te_prefetch_env(monkeypatch)
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    te = tmp_path / "te.safetensors"
    te.write_bytes(b"t" * (3 << 20))
    gate = threading.Event()
    dit_thread = threading.Thread(
        target = gate.wait, name = fl._PREFETCH_THREAD_PREFIX + "-0", daemon = True
    )
    dit_thread.start()
    dit = fl.LoadPrefetch(["dit"], 1 << 20, [dit_thread], threading.Event())
    opened: list = []
    real_open = open

    def _spy(path, *args, **kwargs):
        if str(path) == str(te):
            opened.append(dit_thread.is_alive())
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _spy)
    handle = fl.start_te_prefetch([str(te)], after = dit, min_bytes = 0)
    assert handle is not None and handle.files == [str(te)]
    assert all(t.name.startswith(fl._PREFETCH_TE_THREAD_PREFIX) for t in handle.threads)
    assert not handle.join(0.5) and opened == []  # held back while the denoiser read runs
    gate.set()
    _join_prefetch(handle)
    assert opened and not any(opened)  # every read came after it ended


def test_te_prefetch_stopped_while_waiting_reads_nothing(tmp_path, monkeypatch):
    _te_prefetch_env(monkeypatch)
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    te = tmp_path / "te.safetensors"
    te.write_bytes(b"t" * (3 << 20))
    gate = threading.Event()
    dit_thread = threading.Thread(target = gate.wait, daemon = True)
    dit_thread.start()
    dit = fl.LoadPrefetch(["dit"], 0, [dit_thread], threading.Event())
    opened: list = []
    real_open = open
    monkeypatch.setattr(
        "builtins.open", lambda p, *a, **k: (opened.append(p), real_open(p, *a, **k))[1]
    )
    handle = fl.start_te_prefetch([str(te)], after = dit, min_bytes = 0)
    fl.stop_prefetch(handle)
    _join_prefetch(handle)
    gate.set()
    assert str(te) not in [str(p) for p in opened]


def test_te_prefetch_needs_a_load_prefetch_a_switch_and_ram_for_both(tmp_path, monkeypatch):
    _te_prefetch_env(monkeypatch)
    te = tmp_path / "te.safetensors"
    te.write_bytes(b"t" * (2 << 20))
    done = fl.LoadPrefetch(["dit"], 4 << 20, [], threading.Event())
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    # No load prefetch: the load may still read the denoiser from disk itself.
    assert fl.start_te_prefetch([str(te)], after = None, min_bytes = 0) is None
    assert fl.start_te_prefetch([], after = done, min_bytes = 0) is None
    monkeypatch.setenv(fl.PREFETCH_TE_ENV, "0")
    assert fl.start_te_prefetch([str(te)], after = done, min_bytes = 0) is None
    monkeypatch.setenv(fl.PREFETCH_TE_ENV, "1")
    monkeypatch.setenv(fl.PREFETCH_ENV, "0")
    assert fl.start_te_prefetch([str(te)], after = done, min_bytes = 0) is None
    monkeypatch.delenv(fl.PREFETCH_ENV)
    monkeypatch.delenv(fl.PREFETCH_TE_ENV)
    # 2 MiB of encoder alone fits half of 10 MiB; with the 4 MiB the load prefetch is warming it does not.
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 10)
    _join_prefetch(fl.start_prefetch([str(te)], min_bytes = 0, threads = 1))
    assert fl.start_te_prefetch([str(te)], after = done, min_bytes = 0) is None
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    _join_prefetch(fl.start_te_prefetch([str(te)], after = done, min_bytes = 0))


def test_te_precast_files_name_the_cached_hosted_checkpoint(tmp_path, monkeypatch):
    import core.inference.diffusion_comfy_components as cc
    import core.inference.diffusion_te_prequant as tp

    hosted = tmp_path / "hub" / "Fam-text_encoder-INT8-ConvRot.safetensors"
    hosted.parent.mkdir()
    hosted.write_bytes(b"i")
    local = tmp_path / "local_te.safetensors"
    local.write_bytes(b"l")
    sources = {
        "text_encoder": tp.TePrequantSource(
            kind = "repo",
            location = "unsloth/Fam-FP8",
            filename = hosted.name,
            fallback_filenames = ("Fam-text_encoder-FP8.safetensors",),
        ),
        "text_encoder_2": tp.TePrequantSource(kind = "path", location = str(local)),
        "text_encoder_3": tp.TePrequantSource(kind = "path", location = str(tmp_path / "gone")),
    }
    monkeypatch.setattr(tp, "te_prequant_sources_for_base", lambda *a, **k: dict(sources))
    asked: list = []

    def _cache(
        repo,
        name,
        cache_dir = None,
    ):
        asked.append(name)
        return str(hosted) if name == hosted.name else None

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", _cache)
    got = fl.te_precast_files(object(), "unsloth/Fam", "int8", object())
    assert got == [str(hosted), str(local)]
    # Only the first name: a cached fallback is not what an online load reads.
    assert set(asked) == {hosted.name}
    sources["text_encoder"] = tp.TePrequantSource(
        kind = "repo",
        location = "unsloth/Fam-FP8",
        filename = "absent.safetensors",
        fallback_filenames = (hosted.name,),
    )
    assert fl.te_precast_files(object(), "unsloth/Fam", "int8", object()) == [str(local)]
    # A supplied encoder replaces the hosted file: te_prequant_pipe_kwargs skips it, so does the prefetch.
    monkeypatch.setattr(
        cc,
        "active_component_overrides",
        lambda: types.SimpleNamespace(files = {"text_encoder_2": object()}),
    )
    assert fl.te_precast_files(object(), "unsloth/Fam", "int8", object()) == []
    assert fl.te_precast_files(object(), None, "int8", object()) == []

    def _boom(*a, **k):
        raise RuntimeError("registry down")

    monkeypatch.setattr(tp, "te_prequant_sources_for_base", _boom)
    assert fl.te_precast_files(object(), "unsloth/Fam", "int8", object()) == []


@pytest.mark.parametrize(
    "repo, filename",
    [
        ("unsloth/Qwen-Image-2.1", "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"),
        (
            "unsloth/flux-3-image-klein-FP8",
            "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
        ),
        ("unsloth/Krea-2-Turbo", "Krea-2-Turbo-text_encoder-INT8-ConvRot.safetensors"),
    ],
)
def test_te_precast_files_for_the_image_families_auto_int8(repo, filename, tmp_path, monkeypatch):
    import torch
    import huggingface_hub
    import core.inference.diffusion_precision as prec
    from core.inference.diffusion_families import detect_family
    from core.inference.diffusion_te_prequant import auto_te_request

    monkeypatch.setattr(prec, "te_quant_supported", lambda target, mode: True)
    hosted = tmp_path / filename
    hosted.write_bytes(b"i")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda r, n, cache_dir = None: str(hosted) if n == filename else None,
    )
    target = types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16)
    fam = detect_family(repo)
    with auto_te_request(True):
        assert fl.te_precast_files(fam, repo, "int8", target) == [str(hosted)]
    assert fl.te_precast_files(fam, repo, None, target) == []  # dense load: nothing hosted to read


def test_image_load_starts_the_te_prefetch_after_the_load_prefetch_and_stops_it_at_load_end():
    import ast
    import inspect

    from core.inference import diffusion as d

    src = inspect.getsource(d.DiffusionBackend)
    start_load = src.index("self._load_prefetch = start_load_prefetch(")
    start_te = src.index("self._load_te_prefetch = start_te_prefetch(")
    te_kwargs = src.index("te_prequant_pipe_kwargs(", start_load)
    assert start_load < start_te < te_kwargs
    assert "after = self._load_prefetch" in src[start_te:te_kwargs]
    assert "te_precast_files(" in src[start_te:te_kwargs]
    # The assembly's own stop leaves it running; the load's outer finally ends it.
    tree = ast.parse(__import__("textwrap").dedent(src))
    finals = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        and any(
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and getattr(s.value.func, "attr", "") == "_stop_te_prefetch"
            for s in node.finalbody
        )
    ]
    assert finals, "no finally ends the text-encoder prefetch"
    assert any(n.lineno < src[:start_te].count("\n") + 1 < n.end_lineno for n in finals)


def test_te_prefetch_keeps_a_shallow_queue(tmp_path, monkeypatch):
    # The encoder read shares its window with latency-bound small reads (probe compiles, import unsloth): one
    # thread, 1 MiB requests, whatever the file size.
    _te_prefetch_env(monkeypatch)
    monkeypatch.setattr(fl, "_available_host_mib", lambda: 1 << 20)
    te = tmp_path / "te.safetensors"
    te.write_bytes(b"t" * ((5 << 20) + 7))
    sizes: list = []
    real_open = open

    class _Spy:
        def __init__(self, path, *args, **kwargs):
            self._handle = real_open(path, *args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()

        def seek(self, at):
            return self._handle.seek(at)

        def readinto(self, view):
            sizes.append(len(view))
            return self._handle.readinto(view)

    monkeypatch.setattr("builtins.open", _Spy)
    done = fl.LoadPrefetch(["dit"], 0, [], threading.Event())
    handle = fl.start_te_prefetch([str(te)], after = done, min_bytes = 0)
    assert handle is not None and len(handle.threads) == 1
    _join_prefetch(handle)
    assert sizes and max(sizes) <= 1 << 20 and sum(sizes) >= (5 << 20) + 7
