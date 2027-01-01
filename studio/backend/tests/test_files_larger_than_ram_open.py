# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A sparse file larger than RAM plus swap, against the kernel's own refusal. It takes no disk space and no memory."""

import errno
import gc
import json
import mmap
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ._sparse_file import extend_sparse

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason = "the refusal is Linux's")


def _too_large() -> int:
    info = dict(line.split(":") for line in open("/proc/meminfo", encoding = "ascii"))
    kib = sum(int(info[name].split()[0]) for name in ("MemTotal", "SwapTotal"))
    return int(kib * 1024 * 1.1) & ~4095


@pytest.fixture
def refused(tmp_path):
    """Grows a file until Linux refuses its private writable map; returns the size."""
    import resource

    if open("/proc/sys/vm/overcommit_memory", encoding = "ascii").read().strip() != "0":
        pytest.skip("this Linux counts memory in another way")
    # A shell's limit on data would refuse the uncounted map as well.
    before = resource.getrlimit(resource.RLIMIT_DATA)
    resource.setrlimit(resource.RLIMIT_DATA, (before[1], before[1]))

    def grow(path) -> int:
        size = os.path.getsize(path) + _too_large()
        with open(path, "r+b") as handle:
            extend_sparse(handle, size)
        with open(path, "rb") as handle, pytest.raises(OSError) as error:
            mmap.mmap(handle.fileno(), size, access = mmap.ACCESS_COPY)
        assert error.value.errno == errno.ENOMEM
        return size

    yield grow
    gc.collect()  # maps still held count against the limit of the next test
    resource.setrlimit(resource.RLIMIT_DATA, before)


@pytest.fixture
def patched(monkeypatch):
    from utils import large_file_maps

    monkeypatch.setattr(torch.UntypedStorage, "from_file", torch.UntypedStorage.from_file)
    skipped = []
    assert large_file_maps.install(
        SimpleNamespace(debug = lambda *said: skipped.append(said))
    ), skipped
    return large_file_maps


def _safetensors(path, metadata = None) -> str:
    rest = _too_large()
    header = {
        "first": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
        "rest": {"dtype": "I8", "shape": [rest], "data_offsets": [64, 64 + rest]},
        **({"__metadata__": metadata} if metadata else {}),
    }
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack("<16f", *range(16)))
    return str(path)


def _first_and_last(tensors) -> None:
    assert tensors["first"].tolist() == [[float(4 * r + c) for c in range(4)] for r in range(4)]
    assert int(tensors["rest"][-1]) == 0


def test_the_quantized_denoiser_opens(refused, patched, tmp_path):
    from core.inference.prequant_safetensors import _mapped_tensors

    path = _safetensors(tmp_path / "model.safetensors", {"kind": "test"})
    refused(path)
    metadata, tensors = _mapped_tensors(path)
    assert metadata == {"kind": "test"}
    _first_and_last(tensors)
    tensors["first"].add_(1)  # a LoRA merge writes in place: into memory, never into the file
    _first_and_last(_mapped_tensors(path)[1])


def test_safetensors_opens_it_for_every_loader(refused, patched, tmp_path):
    from safetensors.torch import load_file

    path = _safetensors(tmp_path / "model.safetensors")
    refused(path)
    tensors = load_file(path)
    _first_and_last(tensors)
    tensors["first"].zero_()
    _first_and_last(load_file(path))


def test_a_gguf_opens(refused, tmp_path):
    gguf = pytest.importorskip("gguf")
    pytest.importorskip("diffusers")
    from core.inference import diffusion_gguf_mmap

    path = tmp_path / "model.gguf"
    rest = _too_large()
    writer = gguf.GGUFWriter(str(path), "test")
    import numpy as np

    small = np.arange(12, dtype = np.float32).reshape(3, 4)
    bf16 = gguf.GGMLQuantizationType.BF16
    writer.add_tensor_info("small", small.shape, small.dtype, small.nbytes)
    writer.add_tensor_info("half", (rest // 8192, 8192), np.dtype(np.uint8), rest, raw_dtype = bf16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()
    refused(path)
    with open(path, "r+b") as handle:
        extend_sparse(handle, os.path.getsize(path) + (1 << 20))
    start = gguf.GGUFReader(str(path)).tensors[0].data_offset
    with open(path, "r+b") as handle:
        handle.seek(int(start))
        handle.write(small.tobytes())
    tensors = diffusion_gguf_mmap._mapped_load_gguf_checkpoint(str(path))
    assert tensors["small"].dtype == torch.float32
    assert tensors["small"].tolist() == small.tolist()
    assert tensors["half"].dtype == torch.bfloat16 and tensors["half"].shape[-1] == 4096
    assert float(tensors["half"][-1, -1]) == 0
    tensors["small"].add_(1)
    again = diffusion_gguf_mmap._mapped_load_gguf_checkpoint(str(path))
    assert again["small"].tolist() == small.tolist()


def test_the_read_ahead_still_sees_what_is_cached(refused, tmp_path):
    from core.inference.diffusion_fast_load import _chunk_resident, _residency_map
    from core.inference.video_ltx2 import _uncached_bytes

    path = _safetensors(tmp_path / "model.safetensors")
    size = refused(path)
    view = _residency_map(path)
    assert len(view) == size
    assert view[8:9] == b"{" and _chunk_resident(view, 0, 4096)
    assert _uncached_bytes(path, stride = size // 4) > size // 2


def test_an_image_server_that_never_imports_unsloth_models(refused, tmp_path):
    path = _safetensors(tmp_path / "model.safetensors")
    refused(path)
    code = (
        "import logging, sys\n"
        "from utils.torch_warmup import close_dynamo_import_window\n"
        "close_dynamo_import_window(logging.getLogger('test'))\n"
        "from safetensors import safe_open\n"
        f"with safe_open({path!r}, 'pt') as handle: print('SUM', float(handle.get_tensor('first').sum()))\n"
        "print('CORE', 'unsloth.models._utils' in sys.modules)\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd = BACKEND, env = env, capture_output = True, text = True
    )
    assert "SUM 120.0" in done.stdout and "CORE False" in done.stdout, done.stdout + done.stderr


def test_other_errors_stay_errors(tmp_path):
    from utils.large_file_maps import private_view

    path = tmp_path / "small"
    path.write_bytes(b"x" * 10)
    with open(path, "rb") as handle:
        view = private_view(handle.fileno(), 10)
        view[0:1] = b"y"
        with pytest.raises((OSError, ValueError)):
            private_view(handle.fileno(), 1 << 20)
    assert path.read_bytes() == b"x" * 10
