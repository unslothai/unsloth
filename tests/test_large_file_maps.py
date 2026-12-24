# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Linux refuses a private writable map of a file larger than RAM + swap, so a 50 GB shard did not open on a 32 GB PC.
The retry maps it without counting it as memory. The refusal is simulated; its message is the one torch raises."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_FILE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_large_file_maps.py"
_spec = importlib.util.spec_from_file_location("_unsloth_large_file_maps_under_test", _FILE)
lfm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lfm)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason = "the refusal is Linux's")


@pytest.fixture
def refusing_kernel(monkeypatch):
    def from_file(
        filename,
        shared = False,
        nbytes = 0,
    ):
        raise RuntimeError(
            f"unable to mmap {nbytes} bytes from file <{filename}>: Cannot allocate memory (12)"
        )

    monkeypatch.setattr(torch.UntypedStorage, "from_file", staticmethod(from_file))


@pytest.fixture
def shard(tmp_path):
    path = str(tmp_path / "model.safetensors")
    save_file({"a": torch.arange(12.0).view(3, 4), "b": torch.ones(5, dtype = torch.bfloat16)}, path)
    return path


def _read(path):
    with safe_open(path, framework = "pt", device = "cpu") as f:
        return f.get_tensor("a"), f.get_slice("a")[1:2], f.get_tensor("b")


def test_a_refused_shard_opens_and_reads_the_same(refusing_kernel, shard):
    with pytest.raises(RuntimeError, match = "unable to mmap"):
        _read(shard)
    assert lfm.patch_private_file_maps() and lfm.patch_private_file_maps()
    a, row, b = _read(shard)
    assert torch.equal(a, torch.arange(12.0).view(3, 4)) and torch.equal(row, a[1:2])
    assert b.dtype == torch.bfloat16 and b.sum() == 5
    a += 1  # private: tensors may be edited in place, the file must not change
    assert torch.equal(_read(shard)[0], torch.arange(12.0).view(3, 4))


def test_torch_load_mmap(refusing_kernel, tmp_path):
    path = str(tmp_path / "weights.bin")
    torch.save({"w": torch.arange(6)}, path)
    lfm.patch_private_file_maps()
    assert torch.load(path, mmap = True)["w"].tolist() == list(range(6))


def test_other_errors_and_normal_files_keep_torchs_map(shard, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.UntypedStorage, "from_file", torch.UntypedStorage.from_file)
    lfm.patch_private_file_maps()
    monkeypatch.setattr(lfm, "_map_uncounted", lambda *args: pytest.fail("not refused"))
    assert _read(shard)[0].shape == (3, 4)
    with pytest.raises(RuntimeError):
        torch.UntypedStorage.from_file(str(tmp_path / "missing"), False, 16)


def test_unsloth_installs_it():
    try:
        import unsloth.models._utils  # noqa: F401
    except ImportError as error:
        pytest.skip(f"unsloth does not import here: {error}")
    assert getattr(torch.UntypedStorage.from_file, "_unsloth_uncounted_map", False)
