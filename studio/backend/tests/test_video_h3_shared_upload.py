# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video whole-set-resident placement on Linux ROCm uploads from read-only shared views of the checkpoint.

``_load_h3_modular_pipeline`` places a whole-set-resident pipeline with ``pipe.to(device)`` and never reaches
``apply_memory_plan``, the one place that re-points clean MAP_PRIVATE safetensors views at shared views. A ROCm host to
device copy from a private page breaks copy-on-write (anonymous memory, a fault and a page copy each). CPU only: the
ROCm gate is forced with ``UNSLOTH_ROCM_SHARED_MAPPING=1`` and the upload is recorded, not run on a card."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from core.inference import video as V  # noqa: E402

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux file mappings")


def _perms(tensor) -> str:
    if not sys.platform.startswith("linux"):
        return "unknown"
    ptr = tensor.data_ptr()
    with open("/proc/self/maps") as maps:
        for line in maps:
            lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
            if lo <= ptr < hi:
                return line.split()[1]
    return "none"


class _Pipe:
    """A ModularPipeline stand-in: ``components`` plus a ``to`` that records each source's mapping at upload time."""

    def __init__(self, **components):
        self.components = components
        self.seen: list = []
        self.moved_to = None

    def to(self, device):
        for module in self.components.values():
            for p in module.parameters():
                self.seen.append(_perms(p))
                p.data = p.data.to(device, copy = True)
        self.moved_to = device
        return self


def _mapped_module(tmp_path, name):
    from safetensors.torch import load_file, save_file

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.Linear(512, 256)).to(
        torch.bfloat16
    )
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    path = tmp_path / f"{name}.safetensors"
    save_file(ref, str(path))
    model.load_state_dict(load_file(str(path)), assign = True)
    assert all(
        _perms(p).endswith("p") for p in model.parameters()
    )  # private, as diffusers / Studio read it
    return model, ref


@linux_only
def test_whole_set_upload_reads_shared_views_on_rocm(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    monkeypatch.delenv(
        getattr(V, "H3_SHARED_UPLOAD_ENV", "UNSLOTH_VIDEO_H3_SHARED_UPLOAD"), raising = False
    )
    denoiser, ref_d = _mapped_module(tmp_path, "transformer")
    encoder, ref_e = _mapped_module(tmp_path, "text_encoder")
    pipe = _Pipe(transformer = denoiser, text_encoder = encoder)
    V._h3_place_whole_set(pipe, "cpu", None)
    assert pipe.moved_to == "cpu"
    assert pipe.seen and all(p == "r--s" for p in pipe.seen), pipe.seen
    for module, ref in ((denoiser, ref_d), (encoder, ref_e)):
        for k, v in module.state_dict().items():
            assert torch.equal(v, ref[k])


@linux_only
@pytest.mark.parametrize(
    "envs",
    [
        {"UNSLOTH_VIDEO_H3_SHARED_UPLOAD": "0", "UNSLOTH_ROCM_SHARED_MAPPING": "1"},
        {"UNSLOTH_ROCM_SHARED_MAPPING": "0"},
    ],
)
def test_kill_switches_upload_private_views(monkeypatch, tmp_path, envs):
    for k, v in envs.items():
        monkeypatch.setenv(k, v)
    denoiser, ref = _mapped_module(tmp_path, "transformer")
    pipe = _Pipe(transformer = denoiser)
    V._h3_place_whole_set(pipe, "cpu", None)
    assert pipe.moved_to == "cpu"
    assert pipe.seen and all(p == "rw-p" for p in pipe.seen), pipe.seen
    for k, v in denoiser.state_dict().items():
        assert torch.equal(v, ref[k])


@linux_only
def test_cuda_host_never_engages(monkeypatch, tmp_path):
    """Off a ROCm torch build nothing is re-pointed: the gate is ``shared_mapping_wanted``."""
    import core.inference.rocm_bf16 as rbf

    monkeypatch.delenv("UNSLOTH_ROCM_SHARED_MAPPING", raising = False)
    monkeypatch.setattr(rbf, "is_rocm_torch", lambda *_a, **_k: False)
    denoiser, _ = _mapped_module(tmp_path, "transformer")
    pipe = _Pipe(transformer = denoiser)
    V._h3_place_whole_set(pipe, "cpu", None)
    assert pipe.seen and all(p == "rw-p" for p in pipe.seen)


def test_share_failure_still_places(monkeypatch):
    import core.inference.rocm_shared_mapping as rsm

    def boom(*_a, **_k):
        raise RuntimeError("maps unreadable")

    monkeypatch.setattr(rsm, "share_pipeline_mapped_weights", boom)
    model = torch.nn.Linear(4, 4)
    pipe = _Pipe(transformer = model)
    V._h3_place_whole_set(pipe, "cpu", None)
    assert pipe.moved_to == "cpu"


def test_modular_loader_places_through_the_helper():
    """The whole-set-resident branch must not call ``pipe.to(device)`` directly (that skips the shared views)."""
    src = textwrap.dedent(inspect.getsource(V.VideoBackend._load_h3_modular_pipeline))
    tree = ast.parse(src)
    direct = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "to"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "pipe"
    ]
    assert not direct, [ast.unparse(n) for n in direct]
    helper = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_h3_place_whole_set"
    ]
    assert len(helper) == 1
