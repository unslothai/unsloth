# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Flex attention must not be chosen on sm75: its uncompiled backward dies on Half vs Float."""

import contextlib
import sys
import types
from unittest import mock

import pytest

import unsloth.models._utils as U


@pytest.fixture(autouse = True)
def _compile_on(monkeypatch):
    for name in ("TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE"):
        monkeypatch.delenv(name, raising = False)
    import torch._dynamo
    monkeypatch.setattr(torch._dynamo.config, "disable", False)


class _Model:
    _supports_flex_attn = True


def _supports(model_type = "gemma3"):
    return U._supports_flex_attention(_Model, {}, model_type)


@contextlib.contextmanager
def _vendor(hip):
    """_is_hip_build also reads the +rocm wheel tag, so an NVIDIA simulation drops it too."""
    version = U.torch.__version__
    if hip is None:
        version = type(version)(str(version).split("+")[0])
    with mock.patch.object(U.torch.version, "hip", hip, create = True):
        with mock.patch.object(U.torch, "__version__", version):
            yield


def _cuda(capabilities, hip = None):
    """Patch just enough of torch for the vendor/capability probe."""
    return mock.patch.multiple(
        U.torch.cuda,
        is_available = lambda: bool(capabilities),
        device_count = lambda: len(capabilities),
        get_device_capability = lambda index = 0: capabilities[index],
    ), _vendor(hip)


@pytest.mark.parametrize("capability", [(7, 0), (7, 5)])
def test_a_pre_ampere_card_does_not_get_flex(capability):
    """(7, 5) is the T4 this was measured on; (7, 0) is V100, same fallback."""
    cuda, hip = _cuda([capability])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is False
        assert _supports() is False


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_ampere_and_newer_are_untouched(capability):
    """A100, A10, L4, H100, B200, RTX 50xx keep flex; the notebook passes on A100 with it on."""
    cuda, hip = _cuda([capability])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is True


@pytest.mark.parametrize(
    "name, value", [("TORCHDYNAMO_DISABLE", "1"), ("TORCH_COMPILE_DISABLE", "true"), (None, None)]
)
def test_without_torch_compile_no_card_gets_flex(monkeypatch, name, value):
    """Uncompiled flex trained Gemma 3 to other losses, on a PC whose Triton Windows refused."""
    if name is None:  # what _triton_off does to a torch._dynamo that is loaded already
        monkeypatch.setattr(U.torch._dynamo.config, "disable", True)
    else:
        monkeypatch.setenv(name, value)
    cuda, hip = _cuda([(12, 0)])
    with cuda, hip:
        assert _supports() is False


def test_a_mixed_box_follows_its_weakest_card():
    """One process picks one attn_implementation, so the pair falls back together."""
    cuda, hip = _cuda([(8, 0), (7, 5)])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is False


def test_rocm_is_not_judged_by_a_cuda_capability():
    """`get_device_capability` answers on ROCm too, with numbers that are not
    CUDA's, so reading them would disable flex on AMD for no reason."""
    cuda, hip = _cuda([(7, 5)], hip = "6.2.0")
    with cuda, hip, mock.patch.object(U, "triton_runs_on_device", lambda index = 0: True):
        assert U._flex_attention_gpu_is_supported() is True


def test_no_cuda_device_is_left_alone():
    """CPU, MPS and XPU boxes keep whatever they had."""
    cuda, hip = _cuda([])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is True


def test_an_unreadable_device_fails_open():
    """Same stance as the `is_torch_flex_attn_available` guard below it."""

    def _boom(index = 0):
        raise RuntimeError("no CUDA driver")

    with mock.patch.multiple(
        U.torch.cuda, is_available = lambda: True, device_count = lambda: 1, get_device_capability = _boom
    ):
        assert U._flex_attention_gpu_is_supported() is True


def test_the_gate_runs_before_the_torch_version_check():
    """is_torch_flex_attn_available answers yes on a T4, so the card check must run before it."""
    stub = types.ModuleType("transformers.utils.import_utils")
    stub.is_torch_flex_attn_available = lambda: True
    cuda, hip = _cuda([(7, 5)])
    with cuda, hip, mock.patch.dict(sys.modules, {"transformers.utils.import_utils": stub}):
        assert _supports() is False
