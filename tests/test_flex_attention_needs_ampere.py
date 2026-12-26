# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import sys
import types
from unittest import mock

import pytest

import unsloth.models._utils as U


class _Model:
    _supports_flex_attn = True


def _supports(model_type = "gemma3"):
    return U._supports_flex_attention(_Model, {}, model_type)


@contextlib.contextmanager
def _vendor(hip):
    """_is_hip_build also reads the +rocm tag, so an NVIDIA simulation drops it."""
    version = U.torch.__version__
    if hip is None:
        version = type(version)(str(version).split("+")[0])
    with mock.patch.object(U.torch.version, "hip", hip, create = True):
        with mock.patch.object(U.torch, "__version__", version):
            yield


def _cuda(capabilities, hip = None):
    return mock.patch.multiple(
        U.torch.cuda,
        is_available = lambda: bool(capabilities),
        device_count = lambda: len(capabilities),
        get_device_capability = lambda index = 0: capabilities[index],
    ), _vendor(hip)


@pytest.mark.parametrize("capability", [(7, 0), (7, 5)])
def test_a_pre_ampere_card_does_not_get_flex(capability):
    cuda, hip = _cuda([capability])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is False
        assert _supports() is False


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_ampere_and_newer_are_untouched(capability):
    cuda, hip = _cuda([capability])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is True


def test_a_mixed_box_follows_its_weakest_card():
    cuda, hip = _cuda([(8, 0), (7, 5)])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is False


def test_rocm_is_not_judged_by_a_cuda_capability():
    """ROCm answers get_device_capability with non-CUDA numbers."""
    cuda, hip = _cuda([(7, 5)], hip = "6.2.0")
    with cuda, hip, mock.patch.object(U, "triton_runs_on_device", lambda index = 0: True):
        assert U._flex_attention_gpu_is_supported() is True


def test_no_cuda_device_is_left_alone():
    cuda, hip = _cuda([])
    with cuda, hip:
        assert U._flex_attention_gpu_is_supported() is True


def test_an_unreadable_device_fails_open():
    def _boom(index = 0):
        raise RuntimeError("no CUDA driver")

    with mock.patch.multiple(
        U.torch.cuda, is_available = lambda: True, device_count = lambda: 1, get_device_capability = _boom
    ):
        assert U._flex_attention_gpu_is_supported() is True


def test_the_gate_runs_before_the_torch_version_check():
    stub = types.ModuleType("transformers.utils.import_utils")
    stub.is_torch_flex_attn_available = lambda: True
    cuda, hip = _cuda([(7, 5)])
    with cuda, hip, mock.patch.dict(sys.modules, {"transformers.utils.import_utils": stub}):
        assert _supports() is False
