# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fake a ROCm or a CUDA / CPU torch build in a test.

is_rocm_torch reads torch.version.hip and, as a fallback, a +rocm tag in the version string. Clearing hip alone
on a real ROCm wheel (2.11.0+rocm7.13.0) still reads as ROCm, so a "CUDA" fake has to change both."""

from __future__ import annotations

import torch
from torch.torch_version import TorchVersion

_RELEASE = str(torch.__version__).split("+", 1)[0]


def set_torch_build(monkeypatch, hip):
    """hip set: a ROCm build; None: a CUDA build. torch.__version__ stays a TorchVersion (comparisons keep
    working); is_rocm_torch then reads the plain-str torch.version.__version__."""
    version = f"{_RELEASE}+rocm{hip}" if hip else f"{_RELEASE}+cu130"
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", TorchVersion(version))
    monkeypatch.setattr(torch.version, "__version__", version, raising = False)
