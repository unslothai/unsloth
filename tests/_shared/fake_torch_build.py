# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""+rocm is ROCm."""

from __future__ import annotations

import torch
from torch.torch_version import TorchVersion

_RELEASE = str(torch.__version__).split("+", 1)[0]


def set_torch_build(monkeypatch, hip):
    version = f"{_RELEASE}+rocm{hip}" if hip else f"{_RELEASE}+cu130"
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", TorchVersion(version))
    monkeypatch.setattr(torch.version, "__version__", version, raising = False)
