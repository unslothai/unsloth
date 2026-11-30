# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Scope and fallback tests for opt-in discrete AMD MPS FP16 accumulation."""

import types

import pytest
import torch

from core.inference import (
    diffusion_device,
)


@pytest.mark.skipif(
    not diffusion_device.has_mps_fp16_accumulation(torch), reason = "Requires torch-mps-amd r1"
)
def test_discrete_mps_fp16_accumulation_scope(monkeypatch):
    from core.inference.diffusion_mps_fp16 import discrete_mps_fp16_accumulation
    from core.inference.diffusion_speed import fp16_accumulation_scope

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1")
    monkeypatch.setenv("UNSLOTH_MPS_FP16_ACCUMULATION", "0")
    flag = torch.backends.mps.matmul

    class Probe(torch.nn.Module):
        def forward(self):
            return flag.allow_fp16_accumulation

        encode = decode = forward

    pipe = types.SimpleNamespace(transformer = Probe(), vae = Probe(), text_encoder = Probe())
    with fp16_accumulation_scope(False):
        with discrete_mps_fp16_accumulation(pipe, "mps"):
            assert pipe.transformer() is False
        monkeypatch.setenv("UNSLOTH_MPS_FP16_ACCUMULATION", "1")
        with pytest.raises(RuntimeError, match = "cancelled"):
            with discrete_mps_fp16_accumulation(pipe, "mps"):
                assert pipe.text_encoder() is False
                assert pipe.transformer() is True
                assert pipe.vae.encode() is True
                assert pipe.vae.decode() is True
                assert flag.allow_fp16_accumulation is False
                raise RuntimeError("cancelled")
        assert "forward" not in pipe.transformer.__dict__
        assert "decode" not in pipe.vae.__dict__
        assert pipe.transformer() is False

        monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
        with discrete_mps_fp16_accumulation(pipe, "mps"):
            assert pipe.transformer() is False
        monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
        monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "0")
        with discrete_mps_fp16_accumulation(pipe, "mps"):
            assert pipe.transformer() is False


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_mps_fp16_accumulation_is_inert_without_support(monkeypatch, device):
    from core.inference.diffusion_mps_fp16 import discrete_mps_fp16_accumulation

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1" if device == "mps" else "0")
    monkeypatch.setenv("UNSLOTH_MPS_FP16_ACCUMULATION", "1")
    monkeypatch.setattr(diffusion_device, "has_mps_fp16_accumulation", lambda _: False)
    pipe = types.SimpleNamespace(transformer = torch.nn.Identity(), vae = torch.nn.Identity())
    x = torch.zeros(1)
    with discrete_mps_fp16_accumulation(pipe, device):
        assert "forward" not in pipe.transformer.__dict__
        assert pipe.transformer(x) is x
