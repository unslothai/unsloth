# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch 2.16 removed torch.jit.script, which the SNAC (Orpheus) and DAC (OuteTTS) packages use at import. CPU only."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parents[1]
_REMOVE = """
import torch
if hasattr(torch.jit, "script"):
    del torch.jit.script  # as torch 2.16
"""


def _run(code):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(BACKEND), str(ROOT)]),
        "CUDA_VISIBLE_DEVICES": "",
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        env = env,
        cwd = BACKEND,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        timeout = 300,
    )
    assert "DONE" in out.stdout, out.stdout[-1500:] + out.stderr[-3000:]


def test_a_decorated_function_still_works_and_a_module_still_raises():
    _run(
        _REMOVE
        + """
import core.inference.audio_codecs

@torch.jit.script
def double(x):
    return x * 2

assert torch.equal(double(torch.ones(2)), torch.full((2,), 2.0))
try:
    torch.jit.script(torch.nn.Linear(2, 2))
except AttributeError:
    print("DONE")
"""
    )


def test_nothing_changes_where_torch_has_it():
    _run(
        """
import torch
marker = torch.jit.script = object()
import core.inference.audio_codecs
assert torch.jit.script is marker
print("DONE")
"""
    )


@pytest.mark.parametrize("package", ["snac", "dac"])
def test_the_speech_codec_package_imports_and_decodes(package):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"{package} is not installed")
    code = {
        "snac": """
from snac import SNAC
torch.manual_seed(0)
model = SNAC(encoder_dim = 8, encoder_rates = [2, 2], decoder_dim = 32, decoder_rates = [2, 2],
    attn_window_size = None, codebook_size = 16, codebook_dim = 4, vq_strides = [2, 1]).eval()
""",
        "dac": """
import dac
torch.manual_seed(0)
model = dac.DAC(encoder_dim = 8, encoder_rates = [2, 2], decoder_dim = 32, decoder_rates = [2, 2],
    n_codebooks = 2, codebook_size = 16, codebook_dim = 4, sample_rate = 16000).eval()
""",
    }[package]
    _run(
        _REMOVE
        + "import core.inference.audio_codecs\n"
        + code
        + """
with torch.no_grad():
    out = model(torch.sin(torch.linspace(0, 40, 64))[None, None])
audio = out[0] if isinstance(out, tuple) else out["audio"]
assert audio.shape[-1] >= 64 and torch.isfinite(audio).all()
print("DONE")
"""
    )
