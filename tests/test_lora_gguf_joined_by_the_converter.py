# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""llama.cpp's LoRA converter joins the LoRAs of two projections since 2026-12-28; Unsloth keeps them apart."""

import json
import subprocess
import sys

import pytest

from unsloth._lora_gguf_converter import JOINED_TENSORS, LORA_CONVERTER_RUNNER

_GGUF = """
class MODEL_TENSOR: pass
TENSOR_NAMES = {1: "blk.{bid}.attn_qkv", 2: "blk.{bid}.attn_gate", 3: "blk.{bid}.attn_qkv_gate"}
MODEL_TENSORS = {"qwen35": [1, 2, 3, 99], "llama": [1]}  # 99 has no name, like a few tensors of the real table
"""

_CONVERTER = """
import json, sys
from pathlib import Path
sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf
from gguf import MODEL_TENSORS

class LoraTorchTensor:
    def dim(self) -> int:
        return 2

if __name__ == "__main__":
    halves = sys.argv[1:]
    if %s and 3 in MODEL_TENSORS["qwen35"]:
        if len(halves) != 2:
            raise ValueError("merged weights missing a half")
        halves = ["attn_qkv_gate"]
    print(json.dumps([halves, gguf.MODEL_TENSORS]))
"""


@pytest.mark.parametrize("joins", [False, True], ids = ["older", "newer"])
@pytest.mark.parametrize("halves", [["attn_qkv"], ["attn_gate"], ["attn_qkv", "attn_gate"]])
def test_old_and_new_converters_write_the_same_tensors(tmp_path, joins, halves):
    (tmp_path / "gguf-py" / "gguf").mkdir(parents = True)
    (tmp_path / "gguf-py" / "gguf" / "__init__.py").write_text(_GGUF)
    script = tmp_path / "convert_lora_to_gguf.py"
    script.write_text(_CONVERTER % joins)
    done = subprocess.run(
        [sys.executable, "-c", LORA_CONVERTER_RUNNER, str(script), *halves],
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [halves, {"qwen35": [1, 2, 99], "llama": [1]}]


def test_the_names_are_those_that_unsloth_joins_itself():
    gguf = pytest.importorskip("gguf")
    from unsloth.models.gguf_packed import _HF_FUSED_HALVES

    ours = {
        leaf.removesuffix(".weight")
        for halves in _HF_FUSED_HALVES.values()
        for leaf, _, _ in halves
    }
    assert ours == set(JOINED_TENSORS)
    known = {name.rpartition(".")[2] for name in gguf.TENSOR_NAMES.values()}
    if known & ours:  # an older gguf package knows none of them
        assert ours <= known


@pytest.mark.parametrize("joined", [False, True])
def test_a_file_that_was_joined_anyway_is_named(tmp_path, capsys, joined):
    np = pytest.importorskip("numpy")
    gguf = pytest.importorskip("gguf")
    from unsloth.models import gguf_packed

    path = tmp_path / "Qwen3.5-lora-f16.gguf"
    writer = gguf.GGUFWriter(str(path), arch = "qwen35")
    stem = "blk.0.attn_qkv_gate" if joined else "blk.0.attn_q"
    for half in ("lora_a", "lora_b"):
        writer.add_tensor(f"{stem}.weight.{half}", np.zeros((4, 4), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    import torch

    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), torch.nn.Module(), sibling = True) == 0
    assert ("does not load on base GGUFs" in capsys.readouterr().out) is joined
