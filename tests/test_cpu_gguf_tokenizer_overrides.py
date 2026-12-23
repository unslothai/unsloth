# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A dense `gguf_file` load on the CPU backend builds its tokenizer from the GGUF metadata, so it needs the same
pre-tokenizer splits (DeepSeek V4 `joyai-llm`) the GPU loaders and the packed CPU load install."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_gguf_packed_pre_tokenizer import _write_tokenizer_gguf  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
folder = sys.argv[1]
import unsloth
from unsloth import _cpu_init
from transformers import PreTrainedTokenizerFast

seen = {}


class _Stop(Exception):
    pass


class _FakeCPUModel:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, gguf_file = kwargs["gguf_file"])
        ids = tokenizer("(x1234:\nB", add_special_tokens = False)["input_ids"]
        seen["pieces"] = [tokenizer.decode([i]) for i in ids]
        raise _Stop


_cpu_init.FastCPUModel = _FakeCPUModel
try:
    _cpu_init.FastLanguageModel.from_pretrained(folder, gguf_file = "tok.gguf")
except _Stop:
    pass
tokenizer = PreTrainedTokenizerFast.from_pretrained(folder, gguf_file = "tok.gguf")
after = [tokenizer.decode([i]) for i in tokenizer("(x1234:\nB", add_special_tokens = False)["input_ids"]]
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "file": unsloth.__file__,
                             "pieces": seen.get("pieces"), "after": after}))
"""


def test_dense_cpu_gguf_load_gets_the_extra_pre_tokenizer_splits(tmp_path):
    from unsloth.models import gguf_packed as gp

    if gp.gguf_packed_supported() is not None:
        pytest.skip("the GGUF pre-tokenizer overrides need a newer transformers")
    tokenizer_module = pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    if "joyai-llm" in getattr(tokenizer_module, "GGUF_PRE_TOKENIZER_SPLITS", {}):
        pytest.skip("this transformers maps joyai-llm itself")
    pytest.importorskip("tokenizers")
    pytest.importorskip("gguf")
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    merges = ["1 2", "12 3", "123 4", ": Ċ", "( x"]
    _write_tokenizer_gguf(
        tmp_path / "tok.gguf",
        "joyai-llm",
        list(bytes_to_unicode().values()) + [m.replace(" ", "") for m in merges],
        merges,
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "UNSLOTH_FORCE_CPU": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(_ROOT),
        timeout = 600,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    if probe is None:
        if "No module named 'unsloth_zoo.cpu" in out.stderr:
            pytest.skip("installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    if probe["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({probe['device_type']})")
    assert Path(probe["file"]).resolve().is_relative_to(_ROOT), probe["file"]
    # DeepSeek V4.1's tokenizer.json splits, not GPT-2's byte-level fallback ["(", "x", "1234", ":", "\n", "B"].
    assert probe["pieces"] == ["(x", "123", "4", ":\n", "B"]
    assert probe["after"] == ["(", "x", "1234", ":", "\n", "B"]
