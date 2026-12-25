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

"""A `gguf_file` load on the CPU backend builds its tokenizer from the GGUF metadata, so it needs what the GPU loaders do
for it: the extra pre-tokenizer splits (DeepSeek V4 `joyai-llm`), and no tokens the file does not have (Llama 3)."""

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


def _probe(script, tmp_path, *args):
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
        [sys.executable, "-c", script, str(tmp_path), *args],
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
    return probe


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
    probe = _probe(_PROBE, tmp_path)
    # DeepSeek V4.1's tokenizer.json splits, not GPT-2's byte-level fallback ["(", "x", "1234", ":", "\n", "B"].
    assert probe["pieces"] == ["(x", "123", "4", ":\n", "B"]
    assert probe["after"] == ["(", "x", "1234", ":", "\n", "B"]


_LLAMA3_PROBE = r"""
import json, sys
import unsloth
from unsloth import _cpu_init
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

rows = int(open(sys.argv[1] + "/rows").read())
lengths = []


class _FakeCPUModel:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, gguf_file = kwargs["gguf_file"])
        lengths.append(len(tokenizer))
        sizes = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2)
        return LlamaForCausalLM(LlamaConfig(vocab_size = rows, **sizes)), tokenizer


_cpu_init.FastCPUModel = _FakeCPUModel
_, tokenizer = _cpu_init.FastLanguageModel.from_pretrained(sys.argv[1], gguf_file = "tok.gguf")
tokenizer.save_pretrained(sys.argv[1] + "/saved")
saved = PreTrainedTokenizerFast.from_pretrained(sys.argv[1] + "/saved")
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "file": unsloth.__file__, "before": lengths[0],
                             "after": len(tokenizer), "saved": len(saved), "ids": saved.encode(sys.argv[2])}))
"""


@pytest.mark.parametrize("own", [[], ["<|my_tool|>", "<|endoftext|>"]])
def test_cpu_load_of_a_llama_3_gguf_keeps_the_size_of_its_vocabulary(tmp_path, own):
    # transformers adds GPT-2's "<|endoftext|>" behind Llama 3's last token: the merged GGUF export then stopped.
    # Tokens that are in the file stay, "<|endoftext|>" too.
    pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    pytest.importorskip("tokenizers")
    pytest.importorskip("gguf")
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    tokens = [*bytes_to_unicode().values(), "12", "<|eot_id|>", *own]
    first = tokens.index("<|eot_id|>")
    kinds = [1] * first + [3, 4, 3][: len(tokens) - first]
    _write_tokenizer_gguf(tmp_path / "tok.gguf", "llama-bpe", tokens, ["1 2"], kinds)
    (tmp_path / "rows").write_text(str(len(tokens)))
    probe = _probe(_LLAMA3_PROBE, tmp_path, "1" + "".join(tokens[first:]))
    assert probe["after"] == probe["saved"] == len(tokens) <= probe["before"]
    assert probe["ids"] == [tokens.index("1"), *range(first, len(tokens))]


def test_an_adapter_folder_loses_only_the_token_transformers_added():
    from types import SimpleNamespace

    from transformers import PreTrainedTokenizerFast

    from unsloth.models import gguf_packed as gp

    tokenizers = pytest.importorskip("tokenizers")

    def length(rows, *added):
        backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab = {"a": 0, "b": 1}, merges = []))
        backend.add_special_tokens(list(added))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend)
        table = SimpleNamespace(weight = SimpleNamespace(shape = (rows, 4)))
        gp._drop_added_endoftext(SimpleNamespace(get_input_embeddings = lambda: table), tokenizer)
        return len(tokenizer)

    assert length(2, "<|endoftext|>") == 2
    # Tokens the user added, with rows of their own or not.
    assert length(3, "<|endoftext|>") == 3
    assert length(2, "<|task|>") == 3
    assert length(2, "<|endoftext|>", "<|task|>") == 4
    assert length(4, "<|task|>", "<|endoftext|>") == 4
