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

"""Studio reads a GGUF's tokenizer before its model: families whose classes ship with Unsloth must be known by then."""

import os
import subprocess
import sys

import pytest

gguf = pytest.importorskip("gguf")
pytest.importorskip("transformers.integrations.gguf.gguf_config_mapping")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOKENS = [f"<t{i}>" for i in range(61)] + ["<", "t", "<t"]
_NEMOCHONK = {
    "block_count": 2,
    "context_length": 128,
    "embedding_length": 64,
    "feed_forward_length": [96, 0],
    "expert_feed_forward_length": [0, 128],
    "attention.head_count": 4,
    "attention.head_count_kv": [0, 1],
    "attention.key_length": 32,
    "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 32,
    "attention.indexer.top_k": 8,
    "attention.layer_norm_epsilon": 1e-6,
    "attention.layer_norm_rms_epsilon": 1e-5,
    "ssm.group_count": 2,
    "ssm.state_size": 32,
    "ssm.inner_size": 64,
    "ssm.conv_kernel": 4,
    "expert_count": 8,
    "expert_used_count": 2,
    "expert_shared_count": 1,
    "expert_weights_scale": 1.0,
    "expert_weights_norm": True,
    "expert_gating_func": 2,
    "moe_latent_size": 32,
    "router_bias_space": "score",
    "hyper_connection.count": 3,
}


def _write(path, architecture, metadata):
    writer = gguf.GGUFWriter(str(path), architecture)
    for name, value in metadata.items():
        key = f"{architecture}.{name}"
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        else:
            writer.add_array(key, value)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_array("tokenizer.ggml.tokens", _TOKENS)
    writer.add_array("tokenizer.ggml.token_type", [1] * len(_TOKENS))
    writer.add_array("tokenizer.ggml.merges", ["< t"])
    writer.add_uint32("tokenizer.ggml.bos_token_id", 0)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 1)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _nemochonk(path):
    _write(path, "nemochonk", _NEMOCHONK)


def _deepseek41(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_gguf_packed_deepseek_v41 as deepseek

    deepseek._skip_unless_supported()
    metadata = deepseek._metadata(*deepseek._config())
    tokens = metadata["tokenizer.ggml.tokens"][1]
    tokens[3:6] = ["<", "t", "<t"]
    metadata["tokenizer.ggml.merges"] = ("astr", ["< t"])
    deepseek._write_one(path, metadata, {}, 0, 1, 0)


@pytest.mark.parametrize("write", [_nemochonk, _deepseek41])
def test_tokenizer_loads_before_the_model(tmp_path, write):
    import unsloth  # noqa: F401
    from unsloth.models.gguf_packed import gguf_packed_supported

    if gguf_packed_supported() is not None:
        pytest.skip(gguf_packed_supported())
    write(tmp_path / "tiny.gguf")
    # A fresh process: registration is process-wide and other tests load these models.
    code = (
        "import sys, unsloth\n"
        "from unsloth._gguf_load import load_gguf_tokenizer_if_missing as load\n"
        "print('VOCAB', len(load(sys.argv[1], 'tiny.gguf', local_files_only = True)))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DISABLE_CPU_FALLBACK"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [_ROOT, env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
    )
    assert run.returncode == 0 and "VOCAB" in run.stdout, run.stderr[-2000:]
