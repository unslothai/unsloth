# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""from_pretrained(gguf_file = ...) reads the chat template inside the GGUF. The Phi-4-reasoning files have one that
drops the whole chat when it has a system message, so it is repaired like the one of a tokenizer folder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("transformers")
gguf = pytest.importorskip("gguf")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from test_gguf_load_fixes import write_tiny_gguf_repo  # noqa: E402
from test_templates_keep_every_message import PHI4  # noqa: E402

CHAT = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Question"}]


def _folder(tmp_path, monkeypatch):
    write = gguf.GGUFWriter.add_token_merges

    def with_template(self, merges):
        write(self, merges)
        self.add_chat_template(PHI4)

    monkeypatch.setattr(gguf.GGUFWriter, "add_token_merges", with_template)
    write_tiny_gguf_repo(str(tmp_path))
    return str(tmp_path)


def _check(tokenizer):
    text = tokenizer.apply_chat_template(CHAT, tokenize = False, add_generation_prompt = True)
    assert text.count("FIXED") == 1 and "<|im_start|>user<|im_sep|>Question<|im_end|>" in text
    # What a save or an export writes.
    assert tokenizer.chat_template != PHI4


def test_the_gpu_loader_repairs_the_template_inside_a_gguf(tmp_path, monkeypatch):
    folder = _folder(tmp_path, monkeypatch)
    _check(tokenizer_utils.load_correct_tokenizer(folder, gguf_file = "tiny.gguf"))


def test_from_pretrained_on_a_cpu_repairs_the_template_inside_a_gguf(tmp_path, monkeypatch):
    code = (
        "import sys, unsloth; from unsloth import _cpu_init; tokenizer = _cpu_init._cpu_from_pretrained(sys.argv[1], "
        "gguf_file = 'tiny.gguf', load_in_4bit = False, max_seq_length = 64)[1]; tokenizer.save_pretrained(sys.argv[2])"
    )
    folder, saved = _folder(tmp_path, monkeypatch), str(tmp_path / "saved")
    # In its own process: the CPU backend leaves stand-ins for unsloth's modules.
    root = str(Path(__file__).resolve().parent.parent)
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ALLOW_CPU"}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_GPU_PATH = "1", UNSLOTH_FORCE_CPU = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    command = [sys.executable, "-c", code, folder, saved]
    out = subprocess.run(command, env = env, capture_output = True, text = True)
    assert out.returncode == 0, out.stderr[-3000:]
    from transformers import AutoTokenizer

    _check(AutoTokenizer.from_pretrained(saved))
