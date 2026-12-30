# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""sentencepiece built for a newer protobuf than the installed one, as on Colab: every reader of tokenizer.model works."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("sentencepiece")
ROOT = Path(__file__).resolve().parents[1]

# What sentencepiece 0.2.3 does under protobuf 6: its own file raises, before it registers anything.
OLDER_PROTOBUF = """
import importlib.abc, sys, warnings
warnings.filterwarnings("ignore")
class Older(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path = None, target = None):
        if name == "sentencepiece.sentencepiece_model_pb2":
            raise RuntimeError("Detected incompatible Protobuf Gencode/Runtime versions")
sys.meta_path.insert(0, Older())
"""


def _run(code, *args):
    env = dict(
        os.environ,
        UNSLOTH_ALLOW_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    )
    done = subprocess.run(
        [sys.executable, "-c", OLDER_PROTOBUF + textwrap.dedent(code), *map(str, args)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    assert done.returncode == 0 and "OK" in done.stdout, done.stdout[-1500:] + done.stderr[-3000:]


@pytest.fixture
def model_file(tmp_path):
    import sentencepiece
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator = iter(
            ["the quick brown fox jumps over the lazy dog", "[INST] hello world [/INST]"] * 50
        ),
        model_prefix = str(tmp_path / "tokenizer"),
        vocab_size = 45,
        hard_vocab_limit = False,
        user_defined_symbols = ["[INST]"],
        minloglevel = 2,
    )
    return tmp_path


def test_slow_llama_tokenizer_loads_when_it_was_imported_before_unsloth(model_file):
    (model_file / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "legacy": False,
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
            }
        )
    )
    _run(
        """
        from transformers import LlamaTokenizer
        import unsloth
        from unsloth.tokenizer_utils import load_correct_tokenizer
        for tokenizer in (LlamaTokenizer.from_pretrained(sys.argv[1]), load_correct_tokenizer(sys.argv[1])):
            assert tokenizer.decode(tokenizer("the lazy dog").input_ids, skip_special_tokens = True).strip() == "the lazy dog"
        print("OK")
    """,
        model_file,
    )


def test_gguf_export_still_types_the_special_tokens(model_file):
    _run(
        """
        import json, pathlib
        import unsloth
        from transformers.convert_slow_tokenizer import import_protobuf
        from unsloth.tokenizer_utils import fix_sentencepiece_gguf
        folder = pathlib.Path(sys.argv[1])
        def pieces():
            proto = import_protobuf().ModelProto()
            proto.ParseFromString((folder / "tokenizer.model").read_bytes())
            return proto.pieces
        index = next(i for i, piece in enumerate(pieces()) if piece.type == piece.NORMAL)
        (folder / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": index, "special": True}]}))
        fix_sentencepiece_gguf(str(folder))
        assert pieces()[index].type == pieces()[index].CONTROL
        print("OK")
    """,
        model_file,
    )


def test_the_first_error_is_kept_when_no_definition_loads():
    _run("""
        class NoneAtAll(Older):
            def find_spec(self, name, path = None, target = None):
                if name.startswith("transformers.utils.sentencepiece_model_pb2"):
                    raise ImportError(name)
        sys.meta_path.insert(0, NoneAtAll())
        import unsloth
        from transformers.convert_slow_tokenizer import import_protobuf
        try:
            import_protobuf()
        except RuntimeError as error:
            assert "Gencode" in str(error)
            print("OK")
    """)
