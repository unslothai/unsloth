# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""tiktoken has no wheel for native ARM64 Python on Windows, and Data Designer imports it to count tokens."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent


def test_a_recipe_runs_and_counts_tokens_without_tiktoken(tmp_path, monkeypatch):
    pytest.importorskip("data_designer")
    pytest.importorskip("regex")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    code = """
        import importlib.abc, importlib.util, sys
        sys.path.insert(0, sys.argv[1])

        class Absent(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target = None):
                if name.split(".")[0] == "tiktoken":
                    raise ModuleNotFoundError(f"No module named {name!r}", name = name)

        sys.meta_path.insert(0, Absent())
        real = importlib.util.find_spec
        importlib.util.find_spec = lambda name, package = None: None if name == "tiktoken" else real(name, package)

        import core.data_recipe
        from core.data_recipe.service import preview_recipe, validate_recipe

        recipe = {"columns": [
            {"name": "n", "column_type": "sampler", "sampler_type": "category", "params": {"values": ["a"]}},
            {"name": "out", "column_type": "expression", "expr": "hello {{ n }}"},
        ]}
        validate_recipe(recipe)
        print(preview_recipe(recipe, 2)[0])
        assert "tiktoken" not in sys.modules  # other packages keep seeing that it is absent

        from data_designer.engine.analysis.utils import column_statistics_calculations as statistics
        print("tokens", len(statistics._get_tokenizer().encode("I'm 12345 ok", disallowed_special = ())))
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(_BACKEND)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.count("hello a") == 2
    assert "tokens 6" in run.stdout


def test_the_real_library_is_used_where_it_is_installed():
    tiktoken = pytest.importorskip("tiktoken")
    from core.data_recipe.tiktoken_compat import tiktoken_or_stand_in

    with tiktoken_or_stand_in():
        import tiktoken as seen
    assert seen is tiktoken


@pytest.mark.parametrize(
    "text, tokens",
    [
        ("", []),
        ("hello world", [15339, 1917]),
        ("I'm 12345 ok", [40, 2846, 220, 4513, 1774, 5509]),
        ("<|endoftext|>", [27, 91, 8862, 728, 428, 91, 29]),
        ("a\r\n\r\n  b", None),
        ("数据集是模型训练的关键 🙂🙂", None),
    ],
)
def test_the_stand_in_gives_the_tokens_of_tiktoken(text, tokens):
    pytest.importorskip("regex")
    from core.data_recipe.tiktoken_compat import Encoding

    counted = Encoding().encode(text, disallowed_special = ())
    if tokens is not None:
        assert counted == tokens
    try:
        import tiktoken
        real = tiktoken.get_encoding("cl100k_base")
    except Exception:  # absent, or its vocabulary cannot be downloaded here
        return
    assert counted == real.encode(text, disallowed_special = ())


def test_text_without_any_break_does_not_hang():
    pytest.importorskip("regex")
    from core.data_recipe.tiktoken_compat import Encoding
    assert 20000 <= len(Encoding().encode("abcdefgh" * 20000)) < 20400
