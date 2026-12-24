"""Naming a pre-quantized FP8 repo with load_in_fp8 off loads its 16-bit or 4-bit copy: the loader must say so."""

import ast
import contextlib
import io
import os
import unittest
from unittest.mock import patch

from unsloth.models import loader_utils
from unsloth.models.loader_utils import get_model_name

_LOADER = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models", "loader.py")


def _no_remote_mapper():
    # int_to_float, float_to_int, map_to_16bit, fp8_block, fp8_row
    return {}, {}, {}, {}, {}


def _warn(
    old,
    new,
    load_in_fp8 = False,
):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        warned = loader_utils.warn_fp8_checkpoint_remapped(old, new, load_in_fp8)
    return warned, out.getvalue()


class TestFp8CheckpointRemapWarning(unittest.TestCase):
    @patch.object(loader_utils, "_get_new_mapper", _no_remote_mapper)
    def test_swapped_fp8_repo_warns(self):
        cases = [
            # (requested, load_in_4bit, warns)
            ("unsloth/Qwen3-4B-FP8", False, True),  # -> unsloth/Qwen3-4B (bf16)
            ("unsloth/Qwen3-4B-FP8", True, True),  # -> unsloth/Qwen3-4B-unsloth-bnb-4bit
            ("unsloth/Qwen3-4B-Instruct-2507-FP8", False, True),
            ("Qwen/Qwen3-4B-FP8", True, True),  # -> bnb-4bit
            ("Qwen/Qwen3-4B-FP8", False, False),  # -> unsloth/Qwen3-4B-FP8: still FP8
            ("Qwen/Qwen3-8B", False, False),  # not an FP8 repo
            ("unsloth/Qwen3-4B", True, False),
        ]
        for name, b4, expect in cases:
            with self.subTest(name = name, load_in_4bit = b4):
                resolved = get_model_name(name, load_in_4bit = b4)
                warned, text = _warn(name, resolved)
                self.assertEqual(warned, expect, (name, b4, resolved))
                if expect:
                    self.assertNotEqual(resolved.lower(), name.lower())
                    self.assertIn(name, text)
                    self.assertIn(resolved, text)
                    self.assertIn("load_in_fp8 = True", text)
                else:
                    self.assertEqual(text, "")

    def test_no_warning_when_fp8_requested_or_unchanged(self):
        self.assertFalse(_warn("unsloth/Qwen3-4B-FP8", "unsloth/Qwen3-4B", load_in_fp8 = True)[0])
        self.assertFalse(_warn("unsloth/Qwen3-4B-FP8", "unsloth/Qwen3-4B", load_in_fp8 = "block")[0])
        self.assertFalse(_warn("unsloth/Qwen3-4B-FP8", "unsloth/Qwen3-4B-FP8")[0])
        self.assertFalse(_warn("unsloth/Qwen3-4B-FP8", None)[0])
        self.assertTrue(_warn("someone/Llama-3-8B-FP8-Dynamic", "unsloth/llama-3-8b")[0])

    def test_both_loaders_warn_before_taking_the_mapped_name(self):
        tree = ast.parse(open(_LOADER, encoding = "utf-8").read())
        hits = 0
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for i, stmt in enumerate(body):
                is_take = (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "model_name"
                    and isinstance(stmt.value, ast.Name)
                    and stmt.value.id == "new_model_name"
                )
                if not is_take:
                    continue
                prev = body[i - 1] if i else None
                call = getattr(prev, "value", None)
                self.assertTrue(
                    isinstance(call, ast.Call)
                    and getattr(call.func, "id", None) == "warn_fp8_checkpoint_remapped",
                    f"loader.py:{stmt.lineno} takes the mapped name without warning about a swapped FP8 repo",
                )
                hits += 1
        self.assertEqual(hits, 2, "FastLanguageModel and FastModel both resolve the mapped name")


if __name__ == "__main__":
    unittest.main()
