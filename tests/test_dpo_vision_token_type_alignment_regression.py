"""Regression test: dpo_trainer_vision_process_row aligns token_type_ids and mm_token_type_ids with BOS/EOS."""

import ast
import pathlib


def _load_process_row():
    src = pathlib.Path("unsloth/models/rl_replacements.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    ns = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "dpo_trainer_vision_process_row":
            mod = ast.Module(body = [node], type_ignores = [])
            exec(compile(mod, "unsloth/models/rl_replacements.py", "exec"), ns)
            return ns["dpo_trainer_vision_process_row"]
    raise AssertionError("dpo_trainer_vision_process_row not found")


def test_dpo_vision_process_row_aligns_token_type_ids_with_bos_eos():
    """Prepended BOS and appended EOS must pad [0] on token_type_ids and mm_token_type_ids before truncation."""
    fn = _load_process_row()

    class _Tok:
        bos_token_id = 1
        eos_token_id = 2

        def __call__(
            self,
            text,
            add_special_tokens = False,
        ):
            return {"input_ids": [20, 21]}

    class _Proc:
        tokenizer = _Tok()

        def __call__(
            self,
            images = None,
            text = None,
            add_special_tokens = False,
        ):
            return {
                "input_ids": [[10, 999, 999, 11]],
                "token_type_ids": [[0, 1, 1, 0]],
                "mm_token_type_ids": [[0, 1, 1, 0]],
            }

    row = {"prompt": "p", "chosen": "c", "rejected": "r", "images": [object()]}
    out_full = fn(
        row, _Proc(), max_prompt_length = None, max_completion_length = None, add_special_tokens = True
    )
    assert out_full["prompt_input_ids"] == [1, 10, 999, 999, 11, 2]
    assert out_full["token_type_ids"] == [0, 0, 1, 1, 0, 0]
    assert out_full["mm_token_type_ids"] == [0, 0, 1, 1, 0, 0]

    out_trunc = fn(
        row, _Proc(), max_prompt_length = 5, max_completion_length = None, add_special_tokens = True
    )
    assert out_trunc["prompt_input_ids"] == [10, 999, 999, 11, 2]
    assert out_trunc["token_type_ids"] == [0, 1, 1, 0, 0]
    assert out_trunc["mm_token_type_ids"] == [0, 1, 1, 0, 0]
