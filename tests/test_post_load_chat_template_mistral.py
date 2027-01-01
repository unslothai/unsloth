# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Post-load chat template repair must run on MistralCommonBackend itself, not its raw inner tokenizer."""

import ast
from pathlib import Path

_TOKENIZER_UTILS = Path(__file__).resolve().parent.parent / "unsloth" / "tokenizer_utils.py"


def _load_helper(called):
    tree = ast.parse(_TOKENIZER_UTILS.read_text(encoding = "utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_fix_post_load_chat_template"
    )
    namespace = {
        "_fix_chat_template_for_tokenizer": lambda tok, tmpl: called.append(tok)
        or (tmpl + " PATCHED")
    }
    exec(compile(ast.Module([node], []), str(_TOKENIZER_UTILS), "exec"), namespace)
    return namespace["_fix_post_load_chat_template"]


def test_post_load_repair_uses_mistral_common_backend_not_raw_inner():
    called = []
    fix = _load_helper(called)
    tmpl = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

    class Raw:
        chat_template = None
        name_or_path = "tiny"

    class Backend:
        tokenizer = Raw()
        chat_template = tmpl
        name_or_path = "tiny"

    backend = Backend()
    fix(backend)
    assert called == [backend]
    assert backend.chat_template == tmpl + " PATCHED"
    assert backend.tokenizer.chat_template is None


def test_post_load_repair_still_unwraps_a_processor():
    from transformers import ProcessorMixin

    called = []
    fix = _load_helper(called)
    tmpl = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

    class Inner:
        chat_template = tmpl
        name_or_path = "tiny"

    class Processor(ProcessorMixin):
        attributes = ["tokenizer"]
        tokenizer_class = "PreTrainedTokenizerFast"

        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            self.chat_template = tmpl

    inner = Inner()
    processor = Processor(inner)
    fix(processor)
    assert called == [inner]
    assert inner.chat_template == tmpl + " PATCHED"
    assert processor.chat_template == tmpl + " PATCHED"
