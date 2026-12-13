# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A packed GGUF load with offload_layers records its GGUF before the block swap is planned, so the swap's disk tier
can read packed blocks in place from the .gguf (unsloth_zoo.block_swap_disk.checkpoint_index needs the record)."""

import ast, os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISION = os.path.join(HERE, "unsloth", "models", "vision.py")


def _from_pretrained():
    mod = ast.parse(open(VISION, encoding = "utf-8").read())
    for cls in (n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == "FastBaseModel"):
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "from_pretrained":
                return fn
    raise AssertionError("FastBaseModel.from_pretrained not found")


def _calls(fn, name):
    return [
        n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name
    ]


def test_gguf_record_is_stamped_before_the_block_swap_load_finishes():
    fn = _from_pretrained()
    finish = _calls(fn, "finish_block_swap_load")
    assert len(finish) == 1
    records = [c for c in _calls(fn, "_remember_gguf_load") if c.lineno < finish[0].lineno]
    assert records, "the GGUF record is only stamped after the block swap planned its disk tier"
    args = [ast.unparse(a) for a in records[-1].args]
    assert args[0] == "model"
    assert "gguf_file" in args[1] and "subfolder" in args[2]


def test_gguf_record_is_stamped_only_for_packed_offload_loads():
    fn = _from_pretrained()
    guarded = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "_gguf_packed_offload"
        and "_remember_gguf_load" in ast.unparse(n.body)
    ]
    assert len(guarded) == 1
