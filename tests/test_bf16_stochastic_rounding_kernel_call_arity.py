# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Every launch of a Triton kernel in bf16_stochastic_rounding.py passes exactly the kernel's runtime parameters.

#20164 added OFFSET to _adamw_kernel and #20165 added a multi-tensor probe that still launched it without OFFSET.
The probe catches every exception, so the TypeError only printed "unavailable" and every bf16 AdamW step silently
fell back to one launch per weight. Pure AST, no GPU or Triton needed.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "unsloth/optimizers/bf16_stochastic_rounding.py"


def _kernels(tree):
    """name -> (runtime parameter names, constexpr parameter names) for every @triton.jit function."""
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        jitted = any(
            "jit" in ast.unparse(d.func if isinstance(d, ast.Call) else d)
            for d in node.decorator_list
        )
        if not jitted:
            continue
        runtime, constexpr = [], []
        for a in node.args.args:
            (
                constexpr
                if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)
                else runtime
            ).append(a.arg)
        out[node.name] = (runtime, constexpr)
    return out


def _launches(tree, kernels):
    """(kernel name, line, positional args, keyword names) for every kernel[grid](...) call."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in kernels
        ):
            yield node.func.value.id, node.lineno, node.args, [k.arg for k in node.keywords]


def test_every_launch_passes_every_runtime_parameter():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    kernels = _kernels(tree)
    assert "_adamw_kernel" in kernels and "_adamw_multi_kernel" in kernels
    launches = list(_launches(tree, kernels))
    assert any(name == "_adamw_kernel" for name, *_ in launches)
    bad = []
    for name, line, args, keywords in launches:
        runtime, constexpr = kernels[name]
        if any(isinstance(a, ast.Starred) for a in args):
            # Expand a starred tuple only when it is a literal slice of a known-length name; otherwise count it by
            # the rule below, which is what the interpreter would do at call time.
            starred = [a for a in args if isinstance(a, ast.Starred)]
            plain = len(args) - len(starred)
            widths = []
            for s in starred:
                v = s.value
                if isinstance(v, ast.Subscript) and isinstance(v.slice, ast.Slice):
                    lo = v.slice.lower.value if v.slice.lower is not None else 0
                    hi = v.slice.upper.value if v.slice.upper is not None else None
                    widths.append(None if hi is None else hi - lo)
                else:
                    widths.append(None)
            if None in widths:
                continue  # width unknown statically; the interpreted test covers that launch
            n_positional = plain + sum(widths)
        else:
            n_positional = len(args)
        passed = set(runtime[:n_positional]) | {k for k in keywords if k in runtime}
        missing = [p for p in runtime if p not in passed]
        if missing:
            bad.append(f"{name} at line {line}: missing {missing}")
    assert bad == [], bad
