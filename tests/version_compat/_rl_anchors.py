"""Anchors of unsloth/models/rl.py and rl_replacements.py, read without importing it (that needs a GPU stack)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

RL_PY = Path(__file__).resolve().parents[2] / "unsloth" / "models" / "rl.py"
RL_REPLACEMENTS_PY = RL_PY.with_name("rl_replacements.py")


def _rl_py_constant(name: str) -> str:
    """A module-level string constant of unsloth/models/rl.py."""
    tree = ast.parse(RL_PY.read_text("utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"unsloth/models/rl.py no longer defines {name}")


def _rl_py_function(
    name: str,
    *constants: str,
    path: Path = RL_PY,
):
    """A module-level function of `path` with the module-level names it reads, for code that only needs re."""
    tree = ast.parse(path.read_text("utf-8"))
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in (name, *constants))
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets)
        )
    ]
    found = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in nodes}
    missing = {name, *constants} - found
    assert not missing, f"unsloth/models/{path.name} no longer defines {sorted(missing)}"
    namespace = {"re": re}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(path), "exec"), namespace)
    return namespace[name]


def _rl_replacements_function(name: str, *constants: str):
    return _rl_py_function(name, *constants, path = RL_REPLACEMENTS_PY)


def _reject_aux_loss_opt_in(src: str) -> str:
    """rl.py's substitution, applied exactly as rl.py applies it."""
    return re.sub(
        _rl_py_constant("_GRPO_AUX_LOSS_ENABLED_LINE"),
        lambda m: m.group(0) + "\n" + m.group(1) + _rl_py_constant("_GRPO_AUX_LOSS_REJECT"),
        src,
        count = 1,
        flags = re.MULTILINE,
    )
