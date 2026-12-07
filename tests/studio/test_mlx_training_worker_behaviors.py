# SPDX-License-Identifier: AGPL-3.0-only

import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER = REPO_ROOT / "studio" / "backend" / "core" / "training" / "worker.py"


def _find_func(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def test_run_mlx_training_passes_token_to_from_pretrained():
    tree = ast.parse(WORKER.read_text(encoding = "utf-8"))
    fn = _find_func(tree, "_run_mlx_training")
    assert fn is not None
    found = False
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "FastMLXModel"
        ):
            kwarg_names = {kw.arg for kw in node.keywords if kw.arg}
            assert (
                "token" in kwarg_names
            ), f"FastMLXModel.from_pretrained must forward token=hf_token; got {kwarg_names!r}"
            found = True
    assert found, "FastMLXModel.from_pretrained call not found in _run_mlx_training"


def test_mlx_dora_decided_before_load_and_merged_into_peft_kwargs():
    """Wiring only: dropping the merge would silently train plain LoRA, and deciding after the load would make an unsupported unsloth-zoo cost a multi-gigabyte download first. One shape is asserted, so an equivalent rewrite is meant to fail here and be re-expressed."""
    tree = ast.parse(WORKER.read_text(encoding = "utf-8"))
    fn = _find_func(tree, "_run_mlx_training")
    assert fn is not None

    decided_at = None
    decision_target = None
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_mlx_dora_peft_kwargs"
        ):
            decided_at = node.lineno
            decision_target = node.targets[0].id
            passed = [ast.unparse(arg) for arg in node.value.args]
            assert passed == [
                "config",
                "FastMLXModel.get_peft_model",
            ], f"unexpected arguments to _mlx_dora_peft_kwargs: {passed}"
    assert decided_at is not None, "_mlx_dora_peft_kwargs is never called"

    loaded_at = min(
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained"
    )
    assert decided_at < loaded_at, (
        "DoRA support must be decided before the base model loads; "
        f"decided at line {decided_at}, loaded at line {loaded_at}"
    )

    merge = f"peft_kwargs.update({decision_target})"
    merged_at = [
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and ast.unparse(node) == merge
    ]
    assert merged_at, f"expected {merge}, or a DoRA request silently trains plain LoRA"
    wraps = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "FastMLXModel.get_peft_model"
    ]
    assert wraps, "FastMLXModel.get_peft_model is never called"
    for wrap in wraps:
        assert any(
            kw.arg is None and ast.unparse(kw.value) == "peft_kwargs" for kw in wrap.keywords
        ), (
            "get_peft_model must expand **peft_kwargs, or the merged DoRA "
            f"kwargs never reach it: {ast.unparse(wrap)}"
        )
    first_wrap = min(wrap.lineno for wrap in wraps)
    assert (
        min(merged_at) < first_wrap
    ), "peft_kwargs must be updated before get_peft_model is called"
    # Store/Del only: string-bound names and the merge's own line are out of scope.
    rebound = [
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Name)
        and node.id == "peft_kwargs"
        and isinstance(node.ctx, (ast.Store, ast.Del))
        and min(merged_at) < node.lineno < first_wrap
    ]
    assert not rebound, f"peft_kwargs rebound at {rebound}, discarding the merge"


def test_wandb_init_strips_secret_keys():
    src = WORKER.read_text(encoding = "utf-8")
    assert "_wandb_sensitive" in src, "expected a sensitive-key set near wandb.init"
    assert '"hf_token"' in src and '"wandb_token"' in src
    assert (
        "config = dict(config)" not in src
    ), "wandb.init received raw config dict; secrets would leak"


def test_local_dataset_loader_uses_load_dataset_path():
    src = WORKER.read_text(encoding = "utf-8")
    assert "_resolve_mlx_local_dataset_files" in src
    assert "_mlx_local_dataset_loader_for_files" in src
    assert "data_files = all_files" in src or "data_files=all_files" in src


def test_send_aliases_status_message_to_message():
    src = WORKER.read_text(encoding = "utf-8")
    assert 'kwargs["message"] = sm' in src or 'kwargs["message"]=sm' in src


class _Rows:
    """The slice of `datasets.Dataset` the helper uses: len() and select()."""

    def __init__(self, n):
        self.rows = list(range(n))

    def __len__(self):
        return len(self.rows)

    def select(self, indices):
        out = _Rows(0)
        out.rows = [self.rows[i] for i in indices]
        return out


def _slice_dataset_rows(monkeypatch):
    # studio/backend holds a tests/ package that shadows the repo's; leave sys.path restored.
    monkeypatch.setattr(sys, "path", list(sys.path))
    backend = str(REPO_ROOT / "studio" / "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from core.training.dataset_bounds import slice_dataset_rows

    return slice_dataset_rows


def test_mlx_slice_goes_through_the_shared_helper():
    """Since #17303 the MLX path slices through dataset_bounds.slice_dataset_rows."""
    tree = ast.parse(WORKER.read_text(encoding = "utf-8"))
    fn = _find_func(tree, "_run_mlx_training")
    assert fn is not None
    calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "slice_dataset_rows"
    ]
    assert calls, "_run_mlx_training no longer slices through slice_dataset_rows"
    args = [ast.unparse(a) for a in calls[0].args]
    assert args[1:] == ["slice_start", "slice_end"], args


def test_slice_uses_inclusive_end_and_handles_zero(monkeypatch):
    slice_rows = _slice_dataset_rows(monkeypatch)
    ds = _Rows(5)
    # Inclusive end; a 0 start or end is a row number, not "unset".
    assert slice_rows(ds, 1, 3)[0].rows == [1, 2, 3]
    assert slice_rows(ds, 0, 0)[0].rows == [0]
    assert slice_rows(ds, None, 0)[0].rows == [0]
    # Unset bounds cover the dataset; an end past the last row clamps to it.
    assert slice_rows(ds, None, None)[0].rows == [0, 1, 2, 3, 4]
    assert slice_rows(ds, 2, None)[0].rows == [2, 3, 4]
    assert slice_rows(ds, 3, 99)[0].rows == [3, 4]
    # A start past the last row is refused instead of training on nothing.
    with pytest.raises(ValueError, match = "past the last row"):
        slice_rows(ds, 5, None)


def test_poll_stop_returns_on_broken_pipe():
    tree = ast.parse(WORKER.read_text(encoding = "utf-8"))
    fn = _find_func(tree, "_start_worker_stop_poller")
    assert fn is not None
    handlers = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.ExceptHandler) or not isinstance(node.type, ast.Tuple):
            continue
        exception_names = {item.id for item in node.type.elts if isinstance(item, ast.Name)}
        if {"EOFError", "OSError"}.issubset(exception_names):
            handlers.append(node)
    assert handlers
    assert any(handler.body and isinstance(handler.body[0], ast.Return) for handler in handlers)


def test_unsloth_zoo_mlx_imports_have_friendly_error():
    src = WORKER.read_text(encoding = "utf-8")
    assert "from unsloth_zoo.mlx.loader import FastMLXModel" in src
    assert "from unsloth_zoo.mlx.trainer import" in src
    assert "raise ImportError" in src
    assert "install.sh" in src
