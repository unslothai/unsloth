# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A CPU rank loads its optimizer to "cpu", not "cpu:0"; every other device is left alone."""

import ast
import contextlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

_CPU_INIT = Path(__file__).resolve().parents[1] / "unsloth" / "_cpu_init.py"


def _plain_cpu_device():
    # Importing _cpu_init would install the whole CPU backend in this process.
    tree = ast.parse(_CPU_INIT.read_text(encoding = "utf-8"))
    tree.body = [n for n in tree.body if getattr(n, "name", None) == "_plain_cpu_device"]
    scope = {"contextlib": contextlib, "torch": torch}
    exec(compile(tree, str(_CPU_INIT), "exec"), scope)
    return scope["_plain_cpu_device"]


@pytest.mark.parametrize(
    "device, inside", [("cpu:0", "cpu"), ("cpu:1", "cpu"), ("cpu", "cpu"), ("cuda:1", "cuda:1")]
)
def test_only_an_indexed_cpu_is_replaced_and_restored(tmp_path, device, inside):
    args = transformers.TrainingArguments(output_dir = str(tmp_path), use_cpu = True, report_to = "none")
    assert args.device.type == "cpu"
    # Whatever name this transformers caches the device under.
    (cached,) = [k for k, v in vars(args).items() if isinstance(v, torch.device)]
    device = vars(args)[cached] = torch.device(device)
    assert args.device is device

    with pytest.raises(KeyError):
        with _plain_cpu_device()(args):
            assert args.device == torch.device(inside)
            assert (args.device is device) == (str(device) == inside)
            raise KeyError
    assert args.device is device
