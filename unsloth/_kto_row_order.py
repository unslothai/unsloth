# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""KTO reads its rows in order, and TRL before 1.20 puts up to 1,000 good answers before their bad ones."""

import ast
import importlib
import inspect
import re
import sys


# Backport TRL #7707 before neighbouring answers become KTO's KL pairs.
def kto_trainer_shuffle_rows_once(function_name, function):
    if "dataset.shuffle(" in function:
        return function
    if function_name == "__init__":
        shuffle = "train_dataset = train_dataset.shuffle(seed = args.seed)"
    elif function_name == "_prepare_dataset":
        shuffle = (
            'if dataset_name == "train" and isinstance(dataset, Dataset): '
            "dataset = dataset.shuffle(seed = args.seed)"
        )
    else:
        return function
    return re.sub(
        r"(?m)^([ \t]+)if self\.calculate_KL:",
        rf"\g<1>{shuffle}\n\g<0>",
        function,
        count = 1,
    )


def shuffle_rows_of_trl_kto():
    """For TRL's own class: the CPU backend, trl.experimental, and CUDA when Unsloth's trainer cannot be built."""
    try:
        importlib.import_module("trl.trainer.kto_trainer")
    except Exception:
        pass
    # Where TRL keeps the class in trl.experimental, the import above loads it: asking for it elsewhere only warns.
    for name in ("trl.trainer.kto_trainer", "trl.experimental.kto.kto_trainer"):
        cls = vars(sys.modules.get(name) or object).get("KTOTrainer")
        if isinstance(cls, type) and cls.__module__ == name:
            for method in ("__init__", "_prepare_dataset"):
                _shuffle_in_place(cls, method)


def _shuffle_in_place(cls, name):
    function = inspect.unwrap(vars(cls)[name]) if name in vars(cls) else None
    if not inspect.isfunction(function) or "shuffle" in function.__code__.co_names:
        return
    try:
        source = inspect.getsource(function)
        shuffled = kto_trainer_shuffle_rows_once(name, source)
        if shuffled == source:
            return
        # In a class of the same name, `super()` gets its cell and the code its qualified name.
        tree = ast.parse(f"class {cls.__name__}:\n{shuffled}")
        lines = zip(source.split("\n"), shuffled.split("\n"))
        added = next(i for i, (old, new) in enumerate(lines, 2) if old != new)
        # TRL's own line numbers: tracebacks, debuggers and inspect.getsource read its file.
        for node in ast.walk(tree):
            for field in ("lineno", "end_lineno"):
                if hasattr(node, field):
                    line = getattr(node, field)
                    line += function.__code__.co_firstlineno - 2 - (line > added)
                    setattr(node, field, line)
        namespace = dict(function.__globals__)
        exec(compile(tree, function.__code__.co_filename, "exec", dont_inherit = True), namespace)
        code = inspect.unwrap(vars(namespace[cls.__name__])[name]).__code__
        if code.co_freevars == function.__code__.co_freevars:
            function.__code__ = code
    except Exception as e:
        print(f"Unsloth: KTO trains on its rows in the order they come ({type(e).__name__}: {e}).")
