# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""KTO reads its rows in order, and TRL before 1.20 puts up to 1,000 good answers before their bad ones."""

import importlib
import inspect
import re
import sys
import textwrap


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
    for name in ("trl.trainer.kto_trainer", "trl.experimental.kto.kto_trainer"):
        try:
            module = sys.modules.get(name) or importlib.import_module(name)
        except Exception:  # this TRL keeps it elsewhere
            continue
        for cls in vars(module).values():
            if isinstance(cls, type) and cls.__name__ == "KTOTrainer" and cls.__module__ == name:
                for method in ("__init__", "_prepare_dataset"):
                    _shuffle_in_place(cls, method)


def _shuffle_in_place(cls, name):
    function = inspect.unwrap(vars(cls)[name]) if name in vars(cls) else None
    if not inspect.isfunction(function) or "shuffle" in function.__code__.co_names:
        return
    try:
        source = textwrap.dedent(inspect.getsource(function))
        shuffled = kto_trainer_shuffle_rows_once(name, source)
        if shuffled == source:
            return
        # `super()` needs the cell of the class: the code goes into the old function, which has it.
        names = ", ".join(function.__code__.co_freevars)
        # Same first line as in TRL's file: inspect.getsource, which builds Unsloth's trainer, reads from there.
        lines = "\n" * (function.__code__.co_firstlineno - 2)
        shuffled = f"{lines}def make({names}):\n{textwrap.indent(shuffled, ' ')}\n return {name}\n"
        namespace = dict(function.__globals__)
        exec(compile(shuffled, function.__code__.co_filename, "exec", dont_inherit = True), namespace)
        code = namespace["make"](*function.__code__.co_freevars).__code__
        if code.co_freevars == function.__code__.co_freevars:
            function.__code__ = code
    except Exception as e:
        print(f"Unsloth: KTO trains on its rows in the order they come ({type(e).__name__}: {e}).")
