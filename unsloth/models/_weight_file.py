# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Imports nothing of Unsloth: the ranks of a tensor parallel load can run without an accelerator."""

import json
import os


def checkpoint_file_taken(
    folder,
    config = None,
    variant = None,
):
    """The weight file or index transformers takes from `folder`, which can hold more than one save, else None."""
    if config is not None:
        named = getattr(config, "transformers_weights", None)
    else:
        try:
            with open(os.path.join(folder, "config.json"), encoding = "utf-8") as f:
                named = json.load(f).get("transformers_weights")
        except OSError:
            named = None
    if named is not None:
        base = os.path.abspath(folder)
        inside = isinstance(named, str) and os.path.abspath(os.path.join(base, named)).startswith(
            os.path.join(base, "")
        )
        if not inside or not named.endswith((".safetensors", ".safetensors.index.json")):
            raise ValueError(f"Unsloth: cannot read transformers_weights = {named!r} of {folder}.")
        return named
    for stem, end in (("model", "safetensors"), ("model.safetensors.index", "json")):
        file = f"{stem}.{variant}.{end}" if variant else f"{stem}.{end}"
        if os.path.isfile(os.path.join(folder, file)):
            return file
    return None
