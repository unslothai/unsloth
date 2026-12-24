# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import os

__all__ = [
    "NEMOCHONK_MODEL_TYPES",
    "raise_if_merging_nemochonk",
    "register_nemochonk",
    "resolve_nemochonk",
]

NEMOCHONK_MODEL_TYPES = ("nemochonk",)


def register_nemochonk():
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    from .configuration import NemoChonkConfig
    from .modeling import NemoChonkForCausalLM, NemoChonkModel

    for register, args in (
        (AutoConfig.register, ("nemochonk", NemoChonkConfig)),
        (AutoModel.register, (NemoChonkConfig, NemoChonkModel)),
        (AutoModelForCausalLM.register, (NemoChonkConfig, NemoChonkForCausalLM)),
    ):
        try:
            register(*args)
        except ValueError:
            pass
    return NemoChonkConfig, NemoChonkForCausalLM


def raise_if_merging_nemochonk(model, save_method):
    """Refuse merged saves up front: the generic merge finds no LoRA target in the released files and would save the untrained model."""
    if getattr(getattr(model, "config", None), "model_type", None) not in NEMOCHONK_MODEL_TYPES:
        return
    if str(save_method).strip().lower() == "lora":
        return
    raise NotImplementedError(
        f"Unsloth: a merged NemoChonk model cannot be saved as {save_method!r} yet. Save the LoRA adapter with "
        "`model.save_pretrained(...)` and load it on top of the released model."
    )


def resolve_nemochonk(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = None,
    tokenizer = False,
):
    name = str(model_name)
    if os.path.isdir(name):
        if not os.path.isfile(os.path.join(name, "params.json")):
            return model_name
    elif "nemochonk" not in name.lower():
        return model_name
    from .convert import ensure_converted, ensure_tokenizer

    hub = dict(
        token = token,
        revision = revision,
        cache_dir = cache_dir,
        local_files_only = bool(local_files_only),
    )
    if tokenizer:
        return ensure_tokenizer(model_name, **hub)
    path = ensure_converted(model_name, **hub)
    if path != model_name:
        register_nemochonk()
    return path
