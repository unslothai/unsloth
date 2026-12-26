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

"""Compile generate()'s prompts only once batches have done enough work to repay the compile (9-33 s up front).

UNSLOTH_COMPILE_PROMPT = 1 / 0 compiles every prompt / none, except in models with their own generate() (as before) and
DeepSeek-V4.1 (UNSLOTH_DSV41_COMPILE_PROMPT)."""

import math
import os

from transformers import GenerationMixin

try:
    from unsloth_zoo.temporary_patches.utils import unsloth_eager_decode
except ImportError:
    unsloth_eager_decode = None

__all__ = ["PromptPass"]

# Prompt tokens x layers x hidden size at which compiling pays back: 1.5x the largest RTX 3090 break-even.
_COMPILE_AFTER = 28_000_000 * 5120
_WORK = "_unsloth_prompt_work"
_OWN_RULE = ("deepseek_v41",)


def _text_config(model):
    config = getattr(model, "config", None)
    get = getattr(config, "get_text_config", None)
    return get() if callable(get) else config


def _setting(kwargs, model, name):
    value = kwargs.get(name)
    if value is None:
        config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
        value = getattr(config, name, None)
    return value


def _one_token(kwargs):
    ids = kwargs.get("input_ids")
    if ids is None:
        ids = kwargs.get("inputs_embeds")
    return getattr(ids, "ndim", 0) >= 2 and ids.shape[1] == 1


class PromptPass:
    def __init__(self, model, inputs, kwargs):
        self.model = model
        self.uncompiled = False
        self.scope, self.handles = None, ()
        rows = inputs.shape[0]
        given = (inputs, kwargs.get("inputs_embeds"), kwargs.get("attention_mask"))
        columns = max((x.shape[1] for x in given if getattr(x, "ndim", 0) >= 2), default = 0)
        chunk = _setting(kwargs, model, "prefill_chunk_size")
        self.passes = math.ceil(columns / chunk) if chunk and columns else 1
        flag = os.environ.get("UNSLOTH_COMPILE_PROMPT", "auto").strip()
        config = _text_config(model)
        if (
            unsloth_eager_decode is None
            or flag == "1"
            or not columns
            or str(getattr(config, "model_type", "")).startswith(_OWN_RULE)
            # It may never call the model itself (Omni runs its thinker), so nothing would end the scope.
            or getattr(type(model), "generate", None) is not GenerationMixin.generate
        ):
            return
        rows *= max(
            int(_setting(kwargs, model, "num_return_sequences") or 1),
            int(_setting(kwargs, model, "num_beams") or 1),
        )
        if flag != "0" and rows > 1:
            done = model.__dict__.get(_WORK, 0)
            if done >= _COMPILE_AFTER:
                return
            layers = getattr(config, "num_hidden_layers", None) or 1
            width = getattr(config, "hidden_size", None) or 1
            model.__dict__[_WORK] = done + rows * columns * layers * width
        self.uncompiled = True

    def __enter__(self):
        if self.uncompiled:
            left = [self.passes]

            def after(*_):
                left[0] -= 1
                if left[0] <= 0:
                    self._leave()

            # transformers 4 runs the chunks through model.forward, which calls no hook: the first new token ends them.
            def before(_, args, kwargs):
                if _one_token(kwargs):
                    self._leave()

            self.handles = (
                self.model.register_forward_pre_hook(before, with_kwargs = True),
                self.model.register_forward_hook(after),
            )
            self.scope = unsloth_eager_decode()
            self.scope.__enter__()
        return self

    def _leave(self):
        scope, self.scope = self.scope, None
        if scope is not None:
            for handle in self.handles:
                handle.remove()
            scope.__exit__(None, None, None)

    def __exit__(self, *exc):
        self._leave()
        return False
