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

"""When generate() runs a prompt through torch.compile.

Compiling the prompt takes half a minute to minutes before the first answer, again for some new batch sizes, and makes the
prompt pass about 10% (Qwen4) to 50% (DeepSeek-V4.1) faster. So the first prompts run without it, and batches switch once they have run enough prompts for the
compile to pay back (GRPO, long evaluation loops). One prompt at a time never switches: a chat would stop for a minute to
save less than a second per answer. Training and evaluation passes outside generate() compile as before.

UNSLOTH_COMPILE_PROMPT = 1 / 0 compiles every prompt / none."""

import math
import os

try:
    from unsloth_zoo.temporary_patches.utils import unsloth_eager_decode
except ImportError:
    unsloth_eager_decode = None

__all__ = ["PromptPass"]

# Prompt tokens x layers x hidden size after which compiling has paid back: 1.5 times the break-even of a small Qwen4 on an
# RTX 3090 (compiling cost 33 s and made batches of 4 x 512 to 16 x 512 tokens 8 to 11% faster).
_COMPILE_AFTER = 28_000_000 * 5120
_WORK = "_unsloth_prompt_work"
# Rows x columns of the smallest prompt that ran out of memory uncompiled.
_TOO_LARGE = "_unsloth_prompt_too_large"
# These decide in their own forward.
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


class PromptPass:
    """One generate() call. As a context it runs the prompt uncompiled when that is quicker, and only the prompt: the
    first forward of the call, or its first ones when the prompt goes through in chunks."""

    def __init__(self, model, inputs, kwargs):
        self.model = model
        self.uncompiled = False
        self.failed = False  # the uncompiled prompt itself raised, and compiled it may fit
        self.scope = self.handle = None
        rows = inputs.shape[0]
        given = (inputs, kwargs.get("inputs_embeds"), kwargs.get("attention_mask"))
        columns = max((x.shape[1] for x in given if getattr(x, "ndim", 0) >= 2), default = 0)
        chunk = _setting(kwargs, model, "prefill_chunk_size")
        self.passes = math.ceil(columns / chunk) if chunk and columns else 1
        flag = os.environ.get("UNSLOTH_COMPILE_PROMPT", "auto").strip()
        self.never = flag == "0"
        config = _text_config(model)
        if (
            unsloth_eager_decode is None
            or flag == "1"
            or not columns
            or str(getattr(config, "model_type", "")).startswith(_OWN_RULE)
        ):
            return
        rows *= max(
            int(_setting(kwargs, model, "num_return_sequences") or 1),
            int(_setting(kwargs, model, "num_beams") or 1),
        )
        self.size = rows * columns
        if not self.never and self.size >= model.__dict__.get(_TOO_LARGE, float("inf")):
            return
        if not self.never and rows > 1:
            done = model.__dict__.get(_WORK, 0)
            if done >= _COMPILE_AFTER:
                return
            layers = getattr(config, "num_hidden_layers", None) or 1
            width = getattr(config, "hidden_size", None) or 1
            model.__dict__[_WORK] = done + rows * columns * layers * width
        self.uncompiled = True

    def compile_this_size(self):
        """After a prompt that ran out of memory uncompiled: compiled it needs less. So does every larger one, from now
        on without trying."""
        self.uncompiled = self.failed = False
        self.model.__dict__[_TOO_LARGE] = self.size

    def __enter__(self):
        if self.uncompiled:
            left = [self.passes]

            def after(*_):
                left[0] -= 1
                if left[0] <= 0:
                    self._leave()

            self.handle = self.model.register_forward_hook(after)
            self.scope = unsloth_eager_decode()
            self.scope.__enter__()
        return self

    def _leave(self):
        scope, self.scope = self.scope, None
        if scope is not None:
            self.handle.remove()
            scope.__exit__(None, None, None)

    def __exit__(self, *exc):
        self.failed = self.scope is not None and exc[0] is not None and not self.never
        self._leave()
        return False
