# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Leave the contexts of a backward trace that Dynamo gives up.

Dynamo traces an autograd.Function's backward twice when the first try reads something it cannot know yet (a stride).
Contexts the first try entered stay open and are only left when the whole trace ends. An autocast entered inside
`with torch.autocast(enabled = False)` then switches autocast off after that region is over, and the finished graph is
refused: "Global autocast(cuda)_enabled state changed while dynamo tracing"."""

import functools

# How many backward traces were given up in this process (each one is traced again).
ABANDONED = {"traces": 0}


def close_abandoned_contexts():
    """Installs the fix once; returns whether this torch traces backwards that way."""
    try:
        from torch._dynamo.exc import UnknownPropertiesDuringBackwardTrace
        from torch._dynamo.variables import higher_order_ops
    except Exception:
        return False
    installed = False
    for name in ("speculate_subgraph", "speculate_subgraph_with_auto_output_flattening"):
        original = getattr(higher_order_ops, name, None)
        if original is None:
            continue
        installed = True
        if getattr(original, "_unsloth_closes_contexts", False):
            continue
        setattr(higher_order_ops, name, _closing(original, UnknownPropertiesDuringBackwardTrace))
    return installed


def _closing(original, given_up):
    @functools.wraps(original)
    def speculate(tx, *args, **kwargs):
        hooks = getattr(getattr(tx, "output", None), "cleanup_hooks", None)
        before = len(hooks) if isinstance(hooks, list) else 0
        try:
            return original(tx, *args, **kwargs)
        except given_up as error:
            if not getattr(error, "_unsloth_counted", False):
                error._unsloth_counted = True
                ABANDONED["traces"] += 1
            if isinstance(hooks, list):
                # Newest first, as the contexts were entered; a hook that already ran does nothing.
                abandoned = hooks[before:]
                del hooks[before:]
                for leave in reversed(abandoned):
                    leave()
            raise

    speculate._unsloth_closes_contexts = True
    return speculate
