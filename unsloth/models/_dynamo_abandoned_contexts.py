# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Close the contexts an abandoned backward trace leaves open, or autocast stays off and the graph is refused."""

import functools

ABANDONED = {"traces": 0}


def close_abandoned_contexts():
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
