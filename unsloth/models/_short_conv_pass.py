# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Inductor compiles the backward of a convolution again for every row length (its output strides become guards).

Short convolutions over the tokens (Gated DeltaNet, short-conv layers) have one filter per channel or small channel
group, which is a sum of shifted rows: written that way, one graph serves every length.
"""

import operator
import os

import torch

try:
    from torch._inductor.custom_graph_pass import CustomGraphPass
except ImportError:
    CustomGraphPass = object

_MAX_KERNEL = 8
_PARAMS = ("input", "weight", "bias", "stride", "padding", "dilation", "groups")
_DEFAULTS = dict(bias = None, stride = 1, padding = 0, dilation = 1, groups = 1)


def _single(value):
    """The int of a 1-D setting, or None when it is not a plain int."""
    if isinstance(value, (tuple, list)) and len(value) == 1:
        value = value[0]
    return value if type(value) is int else None


def _example(node):
    return node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None


def _rewrite(graph, node):
    args = {**_DEFAULTS, **dict(zip(_PARAMS, node.args)), **node.kwargs}
    x, weight, bias, out = (
        _example(n) for n in (args["input"], args["weight"], args["bias"], node)
    )
    if x is None or weight is None or out is None or (args["bias"] is not None and bias is None):
        return False
    stride, padding, dilation = (_single(args[key]) for key in ("stride", "padding", "dilation"))
    channels, kernel, groups = weight.shape[0], weight.shape[-1], args["groups"]
    if isinstance(groups, torch.fx.Node):
        # An input once layers with other channel counts ran the same code: int() keeps this graph to its count.
        groups = _example(groups)
        groups = int(groups) if isinstance(groups, (int, torch.SymInt)) else None
    if (
        x.dim() != 3
        or stride != 1
        or padding is None
        or dilation is None
        or any(type(n) is not int for n in (channels, kernel, groups))
        or not (groups > 1 and 1 < kernel <= _MAX_KERNEL)
        or not all(t.is_floating_point() for t in (x, weight, out))
        or type(x.shape[-1]) is int  # one length only: nothing to share
    ):
        return False
    depthwise = groups == channels and weight.shape[1] == 1
    wide = torch.promote_types(torch.promote_types(x.dtype, weight.dtype), torch.float32)
    every = slice(None)
    with graph.inserting_before(node):
        rows = args["input"]
        if padding:
            rows = graph.call_function(torch.nn.functional.pad, (rows, (padding, padding)))
        rows = graph.call_method("to", (rows, wide))
        filters = graph.call_method("to", (args["weight"], wide))
        if not depthwise:
            rows = graph.call_method("unflatten", (rows, 1, (groups, -1)))
            filters = graph.call_method("unflatten", (filters, 0, (groups, -1)))
        total = None
        for j in range(kernel):
            # The end counted from the back keeps the length out of the graph.
            left = dilation * (kernel - 1 - j)
            shifted = slice(dilation * j, -left if left else None)
            row = graph.call_function(operator.getitem, (rows, (..., shifted)))
            if depthwise:
                tap = graph.call_function(operator.getitem, (filters, (every, 0, j, None)))
                row = graph.call_function(torch.mul, (row, tap))
            else:
                # Not a matmul: autocast would round its inputs and each row's sum to half precision.
                tap = graph.call_function(operator.getitem, (filters, (..., j, None)))
                row = graph.call_method("unsqueeze", (row, 2))
                row = graph.call_method("sum", (graph.call_function(torch.mul, (row, tap)), 3))
            total = row if total is None else graph.call_function(torch.add, (total, row))
        if not depthwise:
            total = graph.call_method("flatten", (total, 1, 2))
        if args["bias"] is not None:
            shift = graph.call_function(operator.getitem, (args["bias"], (every, None)))
            total = graph.call_function(torch.add, (total, shift))
        total = graph.call_method("to", (total, out.dtype))
    total.meta["example_value"] = out
    node.replace_all_uses_with(total)
    graph.erase_node(node)
    return True


class GroupedConvAsShiftedRows(CustomGraphPass):
    """``wait``: a graph of one length is a little faster, so the first length keeps PyTorch's convolution."""

    replaced = 0

    def __init__(self, wait = False):
        super().__init__()
        self.waits = wait
        self.length = None

    def see(self, hidden_states):
        """Before each call of a waiting layer: the second row length ends the wait."""
        length = hidden_states.shape[1] if hidden_states.dim() == 3 else self.length
        if self.length is None:
            self.length = length
        elif length != self.length:
            self.waits = False

    def __call__(self, graph):
        if self.waits:
            return
        for node in list(graph.nodes):
            if node.op == "call_function" and node.target == torch.nn.functional.conv1d:
                type(self).replaced += bool(_rewrite(graph, node))

    def uuid(self):
        # Part of Inductor's cache key: the two states build different graphs.
        return f"unsloth_grouped_conv_as_shifted_rows_1{'_waits' if self.waits else ''}"

    def __repr__(self):
        return self.uuid()

    def __eq__(self, other):
        return type(other) is type(self) and other.uuid() == self.uuid()

    def __hash__(self):
        return hash(type(self))


def shifted_rows_options(layers):
    """The compile options for a class whose layers hold a convolution of their own: none for every other class."""
    names = [name for layer in layers for name, _ in layer.named_parameters() if "conv" in name]
    if not names or os.environ.get("UNSLOTH_CONV_AS_SHIFTED_ROWS", "1") == "0":
        return {}
    try:
        import torch._inductor.config as config
    except Exception:
        return {}
    if getattr(config, "pre_grad_custom_pass", False) is not None:
        return {}  # this torch has no such pass, or the user set one
    # Linear attention takes up to two minutes to compile, a short convolution layer a few seconds.
    wait = not any("linear_attn" in name for name in names)
    return {"pre_grad_custom_pass": GroupedConvAsShiftedRows(wait)}
