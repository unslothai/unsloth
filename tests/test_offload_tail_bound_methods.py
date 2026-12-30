# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Methods bound to layers[0] modules must not be copied: tail layers would run layers[0]'s weights."""

import ast, functools, os, types

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")
LOADER = os.path.join(HERE, "unsloth", "models", "loader.py")


def _functions(path):
    return [
        node
        for node in ast.parse(open(path, encoding = "utf-8").read()).body
        if isinstance(node, ast.FunctionDef)
    ]


class _Layer(torch.nn.Module):
    def __init__(
        self,
        fill,
        proj = torch.nn.Linear,
    ):
        super().__init__()
        self.q_proj = proj(4, 4, bias = False)
        with torch.no_grad():
            self.q_proj.weight.fill_(fill)


class _Patched(torch.nn.Linear):
    pass


def _patched_forward(self, x):
    return torch.nn.functional.linear(x, self.weight) * 2


def _attach(tail):
    ns = {
        "torch": torch,
        "functools": functools,
        "types": types,
        "find_decoder_layers": lambda model: model.layers,
        "_checkpoint_tensors": lambda name, **kw: ({}, None),
        "build_host_layers": lambda make, first, count, tensors, **kw: tail,
        "_new_block_swap": lambda layers, n, depth, device, placement: types.SimpleNamespace(n = n),
    }
    nodes = [n for n in _functions(UTILS) if n.name in ("_holds_a_module", "attach_offload_layers")]
    exec(compile(ast.Module(nodes, []), UTILS, "exec"), ns)
    return ns["attach_offload_layers"]


def _model(head):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([head])
    model.config = types.SimpleNamespace(num_hidden_layers = 1)
    weight = types.SimpleNamespace(device = torch.device("cuda", 0))
    model.get_output_embeddings = lambda: types.SimpleNamespace(weight = weight)
    return model


def test_tail_of_another_class_does_not_run_the_head_weights():
    head = _Layer(1.0, _Patched)
    head.q_proj.forward = types.MethodType(_patched_forward, head.q_proj)
    head.q_proj.dequantize_ = types.MethodType(lambda self: None, head.q_proj)
    head.q_proj.variance_epsilon = 1e-6
    tail = _Layer(-1.0)
    model = _model(head)
    _attach([tail])(model, {"num_hidden_layers": 2}, "m", torch.float32, False)
    assert "forward" not in vars(tail.q_proj) and "dequantize_" not in vars(tail.q_proj)
    assert tail.q_proj.variance_epsilon == 1e-6
    x = torch.ones(1, 4)
    assert torch.equal(model.layers[1].q_proj(x), torch.full((1, 4), -4.0))


def test_tail_of_the_same_class_gets_the_method_bound_to_itself():
    head = _Layer(1.0, _Patched)
    head.q_proj.forward = types.MethodType(_patched_forward, head.q_proj)
    tail = _Layer(-1.0, _Patched)
    model = _model(head)
    _attach([tail])(model, {"num_hidden_layers": 2}, "m", torch.float32, False)
    assert tail.q_proj.forward.__self__ is tail.q_proj
    assert torch.equal(model.layers[1].q_proj(torch.ones(1, 4)), torch.full((1, 4), -8.0))


def _hook(module):
    """What accelerate's dispatch_model does to every module of a hooked model."""
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    for sub in module.modules():
        add_hook_to_module(sub, AlignDevicesHook(execution_device = "cpu"))


def test_tail_does_not_run_the_forward_accelerate_hooked_on_the_head():
    head = _Layer(1.0)
    _hook(head)
    tail = _Layer(-1.0)
    model = _model(head)
    _attach([tail])(model, {"num_hidden_layers": 2}, "m", torch.float32, False)
    assert "forward" not in vars(tail) and "forward" not in vars(tail.q_proj)
    x = torch.ones(1, 4)
    assert torch.equal(model.layers[0].q_proj(x), torch.full((1, 4), 4.0))
    assert torch.equal(model.layers[1].q_proj(x), torch.full((1, 4), -4.0))


def test_tail_still_gets_the_method_accelerate_wrapped_on_the_head():
    head = _Layer(1.0, _Patched)
    head.q_proj.forward = types.MethodType(_patched_forward, head.q_proj)
    _hook(head)
    tail = _Layer(-1.0, _Patched)
    model = _model(head)
    _attach([tail])(model, {"num_hidden_layers": 2}, "m", torch.float32, False)
    assert tail.q_proj.forward.__self__ is tail.q_proj
    assert torch.equal(model.layers[1].q_proj(torch.ones(1, 4)), torch.full((1, 4), -8.0))


def test_other_callables_tied_to_a_head_module_stay_there():
    head = _Layer(1.0)
    proj = head.q_proj
    proj.partial_of_module = functools.partial(_patched_forward, proj)
    proj.closure_of_module = lambda x: _patched_forward(proj, x)
    proj.wrapper_of_method = functools.partial(proj.forward)
    proj.act = functools.partial(torch.nn.functional.gelu, approximate = "tanh")
    tail = _Layer(-1.0)
    _attach([tail])(_model(head), {"num_hidden_layers": 2}, "m", torch.float32, False)
    assert tail.q_proj.act is proj.act
    assert not {"partial_of_module", "closure_of_module", "wrapper_of_method"} & set(
        vars(tail.q_proj)
    )


@pytest.mark.parametrize("cards", [[0], [1], [0, 1]])
def test_only_a_split_model_moves_the_tails_inputs(cards):
    """RoPE tables and masks of a split model come from another card; one card needs no hook on every step."""
    tail = _Layer(-1.0)
    model = _model(_Layer(1.0))
    model._skip_keys_device_placement = "past_key_values"
    weights = [types.SimpleNamespace(device = torch.device("cuda", card)) for card in cards]
    model.parameters = lambda: iter(weights)
    _attach([tail])(model, {"num_hidden_layers": 2}, "m", torch.float32, False)
    hook = vars(tail).get("_hf_hook")
    if len(cards) == 1:
        assert hook is None and "forward" not in vars(tail)
    else:
        assert hook.execution_device == torch.device("cuda", 0)  # the head's card
        assert hook.skip_keys == "past_key_values" and not hook.offload
        assert not hasattr(tail.q_proj, "_hf_hook")


def test_fp4_offload_loads_are_delegated_to_fastmodel():
    src = open(LOADER, encoding = "utf-8").read()
    tree = ast.parse(src)
    names = {
        n.targets[0].id
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
    }
    assert "_onthefly_fp4_offload" in names
    test = next(
        n.test
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and "FastModel.from_pretrained" in ast.unparse(n)
        and "_gguf_packed_offload" in ast.unparse(n.test)
    )
    assert "_onthefly_fp4_offload" in ast.unparse(test)
