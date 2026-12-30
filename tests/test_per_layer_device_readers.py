# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import functools
import pathlib
import re

import pytest
from real_accelerator import (
    has_real_cuda,
)
import torch


# Keep in step with a grep for `_per_layer_device` across the repository.
READERS = {
    # llama's reader is nested, so the scope is located from the call site.
    "unsloth/models/llama.py": ("temp_gates", "temp_ups"),
    "unsloth/models/granite.py": (),
    "unsloth/models/gemma.py": ("out_weights",),
    "unsloth/models/gemma2.py": ("out_weights",),
    "unsloth/models/cohere.py": ("out_weights",),
}

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _device_or_none(value):
    try:
        return torch.device(value)
    except (RuntimeError, TypeError, ValueError):
        return None


@functools.lru_cache(maxsize = 1)
def default_device_is_usable() -> bool:
    """Probed by allocating: torch 2.6 raises here, torch 2.11 returns cuda:0 and fails later."""
    try:
        torch.zeros(1, device = torch.device(0))
        return True
    except Exception:
        return False


class _Layer(torch.nn.Module):
    def __init__(
        self,
        device = None,
        index = "absent",
        parameter_device = "cpu",
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(2, device = torch.device(parameter_device)),
            requires_grad = False,
        )
        if device is not None:
            self._per_layer_device = device
        if index != "absent":
            self._per_layer_device_index = index


def test_current_unsloth_zoo_device_wins():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(device = torch.device("cuda:2"), index = 2)
    device, buffer_index = per_layer_device(layer)
    assert device == torch.device("cuda:2")
    assert buffer_index == 2


def test_cpu_offloaded_layer_resolves_to_cpu_not_cuda_zero():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(device = torch.device("cpu"), index = "cpu")
    device, buffer_index = per_layer_device(layer)
    assert device == torch.device("cpu")
    assert isinstance(
        buffer_index, int
    ), "gemma, gemma2 and cohere subscript a per-device tuple with this"


def test_older_unsloth_zoo_integer_index_is_unchanged():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(index = 1, parameter_device = "cpu")
    device, buffer_index = per_layer_device(layer)
    if default_device_is_usable():
        assert device == torch.device(1)
    else:
        assert device == torch.device("cpu")
    assert buffer_index == 1, "the buffer subscript must survive either way"


@pytest.mark.skipif(not has_real_cuda(), reason = "needs two orderable accelerator ordinals")
def test_a_boolean_index_is_not_an_accelerator_ordinal():
    """False hashes equal to 0, so as an ordinal it would key the memo for another value."""
    from unsloth.models._utils import per_layer_device

    layer = _Layer(index = False, parameter_device = "cpu")
    device, buffer_index = per_layer_device(layer, default = 1)
    assert device == torch.device(1), "a bool index resolved as the ordinal 0"
    assert buffer_index == 1


def test_a_boolean_index_does_not_poison_the_memo_for_zero():
    """Bool first, then 0: reversed, a shared memo entry is masked by the correct value."""
    from unsloth.models._utils import per_layer_device

    per_layer_device(_Layer(index = False, parameter_device = "cpu"))
    device, buffer_index = per_layer_device(_Layer(index = 0, parameter_device = "cpu"))
    if default_device_is_usable():
        assert device == torch.device(0)
    else:
        assert device == torch.device("cpu")
    assert buffer_index == 0


def test_a_re_placed_layer_is_not_answered_from_the_memo():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(index = 0, parameter_device = "cpu")
    per_layer_device(layer)
    layer._per_layer_device_index = "cpu"
    device, buffer_index = per_layer_device(layer)
    assert device == torch.device("cpu"), "the memo survived the index it was derived from"
    assert buffer_index == 0


def test_a_published_device_is_memoised_too():
    from unsloth.models._utils import per_layer_device

    published = torch.device("cpu")
    layer = _Layer(device = published, index = 0, parameter_device = "cpu")
    first = per_layer_device(layer)
    second = per_layer_device(layer)
    assert first == second == (published, 0)
    layer._per_layer_device = torch.device("meta")
    third_device, _ = per_layer_device(layer)
    assert third_device != torch.device("meta"), (
        "the memo answered for a device that is no longer published, and meta destroys an "
        "activation moved to it"
    )


def test_a_hook_derived_answer_is_never_memoised():
    """accelerate moves an offloaded layer between runs without touching _per_layer_device."""
    from unsloth.models._utils import per_layer_device

    class _Hook:
        def __init__(self, execution_device):
            self.execution_device = execution_device

    layer = _Layer(device = torch.device("meta"), index = 0, parameter_device = "meta")
    layer._hf_hook = _Hook(torch.device("cpu"))
    first, _ = per_layer_device(layer)
    assert first == torch.device("cpu")

    layer._hf_hook.execution_device = (
        torch.device("cpu") if not has_real_cuda() else torch.device(0)
    )
    second, _ = per_layer_device(layer)
    assert (
        second == layer._hf_hook.execution_device
    ), "the memo answered with the device accelerate has already moved this layer off"


def test_the_memo_is_keyed_on_the_default_as_well_as_the_index():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(index = "cpu", parameter_device = "cpu")
    first_device, first_index = per_layer_device(layer, default = 0)
    second_device, second_index = per_layer_device(layer, default = 1)
    assert first_device == torch.device("cpu")
    assert second_device == torch.device("cpu")
    assert first_index == 0
    assert second_index == 1, "the memo returned the subscript for a different default"


def test_two_layers_on_different_devices_do_not_share_a_memo_entry():
    from unsloth.models._utils import per_layer_device

    first, _ = per_layer_device(_Layer(index = 0, parameter_device = "cpu"))
    second, second_index = per_layer_device(_Layer(index = 1, parameter_device = "cpu"))
    if default_device_is_usable():
        assert first == torch.device(0)
        assert second == torch.device(1)
    assert second_index == 1


def test_older_unsloth_zoo_none_index_reads_the_layer_instead():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(index = None, parameter_device = "cpu")
    device, buffer_index = per_layer_device(layer)
    assert device == torch.device("cpu"), (
        "a None index must not resolve to cuda:0, which would move a CPU layer's "
        "activations off the layer"
    )
    assert isinstance(buffer_index, int)


def test_a_layer_with_no_attributes_keeps_the_historical_default():
    from unsloth.models._utils import per_layer_device

    layer = _Layer()
    device, buffer_index = per_layer_device(layer)
    if default_device_is_usable():
        assert device == torch.device(0)
    else:
        assert device == torch.device("cpu")
    assert buffer_index == 0


def test_an_unavailable_accelerator_is_not_a_usable_device():
    from unsloth.models import _utils

    assert _utils._device_type_is_usable("cpu")
    assert _utils._device_type_is_usable(
        "meta"
    ), "meta has no is_available to ask, and an offloaded layer sits on it"
    assert _utils._device_type_is_usable(
        "not-a-backend"
    ), "an unknown backend must be taken at its word, not refused"
    assert _utils._device_type_is_usable("cuda") == torch.cuda.is_available()


def test_a_default_pointing_at_a_missing_accelerator_reads_the_layer(monkeypatch):
    from unsloth.models import _utils

    monkeypatch.setattr(_utils, "_device_type_is_usable", lambda device_type: device_type == "cpu")
    assert _utils._as_torch_device(0) is None
    assert _utils._as_torch_device("cpu") == torch.device("cpu")

    layer = _Layer(parameter_device = "cpu")
    device, buffer_index = _utils.per_layer_device(layer)
    assert device == torch.device(
        "cpu"
    ), "with no accelerator the layer's own parameters are the only real answer"
    assert buffer_index == 0, "the historical subscript must survive the fallback"


def test_an_available_accelerator_still_wins_the_default(monkeypatch):
    from unsloth.models import _utils

    monkeypatch.setattr(_utils, "_device_type_is_usable", lambda device_type: True)
    layer = _Layer(parameter_device = "cpu")
    device, buffer_index = _utils.per_layer_device(layer)
    expected = _device_or_none(0)
    if expected is not None:
        assert device == expected
    assert buffer_index == 0


def test_a_garbage_index_falls_back_rather_than_raising():
    from unsloth.models._utils import per_layer_device

    layer = _Layer(index = "not a device")
    device, buffer_index = per_layer_device(layer)
    assert isinstance(device, torch.device)
    if default_device_is_usable():
        assert device == torch.device(0)
    else:
        assert device == torch.device("cpu")
    assert buffer_index == 0


@pytest.mark.parametrize(
    "device,index",
    [
        (torch.device("cpu"), "cpu"),
        (torch.device("cuda:0"), 0),
        (None, None),
        (None, 3),
        (None, "absent"),
    ],
)
def test_move_to_device_accepts_every_resolution(device, index):
    from unsloth.models._utils import move_to_device, per_layer_device

    layer = _Layer(device = device, index = index)
    resolved, buffer_index = per_layer_device(layer)
    assert isinstance(resolved, torch.device)

    per_device_buffers = tuple(range(8))
    assert per_device_buffers[buffer_index] == buffer_index

    if resolved.type == "cpu":
        moved = move_to_device(resolved, torch.zeros(2))
        assert moved.device == torch.device("cpu")


def test_cpu_offloaded_layer_no_longer_raises_invalid_target_device():
    from unsloth.models._utils import move_to_device, per_layer_device

    layer = _Layer(device = torch.device("cpu"), index = "cpu")
    resolved, _ = per_layer_device(layer)
    hidden_states = torch.zeros(1, 2, 4)
    position_ids = torch.zeros(1, 2, dtype = torch.long)
    hidden_states, position_ids = move_to_device(resolved, hidden_states, position_ids)
    assert hidden_states.device == torch.device("cpu")
    assert position_ids.device == torch.device("cpu")

    with pytest.raises(ValueError, match = "Invalid target device"):
        move_to_device(None, hidden_states)


def test_unsloth_zoo_setter_and_reader_agree():
    from unsloth.models._utils import per_layer_device

    try:
        from unsloth_zoo.patching_utils import verify_and_set_device
    except Exception as exception:  # pragma: no cover
        pytest.skip(f"unsloth_zoo not importable: {exception}")

    layer = torch.nn.Linear(4, 4)
    verify_and_set_device(layer)
    device, buffer_index = per_layer_device(layer)
    assert device == torch.device("cpu")
    assert isinstance(buffer_index, int)


@pytest.mark.parametrize("path", sorted(READERS))
def test_every_reader_goes_through_the_helper(path):
    source = (REPOSITORY_ROOT / path).read_text(encoding = "utf-8")
    assert (
        'getattr(decoder_layer, "_per_layer_device_index"' not in source
    ), f"{path} reads the raw index again; a None there is #3538"
    assert (
        "per_layer_device(decoder_layer)" in source
    ), f"{path} no longer resolves the layer device through per_layer_device"
    assert re.search(
        r"move_to_device\(\s*layer_device", source
    ), f"{path} does not hand the resolved device to move_to_device"


@pytest.mark.parametrize("path", sorted(READERS))
def test_every_reader_imports_the_helper_explicitly(path):
    source = (REPOSITORY_ROOT / path).read_text(encoding = "utf-8")
    assert re.search(
        r"^from \._utils import .*per_layer_device", source, re.MULTILINE
    ), f"{path} must import per_layer_device from ._utils explicitly"


def _reader_scopes(source: str, path: str):
    import ast

    tree = ast.parse(source)
    functions = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "id", None) != "per_layer_device":
            continue
        enclosing = [
            function
            for function in functions
            if function.lineno <= node.lineno <= (function.end_lineno or function.lineno)
        ]
        assert enclosing, f"{path}: per_layer_device call at module level?"
        innermost = max(enclosing, key = lambda function: function.lineno)
        found.append((innermost.name, innermost.lineno))
    return found


@pytest.mark.parametrize("path", sorted(READERS))
def test_no_reader_reads_a_name_it_never_binds(path):
    import builtins
    import importlib
    import symtable

    module = importlib.import_module("unsloth.models." + pathlib.Path(path).stem)
    source = (REPOSITORY_ROOT / path).read_text(encoding = "utf-8")
    wanted = _reader_scopes(source, path)
    assert wanted, f"{path}: no per_layer_device call found"

    def scopes(table):
        yield table
        for child in table.get_children():
            yield from scopes(child)

    checked = []
    unbound = []
    for scope in scopes(symtable.symtable(source, path, "exec")):
        if scope.get_type() != "function":
            continue
        if (scope.get_name(), scope.get_lineno()) not in wanted:
            continue
        checked.append(scope.get_name())
        for symbol in scope.get_symbols():
            name = symbol.get_name()
            if not symbol.is_global():
                continue
            if hasattr(module, name) or hasattr(builtins, name):
                continue
            unbound.append(name)

    assert len(checked) == len(
        wanted
    ), f"{path}: located {wanted} from the call sites but symtable matched {checked}"
    assert not unbound, (
        f"{path}:{checked} reads {sorted(set(unbound))} without binding it and "
        f"without {module.__name__} defining it, so generation raises NameError"
    )


@pytest.mark.parametrize("path", sorted(READERS))
def test_per_accelerator_tuples_are_still_subscripted_by_an_int(path):
    source = (REPOSITORY_ROOT / path).read_text(encoding = "utf-8")
    for tuple_name in READERS[path]:
        assert f"{tuple_name}[device_index]" in source, (
            f"{path} subscripts {tuple_name} with something other than the "
            "buffer index per_layer_device returns"
        )
        assert "layer_device, device_index = per_layer_device(decoder_layer)" in source


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a real GPU")
def test_cuda_layer_path_is_unchanged():
    from unsloth.models._utils import move_to_device, per_layer_device

    try:
        from unsloth_zoo.patching_utils import verify_and_set_device
    except Exception as exception:  # pragma: no cover
        pytest.skip(f"unsloth_zoo not importable: {exception}")

    layer = torch.nn.Linear(4, 4).cuda()
    verify_and_set_device(layer)
    device, buffer_index = per_layer_device(layer)

    assert device.type == "cuda"
    assert buffer_index == torch.cuda.current_device()
    moved = move_to_device(device, torch.zeros(2))
    assert moved.device == next(layer.parameters()).device


def test_the_backend_probe_is_asked_once_per_device_type():
    from unsloth.models import _utils

    assert hasattr(
        _utils._device_type_is_usable, "cache_clear"
    ), "_device_type_is_usable must stay memoised; it is on the per-token path"

    _utils._device_type_is_usable.cache_clear()
    calls = []
    real = torch.cuda.is_available

    def counted():
        calls.append(1)
        return real()

    try:
        torch.cuda.is_available = counted
        first = _utils._device_type_is_usable("cuda")
        for _ in range(50):
            assert _utils._device_type_is_usable("cuda") == first
    finally:
        torch.cuda.is_available = real
        _utils._device_type_is_usable.cache_clear()

    assert len(calls) <= 1, (
        f"the backend was probed {len(calls)} times for one device type; "
        "that is a per-layer per-token cost"
    )


def test_the_published_attributes_are_read_without_a_failed_getattr():
    """`nn.Module.__getattr__` scans _parameters, _buffers and _modules before raising."""
    from unsloth.models._utils import per_layer_device

    class _Counting(_Layer):
        misses = 0

        def __getattr__(self, name):
            if name in ("_per_layer_device", "_per_layer_device_index"):
                type(self).misses += 1
            return super().__getattr__(name)

    layer = _Counting(device = torch.device("cpu"), index = "cpu")
    _Counting.misses = 0
    per_layer_device(layer)
    assert _Counting.misses == 0

    # unsloth_zoo from before the device attribute existed: the index alone.
    layer = _Counting(index = 0)
    _Counting.misses = 0
    per_layer_device(layer)
    assert _Counting.misses == 0, (
        "the missing device attribute must not be discovered through "
        "nn.Module.__getattr__ on every layer of every token"
    )


def test_a_class_level_attribute_is_still_honoured():
    from unsloth.models._utils import per_layer_device

    class _ClassAttribute(_Layer):
        _per_layer_device = torch.device("cpu")
        _per_layer_device_index = "cpu"

    device, buffer_index = per_layer_device(_ClassAttribute())
    assert device == torch.device("cpu")
    assert buffer_index == 0

    class _Property(_Layer):
        @property
        def _per_layer_device_index(self):
            return "cpu"

    device, buffer_index = per_layer_device(_Property())
    assert device == torch.device("cpu")
    assert buffer_index == 0


def test_moving_an_activation_to_meta_destroys_it_silently():
    activation = torch.ones(2, 4)
    moved = activation.to("meta")
    assert moved.device.type == "meta"
    assert torch.matmul(moved, torch.ones(4, 4)).device.type == "meta"


def test_a_meta_layer_never_resolves_to_meta():
    from unsloth.models._utils import per_layer_device
    for layer in (
        _Layer(parameter_device = "meta", index = None),
        _Layer(device = torch.device("meta"), index = "meta"),
        _Layer(parameter_device = "meta", index = "meta"),
    ):
        device, buffer_index = per_layer_device(layer)
        assert device.type != "meta", device
        assert isinstance(buffer_index, int), buffer_index


def test_a_meta_layer_uses_the_accelerate_hook_execution_device():
    from types import SimpleNamespace

    from unsloth.models._utils import per_layer_device

    layer = _Layer(parameter_device = "meta", index = None)
    layer._hf_hook = SimpleNamespace(execution_device = "cpu")
    device, _buffer_index = per_layer_device(layer)
    assert device == torch.device("cpu")


def test_a_hook_that_itself_says_meta_is_not_believed():
    """accelerate sets execution_device to meta while a model is still being built."""
    from types import SimpleNamespace

    from unsloth.models._utils import per_layer_device

    for execution_device in (None, "meta", torch.device("meta")):
        layer = _Layer(parameter_device = "meta", index = None)
        layer._hf_hook = SimpleNamespace(execution_device = execution_device)
        device, _buffer_index = per_layer_device(layer)
        assert device.type != "meta", (execution_device, device)


def test_a_non_meta_layer_is_unchanged_by_the_meta_guard():
    from unsloth.models._utils import per_layer_device

    device, buffer_index = per_layer_device(_Layer(parameter_device = "cpu", index = None))
    assert device == torch.device("cpu")
    assert buffer_index == 0

    device, buffer_index = per_layer_device(_Layer(device = torch.device("cuda:1"), index = 1))
    assert device == torch.device("cuda:1")
    assert buffer_index == 1


def test_the_fast_path_spells_the_memo_name_the_constant_holds():
    """Read as a literal, written through the constant: a rename is a silent miss."""
    from unsloth.models import _utils

    source = (REPOSITORY_ROOT / "unsloth/models/_utils.py").read_text(encoding = "utf-8")
    fast_path = source.split("def per_layer_device(")[1].split("\n    published =")[0]
    assert f"module.{_utils._PER_LAYER_DEVICE_MEMO}" in fast_path, (
        "the fast path does not read the attribute _PER_LAYER_DEVICE_MEMO names, so the "
        "memo is written and never read"
    )


def test_a_layer_that_publishes_nothing_is_memoised_from_the_default():
    from unsloth.models import _utils

    layer = _Layer(parameter_device = "cpu")
    first = _utils.per_layer_device(layer)
    memo = layer.__dict__.get(_utils._PER_LAYER_DEVICE_MEMO)
    if not default_device_is_usable():
        assert memo is None, (
            "with no usable default the answer came off the layer's own parameters, which "
            "move with the layer, and memoising that sends activations to a dead device"
        )
        return
    assert memo is not None, "the unpublished shape was left unmemoised"
    assert memo[2] == _utils._MEMO_FROM_DEFAULT
    assert _utils.per_layer_device(layer) == first


@pytest.mark.parametrize("name", ["_per_layer_device_index", "_per_layer_device"])
def test_the_default_memo_yields_the_moment_the_layer_publishes_a_name(name):
    from unsloth.models import _utils

    if not default_device_is_usable():
        pytest.skip("no usable default device, so this shape is never memoised")

    layer = _Layer(parameter_device = "cpu")
    _utils.per_layer_device(layer)
    _utils.per_layer_device(layer)
    assert layer.__dict__[_utils._PER_LAYER_DEVICE_MEMO][2] == _utils._MEMO_FROM_DEFAULT

    setattr(layer, name, torch.device("cpu") if name == "_per_layer_device" else "cpu")
    device, buffer_index = _utils.per_layer_device(layer)
    assert device == torch.device("cpu"), f"the memo survived {name} being published on the layer"
    assert buffer_index == 0


def test_a_parameter_derived_answer_is_never_memoised(monkeypatch):
    from unsloth.models import _utils

    monkeypatch.setattr(_utils, "_device_type_is_usable", lambda device_type: device_type == "cpu")
    layer = _Layer(parameter_device = "cpu")
    device, _ = _utils.per_layer_device(layer)
    assert device == torch.device("cpu")
    assert _utils._PER_LAYER_DEVICE_MEMO not in layer.__dict__, (
        "a parameter-derived answer was memoised; the layer can move without any published "
        "value changing, so the next token would go to the device it left"
    )


class _CardTensor(torch.Tensor):
    """A host tensor that says it is on `card`."""

    device = property(lambda self: self.card)


def _cards(
    monkeypatch,
    count,
    current,
    initialized = True,
):
    from unsloth.models import _utils

    monkeypatch.setattr(
        _utils,
        "_as_torch_device",
        lambda value: torch.device("cuda", value)
        if value.__class__ is int
        else torch.device(value),
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    return _utils


def _on_card(layer, card):
    weight = torch.zeros(2).as_subclass(_CardTensor)
    weight.card = torch.device("cuda", card)
    # First the host weight: only the card's one may answer.
    weights = [layer.weight, weight]
    layer.parameters = lambda recurse = True: iter(weights)
    return layer


@pytest.mark.parametrize("card", [0, 1])
def test_a_layer_without_a_card_runs_on_this_processs_card(monkeypatch, card):
    _utils = _cards(monkeypatch, 2, card)
    layer = _Layer()
    for _ in range(2):
        assert _utils.per_layer_device(layer) == (torch.device("cuda", card), card)
    # A published card always wins.
    layer._per_layer_device, layer._per_layer_device_index = torch.device("cuda", 0), 0
    assert _utils.per_layer_device(layer) == (torch.device("cuda", 0), 0)


@pytest.mark.parametrize("model_card, current", [(0, 1), (1, 0)])
def test_the_card_of_the_weights_wins_over_the_current_card(monkeypatch, model_card, current):
    _utils = _cards(monkeypatch, 2, current)
    layer = _on_card(_Layer(), model_card)
    expected = (torch.device("cuda", model_card), model_card)
    assert _utils.per_layer_device(layer) == expected
    assert _utils.per_layer_device(layer) == expected


def test_an_answer_from_before_the_process_chose_its_card_is_not_kept(monkeypatch):
    _utils = _cards(monkeypatch, 2, 0, initialized = False)
    layer = _Layer()
    assert _utils.per_layer_device(layer)[1] == 0
    _cards(monkeypatch, 2, 1)
    assert _utils.per_layer_device(layer) == (torch.device("cuda", 1), 1)


def test_a_meta_layer_without_a_hook_runs_on_this_processs_card(monkeypatch):
    _utils = _cards(monkeypatch, 2, 1)
    layer = _Layer(parameter_device = "meta", index = None)
    assert _utils.per_layer_device(layer) == (torch.device("cuda", 1), 1)


def test_one_card_keeps_the_memo(monkeypatch):
    _utils = _cards(monkeypatch, 1, 0)
    layer = _Layer()
    assert _utils.per_layer_device(layer) == (torch.device("cuda", 0), 0)
    memo = layer.__dict__[_utils._PER_LAYER_DEVICE_MEMO]
    assert memo[2] == _utils._MEMO_FROM_DEFAULT
    assert _utils.per_layer_device(layer) is memo[1]


@pytest.mark.parametrize("model_card, current", [(0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("placement_support", [True, False])
def test_every_swapped_layer_in_a_chain_gets_its_blocks_card(
    monkeypatch, model_card, current, placement_support
):
    """offload_layers = N appends layers after the loader published the others; host-held ones say "cpu"."""
    from types import SimpleNamespace

    _utils = _cards(monkeypatch, 2, current)
    home = torch.device("cuda", model_card)
    layers = torch.nn.ModuleList(
        [_Layer(device = home, index = model_card), _Layer(device = torch.device("cpu"), index = "cpu")]
        + [_Layer() for _ in range(6)]
    )

    def swap(
        layers,
        n,
        depth = 2,
        **kwargs,
    ):
        if kwargs and not placement_support:
            raise TypeError("unexpected keyword argument 'placement'")
        return SimpleNamespace(indices = n, blocks = [SimpleNamespace(home = home) for _ in n])

    monkeypatch.setattr(_utils, "BlockSwap", swap)
    _utils._new_block_swap(layers, list(range(1, 8)), 2, placement = "tail")
    for layer in layers:
        assert _utils.per_layer_device(layer) == (home, model_card)
        # Every later token is answered from the memo.
        memo = layer.__dict__[_utils._PER_LAYER_DEVICE_MEMO]
        assert memo[2] == _utils._MEMO_FROM_DEVICE
        assert _utils.per_layer_device(layer) is memo[1]


@pytest.mark.parametrize("model_card, current", [(0, 1), (1, 0)])
def test_offloaded_tail_is_built_for_the_models_card_when_the_head_is_in_host_ram(
    monkeypatch, model_card, current
):
    from types import SimpleNamespace

    _utils = _cards(monkeypatch, 2, current)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([_on_card(_Layer(), model_card)])
    model.config = SimpleNamespace(num_hidden_layers = 1)
    model.get_output_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1))
    built = []
    monkeypatch.setattr(_utils, "find_decoder_layers", lambda model: model.layers)
    monkeypatch.setattr(_utils, "_checkpoint_tensors", lambda name, **kwargs: ({}, None))
    monkeypatch.setattr(
        _utils,
        "build_host_layers",
        lambda *args, device, **kwargs: built.append(device) or [_Layer()],
    )
    monkeypatch.setattr(
        _utils, "_new_block_swap", lambda *args, device, **kwargs: built.append(device)
    )
    _utils.attach_offload_layers(model, {"num_hidden_layers": 2}, "m", torch.float32, False)
    assert built == [torch.device("cuda", model_card)] * 2
