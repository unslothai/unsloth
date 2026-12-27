# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "unsloth", "models")
LOADER_UTILS = os.path.join(MODELS, "loader_utils.py")
_SRC = open(LOADER_UTILS, encoding = "utf-8").read()


# _build stubs this; a later real import in the same xdist worker would get the stub.
@pytest.fixture(autouse = True)
def _restore_stubbed_planner():
    saved = sys.modules.get("unsloth_zoo.device_map_planner")
    yield
    if saved is None:
        sys.modules.pop("unsloth_zoo.device_map_planner", None)
    else:
        sys.modules["unsloth_zoo.device_map_planner"] = saved


class _FakeCuda:
    def __init__(
        self,
        count,
        free,
        refuses = (),
    ):
        self._count = count
        self._free = free
        self._refuses = set(refuses)
        self.probed = []

    def device_count(self):
        return self._count

    def mem_get_info(self, index):
        self.probed.append(index)
        if index in self._refuses:
            raise RuntimeError(f"CUDA error: device {index} is in Exclusive_Process mode")
        return (self._free.get(index, 8 * 2**30), 16 * 2**30)


class _Recorder:
    def __init__(self, plan = None):
        self.calls = []
        self._plan = plan

    def __call__(self, model_name, **kwargs):
        self.calls.append((model_name, kwargs))
        return self._plan


class _Plan:
    device_map = {"model.embed_tokens": 0, "lm_head": 1}

    def describe(self):
        return "<plan>"


def _build(
    *,
    devices = 2,
    free = None,
    planner = None,
    refuses = (),
):
    cuda = _FakeCuda(devices, free or {}, refuses = refuses)
    ns = {
        "os": os,
        "torch": types.SimpleNamespace(cuda = cuda),
        "DEVICE_TYPE_TORCH": "cuda",
        "is_distributed": lambda: False,
        "unsloth_logging_enabled": lambda: False,
    }
    for node in ast.parse(_SRC).body:
        keep = (
            (
                isinstance(node, ast.FunctionDef)
                and node.name
                in (
                    "requested_device_map",
                    "resolve_unsloth_device_map",
                    "_placement_report",
                    "_as_bytes",
                    "unmarked_device_map",
                )
            )
            or (isinstance(node, ast.ClassDef) and node.name == "_DefaultDeviceMap")
            or (
                isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None)
                in (
                    "UNSLOTH_DEVICE_MAP",
                    "UNSLOTH_BALANCED_DEVICE_MAP",
                    "_PLANNED_DEVICE_MAPS",
                    "DEFAULT_DEVICE_MAP",
                    "_SIZE_UNITS",
                )
            )
        )
        if keep:
            exec(ast.get_source_segment(_SRC, node), ns)
    module = types.ModuleType("unsloth_zoo.device_map_planner")
    module.plan_device_map_for_pretrained = planner
    sys.modules["unsloth_zoo.device_map_planner"] = module
    ns["_cuda"] = cuda
    return ns


def test_the_env_opt_in_leaves_an_explicitly_requested_sequential_alone(monkeypatch):
    monkeypatch.setenv("UNSLOTH_AUTO_DEVICE_MAP", "1")
    ns = _build()
    assert ns["requested_device_map"]("sequential") == "sequential"
    assert ns["requested_device_map"](ns["DEFAULT_DEVICE_MAP"]) == "unsloth"


def test_the_default_is_indistinguishable_from_sequential_to_everyone_else():
    """The marked default goes to transformers, so it must still behave as "sequential"."""
    ns = _build()
    default = ns["DEFAULT_DEVICE_MAP"]
    assert default == "sequential"
    assert str(default) == "sequential"
    assert isinstance(default, str)
    assert hash(default) == hash("sequential")
    assert {default: 1}["sequential"] == 1
    assert f"{default}" == "sequential"


@pytest.mark.parametrize("name", ["loader.py", "llama.py", "vision.py", "sentence_transformer.py"])
def test_every_entry_point_defaults_to_the_marked_value(name):
    source = open(os.path.join(MODELS, name), encoding = "utf-8").read()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef) or node.name != "from_pretrained":
            continue
        args = node.args
        defaults = (
            dict(zip([a.arg for a in args.args][-len(args.defaults) :], args.defaults))
            if args.defaults
            else {}
        )
        defaults.update(
            {a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None}
        )
        if "device_map" not in defaults:
            continue
        rendered = ast.unparse(defaults["device_map"])
        assert rendered != "'sequential'", (
            f"{name}:{node.lineno} defaults device_map to the bare string, so the env "
            f"opt-in cannot tell it from a caller who asked for sequential"
        )


def test_sentence_transformers_hands_the_nested_load_a_plain_value():
    source = open(os.path.join(MODELS, "sentence_transformer.py"), encoding = "utf-8").read()
    assert "device_map = unmarked_device_map(device_map)" in source
    assert (
        "device_map = str(device_map)" not in source
    ), "a bare str() also stringifies an explicit dict placement into \"{'': 0}\""
    assert (
        'os.environ["UNSLOTH_AUTO_DEVICE_MAP"]' not in source
    ), "the process-wide pin is back; it is visible to every other thread"


def test_a_caller_supplied_max_memory_does_not_collide_with_the_measured_one():
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 10 * 2**30, 1: 10 * 2**30}, planner = planner)
    resolved = ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: 4 * 2**30, 1: 10 * 2**30}, "retained_rows": 128},
    )
    assert resolved == _Plan.device_map, "the plan was lost to a TypeError"
    assert len(planner.calls) == 1
    _, kwargs = planner.calls[0]
    assert kwargs["retained_rows"] == 128
    assert kwargs["max_memory"][0] == 4 * 2**30


def test_a_cap_above_free_memory_does_not_raise_the_budget():
    """Planning above free memory OOMs on dispatch."""
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 2 * 2**30, 1: 2 * 2**30}, planner = planner)
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: 99 * 2**30, 1: 99 * 2**30}},
    )
    assert planner.calls[0][1]["max_memory"][0] == 2 * 2**30


@pytest.mark.parametrize(
    "written,expected",
    [(4 * 2**30, 4 * 2**30), ("4GiB", 4 * 2**30), ("2MiB", 2 * 2**20)],
    ids = ["int", "GiB", "MiB"],
)
def test_the_cap_is_read_the_way_accelerate_reads_it(written, expected):
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 8 * 2**30, 1: 8 * 2**30}, planner = planner)
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: written, 1: written}},
    )
    assert planner.calls[0][1]["max_memory"][0] == min(expected, 8 * 2**30)


def test_the_cap_is_read_without_needing_accelerate_importable():
    import builtins

    as_bytes = _build()["_as_bytes"]
    real_import = builtins.__import__

    def no_accelerate(name, *args, **kwargs):
        if name.split(".")[0] == "accelerate":
            raise ImportError("No module named 'accelerate'")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = no_accelerate
    try:
        assert as_bytes("4GiB") == 4 * 2**30
        assert as_bytes(4 * 2**30) == 4 * 2**30
    finally:
        builtins.__import__ = real_import


@pytest.mark.parametrize(
    "written",
    [
        0,
        1,
        4 * 2**30,
        "0GiB",
        "4GiB",
        "2MiB",
        "512KiB",
        "1.5GiB",
        "0.5MiB",
        "4gib",
        "4GIB",
        "4Gib",
        "10GB",
        "10gb",
        "10Gb",
        "8MB",
        "8Mb",
        "900KB",
        "900Kb",
        "1.5GB",
        ".5GB",
        "1e3MB",
        "not a size",
        "",
        "GiB",
        "-4GiB",
        -1,
        "4 GiB",
        "4GiBs",
        "4G",
        "4B",
        "4",
        None,
        3.5,
        (),
        {"0": 1},
    ],
)
def test_the_local_size_parser_agrees_with_accelerate(written):
    """The parser copies accelerate's rules; accelerate raises where ours returns None."""
    accelerate_modeling = pytest.importorskip("accelerate.utils.modeling")
    try:
        theirs = accelerate_modeling.convert_file_size_to_int(written)
    except Exception:
        theirs = None
    assert _build()["_as_bytes"](written) == theirs


def test_an_unreadable_cap_leaves_the_measured_value_rather_than_dropping_the_device():
    """A device missing from max_memory is one the planner may not use at all."""
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 8 * 2**30, 1: 8 * 2**30}, planner = planner)
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: "not a size", 1: "not a size"}},
    )
    assert planner.calls[0][1]["max_memory"][0] == 8 * 2**30


def test_the_callers_kwargs_dict_is_not_mutated():
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 8 * 2**30, 1: 8 * 2**30}, planner = planner)
    caller_kwargs = {"max_memory": {0: 4 * 2**30, 1: 4 * 2**30}, "retained_rows": 8}
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = caller_kwargs,
    )
    assert caller_kwargs == {"max_memory": {0: 4 * 2**30, 1: 4 * 2**30}, "retained_rows": 8}


def test_the_legacy_diffusion_alias_declines_planning_with_its_own_reason():
    source = open(os.path.join(MODELS, "diffusion.py"), encoding = "utf-8").read()
    tree = ast.parse(source)

    assert (
        "_unsloth_legacy_alias = True" in source
    ), "nothing records that the alias was applied, so the planner call cannot know"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "id", None) != "resolve_unsloth_device_map":
            continue
        reasons = [kw for kw in node.keywords if kw.arg == "skip_reason"]
        assert reasons, f"diffusion.py:{node.lineno} plans without vetoing the legacy alias"
        rendered = ast.unparse(reasons[0].value)
        assert "_unsloth_legacy_alias" in rendered
        assert "diffusion_gemma" in rendered
        return
    raise AssertionError("no resolve_unsloth_device_map call in diffusion.py")


def test_the_caller_max_memory_keys_are_the_devices_the_load_may_use():
    planner = _Recorder(plan = _Plan())
    ns = _build(
        devices = 4,
        free = {i: 16 * 2**30 for i in range(4)},
        planner = planner,
    )
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: "12GiB", 1: "12GiB"}},
    )
    assert sorted(planner.calls[0][1]["max_memory"]) == [0, 1]


def test_a_device_the_caller_names_but_we_cannot_measure_survives():
    """cpu and disk are valid max_memory keys that have no mem_get_info."""
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 8 * 2**30, 1: 8 * 2**30}, planner = planner)
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {
            "max_memory": {0: "4GiB", 1: "4GiB", "cpu": "30GiB", "disk": "unreadable"},
        },
    )
    budgets = planner.calls[0][1]["max_memory"]
    assert budgets[0] == 4 * 2**30
    assert budgets["cpu"] == 30 * 2**30
    assert budgets["disk"] == "unreadable"


def test_an_empty_max_memory_is_not_a_request_to_use_no_devices():
    planner = _Recorder(plan = _Plan())
    ns = _build(free = {0: 8 * 2**30, 1: 8 * 2**30}, planner = planner)
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {}},
    )
    assert sorted(planner.calls[0][1]["max_memory"]) == [0, 1]


@pytest.mark.parametrize(
    "placement",
    [
        {"": 0, "model": 1},
        {"": "cuda:0"},
        "auto",
        "balanced",
        "cuda:0",
        None,
    ],
)
def test_only_the_marker_is_stringified_on_the_way_to_the_nested_load(placement):
    """str() on a dict placement yields text that transformers rejects as a device name."""
    ns = _build()
    assert ns["unmarked_device_map"](placement) is placement


def test_the_marker_still_arrives_at_the_nested_load_as_a_plain_string():
    ns = _build()
    plain = ns["unmarked_device_map"](ns["DEFAULT_DEVICE_MAP"])
    assert plain == "sequential"
    assert type(plain) is str


def test_a_prequantized_hybrid_checkpoint_declines_rather_than_mis_sizing_mamba():
    """Otherwise Mamba is sized as 4bit but kept dense."""
    source = open(os.path.join(MODELS, "llama.py"), encoding = "utf-8").read()
    tree = ast.parse(source)

    guard_line = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        rendered = ast.unparse(node)
        if "IS_FALCON_H1" in rendered and "llm_int8_skip_modules" in rendered:
            guard_line = node.lineno
            break
    assert guard_line is not None, "nothing guards the plan against the unbundled exclusions"

    plan_line = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "resolve_unsloth_device_map"
        ):
            plan_line = node.lineno
            break
    assert plan_line is not None
    assert guard_line < plan_line, (
        f"llama.py:{guard_line} decides the skip-list gap after llama.py:{plan_line} has "
        f"already planned, so the plan is built before the veto exists"
    )


def test_gpus_the_caller_withheld_are_never_probed():
    """mem_get_info initialises a CUDA context on each card it touches."""
    planner = _Recorder(plan = _Plan())
    ns = _build(devices = 4, free = {i: 16 * 2**30 for i in range(4)}, planner = planner)
    ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: "12GiB", 1: "12GiB"}},
    )
    assert sorted(ns["_cuda"].probed) == [0, 1]


def test_a_refusing_card_outside_the_requested_set_does_not_cost_the_plan():
    """GPU 3 stands for a card in Exclusive_Process mode."""
    planner = _Recorder(plan = _Plan())
    ns = _build(
        devices = 4,
        free = {i: 16 * 2**30 for i in range(4)},
        planner = planner,
        refuses = (2, 3),
    )
    resolved = ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: "12GiB", 1: "12GiB"}},
    )
    assert resolved == _Plan.device_map


def test_a_refusing_card_inside_the_requested_set_still_falls_back():
    planner = _Recorder(plan = _Plan())
    ns = _build(
        devices = 4,
        free = {i: 16 * 2**30 for i in range(4)},
        planner = planner,
        refuses = (1,),
    )
    resolved = ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: "12GiB", 1: "12GiB"}},
    )
    assert resolved == "sequential"


def test_restricting_to_one_gpu_is_not_a_multi_gpu_plan():
    planner = _Recorder(plan = _Plan())
    ns = _build(devices = 4, free = {i: 16 * 2**30 for i in range(4)}, planner = planner)
    resolved = ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        planner_kwargs = {"max_memory": {0: "12GiB"}},
    )
    assert resolved == "sequential"
    assert planner.calls == []
    assert ns["_cuda"].probed == []
