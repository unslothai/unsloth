# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Exercise the loader's actual resolution blocks without loading GPU weights."""

import ast
import functools
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[2]
LOADER = ROOT / "unsloth/models/loader.py"


def _mapper_function(name):
    """A plain function from mapper.py, run for real (importing unsloth would pull in torch)."""
    path = ROOT / "unsloth/models/mapper.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {}
    exec(compile(ast.Module(body = [node], type_ignores = []), str(path), "exec"), scope)
    return scope[name]


# The -bf16 repo check moved into mapper.py in #18061; the blocks below call it.
bf16_repo_loads_16bit = _mapper_function("bf16_repo_loads_16bit")


def _run(body, scope):
    """Run statements of a from_pretrained with loader.py's own name-resolution helpers in scope."""
    helpers = ("_config_get", "_config_wants_bitsandbytes", "_precision_flags_conflict")
    helpers += ("_settle_repo", "_resolve_adapter_base")
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helpers]
    for node in functions:
        node.decorator_list = []
    module = ast.Module(body = [*functions, *body], type_ignores = [])
    exec(compile(ast.fix_missing_locations(module), str(LOADER), "exec"), scope)


def _loader(cls):
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(
        n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained"
    )


@pytest.mark.parametrize("cls", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("exact,prequant", [(False, True), (True, True), (False, False)])
def test_reports_actual_repo_after_mapping_and_capability_normalization(cls, exact, prequant):
    function = _loader(cls)
    start = next(
        i for i, n in enumerate(function.body) if ast.unparse(n) == "old_model_name = model_name"
    )
    end = next(
        i
        for i in range(start, len(function.body))
        if "USE_MODELSCOPE" in ast.unparse(function.body[i])
    )
    reports = []
    mapping_calls = []
    fp8_remaps = []

    def mapper(name, **kwargs):
        mapping_calls.append(name)
        return "org/resolved-unsloth-bnb-4bit"

    scope = dict(
        fast_inference = False,
        model_name = "org/requested",
        use_exact_model_name = exact,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        load_in_fp8 = False,
        token = None,
        trust_remote_code = False,
        get_model_name = mapper,
        ALLOW_PREQUANTIZED_MODELS = prequant,
        _strip_unsloth_bnb_4bit_suffix = lambda name: name.removesuffix("-unsloth-bnb-4bit"),
        _prefer_legacy_lowercase_cache = lambda name, *a: name,
        on_model_resolved = reports.append,
        bf16_repo_loads_16bit = bf16_repo_loads_16bit,
        # #22579: the mapper block reports a swapped FP8 checkpoint. Its wording is tested in
        # tests/test_fp8_checkpoint_remap_warning.py; here only the call, and these names are not FP8.
        warn_fp8_checkpoint_remapped = lambda old, new, fp8: fp8_remaps.append((old, fp8)) and False,
        os = os,
        kwargs = {},
        revision = None,
        quantization_config = None,
    )
    _run(function.body[start:end], scope)
    expected = (
        "org/requested"
        if exact
        else "org/resolved-unsloth-bnb-4bit"
        if prequant
        else "org/resolved"
    )
    assert reports == [expected]
    assert scope["model_name"] == expected
    assert mapping_calls == ([] if exact else ["org/requested"])
    # Wherever the mapper runs, the FP8 remap check sees the requested name and the caller's load_in_fp8.
    assert fp8_remaps == ([] if exact else [("org/requested", False)])


@pytest.mark.parametrize("cls", ["FastLanguageModel", "FastModel"])
def test_adapter_base_resolution_updates_report_before_base_config_load(cls):
    function = _loader(cls)
    block = next(
        n for n in function.body if isinstance(n, ast.If) and ast.unparse(n.test) == "is_peft"
    )
    reports = []

    class Probed(Exception):
        pass

    def base_config(name, *args):
        assert reports == [name]
        raise Probed

    scope = dict(
        fast_inference = False,
        peft_config = SimpleNamespace(base_model_name_or_path = "org/base"),
        use_exact_model_name = False,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        load_in_fp8 = False,
        token = None,
        trust_remote_code = False,
        user_config = None,
        ALLOW_PREQUANTIZED_MODELS = True,
        USE_MODELSCOPE = False,
        get_model_name = lambda *a, **k: "org/base-unsloth-bnb-4bit",
        _adapter_base_is_mistral_format = lambda *a: False,
        _adapter_base_config = base_config,
        on_model_resolved = reports.append,
        bf16_repo_loads_16bit = bf16_repo_loads_16bit,
        functools = functools,
        os = os,
        kwargs = {},
        full_finetuning = False,
        text_only = False,
        adapter_fp8_source = None,
        # No load_in_fp8 here: the mapped name comes back as it is.
        _adapter_base_in_fp8 = lambda base, mapped, *a, **k: (mapped, None),
        _adapter_base_revision = lambda *a: None,
        _vllm_will_load_weights = lambda *a: False,
        is_vLLM_available = lambda: False,
    )
    with pytest.raises(Probed):
        _run(block.body, scope)
    assert reports == ["org/base-unsloth-bnb-4bit"]


def test_callback_is_consumed_by_loaders_and_forwarded_only_to_delegated_loader():
    for cls in ("FastLanguageModel", "FastModel"):
        function = _loader(cls)
        assert "on_model_resolved" in [a.arg for a in function.args.args + function.args.kwonlyargs]
        for call in (n for n in ast.walk(function) if isinstance(n, ast.Call)):
            if ast.unparse(call.func) == "FastModel.from_pretrained":
                assert any(k.arg == "on_model_resolved" for k in call.keywords)
            elif ast.unparse(call.func) in (
                "dispatch_model.from_pretrained",
                "FastBaseModel.from_pretrained",
            ):
                assert not any(k.arg == "on_model_resolved" for k in call.keywords)


def test_training_forwards_observer_through_each_loader_and_retry():
    path = ROOT / "studio/backend/core/training/trainer.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_model"
    )
    calls = [
        n
        for n in ast.walk(load)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func)
        in (
            "FastLanguageModel.from_pretrained",
            "FastModel.from_pretrained",
            "FastVisionModel.from_pretrained",
            "self.load_model",
        )
    ]
    assert len(calls) == 10
    for call in calls:
        assert any(
            k.arg == "on_model_resolved" and ast.unparse(k.value) == "on_model_resolved"
            for k in call.keywords
        )


@pytest.mark.parametrize("cls", ["FastLanguageModel", "FastModel"])
def test_stripped_prequant_base_can_use_the_legacy_lowercase_cache(cls):
    function = _loader(cls)
    start = next(
        i for i, n in enumerate(function.body) if ast.unparse(n) == "old_model_name = model_name"
    )
    end = next(
        i
        for i in range(start, len(function.body))
        if "USE_MODELSCOPE" in ast.unparse(function.body[i])
    )
    reports = []
    scope = dict(
        fast_inference = False,
        model_name = "Org/Requested",
        use_exact_model_name = False,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        load_in_fp8 = False,
        token = None,
        trust_remote_code = False,
        get_model_name = lambda name, **k: "Org/Resolved-unsloth-bnb-4bit",
        ALLOW_PREQUANTIZED_MODELS = False,
        _strip_unsloth_bnb_4bit_suffix = lambda name: name.removesuffix("-unsloth-bnb-4bit"),
        _prefer_legacy_lowercase_cache = lambda name, *a: name.lower(),
        on_model_resolved = reports.append,
        bf16_repo_loads_16bit = bf16_repo_loads_16bit,
        warn_fp8_checkpoint_remapped = lambda old, new, fp8: False,
        os = os,
        kwargs = {"local_files_only": True},
        revision = None,
        quantization_config = None,
    )
    _run(function.body[start:end], scope)
    assert reports == ["org/resolved"]
