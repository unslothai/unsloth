# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import __future__
import ast
import functools
import importlib.util
import inspect
import fnmatch
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


class DispatchReached(Exception):
    pass


def _mistral_format_names(tree):
    """Names loader.py imports from .mistral_format, and its own *mistral_format* helpers."""
    names = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "mistral_format":
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.FunctionDef) and "mistral_format" in node.name:
            names.add(node.name)
    return names


def _tiling_names(tree):
    """Names loader.py imports from ..tiling (tiled MLP), which these precision checks never reach."""
    return {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "tiling" and node.level == 2
        for alias in node.names
    }


# Sibling modules whose plain functions from_pretrained calls are run for real, not stubbed.
_LIFTED_MODULES = ("loader_utils", "mapper")


def _loader_utils_functions(
    tree,
    path,
    callers,
    module = "loader_utils",
):
    """Real definitions of the .<module> functions loader.py imports and `callers` call."""
    imported = {
        alias.asname or alias.name: alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == module
        for alias in node.names
    }
    used = {n.id for caller in callers for n in ast.walk(caller) if isinstance(n, ast.Name)}
    source = ast.parse((path.parent / f"{module}.py").read_text(encoding = "utf-8"))
    defs = {n.name: n for n in source.body if isinstance(n, ast.FunctionDef)}
    return [
        defs[imported[name]] for name in sorted(used & imported.keys()) if imported[name] in defs
    ]


def _real_function(path, name):
    """One self-contained function compiled from its module's source, so the fixture runs the real code without
    importing the module (unsloth.models._utils pulls in torch). Module-level literal constants the function
    reads (gguf_packed.GGUF_PACKED_KWARG) come with it, and so do globals built only from standard-library modules
    (gguf_packed._HUB_OPTIONS, a contextvars.ContextVar since #21326) together with those imports."""
    body = ast.parse(path.read_text(encoding = "utf-8")).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    reads = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    stdlib = _stdlib_imports(body)
    imports, constants = {}, []
    for n in body:
        if not (
            isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in reads
        ):
            continue
        if _is_literal(n.value):
            constants.append(n)
            continue
        refs = {r.id for r in ast.walk(n.value) if isinstance(r, ast.Name)}
        if refs and refs <= stdlib.keys():
            constants.append(n)
            imports.update((r, stdlib[r]) for r in refs)
    imports.update((r, stdlib[r]) for r in reads & stdlib.keys())
    namespace = {}
    module = ast.Module([*dict.fromkeys(imports.values()), *constants, node], type_ignores = [])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def _stdlib_imports(body):
    """Module-level `import x` / `from x import y` statements of standard-library modules, by bound name."""
    bound = {}
    for n in body:
        if isinstance(n, ast.Import):
            for alias in n.names:
                if alias.name.split(".")[0] in sys.stdlib_module_names:
                    bound[alias.asname or alias.name.split(".")[0]] = ast.Import(names = [alias])
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            if n.module.split(".")[0] in sys.stdlib_module_names:
                for alias in n.names:
                    bound[alias.asname or alias.name] = ast.ImportFrom(
                        module = n.module, names = [alias], level = 0
                    )
    for stmt in bound.values():
        ast.fix_missing_locations(stmt)
    return bound


def _is_literal(node):
    try:
        ast.literal_eval(node)
    except ValueError:
        return False
    return True


def _gguf_load_module(path):
    spec = importlib.util.spec_from_file_location("_unsloth_gguf_load_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stdlib_sibling_names(node, models_dir):
    """What `node` imports from a module or package beside loader.py that needs only the standard library, loaded for
    real; nothing for any other import."""
    if not (isinstance(node, ast.ImportFrom) and node.level == 1 and node.module):
        return {}
    base = models_dir / node.module.replace(".", "/")
    source = next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.exists()), None)
    if source is None:
        return {}
    roots = set()
    for top in ast.parse(source.read_text("utf-8")).body:
        if isinstance(top, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in top.names)
        elif isinstance(top, ast.ImportFrom):
            roots.add(top.module.split(".")[0] if top.level == 0 and top.module else ".")
    if not roots <= set(sys.stdlib_module_names):
        return {}
    spec = importlib.util.spec_from_file_location(f"_unsloth_{node.module}_for_tests", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        alias.asname or alias.name: getattr(module, alias.name)
        for alias in node.names
        if hasattr(module, alias.name)
    }


def _stdlib_sibling_imports(tree, models_dir):
    """loader.py's module-level imports of such siblings: a helper moved out of loader.py into one (#23752 moved
    _fold_rope_parameters) keeps working."""
    found = {}
    for node in tree.body:
        found.update(_stdlib_sibling_names(node, models_dir))
    return found


def _module_definitions(tree):
    """loader.py's own top-level functions and literal constants, by name."""
    defined = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            defined[node.name] = node
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                ast.literal_eval(node.value)
            except ValueError:
                continue
            defined[node.targets[0].id] = node
    return defined


def _closure(roots, defined):
    """Every definition in `defined` the roots reach by name, transitively, in source order."""
    wanted, pending = set(), list(roots)
    while pending:
        for node in ast.walk(pending.pop()):
            if isinstance(node, ast.Name) and node.id in defined and node.id not in wanted:
                wanted.add(node.id)
                pending.append(defined[node.id])
    return [node for name, node in defined.items() if name in wanted]


def _no_gguf_file_dense_switch(model_name, kwargs, **_):
    assert not kwargs.get(
        "gguf_file"
    ), "a gguf_file case needs the real gguf_dense_load_goes_packed"
    return False


def _no_packed_gguf_offload(model_name, kwargs, **_):
    assert not (
        kwargs.get("gguf_file") and kwargs.get("gguf_packed")
    ), "a packed gguf_file case needs the real gguf_packed_offload_default"
    return False


def _released_inkling2_repos():
    """inkling2_default_load._INKLING2_RELEASED's keys, read from source: the module imports torch-backed helpers."""
    path = Path(__file__).resolve().parents[1] / "unsloth/models/inkling2_default_load.py"
    for node in ast.parse(path.read_text(encoding = "utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_INKLING2_RELEASED"
        ):
            return set(ast.literal_eval(node.value))
    raise AssertionError("_INKLING2_RELEASED moved out of inkling2_default_load.py")


def _not_inkling2_default_load(
    model_name,
    load_in_4bit,
    load_in_16bit = False,
    **_,
):
    # #21689: the default precision pick changes only a released Inkling 2 repo; every other model keeps its flags.
    key = str(model_name).strip().rstrip("/").lower()
    assert key not in _released_inkling2_repos(), "an Inkling 2 case needs the real resolver"
    return load_in_4bit, load_in_16bit


@pytest.fixture
def loader():
    path = Path(__file__).resolve().parents[1] / "unsloth/models/loader.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FastLanguageModel"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained"
    )
    method.decorator_list = []
    captured = {"config_calls": 0}

    def dispatch(**kwargs):
        captured["dispatch"] = kwargs
        raise DispatchReached()

    def config(*args, **kwargs):
        captured["config_calls"] += 1
        return SimpleNamespace(model_type = "llama", rope_scaling = None)

    def no_adapter(*args, **kwargs):
        raise ValueError("No adapter")

    env = dict(
        os = os,
        functools = functools,
        DEFAULT_DEVICE_MAP = "sequential",
        OFFLOAD_EMBEDDING_AUTO = "auto",
        torch = SimpleNamespace(
            float16 = "float16", bfloat16 = "bfloat16", float32 = "float32", dtype = type(None)
        ),
        _requested_float32 = lambda dtype: False,
        hf_login = lambda token: token,
        requested_device_map = lambda device: device,
        deepspeed_zero3_device_map = lambda device: device,
        is_automatic_device_map = lambda device: isinstance(device, str),
        prepare_device_map = lambda: ("sequential", False),
        ALLOW_BITSANDBYTES = True,
        ALLOW_PREQUANTIZED_MODELS = True,
        USE_MODELSCOPE = False,
        logger = SimpleNamespace(warning_once = lambda *args, **kwargs: None),
        SUPPORTS_LLAMA32 = True,
        get_model_name = lambda name, **kwargs: name,
        _revision_for_resolved_repo = lambda revision, *args: revision,
        AutoConfig = SimpleNamespace(from_pretrained = config),
        PeftConfig = SimpleNamespace(from_pretrained = no_adapter),
        # No load scope here, so every probe reaches its loader, as _memo_config_probe does outside one.
        _memo_config_probe = lambda loader, name, **kwargs: loader(name, **kwargs),
        get_transformers_model_type = lambda *args, **kwargs: ["llama"],
        FastLlamaModel = SimpleNamespace(from_pretrained = dispatch),
        apply_unsloth_gradient_checkpointing = lambda value, *args: value,
        _resolve_checkpoint_tokenizer_name = lambda *args: None,
        patch_compiling_bitsandbytes = lambda: None,
        _get_dtype = lambda dtype: dtype,
        _revision_for_tokenizer_repo = lambda *args: None,
        _raise_if_modeling_ignores_config = lambda *args: None,
        raise_if_fast_inference_under_fsdp2 = lambda fast_inference: None,
        _vllm_will_load_weights = lambda *args: False,
        _refuse_network_share_raw_adapter_base = lambda *args, **kwargs: None,
        _resolved_revision = lambda model_name, revision, *args, **kwargs: revision,
        _probed_adapter_commit = lambda adapter_name, revision, *args: revision,
        # #19464: from_pretrained starts every load with a backend switch that needs a real torch.
        _unsloth_load_begins = lambda: None,
        # #19889: the real helper. No case passes gguf_file, so it returns the 4bit / 8bit flags unchanged.
        gguf_drop_bitsandbytes = _real_function(path.parent / "_utils.py", "gguf_drop_bitsandbytes"),
        # #20096: every fixture runs with the native bitsandbytes, never the NF4 stand-in, so no load is refused for
        # int8 and vLLM is never steered away from a bitsandbytes model.
        bnb_shim_refuse_int8 = lambda load_in_8bit: None,
        bnb_shim_vllm_blocked = lambda *args, **kwargs: False,
        # #20022: the real check. No case passes gguf_packed, so it pops nothing and answers False.
        check_gguf_packed_request = _real_function(
            path.parent / "gguf_packed.py", "check_gguf_packed_request"
        ),
        # #21593: the host-RAM switch to packed returns False without a gguf_file, and no case passes one.
        gguf_dense_load_goes_packed = _no_gguf_file_dense_switch,
        # #22330: only a packed GGUF load picks offload_layers = "auto" here, and no case passes one.
        gguf_packed_offload_default = _no_packed_gguf_offload,
        resolve_inkling2_default_load = _not_inkling2_default_load,
        resolve_inkling2_nf4_experts_only = _not_inkling2_default_load,
        inkling2_resolver_target = lambda model_name, revision = None, **kwargs: (
            model_name,
            revision,
        ),
        # Only a packed Inkling 2 pick re-pins the map, and the resolver above never picks.
        inkling2_default_load_device_map = lambda device_map: device_map,
        # #23655: no case enables on-the-fly FP4, so offload requests never route through FastModel.
        onthefly_fp4_active = lambda: None,
    )
    # #19947: from_pretrained imports its GGUF checks from unsloth/_gguf_load.py. That module needs only the stdlib,
    # so the fixture loads all of it (helpers added there later included) instead of stubbing one name at a time.
    for name, value in vars(_gguf_load_module(path.parent.parent / "_gguf_load.py")).items():
        if callable(value) and not name.startswith("__"):
            env.setdefault(name, value)
    # Also only the stdlib; loader_utils' _adapter_fp8_source reads its names.
    for name, value in vars(_gguf_load_module(path.parent.parent / "_fp8_adapter.py")).items():
        if not name.startswith("__"):
            env.setdefault(name, value)
    # No fixture is Mistral-format: stub each loader.py helper deciding that, new ones included.
    for name in _mistral_format_names(tree):
        env.setdefault(name, RuntimeError if name[0].isupper() else (lambda *args, **kwargs: False))
    for name in _tiling_names(tree):
        env.setdefault(name, lambda *args, **kwargs: None)
    # Real helpers loader.py imports from standard-library-only siblings (_rope_scaling, ...); every stub above wins.
    for name, value in _stdlib_sibling_imports(tree, path.parent).items():
        env.setdefault(name, value)
    # Real loader_utils helpers (e.g. the fp8 dequantize check from #14516) where no stub is given.
    env.setdefault("inspect", inspect)
    flags = __future__.annotations.compiler_flag  # annotations such as Union stay unevaluated
    # .mapper too: from_pretrained calls mapper.bf16_repo_loads_16bit since #18061.
    # Every loader.py helper from_pretrained reaches and no stub above replaces, new ones included
    # (a fixed list missed _agree_fast_inference_across_ranks from #15390).
    defined = {name: node for name, node in _module_definitions(tree).items() if name not in env}
    helpers = _closure([method], defined)
    for module in _LIFTED_MODULES:
        lifted = _loader_utils_functions(tree, path, [method, *helpers], module)
        real = [n for n in lifted if n.name not in env]
        source = str(path.parent / f"{module}.py")
        real = [
            ast.fix_missing_locations(_RelativeImports(env, path.parent).visit(n)) for n in real
        ]
        exec(compile(ast.Module(body = real, type_ignores = []), source, "exec", flags = flags), env)
    for node in helpers:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    # Relative imports inside from_pretrained cannot run here (no package context): a stubbed name
    # is read from env instead, a sibling of standard library only is loaded for real, and any other one fails by
    # name if a test reaches it.
    ast.fix_missing_locations(_RelativeImports(env, path.parent).visit(method))
    exec(compile(ast.Module(body = [*helpers, method], type_ignores = []), str(path), "exec"), env)
    return env, captured


class _RelativeImports(ast.NodeTransformer):
    def __init__(self, env, models_dir):
        self.env, self.models_dir = env, models_dir

    def visit_ImportFrom(self, node):
        if not node.level:
            return node
        if any((a.asname or a.name) not in self.env for a in node.names):
            for name, value in _stdlib_sibling_names(node, self.models_dir).items():
                self.env.setdefault(name, value)
        missing = [a.name for a in node.names if (a.asname or a.name) not in self.env]
        if not missing:
            return ast.copy_location(ast.Pass(), node)
        message = f"from_pretrained reached `from {'.' * node.level}{node.module or ''} import {', '.join(missing)}`: stub it in the loader fixture"
        return ast.copy_location(
            ast.Raise(
                exc = ast.Call(ast.Name("AssertionError", ast.Load()), [ast.Constant(message)], []),
                cause = None,
            ),
            node,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"load_in_16bit": True},
        {"load_in_4bit": True, "load_in_16bit": True},
        {"load_in_16bit": True, "quantization_config": {"load_in_4bit": True}},
        {"load_in_fp8": True},
    ],
)
def test_conflicts_fail_before_model_loading(loader, kwargs):
    env, captured = loader
    with pytest.raises(RuntimeError, match = "Can only load in"):
        env["from_pretrained"](**kwargs)
    assert "dispatch" not in captured


@pytest.mark.parametrize(
    "kwargs, allow_bnb, expected_4bit",
    [
        ({}, True, True),
        ({"load_in_4bit": False, "load_in_16bit": True}, True, False),
        ({"model_name": "example/model-bf16", "load_in_16bit": True}, True, False),
        ({"load_in_16bit": True}, False, False),
        ({"load_in_16bit": True, "quantization_config": {"quant_method": "awq"}}, True, False),
    ],
)
def test_valid_precision_and_existing_overrides(loader, kwargs, allow_bnb, expected_4bit):
    env, captured = loader
    env["ALLOW_BITSANDBYTES"] = allow_bnb
    with pytest.raises(DispatchReached):
        env["from_pretrained"](**kwargs)
    assert captured["dispatch"]["load_in_4bit"] is expected_4bit
    if "quantization_config" in kwargs:
        assert captured["dispatch"]["quantization_config"] == kwargs["quantization_config"]


@pytest.mark.parametrize("base_name, expected", [("owner/base-bf16", False), ("owner/base", None)])
def test_adapter_base_precision_is_resolved_before_validation(loader, base_name, expected):
    env, captured = loader

    def config(name, **kwargs):
        if name == "owner/adapter":
            raise ValueError("Adapter has no model config")
        return SimpleNamespace(model_type = "llama", rope_scaling = None)

    env["AutoConfig"] = SimpleNamespace(from_pretrained = config)
    env["PeftConfig"] = SimpleNamespace(
        from_pretrained = lambda *a, **k: SimpleNamespace(base_model_name_or_path = base_name)
    )
    if expected is None:
        with pytest.raises(RuntimeError, match = "Can only load in"):
            env["from_pretrained"](model_name = "owner/adapter", load_in_16bit = True)
        assert "dispatch" not in captured
    else:
        with pytest.raises(DispatchReached):
            env["from_pretrained"](model_name = "owner/adapter", load_in_16bit = True)
        assert captured["dispatch"]["model_name"] == base_name
        assert captured["dispatch"]["load_in_4bit"] is expected


@pytest.fixture
def modelscope_snapshot(monkeypatch, tmp_path):
    cache = tmp_path / "modelscope-cache"
    cache.mkdir()
    downloaded = []
    calls = []

    def snapshot_download(name, allow_file_pattern = None):
        calls.append((name, allow_file_pattern))
        if name.startswith("hf-only/"):
            raise ValueError(f"{name} is not on ModelScope")
        snapshot = cache / name.replace("/", "--")
        snapshot.mkdir(exist_ok = True)
        for filename in (
            "config.json",
            "adapter_config.json",
            "configuration_custom.py",
            "model.safetensors",
        ):
            if allow_file_pattern is None or any(
                fnmatch.fnmatch(filename, pattern) for pattern in allow_file_pattern
            ):
                (snapshot / filename).write_text("test fixture")
                downloaded.append(filename)
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules, "modelscope", SimpleNamespace(snapshot_download = snapshot_download)
    )
    return cache, downloaded, calls


def use_modelscope_adapter(env, cache, base_name):
    def config(name, **kwargs):
        if name == str(cache / "owner--model"):
            raise ValueError("Adapter has no model config")
        return SimpleNamespace(model_type = "llama", rope_scaling = None)

    env["AutoConfig"] = SimpleNamespace(from_pretrained = config)
    env["PeftConfig"] = SimpleNamespace(
        from_pretrained = lambda *a, **k: SimpleNamespace(base_model_name_or_path = base_name)
    )


@pytest.mark.parametrize(
    "kwargs, adapter_base",
    [
        ({"load_in_16bit": True}, None),
        ({"load_in_4bit": True, "load_in_16bit": True}, None),
        ({"load_in_16bit": True, "quantization_config": {"load_in_4bit": True}}, None),
        ({"load_in_16bit": True}, "owner/base"),
    ],
)
def test_modelscope_conflicts_do_not_download_weights(
    loader, modelscope_snapshot, kwargs, adapter_base
):
    env, captured = loader
    cache, downloaded, calls = modelscope_snapshot
    env["USE_MODELSCOPE"] = True
    if adapter_base:
        use_modelscope_adapter(env, cache, adapter_base)

    with pytest.raises(RuntimeError, match = "Can only load in"):
        env["from_pretrained"](model_name = "owner/model", **kwargs)

    assert "dispatch" not in captured
    assert "model.safetensors" not in downloaded
    assert "config.json" in downloaded
    assert "adapter_config.json" in downloaded
    assert "configuration_custom.py" in downloaded
    assert len(calls) == 1


def test_modelscope_adapter_with_network_share_base_is_refused(
    loader, modelscope_snapshot, monkeypatch
):
    env, captured = loader
    cache, _, _ = modelscope_snapshot
    env["USE_MODELSCOPE"] = True
    use_modelscope_adapter(env, cache, r"\\evil.example\share\model")
    monkeypatch.setitem(sys.modules, "unsloth_zoo", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "unsloth_zoo.vision_utils",
        SimpleNamespace(_is_network_share = lambda path: path.startswith("\\\\")),
    )

    with pytest.raises(ValueError, match = "network share"):
        env["from_pretrained"](model_name = "owner/model", load_in_4bit = False)
    assert "dispatch" not in captured


@pytest.mark.parametrize(
    "kwargs, adapter_base, expected_4bit",
    [
        ({}, None, True),
        ({"load_in_4bit": False, "load_in_16bit": True}, None, False),
        ({"load_in_16bit": True}, "owner/base-bf16", False),
    ],
)
def test_modelscope_valid_loads_download_weights(
    loader, modelscope_snapshot, kwargs, adapter_base, expected_4bit
):
    env, captured = loader
    cache, downloaded, calls = modelscope_snapshot
    env["USE_MODELSCOPE"] = True
    if adapter_base:
        use_modelscope_adapter(env, cache, adapter_base)

    with pytest.raises(DispatchReached):
        env["from_pretrained"](model_name = "owner/model", **kwargs)

    assert "model.safetensors" in downloaded
    # An adapter's base is fetched from ModelScope as well (#3726).
    loaded = adapter_base or "owner/model"
    assert captured["dispatch"]["model_name"] == str(cache / loaded.replace("/", "--"))
    assert captured["dispatch"]["load_in_4bit"] is expected_4bit
    assert calls[-1] == ("owner/model", None)
    assert (loaded, None) in calls


def test_modelscope_adapter_base_missing_there_loads_from_the_hub(loader, modelscope_snapshot):
    """#3726: an adapter on ModelScope whose base is only on the Hub still loads that base by repo id."""
    env, captured = loader
    cache, downloaded, calls = modelscope_snapshot
    env["USE_MODELSCOPE"] = True
    use_modelscope_adapter(env, cache, "hf-only/base")

    with pytest.raises(DispatchReached):
        env["from_pretrained"](model_name = "owner/model", load_in_4bit = False, load_in_16bit = True)

    assert captured["dispatch"]["model_name"] == "hf-only/base"
    assert ("hf-only/base", None) in calls


def test_the_real_gguf_packed_check_runs_at_the_entry_point(loader):
    """The fixture binds the real check_gguf_packed_request, so a packed request without a file is refused
    before any config probe or dispatch, as it is for users."""
    env, captured = loader
    with pytest.raises(ValueError, match = "gguf_file"):
        env["from_pretrained"](gguf_packed = True)
    assert captured["config_calls"] == 0
    assert "dispatch" not in captured
