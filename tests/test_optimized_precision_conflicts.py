# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import __future__
import ast
import contextlib
import copy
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
    names = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "mistral_format":
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.FunctionDef) and "mistral_format" in node.name:
            names.add(node.name)
    return names


def _tiling_names(tree):
    return {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "tiling" and node.level == 2
        for alias in node.names
    }


def _module_source(node, folder):
    """The file that a relative `from ... import` reads, for a module in `folder`."""
    if not (isinstance(node, ast.ImportFrom) and node.level and node.module):
        return None
    base = [folder, *folder.parents][node.level - 1] / node.module.replace(".", "/")
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.exists()), None)


@functools.lru_cache(maxsize = None)
def _parsed(source):
    """(functions and literal constants, imports) of a file, by name."""
    tree = ast.parse(source.read_text(encoding = "utf-8"))
    imports = {
        alias.asname or alias.name.split(".")[0]: (node, alias)
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    return _module_definitions(tree), imports


class _Names(dict):
    """Globals of functions copied out of `source`. A name is copied when it is first read, from its own file: a new
    helper or import needs no edit here. The names of `stubs` win everywhere."""

    def __init__(
        self,
        source,
        stubs = None,
    ):
        super().__init__(__name__ = "copied_" + source.stem)
        self.source, self.stubs, self.copied = source, self if stubs is None else stubs, set()

    def __missing__(self, name):
        stubs = self.stubs
        if stubs is not self and name in stubs and name not in stubs.copied:
            return stubs[name]
        definitions, imports = _parsed(self.source)
        if name in definitions:
            node = copy.deepcopy(definitions[name])
            if isinstance(node, ast.FunctionDef):
                if stubs is self:
                    node.decorator_list = []
                _RelativeImports(stubs, self.source.parent).visit(node)
            self._run(node)
        elif name in imports:
            node, alias = imports[name]
            other = _module_source(node, self.source.parent)
            if other is not None:
                self[name] = _Names(other, stubs)[alias.name]
            elif (getattr(node, "module", None) or alias.name).split(".")[
                0
            ] in sys.stdlib_module_names:
                one = copy.copy(node)
                one.names = [alias]
                self._run(one)
            else:
                raise AssertionError(
                    f"{self.source.name} reads {name}: stub it in the loader fixture"
                )
        else:
            raise KeyError(name)  # a builtin
        self.copied.add(name)
        return self[name]

    def _run(self, node):
        module = ast.fix_missing_locations(ast.Module([node], []))
        flags = __future__.annotations.compiler_flag
        exec(compile(module, str(self.source), "exec", flags = flags), self)


def _real_function(path, name):
    """Compile one function from source, since importing its module may pull in torch."""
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
    if not (isinstance(node, ast.ImportFrom) and node.level in (1, 2) and node.module):
        return {}
    folder = models_dir if node.level == 1 else models_dir.parent
    base = folder / node.module.replace(".", "/")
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
    found = {}
    for node in tree.body:
        found.update(_stdlib_sibling_names(node, models_dir))
    return found


def _module_definitions(tree):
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
    """Read from source: the module imports torch-backed helpers."""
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
    # #21689: the default precision pick changes only a released Inkling 2 repo.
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

    env = _Names(path)
    env.update(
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
        # No load scope, so every probe reaches its loader.
        _memo_config_probe = lambda loader, name, **kwargs: loader(name, **kwargs),
        get_transformers_model_type = lambda *args, **kwargs: ["llama"],
        FastLlamaModel = SimpleNamespace(from_pretrained = dispatch),
        _loads_a_lora = contextlib.nullcontext,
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
        # #19889: the real helper returns the 4bit / 8bit flags unchanged without gguf_file.
        gguf_drop_bitsandbytes = _real_function(path.parent / "_utils.py", "gguf_drop_bitsandbytes"),
        # #20096: fixtures run with native bitsandbytes, never the NF4 stand-in.
        bnb_shim_refuse_int8 = lambda load_in_8bit: None,
        bnb_shim_vllm_blocked = lambda *args, **kwargs: False,
        check_gguf_packed_request = _real_function(
            path.parent / "gguf_packed.py", "check_gguf_packed_request"
        ),
        gguf_dense_load_goes_packed = _no_gguf_file_dense_switch,
        gguf_packed_offload_default = _no_packed_gguf_offload,
        resolve_inkling2_default_load = _not_inkling2_default_load,
        resolve_inkling2_nf4_experts_only = _not_inkling2_default_load,
        inkling2_resolver_target = lambda model_name, revision = None, **kwargs: (
            model_name,
            revision,
        ),
        # Only a packed Inkling 2 pick re-pins the map.
        inkling2_default_load_device_map = lambda device_map: device_map,
        onthefly_fp4_active = lambda: None,
    )
    # #19947: load all of the stdlib-only _gguf_load.py, so later helpers are included.
    for name, value in vars(_gguf_load_module(path.parent.parent / "_gguf_load.py")).items():
        if callable(value) and not name.startswith("__"):
            env.setdefault(name, value)
    # Also stdlib only; loader_utils' _adapter_fp8_source reads its names.
    for name, value in vars(_gguf_load_module(path.parent.parent / "_fp8_adapter.py")).items():
        if not name.startswith("__"):
            env.setdefault(name, value)
    for name in _mistral_format_names(tree):
        env.setdefault(name, RuntimeError if name[0].isupper() else (lambda *args, **kwargs: False))
    for name in _tiling_names(tree):
        env.setdefault(name, lambda *args, **kwargs: None)
    # Real helpers from stdlib-only siblings; every stub above wins.
    for name, value in _stdlib_sibling_imports(tree, path.parent).items():
        env.setdefault(name, value)
    # Relative imports fail here without a package context.
    _RelativeImports(env, path.parent).visit(method)
    env._run(method)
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


def test_an_import_inside_a_copied_function_finds_a_helper_one_folder_up():
    path = Path(__file__).resolve().parents[1] / "unsloth/models/loader.py"
    source = "def f():\n    from ..nccl_env import default_group_made_here\n    return default_group_made_here"
    function = ast.parse(source).body[0]
    env = _Names(path)
    _RelativeImports(env, path.parent).visit(function)
    env._run(function)
    assert env["f"]().__name__ == "default_group_made_here"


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
    assert all(patterns is not None for _, patterns in calls)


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
    env, captured = loader
    cache, downloaded, calls = modelscope_snapshot
    env["USE_MODELSCOPE"] = True
    use_modelscope_adapter(env, cache, "hf-only/base")

    with pytest.raises(DispatchReached):
        env["from_pretrained"](model_name = "owner/model", load_in_4bit = False, load_in_16bit = True)

    assert captured["dispatch"]["model_name"] == "hf-only/base"
    assert ("hf-only/base", None) in calls


def test_the_real_gguf_packed_check_runs_at_the_entry_point(loader):
    env, captured = loader
    with pytest.raises(ValueError, match = "gguf_file"):
        env["from_pretrained"](gguf_packed = True)
    assert captured["config_calls"] == 0
    assert "dispatch" not in captured
