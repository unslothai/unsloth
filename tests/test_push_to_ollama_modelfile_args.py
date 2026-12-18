# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""push_to_ollama must pass create_ollama_modelfile's current arguments, or it raises TypeError."""

import ast
import importlib.util
import os

import pytest

_TESTS = os.path.dirname(__file__)
_SAVE = os.path.join(_TESTS, os.pardir, "unsloth", "save.py")
_MAPPERS = os.path.join(_TESTS, os.pardir, "unsloth", "ollama_template_mappers.py")

MAPPED = "unsloth/llama-3-8b-Instruct"
UNMAPPED = "some/unmapped-model"


def _parse():
    with open(_SAVE, encoding = "utf-8") as f:
        source = f.read()
    return source, ast.parse(source)


def _extract(name):
    source, tree = _parse()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{name} not found in save.py")


def _params(name):
    """save.py's real parameter names, so a stub cannot drift away from them."""
    _, tree = _parse()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            args = node.args
            return [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    raise AssertionError(f"{name} not found in save.py")


def _mappers():
    """stdlib-only, so it loads without save.py's GPU import chain."""
    spec = importlib.util.spec_from_file_location("_ollama_mappers", _MAPPERS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(modelfile):
    """Exec push_to_ollama beside stubs that carry the REAL signatures of what it calls."""
    seen = {}

    def create_ollama_modelfile(tokenizer, base_model_name, model_location):
        seen["modelfile"] = (tokenizer, base_model_name, model_location)
        return modelfile

    def create_ollama_model(username, model_name, tag, modelfile_path):
        seen["model"] = (username, model_name, tag, modelfile_path)

    def push_to_ollama_hub(username, model_name, tag):
        seen["hub"] = (username, model_name, tag)

    namespace = {
        "create_ollama_modelfile": create_ollama_modelfile,
        "create_ollama_model": create_ollama_model,
        "push_to_ollama_hub": push_to_ollama_hub,
    }
    for name, stub in namespace.items():
        assert _params(name) == list(
            stub.__code__.co_varnames[: stub.__code__.co_argcount]
        ), f"the {name} stub no longer matches save.py; update it and this test's assertions"
    exec(compile(_extract("push_to_ollama"), "push_to_ollama", "exec"), namespace)
    return namespace["push_to_ollama"], seen


def _load_real():
    """Same, but the real create_ollama_modelfile and the real templates."""
    mappers = _mappers()
    calls = []
    namespace = {
        "OLLAMA_TEMPLATES": mappers.OLLAMA_TEMPLATES,
        "MODEL_TO_OLLAMA_TEMPLATE_MAPPER": mappers.MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
        "create_ollama_model": lambda **kw: calls.append(("create", kw)),
        "push_to_ollama_hub": lambda **kw: calls.append(("push", kw)),
    }
    for name in ("create_ollama_modelfile", "push_to_ollama"):
        exec(compile(_extract(name), name, "exec"), namespace)
    return namespace["push_to_ollama"], calls, mappers


class _Tokenizer:
    eos_token = "<|eot_id|>"


def test_push_to_ollama_reaches_create_ollama_modelfile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    push_to_ollama, seen = _load("FROM ./model.gguf\n")

    push_to_ollama(
        tokenizer = "TOKENIZER",
        base_model_name = MAPPED,
        gguf_location = "./model.gguf",
        username = "user",
        model_name = "my-model",
        tag = "latest",
    )

    assert seen["modelfile"] == ("TOKENIZER", MAPPED, "./model.gguf")
    assert seen["model"] == ("user", "my-model", "latest", "Modelfile_my-model")
    assert seen["hub"] == ("user", "my-model", "latest")
    assert (tmp_path / "Modelfile_my-model").read_text(encoding = "utf-8") == "FROM ./model.gguf\n"


def test_push_to_ollama_reports_a_missing_template(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    push_to_ollama, _ = _load(None)

    with pytest.raises(RuntimeError, match = "No Ollama template mapping"):
        push_to_ollama(
            tokenizer = "TOKENIZER",
            base_model_name = UNMAPPED,
            gguf_location = "./model.gguf",
            username = "user",
            model_name = "my-model",
            tag = "latest",
        )

    assert not (tmp_path / "Modelfile_my-model").exists()


def test_push_to_ollama_writes_a_real_modelfile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    push_to_ollama, calls, mappers = _load_real()
    assert mappers.MODEL_TO_OLLAMA_TEMPLATE_MAPPER.get(MAPPED), f"{MAPPED} left the mapper"

    push_to_ollama(
        tokenizer = _Tokenizer(),
        base_model_name = MAPPED,
        gguf_location = "./model.gguf",
        username = "user",
        model_name = "my-model",
        tag = "latest",
    )

    text = (tmp_path / "Modelfile_my-model").read_text(encoding = "utf-8")
    assert "FROM ./model.gguf" in text
    assert "__FILE_LOCATION__" not in text and "__EOS_TOKEN__" not in text
    assert [c[0] for c in calls] == ["create", "push"]
    assert calls[0][1]["modelfile_path"] == "Modelfile_my-model"


def test_push_to_ollama_rejects_an_unmapped_model_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    push_to_ollama, calls, mappers = _load_real()
    assert mappers.MODEL_TO_OLLAMA_TEMPLATE_MAPPER.get(UNMAPPED) is None

    with pytest.raises(RuntimeError, match = "No Ollama template mapping"):
        push_to_ollama(
            tokenizer = _Tokenizer(),
            base_model_name = UNMAPPED,
            gguf_location = "./model.gguf",
            username = "user",
            model_name = "my-model",
            tag = "latest",
        )

    assert not (tmp_path / "Modelfile_my-model").exists()
    assert calls == []


QWEN_RENDERERS = {
    "unsloth/Qwen3.5-0.8B": "qwen3.5",
    "unsloth/Qwen3.5-2B": "qwen3.5",
    "Qwen/Qwen3.5-9B": "qwen3.5",
    "unsloth/Qwen3.5-35B-A3B": "qwen3.5",
    "unsloth/Qwen3.6-27B": "qwen3.5",
    "Qwen/Qwen3.6-35B-A3B": "qwen3.5",
    "unsloth/Qwen4-35B-A3B": "qwen4",
    "qwen/qwen4-35b-a3b": "qwen4",
}


@pytest.mark.parametrize("base_model_name", sorted(QWEN_RENDERERS))
@pytest.mark.parametrize("model_location", ["model.gguf", "."])
def test_qwen35_qwen36_qwen4_get_a_modelfile(base_model_name, model_location):
    _, _, mappers = _load_real()
    namespace = {
        "OLLAMA_TEMPLATES": mappers.OLLAMA_TEMPLATES,
        "MODEL_TO_OLLAMA_TEMPLATE_MAPPER": mappers.MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
    }
    exec(compile(_extract("create_ollama_modelfile"), "create_ollama_modelfile", "exec"), namespace)
    tokenizer = _Tokenizer()
    tokenizer.eos_token = "<|im_end|>"

    modelfile = namespace["create_ollama_modelfile"](tokenizer, base_model_name, model_location)

    renderer = QWEN_RENDERERS[base_model_name]
    assert modelfile is not None
    lines = modelfile.splitlines()
    assert f"FROM {model_location}" in lines
    assert f"RENDERER {renderer}" in lines and f"PARSER {renderer}" in lines
    assert "TEMPLATE" not in modelfile


@pytest.mark.parametrize("base_model_name", sorted(QWEN_RENDERERS))
def test_push_to_ollama_accepts_qwen35_qwen36_qwen4(tmp_path, monkeypatch, base_model_name):
    monkeypatch.chdir(tmp_path)
    push_to_ollama, calls, _ = _load_real()

    push_to_ollama(
        tokenizer = _Tokenizer(),
        base_model_name = base_model_name,
        gguf_location = "./model.gguf",
        username = "user",
        model_name = "my-model",
        tag = "latest",
    )

    text = (tmp_path / "Modelfile_my-model").read_text(encoding = "utf-8")
    assert "FROM ./model.gguf" in text.splitlines()
    assert f"RENDERER {QWEN_RENDERERS[base_model_name]}" in text
    assert [c[0] for c in calls] == ["create", "push"]


# Ollama's library qwen3.8 uses its own renderer with the qwen3.5 parser; gemma4:12b uses the gemma4
# renderer; gpt-oss-safeguard uses the gpt-oss template blob (fa6710a93d78).
NEWER_MODELS = {
    "unsloth/Qwen3.8-27B": ("RENDERER qwen3.8", "PARSER qwen3.5"),
    "Qwen/Qwen3.8-27B": ("RENDERER qwen3.8", "PARSER qwen3.5"),
    "unsloth/gemma-4-12b-it": ("<|turn>model",),
    "google/gemma-4-12B-it": ("<|turn>model",),
    "unsloth/gemma-4-12b": ("<|turn>model",),
    "unsloth/gpt-oss-safeguard-20b": ("<|start|>assistant",),
    "openai/gpt-oss-safeguard-120b": ("<|start|>assistant",),
}


@pytest.mark.parametrize("base_model_name", sorted(NEWER_MODELS))
def test_qwen38_gemma4_12b_and_gpt_oss_safeguard_get_a_modelfile(base_model_name):
    _, _, mappers = _load_real()
    namespace = {
        "OLLAMA_TEMPLATES": mappers.OLLAMA_TEMPLATES,
        "MODEL_TO_OLLAMA_TEMPLATE_MAPPER": mappers.MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
    }
    exec(compile(_extract("create_ollama_modelfile"), "create_ollama_modelfile", "exec"), namespace)

    modelfile = namespace["create_ollama_modelfile"](_Tokenizer(), base_model_name, "model.gguf")

    assert modelfile is not None
    assert "FROM model.gguf" in modelfile.splitlines()
    for expected in NEWER_MODELS[base_model_name]:
        assert expected in modelfile
