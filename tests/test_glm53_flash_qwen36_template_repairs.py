# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""At load, GLM-5.3-Flash and Qwen3.6 get what the template of their maker writes. Hub files are pinned by commit."""

import pytest

from unsloth._chat_template_repairs import repaired_model_template, repaired_prompt_template


GLM = "unsloth/GLM-5.3-Flash"
QWEN = "unsloth/Qwen3.6-27B"
PINNED = {
    "glm wrong": ("zai-org/GLM-5.3-Flash", "c5b82b63e37b10546e7ac2eae571fd8d099ae898"),
    "glm right": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"),
    "qwen wrong": ("unsloth/Qwen3.6-27B", "c7d3d676ae77b6ae969f875aec68ed2daad7118c"),
    "qwen3.5": ("unsloth/Qwen3.5-27B", "68443620da0c3847c1ba5042b5dcf1e78c42bfba"),
    "qwen right": ("Qwen/Qwen3.6-27B", "8f33b98937c6031bb49e713dee3e8e185aafd26f"),
}
PICTURE, TEXT = {"type": "image"}, {"type": "text", "text": "Q"}
THINKS = [
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
    {"role": "user", "content": "Q2"},
    {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
]
CALL = {
    "name": "f",
    "arguments": {"a": True, "b": None, "c": 1.5, "d": "True", "e": [1, None], "f": {"g": False}},
}
CALLS = [
    {"role": "user", "content": "Q"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "type": "function", "function": CALL}],
    },
    {"role": "tool", "tool_call_id": "1", "name": "f", "content": "R"},
]


def _results(*ids, calls = ("1", "2")):
    """Tool calls without text, as OpenAI writes them, and one result per id."""
    call = {"type": "function", "function": CALL}
    return [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": i, **call} for i in calls]},
        *({"role": "tool", "tool_call_id": i, "content": f"R{n}"} for n, i in enumerate(ids)),
    ]


TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def _template(name):
    from huggingface_hub import hf_hub_download

    repo, commit = PINNED[name]
    try:
        path = hf_hub_download(repo, "chat_template.jinja", revision = commit)
    except Exception as e:
        pytest.skip(f"{repo} unavailable: {e}")
    with open(path, encoding = "utf-8") as file:
        return file.read()


def _render(
    template,
    messages,
    tools = None,
):
    from transformers.utils.chat_template_utils import render_jinja_template
    return render_jinja_template([messages], tools = tools, chat_template = template)[0][0]


@pytest.mark.parametrize(
    "messages, tools, was_wrong",
    [
        ([{"role": "user", "content": [PICTURE, TEXT]}], None, True),
        ([{"role": "user", "content": [PICTURE, TEXT, PICTURE, TEXT]}], None, True),
        ([{"role": "user", "content": [{"type": "video"}, {"type": "audio"}, TEXT]}], None, True),
        (THINKS, None, True),
        (CALLS, TOOLS, False),
        (THINKS[:2], None, False),
        (_results("2", "1"), TOOLS, True),
        (_results("1", "unknown"), TOOLS, True),
        (_results("1", "1", calls = ("1", "1")), TOOLS, True),
    ],
    ids = [
        "picture",
        "two pictures",
        "video and audio",
        "earlier reasoning",
        "tool call",
        "text",
        "results in another order",
        "result with an unknown id",
        "calls with one id",
    ],
)
def test_glm53_flash_renders_like_its_maker(messages, tools, was_wrong):
    wrong, right = _template("glm wrong"), _template("glm right")
    repaired = repaired_model_template(wrong, GLM)
    assert _render(repaired, messages, tools) == _render(right, messages, tools)
    assert (_render(wrong, messages, tools) != _render(right, messages, tools)) == was_wrong
    assert repaired_model_template(repaired, GLM) == repaired
    assert repaired_model_template(right, GLM) == right


def test_glm_models_without_eyes_keep_their_reminder():
    wrong = _template("glm wrong")
    assert repaired_model_template(wrong, "unsloth/GLM-5.3") == wrong


def test_qwen36_tool_calls_write_json():
    wrong, right = _template("qwen wrong"), _template("qwen right")
    repaired = repaired_model_template(wrong, QWEN)
    # Studio launches a GGUF with this one.
    assert repaired_prompt_template(wrong) == repaired != wrong
    assert _render(repaired, CALLS, TOOLS) == _render(right, CALLS, TOOLS)
    assert "<parameter=a>\ntrue\n" in _render(repaired, CALLS, TOOLS)
    assert _render(repaired, THINKS) == _render(wrong, THINKS)
    assert repaired_model_template(right, QWEN) == right


def test_qwen35_and_ornith_write_python_values_as_trained():
    # Our Ornith files hold our Qwen3.6 template without its indentation.
    ornith = "\n".join(line.strip() for line in _template("qwen wrong").splitlines())
    for template, name in (
        (_template("qwen3.5"), "unsloth/Qwen3.5-27B"),
        (ornith, "unsloth/Ornith-1.0-9B"),
    ):
        assert repaired_model_template(template, name) == template
        assert "<parameter=a>\nTrue\n" in _render(template, CALLS, TOOLS)


def test_a_processor_is_repaired_by_the_name_of_its_tokenizer():
    from types import SimpleNamespace

    # A Mac has no PEFT.
    tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

    wrong = _template("glm wrong")
    inner = SimpleNamespace(chat_template = wrong, name_or_path = GLM)
    processor = SimpleNamespace(chat_template = wrong, tokenizer = inner)
    tokenizer_utils._repair_chat_template(processor)
    assert processor.chat_template == inner.chat_template != wrong


@pytest.fixture
def lora_folder(tmp_path):
    folder = tmp_path / "GLM-5.3-Flash_1767225600"
    folder.mkdir()
    (folder / "adapter_config.json").write_text("{}")
    return str(folder)


def test_a_saved_lora_keeps_how_it_learned_earlier_reasoning(lora_folder):
    wrong, right = _template("glm wrong"), _template("glm right")
    turns = [*THINKS, {"role": "user", "content": "Q3"}]
    lora, hub = repaired_model_template(wrong, lora_folder), repaired_model_template(wrong, GLM)
    assert _render(lora, turns) == _render(wrong, turns) != _render(right, turns)
    assert _render(hub, turns) == _render(right, turns)
    picture = [{"role": "user", "content": [PICTURE, TEXT]}]
    for messages, tools in ((picture, None), (_results("1", "unknown"), TOOLS)):
        assert _render(lora, messages, tools) == _render(right, messages, tools)


def test_a_mac_lora_is_recognised_by_its_base(tmp_path):
    """There its tokenizer has the name of the base, whatever the folder of the LoRA is called."""
    from types import SimpleNamespace

    from unsloth._chat_template_repairs import repair_mlx_tokenizer

    (tmp_path / "adapter_config.json").write_text("{}")
    think = "{%- if loop.last or (not loop.last and reasoning_content) %}"
    qwen = SimpleNamespace(chat_template = think, name_or_path = "unsloth/Qwen3-4B-Instruct-2507")
    repair_mlx_tokenizer(None, qwen, str(tmp_path))
    assert qwen.chat_template == "{%- if reasoning_content %}"

    wrong = _template("glm wrong")
    for loaded in (str(tmp_path), "someone/my-lora"):
        glm = SimpleNamespace(chat_template = wrong, name_or_path = GLM)
        repair_mlx_tokenizer(None, glm, loaded)
        assert _render(glm.chat_template, THINKS) == _render(wrong, THINKS)
        picture = [{"role": "user", "content": [PICTURE, TEXT]}]
        assert _render(glm.chat_template, picture) == _render(_template("glm right"), picture)


def test_a_lora_on_the_tokenizer_of_its_base_keeps_how_it_learned():
    """A LoRA saved without its tokenizer gets the one of the base, and a Hub name is no folder to look into."""
    from types import SimpleNamespace

    from unsloth._chat_template_repairs import repair_mlx_tokenizer

    wrong, right = _template("glm wrong"), _template("glm right")
    for name in (GLM, "someone/GLM-5.3-Flash-lora"):
        for lora in ("LoRALinear", "DoRALinear", None):
            modules = [("q_proj", type(lora or "Linear", (), {})())]
            mac = SimpleNamespace(chat_template = wrong, name_or_path = GLM)
            repair_mlx_tokenizer(SimpleNamespace(named_modules = lambda: modules), mac, name)
            assert _render(mac.chat_template, THINKS) == _render(wrong if lora else right, THINKS)

    tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)
    for lora in (True, False):
        for name in (GLM, "someone/GLM-5.3-Flash-lora"):
            tokenizer = SimpleNamespace(chat_template = wrong, name_or_path = name)
            with tokenizer_utils._loads_a_lora(lora):
                tokenizer_utils._repair_chat_template(tokenizer)
            assert _render(tokenizer.chat_template, THINKS) == _render(
                wrong if lora else right, THINKS
            )


def test_the_mark_of_a_lora_ends_with_its_load():
    from concurrent.futures import ThreadPoolExecutor

    tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)
    mark = tokenizer_utils._LOADS_A_LORA
    with ThreadPoolExecutor(1) as other_load:
        with pytest.raises(OSError), tokenizer_utils._loads_a_lora(True):
            assert mark.get() and not other_load.submit(mark.get).result()
            with tokenizer_utils._loads_a_lora(False):
                assert not mark.get()
            assert mark.get()
            raise OSError
    assert not mark.get()


class _Wrapper:
    """mlx-lm's TokenizerWrapper: reads and writes go to the tokenizer inside."""

    def __init__(self, tokenizer):
        object.__setattr__(self, "_tokenizer", tokenizer)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __setattr__(self, name, value):
        setattr(self._tokenizer, name, value)


def _mlx_from_pretrained(model, tokenizer):
    """Unsloth's Mac loader on top of a fake FastMLXModel."""
    import ast
    import inspect
    import types
    from pathlib import Path

    import unsloth

    tree = ast.parse(Path(unsloth.__file__).read_text(encoding = "utf-8"))
    name = "_mlx_from_pretrained"
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    fake = types.SimpleNamespace(from_pretrained = lambda model_name, **kwargs: (model, tokenizer))
    namespace = {
        "__name__": "unsloth",
        "__package__": "unsloth",
        "FastMLXModel": fake,
        "is_bfloat16_supported": lambda: True,
        "_inspect": inspect,
        "_types": types,
    }
    exec(compile(ast.Module(body = [node], type_ignores = []), unsloth.__file__, "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("kind", ["wrapper", "processor", "tokenizer", "text load"])
@pytest.mark.parametrize("model", ["glm", "glm lora", "qwen"])
def test_the_mac_loader_repairs_the_stored_template(model, kind, lora_folder):
    """Saves and exports write the stored one; rendering alone already repairs Qwen3.6."""
    from types import SimpleNamespace

    wrong = _template(f"{model[:4].strip()} wrong")
    name = {"glm": GLM, "glm lora": lora_folder, "qwen": QWEN}[model]
    # Zoo gives the tokenizer of a LoRA the name of its base.
    inner = SimpleNamespace(chat_template = wrong, name_or_path = QWEN if model == "qwen" else GLM)
    processor = SimpleNamespace(chat_template = wrong, tokenizer = inner)
    tokenizer = {"wrapper": _Wrapper(inner), "processor": processor}.get(kind, inner)
    loaded = SimpleNamespace(**({"_processor": processor} if kind == "text load" else {}))

    assert _mlx_from_pretrained(loaded, tokenizer)(name) == (loaded, tokenizer)
    expected = repaired_model_template(wrong, name)
    assert tokenizer.chat_template == inner.chat_template == expected != wrong
    if kind == "text load":
        assert processor.chat_template == expected

    inner.chat_template = wrong
    _mlx_from_pretrained(loaded, inner)(model_name = name, fix_tokenizer = False)
    assert inner.chat_template == wrong
