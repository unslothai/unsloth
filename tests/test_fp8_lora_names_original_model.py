# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import functools
import json
import os
import types

import pytest

pytest.importorskip("peft")
loader = pytest.importorskip("unsloth.models.loader")

from unsloth import _fp8_adapter as fp8  # noqa: E402

COPY_NAME = "tiny-fp8-block-0123456789ab"


def _tiny(folder):
    from transformers import LlamaConfig, LlamaForCausalLM
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    LlamaForCausalLM(config).save_pretrained(folder)


def _copy(
    folder,
    revision = None,
    source = "org/tiny",
):
    copy = folder / "unsloth-fp8-1000" / COPY_NAME
    _tiny(copy)
    (copy / fp8.FP8_SOURCE_FILE).write_text(
        json.dumps({"model_name": source, "revision": revision})
    )
    return str(copy)


def _lora(copy, adapter = "default"):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaForCausalLM

    model = LlamaForCausalLM.from_pretrained(copy)
    fp8.record_fp8_source(model, copy)
    config = LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    return get_peft_model(model, config, adapter_name = adapter)


def _check(
    folder,
    copy,
    revision = None,
):
    config = json.loads((folder / "adapter_config.json").read_text())
    assert (config["base_model_name_or_path"], config["revision"]) == ("org/tiny", revision)
    note = json.loads((folder / fp8.ADAPTER_BASE_RECORD).read_text())
    assert note == {"load_in_fp8": "block", "model_name": "org/tiny", "revision": revision}
    for path in folder.rglob("*"):
        if path.suffix in (".json", ".md"):
            assert copy not in path.read_text(encoding = "utf-8"), path


@pytest.mark.parametrize("revision", [None, "v1.0"])
def test_a_saved_adapter_names_the_original(tmp_path, revision):
    copy = _copy(tmp_path, revision)
    model = _lora(copy)
    model.save_pretrained(tmp_path / "lora")
    _check(tmp_path / "lora", copy, revision)
    assert "base_model: org/tiny" in (tmp_path / "lora" / "README.md").read_text()
    assert model.config._name_or_path == copy


def test_the_copy_may_be_gone_when_the_adapter_is_saved(tmp_path):
    import shutil

    copy = _copy(tmp_path)
    model = _lora(copy)
    shutil.rmtree(copy)
    model.save_pretrained(tmp_path / "lora")
    _check(tmp_path / "lora", copy)


def test_save_lora_and_named_adapters(tmp_path):
    from unsloth.models._utils import save_lora_adapter

    copy = _copy(tmp_path)
    functools.partial(save_lora_adapter, _lora(copy))(tmp_path / "save_lora")
    _check(tmp_path / "save_lora", copy)
    _lora(copy, adapter = "mine").save_pretrained(str(tmp_path / "named"))
    _check(tmp_path / "named" / "mine", copy)


@pytest.mark.parametrize(
    "suffix", ["", "-text-only", "-text-only-own-names", "-renamed", "-checked", "-renamed-checked"]
)
@pytest.mark.parametrize("mode, value", [("row", True), ("block", "block")])
def test_the_mode_is_read_from_every_name_a_copy_can_have(tmp_path, mode, value, suffix):
    copy = tmp_path / f"tiny-fp8-{mode}-0123456789ab{suffix}"
    copy.mkdir()
    record = {"model_name": "org/tiny", "revision": None}
    (copy / fp8.FP8_SOURCE_FILE).write_text(json.dumps(record))
    assert fp8.fp8_copy_source(str(copy))["load_in_fp8"] == value


def test_other_ranks_write_nothing(tmp_path):
    copy = _copy(tmp_path)
    (tmp_path / "rank1").mkdir()
    _lora(copy).save_pretrained(tmp_path / "rank1", is_main_process = False)
    assert not (tmp_path / "rank1" / fp8.ADAPTER_BASE_RECORD).exists()


def _train(
    model,
    folder,
    steps,
    resume = None,
):
    import torch
    from transformers import Trainer, TrainingArguments

    rows = [{"input_ids": torch.arange(8), "labels": torch.arange(8)} for _ in range(4)]
    args = TrainingArguments(
        output_dir = str(folder),
        max_steps = steps,
        save_steps = 1,
        per_device_train_batch_size = 1,
        report_to = [],
        use_cpu = True,
    )
    trainer = Trainer(model = model, args = args, train_dataset = rows)
    trainer.train(resume_from_checkpoint = resume)
    return trainer


def test_checkpoints_name_the_original_and_resume(tmp_path):
    copy = _copy(tmp_path)
    _train(_lora(copy), tmp_path / "out", 1)
    _check(tmp_path / "out" / "checkpoint-1", copy)
    trainer = _train(
        _lora(copy), tmp_path / "out", 2, resume = str(tmp_path / "out" / "checkpoint-1")
    )
    assert trainer.state.global_step == 2
    _check(tmp_path / "out" / "checkpoint-2", copy)


@pytest.fixture
def no_hub(monkeypatch):
    import socket

    import huggingface_hub

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_TOKEN_PATH", os.devnull)
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", "http://127.0.0.1:9")
    calls = []

    def refuse(_socket, address, *_args):
        calls.append(address)
        raise OSError(f"this test may not connect to {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *address, **_k: refuse(None, address[:2]))
    return calls


def test_push_to_hub_uploads_the_original_name_and_the_note(tmp_path, monkeypatch, no_hub):
    import huggingface_hub
    import transformers.utils.hub as hub

    copy, sent = _copy(tmp_path), {}
    created = lambda *_a, **_k: types.SimpleNamespace(repo_id = "some-org/lora")
    monkeypatch.setattr(huggingface_hub.HfApi, "create_repo", created)
    monkeypatch.setattr(hub, "create_repo", created, raising = False)
    card = huggingface_hub.ModelCard("---\nlibrary_name: transformers\n---\n")
    monkeypatch.setattr(hub, "create_and_tag_model_card", lambda *_a, **_k: card)

    def upload(self, working_dir, *_a, **_k):
        for name in os.listdir(working_dir):
            if name.endswith((".json", ".md")):
                with open(os.path.join(working_dir, name), encoding = "utf-8") as f:
                    sent[name] = f.read()

    model = _lora(copy)
    monkeypatch.setattr(type(model), "_upload_modified_files", upload)
    model.push_to_hub("some-org/lora")
    assert no_hub == [], "the push reached the network"
    assert fp8.ADAPTER_BASE_RECORD in sent
    assert json.loads(sent["adapter_config.json"])["base_model_name_or_path"] == "org/tiny"
    assert not [name for name, text in sent.items() if copy in text]


def test_the_hub_accepts_the_saved_model_card(tmp_path):
    from huggingface_hub import ModelCard
    from huggingface_hub.utils import validate_repo_id

    _lora(_copy(tmp_path)).save_pretrained(tmp_path / "lora")
    validate_repo_id(ModelCard.load(tmp_path / "lora" / "README.md").data.base_model)


def test_a_local_model_is_named_by_its_own_folder(tmp_path):
    source = str(tmp_path / "my model")
    copy = _copy(tmp_path, source = source)
    _lora(copy).save_pretrained(tmp_path / "lora")
    assert (
        json.loads((tmp_path / "lora" / "adapter_config.json").read_text())[
            "base_model_name_or_path"
        ]
        == source
    )
    assert copy not in (tmp_path / "lora" / "README.md").read_text()


@pytest.mark.parametrize("part", ["whole model", "text model"])
def test_vision_models_and_a_lora_on_their_text_model(tmp_path, part):
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _tiny_mm
    from peft import LoraConfig, get_peft_model

    from unsloth.models.vision import _carry_loader_state_to_core

    copy = _copy(tmp_path)
    model = _tiny_mm.build("gemma3", layers = 1, lora = False)
    model.config._name_or_path = model.name_or_path = copy
    fp8.record_fp8_source(model, copy)
    if part == "text model":
        core = model.model.language_model
        _carry_loader_state_to_core(model, core, "model.language_model")
        model = core
    config = LoraConfig(r = 2, target_modules = ["q_proj"])
    get_peft_model(model, config).save_pretrained(tmp_path / "lora")
    _check(tmp_path / "lora", copy)


def test_gguf_exports_see_the_original(tmp_path):
    from unsloth.save import _lora_base_model_id
    assert _lora_base_model_id(_lora(_copy(tmp_path))) == "org/tiny"


def test_a_plain_adapter_is_untouched_and_replaces_an_old_note(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaForCausalLM

    _lora(_copy(tmp_path)).save_pretrained(tmp_path / "lora")
    plain = str(tmp_path / "plain")
    _tiny(plain)
    config = LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    get_peft_model(LlamaForCausalLM.from_pretrained(plain), config).save_pretrained(
        tmp_path / "lora"
    )
    saved = json.loads((tmp_path / "lora" / "adapter_config.json").read_text())
    assert saved["base_model_name_or_path"] == plain
    assert not (tmp_path / "lora" / fp8.ADAPTER_BASE_RECORD).exists()


@pytest.mark.parametrize(
    "base",
    [
        "/tmp/unsloth-fp8-1000/tiny-fp8-row-0123456789ab",
        "/tmp/unsloth-fp8-1000/tiny-fp8-row-0123456789ab-rev-v1_0-0123456789ab-text-only",
        "/tmp/unsloth-fp8-1000/tiny-fp8-row-0123456789ab-text-only-own-names",
        "/tmp/unsloth-fp8-1000/tiny-fp8-row-0123456789ab-checked",
        "/tmp/tiny-fp8-row",
        "C:\\Users\\me\\AppData\\Local\\unsloth\\fp8-cache\\tiny-fp8-row-0123456789ab",
    ],
)
def test_a_copy_that_is_gone_names_the_fix(base):
    with pytest.raises(ValueError) as error:
        fp8.resolve_adapter_fp8_base("me/lora", base)
    for text in ("base_model_name_or_path", "unsloth/tiny", "load_in_fp8 = True", "me/lora"):
        assert text in str(error.value)


@pytest.mark.parametrize("cached, version", [(False, ""), (True, ""), (True, "\nc0ffee")])
def test_the_message_names_the_model_when_the_copy_tells(monkeypatch, tmp_path, cached, version):
    import hashlib

    model = "some-org/my--model" if cached else "Qwen/Qwen3-1.7B-Base"
    if cached:
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
        (tmp_path / "models--some-org--my--model" / "snapshots" / "c0ffee").mkdir(parents = True)
        (tmp_path / "models--other--my--model").mkdir()
    digest = hashlib.sha256((model + version).encode()).hexdigest()[:12]
    base = f"/tmp/unsloth-fp8-1000/{model.split('/')[1]}-fp8-row-{digest}"
    with pytest.raises(ValueError, match = f'to "{model}", the model it was trained on'):
        fp8.resolve_adapter_fp8_base("me/lora", base)


@pytest.mark.parametrize(
    "base", [None, "org/tiny", "org/tiny-fp8-row", "/data/tiny", "unsloth/Qwen3-8B-FP8"]
)
def test_other_bases_are_left_alone(base):
    assert fp8.resolve_adapter_fp8_base("me/lora", base) is None


class _Reached(Exception):
    pass


def _saved(
    tmp_path,
    base,
    note = None,
):
    folder = tmp_path / "adapter"
    folder.mkdir()
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": base,
        "r": 2,
        "target_modules": ["q_proj"],
    }
    (folder / "adapter_config.json").write_text(json.dumps(config))
    if note is not None:
        (folder / fp8.ADAPTER_BASE_RECORD).write_text(json.dumps(note))
    return str(folder)


def _load(monkeypatch, entry, adapter, **flags):
    calls = []

    def convert(name, mode, **kwargs):
        calls.append((name, mode, kwargs["revision"]))
        assert kwargs["text_only"] == bool(flags.get("text_only"))
        raise _Reached()

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(loader, "get_model_name", lambda name, *_a, **_k: name)
    monkeypatch.setattr(
        loader,
        "_get_fp8_mode_and_check_settings",
        lambda want, *a, **k: "row" if want is True else want,
    )
    monkeypatch.setattr(loader, "_offline_quantize_to_fp8", convert)
    try:
        getattr(loader, entry).from_pretrained(adapter, fast_inference = False, **flags)
    except _Reached:
        pass
    return calls


ENTRIES = pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])


@ENTRIES
@pytest.mark.parametrize(
    "trained, asked, mode",
    [("block", True, "block"), (True, True, "row"), (True, "block", "block")],
)
def test_a_reload_converts_the_original_again(monkeypatch, tmp_path, entry, trained, asked, mode):
    base = str(tmp_path / "base")
    _tiny(base)
    note = {"load_in_fp8": trained, "model_name": base, "revision": "v1.0"}
    adapter = _saved(tmp_path, base, note)
    calls = _load(monkeypatch, entry, adapter, load_in_4bit = False, load_in_fp8 = asked)
    assert calls == [(base, mode, "v1.0")]


@ENTRIES
def test_a_reload_in_another_precision_says_how_to_get_fp8(monkeypatch, tmp_path, entry, capsys):
    base = str(tmp_path / "base")
    _tiny(base)
    adapter = _saved(tmp_path, base, {"load_in_fp8": True, "model_name": base, "revision": None})

    def stop(name, *_a, **_k):
        if name == base:
            raise _Reached()
        return False

    monkeypatch.setattr(loader, "bf16_repo_loads_16bit", stop)
    assert _load(monkeypatch, entry, adapter) == []
    assert "load_in_4bit = False, load_in_fp8 = True" in capsys.readouterr().out


@ENTRIES
def test_the_note_of_another_low_bit_base_is_not_read(monkeypatch, tmp_path, entry, capsys):
    base = str(tmp_path / "base")
    _tiny(base)
    adapter = _saved(
        tmp_path, base, {"load_in_4bit": "nvfp4", "model_name": base, "revision": None}
    )
    calls = _load(monkeypatch, entry, adapter, load_in_4bit = False, load_in_fp8 = True)
    assert calls == [(base, "row", None)]
    assert "was trained on" not in capsys.readouterr().out


@ENTRIES
def test_text_only_reaches_the_conversion(monkeypatch, tmp_path, entry):
    base = str(tmp_path / "base")
    _tiny(base)
    note = {"load_in_fp8": True, "model_name": base, "revision": None}
    flags = {"load_in_4bit": False, "load_in_fp8": True, "text_only": True}
    assert _load(monkeypatch, entry, _saved(tmp_path, base, note), **flags) == [(base, "row", None)]


@ENTRIES
def test_a_16bit_adapter_reloads_in_fp8_when_asked(monkeypatch, tmp_path, entry):
    base = str(tmp_path / "base")
    _tiny(base)
    calls = _load(monkeypatch, entry, _saved(tmp_path, base), load_in_4bit = False, load_in_fp8 = True)
    assert calls == [(base, "row", None)]


@ENTRIES
def test_an_older_adapter_loads_through_the_record_of_the_copy(monkeypatch, tmp_path, entry):
    base = str(tmp_path / "base")
    _tiny(base)
    adapter = _saved(tmp_path, _copy(tmp_path, "v1.0", source = base))
    calls = _load(monkeypatch, entry, adapter, load_in_4bit = False, load_in_fp8 = True)
    assert calls == [(base, "block", "v1.0")]


@ENTRIES
@pytest.mark.parametrize("flags", [{}, {"load_in_4bit": False, "load_in_fp8": True}])
def test_both_loaders_name_the_fix_when_the_copy_is_gone(monkeypatch, tmp_path, entry, flags):
    adapter = _saved(tmp_path, f"/tmp/unsloth-fp8-1000/{COPY_NAME}")
    with pytest.raises(ValueError, match = "base_model_name_or_path"):
        _load(monkeypatch, entry, adapter, **flags)


@ENTRIES
@pytest.mark.parametrize("storage", ["copy", "sidecar", "peft"])
@pytest.mark.parametrize("flags", [{}, {"load_in_4bit": False, "load_in_16bit": True}])
def test_another_precision_keeps_the_pinned_revision(monkeypatch, tmp_path, entry, storage, flags):
    import huggingface_hub
    from transformers import AutoConfig

    base, name, asked = str(tmp_path / "base"), "org/tiny", []
    _tiny(base)
    note = {"load_in_fp8": True, "model_name": name, "revision": "v1.0"}
    if storage == "peft":
        adapter = _saved(tmp_path, name)
        path = tmp_path / "adapter" / "adapter_config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "revision": "v1.0"}))
    elif storage == "copy":
        adapter = _saved(tmp_path, _copy(tmp_path, "v1.0"))
    else:
        adapter = _saved(tmp_path, name, note)
    real = AutoConfig.from_pretrained

    def config(source, *args, **kwargs):
        if source != name:
            return real(source, *args, **kwargs)
        asked.append(kwargs.get("revision"))
        return real(base)

    def weights(*_a, **kwargs):
        assert (kwargs["model_name"], kwargs["revision"]) == (name, "v1.0")
        raise _Reached()

    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(loader, "_adapter_base_is_mistral_format", lambda *_a, **_k: False)
    for model_class in ("FastLlamaModel", "FastBaseModel"):
        monkeypatch.setattr(getattr(loader, model_class), "from_pretrained", weights)
    monkeypatch.setattr(loader, "get_model_name", lambda name, *_a, **_k: name)
    with pytest.raises(_Reached):
        getattr(loader, entry).from_pretrained(
            adapter, fast_inference = False, use_gradient_checkpointing = False, **flags
        )
    assert asked[-1] == "v1.0"


@ENTRIES
@pytest.mark.parametrize("revision", ["absent", None, "", "main"])
def test_a_lora_without_a_pin_asks_for_no_revision(monkeypatch, tmp_path, entry, revision):
    import huggingface_hub
    from transformers import AutoConfig

    base, name, asked = str(tmp_path / "base"), "org/tiny", []
    _tiny(base)
    adapter = _saved(tmp_path, name)
    if revision != "absent":
        path = tmp_path / "adapter" / "adapter_config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "revision": revision}))
    real = AutoConfig.from_pretrained

    def config(source, *args, **kwargs):
        if source != name:
            return real(source, *args, **kwargs)
        asked.append(kwargs.get("revision"))
        return real(base)

    def weights(*_a, **kwargs):
        assert (kwargs["model_name"], kwargs["revision"]) == (name, None)
        raise _Reached()

    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(loader, "_adapter_base_is_mistral_format", lambda *_a, **_k: False)
    for model_class in ("FastLlamaModel", "FastBaseModel"):
        monkeypatch.setattr(getattr(loader, model_class), "from_pretrained", weights)
    monkeypatch.setattr(loader, "get_model_name", lambda name, *_a, **_k: name)
    with pytest.raises(_Reached):
        getattr(loader, entry).from_pretrained(
            adapter, fast_inference = False, use_gradient_checkpointing = False
        )
    assert asked and set(asked) == {None}


@ENTRIES
def test_another_repo_still_loads_where_the_pinned_base_is_gone(monkeypatch, tmp_path, entry):
    import huggingface_hub
    from transformers import AutoConfig

    base, name, copy = str(tmp_path / "base"), "org/tiny", "unsloth/tiny-copy"
    _tiny(base)
    adapter = _saved(tmp_path, name)
    path = tmp_path / "adapter" / "adapter_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "revision": "v1.0"}))
    real = AutoConfig.from_pretrained

    def config(source, *args, **kwargs):
        if source not in (name, copy):
            return real(source, *args, **kwargs)
        if kwargs.get("revision") is not None:
            raise OSError("no such revision")
        return real(base)

    def weights(*_a, **kwargs):
        assert (kwargs["model_name"], kwargs["revision"]) == (copy, None)
        raise _Reached()

    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(loader, "_adapter_base_is_mistral_format", lambda *_a, **_k: False)
    for model_class in ("FastLlamaModel", "FastBaseModel"):
        monkeypatch.setattr(getattr(loader, model_class), "from_pretrained", weights)
    monkeypatch.setattr(
        loader, "get_model_name", lambda source, *_a, **_k: copy if source == name else source
    )
    with pytest.raises(_Reached):
        getattr(loader, entry).from_pretrained(
            adapter, fast_inference = False, use_gradient_checkpointing = False
        )


def test_the_pin_is_dropped_where_the_weights_do_not_have_it():
    source = {"revision": "v1.0"}
    pin = lambda name, mode = None, vllm = False: loader._adapter_base_revision(
        source, mode, name, "org/tiny", False, vllm
    )
    assert pin("Org/tiny") == "v1.0"
    assert pin("unsloth/tiny-bnb-4bit") is None
    assert pin("/tmp/copy", mode = "row") is None
    assert pin("org/tiny", vllm = True) is None
    assert loader._adapter_base_revision(None, None, "a", "a", False, False) is None


@pytest.mark.parametrize("older", [False, True])
def test_a_pinned_adapter_saved_after_a_4bit_load_keeps_the_pin(tmp_path, older):
    from peft import LoraConfig, PeftConfig, get_peft_model
    from transformers import LlamaForCausalLM

    from unsloth.models.loader_utils import _adapter_fp8_source

    note = {"load_in_fp8": True, "model_name": "org/tiny", "revision": "v1.0"}
    copy = _copy(tmp_path, "v1.0")
    folder = _saved(tmp_path, copy) if older else _saved(tmp_path, "org/tiny", note)
    plain = tmp_path / "plain"
    _tiny(plain)
    config = LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    for _ in range(2):
        saved = PeftConfig.from_pretrained(folder)
        source = _adapter_fp8_source(folder, saved, False)
        assert source["revision"] == "v1.0"
        model = get_peft_model(LlamaForCausalLM.from_pretrained(plain), config)
        model.peft_config["default"].base_model_name_or_path = copy if older else "org/tiny"
        fp8.point_adapters_at_original(model, source)
        folder, older = str(tmp_path / "again"), False
        model.save_pretrained(folder)
        with open(os.path.join(folder, fp8.ADAPTER_BASE_RECORD), encoding = "utf-8") as f:
            assert json.load(f) == {**note, "load_in_fp8": False}
