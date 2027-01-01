# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference.worker import _resolve_lora_4bit

_TRAINER = Path(__file__).resolve().parents[1] / "core/training/trainer.py"


def _trainer_methods():
    tree = ast.parse(_TRAINER.read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}


def _self_attrs(fn, ctx):
    return {
        n.attr
        for n in ast.walk(fn)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
        and isinstance(n.ctx, ctx)
    }


def _trainer(is_cpt, load_in_4bit):
    """As UnslothTrainer.__init__ leaves it, for what _patch_adapter_config reads."""
    return SimpleNamespace(
        is_cpt = is_cpt, load_in_4bit = load_in_4bit, gguf_file = None, _applied_base_precision = None
    )


class _RaisingLogger(logging.Logger):
    # The code logs its errors as warnings; raising here surfaces a missing fake attribute.
    def warning(self, msg, *args, **kwargs):
        raise AssertionError(msg % args if args else msg)


def _patch_adapter_config(bnb_usable = True):
    fn = _trainer_methods()["_patch_adapter_config"]
    namespace = {
        "os": os,
        "json": json,
        "logger": _RaisingLogger(__name__),
        "_bitsandbytes_allows_4bit": lambda: bnb_usable,
        "write_base_precision_note": lambda *_args: None,
    }
    exec(compile(ast.Module(body = [fn], type_ignores = []), str(_TRAINER), "exec"), namespace)
    return namespace["_patch_adapter_config"]


def _adapter(tmp_path, payload, base_model):
    (tmp_path / "adapter_config.json").write_text(json.dumps(payload))
    return SimpleNamespace(is_lora = True, path = str(tmp_path), base_model = base_model)


@pytest.mark.parametrize(
    "is_cpt, load_in_4bit, method",
    [(True, False, "CPT"), (True, True, "CPT"), (False, False, "lora"), (False, True, "qlora")],
)
def test_trainer_records_training_precision(tmp_path, is_cpt, load_in_4bit, method):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    trainer = _trainer(is_cpt, load_in_4bit)
    _patch_adapter_config()(trainer, str(tmp_path))
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["unsloth_training_method"] == method
    assert cfg["unsloth_load_in_4bit"] is load_in_4bit


def test_trainer_records_16bit_when_bitsandbytes_unusable(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    trainer = _trainer(True, True)
    _patch_adapter_config(bnb_usable = False)(trainer, str(tmp_path))
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["unsloth_load_in_4bit"] is False


@pytest.mark.parametrize("requested", [True, False])
def test_worker_legacy_cpt_keeps_request(tmp_path, requested):
    mc = _adapter(tmp_path, {"unsloth_training_method": "CPT"}, "unsloth/Qwen3-4B")
    assert _resolve_lora_4bit(mc, requested) is requested


def test_worker_cpt_on_bnb_base_keeps_4bit(tmp_path):
    mc = _adapter(tmp_path, {"unsloth_training_method": "CPT"}, "unsloth/Qwen3-4B-unsloth-bnb-4bit")
    assert _resolve_lora_4bit(mc, True) is True


@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.parametrize("requested", [True, False])
def test_worker_recorded_precision_wins(tmp_path, recorded, requested):
    payload = {"unsloth_training_method": "CPT", "unsloth_load_in_4bit": recorded}
    mc = _adapter(tmp_path, payload, "unsloth/Qwen3-4B")
    assert _resolve_lora_4bit(mc, requested) is recorded


@pytest.mark.parametrize(
    "method, requested, expected",
    [("lora", True, False), ("lora", False, False), ("qlora", True, True), ("qlora", False, True)],
)
def test_worker_lora_qlora_unchanged(tmp_path, method, requested, expected):
    mc = _adapter(tmp_path, {"unsloth_training_method": method}, "unsloth/Qwen3-4B")
    assert _resolve_lora_4bit(mc, requested) is expected


def test_method_and_precision_never_disagree(tmp_path):
    # No bitsandbytes: trained on a 16-bit base, so it is a lora, not qlora.
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    _patch_adapter_config(bnb_usable = False)(_trainer(False, True), str(tmp_path))
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["unsloth_training_method"] == "lora"
    assert cfg["unsloth_load_in_4bit"] is False


def _forced_16bit_branches_in_load_model():
    tree = ast.parse(_TRAINER.read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    load_model = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_model"
    )
    forced = set()
    for node in ast.walk(load_model):
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)):
            continue
        left, ops, comparators = node.test.left, node.test.ops, node.test.comparators
        if not (
            isinstance(left, ast.Attribute)
            and left.attr == "_audio_type"
            and len(ops) == 1
            and isinstance(ops[0], ast.Eq)
            and isinstance(comparators[0], ast.Constant)
            and isinstance(comparators[0].value, str)
        ):
            continue
        for call in (
            c
            for c in ast.walk(ast.Module(body = node.body, type_ignores = []))
            if isinstance(c, ast.Call)
        ):
            if not (isinstance(call.func, ast.Attribute) and call.func.attr == "from_pretrained"):
                continue
            for kw in call.keywords:
                if (
                    kw.arg == "load_in_4bit"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                ):
                    forced.add(comparators[0].value)
    return forced


def _declared_forced_16bit_audio_types():
    """Parses the source, since importing the trainer needs torch and unsloth."""
    for node in ast.parse(_TRAINER.read_text(encoding = "utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "_FORCED_16BIT_AUDIO_TYPES" for t in node.targets
        ):
            value = node.value
            if isinstance(value, ast.Call) and value.args:
                value = value.args[0]
            return set(ast.literal_eval(value))
    raise AssertionError("_FORCED_16BIT_AUDIO_TYPES is not defined in trainer.py")


def test_forced_16bit_audio_types_match_the_loader():
    # Read the branches, not the list: an unlisted forced-16-bit type would record 4-bit.
    declared = _declared_forced_16bit_audio_types()
    assert declared == _forced_16bit_branches_in_load_model()
    assert "snac" not in declared


def test_load_model_records_the_forced_16bit_precision():
    # load_model must correct load_in_4bit before the forced-16-bit branches run.
    tree = ast.parse(_TRAINER.read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    load_model = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_model"
    )
    fixups = [
        node
        for node in ast.walk(load_model)
        if isinstance(node, ast.If)
        and any(
            isinstance(n, ast.Name) and n.id == "_FORCED_16BIT_AUDIO_TYPES"
            for n in ast.walk(node.test)
        )
        and any(
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "load_in_4bit" for t in n.targets)
            and isinstance(n.value, ast.Constant)
            and n.value.value is False
            for n in node.body
        )
    ]
    assert len(fixups) == 1, "load_model must set self.load_in_4bit = False for the forced types"
    csm = next(
        node
        for node in ast.walk(load_model)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Attribute)
        and node.test.left.attr == "_audio_type"
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == "csm"
    )
    assert fixups[0].lineno < csm.lineno


def test_forced_16bit_audio_run_reloads_in_16bit(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    trainer = _trainer(False, False)
    _patch_adapter_config()(trainer, str(tmp_path))
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["unsloth_load_in_4bit"] is False
    mc = SimpleNamespace(is_lora = True, path = str(tmp_path), base_model = "unsloth/csm-1b")
    assert _resolve_lora_4bit(mc, True) is False


def test_fake_trainer_carries_every_attribute_the_patch_reads():
    methods = _trainer_methods()
    read = _self_attrs(methods["_patch_adapter_config"], ast.Load)
    missing = read - set(vars(_trainer(False, False)))
    assert not missing, f"add {sorted(missing)} to _trainer(): _patch_adapter_config reads them"
    unset = read - _self_attrs(methods["__init__"], ast.Store)
    assert not unset, unset


def test_gguf_run_records_its_base_file(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    gguf = tmp_path / "base" / "model-Q4_K_M.gguf"
    trainer = _trainer(False, False)
    trainer.gguf_file = str(gguf)
    _patch_adapter_config()(trainer, str(tmp_path))
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["unsloth_gguf_file"] == os.path.abspath(gguf)
    assert cfg["unsloth_training_method"] == "lora"


@pytest.mark.parametrize(
    "folder, own, run_base, expected",
    [
        ("checkpoint-2", {}, "org/dense", True),
        ("checkpoint-2", {"unsloth_load_in_4bit": False}, "org/dense", False),
        ("checkpoint-2", {}, "org/other", False),
        ("exported", {}, "org/dense", False),
        ("checkpoint-best", {}, "org/dense", False),
    ],
)
def test_an_unmarked_checkpoint_loads_as_its_run_does(tmp_path, folder, own, run_base, expected):
    from hub.services.models.common import _read_adapter_config
    from routes.inference import _effective_load_in_4bit
    from utils.models.checkpoints import with_run_precision

    marks = {"unsloth_training_method": "qlora", "unsloth_load_in_4bit": True}
    _adapter(tmp_path, {"base_model_name_or_path": run_base, **marks}, run_base)
    (tmp_path / folder).mkdir()
    base = {"base_model_name_or_path": "org/dense"}
    mc = _adapter(tmp_path / folder, {**base, **own}, "org/dense")
    assert _resolve_lora_4bit(mc, True) is _effective_load_in_4bit(mc, True) is expected
    if expected:
        read = with_run_precision(mc.path, _read_adapter_config(Path(mc.path)))
        assert read == {**base, **marks}


def test_a_checkpoint_that_names_no_base_takes_nothing(tmp_path):
    from utils.models.checkpoints import with_run_precision
    (tmp_path / "adapter_config.json").write_text(json.dumps({"unsloth_load_in_4bit": True}))
    assert with_run_precision(tmp_path / "checkpoint-2", {"r": 8}) == {"r": 8}
