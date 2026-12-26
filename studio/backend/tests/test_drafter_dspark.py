# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from models.training import TrainingStartRequest  # noqa: E402

BASE = dict(model_name = "x", format_type = "auto", hf_dataset = "a/b", training_type = "LoRA/QLoRA")


def test_request_accepts_dspark():
    req = TrainingStartRequest(**BASE, drafter = {"enabled": True, "strategy": "dspark"})
    assert req.drafter.strategy == "dspark"
    with pytest.raises(ValueError):
        TrainingStartRequest(**BASE, drafter = {"enabled": True, "strategy": "dspark2"})


def _zoo_with_dspark(monkeypatch, present = True):
    pkg = types.ModuleType("unsloth_zoo")
    spec = types.ModuleType("unsloth_zoo.speculative")
    pkg.speculative = spec
    monkeypatch.setitem(sys.modules, "unsloth_zoo", pkg)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.speculative", spec)
    if present:
        monkeypatch.setitem(
            sys.modules, "unsloth_zoo.speculative.dspark", types.ModuleType("dspark")
        )
    else:
        monkeypatch.setitem(sys.modules, "unsloth_zoo.speculative.dspark", None)


def test_dspark_support_is_qwen3_only(monkeypatch):
    from core.training.drafter import dspark_support

    _zoo_with_dspark(monkeypatch)
    assert dspark_support(types.SimpleNamespace(model_type = "qwen3")) == (True, None)
    ok, reason = dspark_support(types.SimpleNamespace(model_type = "llama"))
    assert not ok and "Qwen3" in reason and "`llama`" in reason
    assert dspark_support(types.SimpleNamespace(model_type = "qwen3_moe"))[0] is False
    _zoo_with_dspark(monkeypatch, present = False)
    ok, reason = dspark_support(types.SimpleNamespace(model_type = "qwen3"))
    assert not ok and "unsloth_zoo" in reason


def test_capability_reports_dspark_beside_the_auto_strategy(monkeypatch):
    from core.training import drafter

    _zoo_with_dspark(monkeypatch)
    for name in ("eagle3", "mtp"):
        monkeypatch.setitem(sys.modules, f"unsloth_zoo.speculative.{name}", types.ModuleType(name))
    qwen3 = types.SimpleNamespace(model_type = "qwen3")
    monkeypatch.setattr(drafter, "_text_config", lambda name, token = None: (qwen3, name))
    monkeypatch.setattr(drafter, "_mtp_family", lambda config: (None, None))
    monkeypatch.setattr(drafter, "eagle3_support", lambda config: (True, True, None))
    cap = drafter.capability_in_process("Qwen/Qwen3-0.6B")
    assert cap["strategy"] == "eagle3" and cap["supported"] is True
    assert cap["dspark"] is True and cap["dspark_reason"] is None
    llama = types.SimpleNamespace(model_type = "llama")
    monkeypatch.setattr(drafter, "_text_config", lambda name, token = None: (llama, name))
    cap = drafter.capability_in_process("meta-llama/Llama-3.2-1B")
    assert cap["strategy"] == "eagle3" and cap["dspark"] is False
    assert "Qwen3" in cap["dspark_reason"]


def test_auto_never_picks_dspark_and_dspark_needs_a_qwen3_target():
    from core.training.drafter import resolve_strategy

    qwen3 = {"supported": True, "strategy": "eagle3", "has_native_mtp": False, "dspark": True}
    assert resolve_strategy("auto", qwen3) == ("eagle3", None)
    assert resolve_strategy(None, qwen3) == ("eagle3", None)
    assert resolve_strategy("dspark", qwen3) == ("dspark", None)
    other = {
        "supported": True,
        "strategy": "eagle3",
        "has_native_mtp": False,
        "dspark": False,
        "dspark_reason": "DSpark drafters train only for Qwen3 targets, not `llama`.",
    }
    strategy, reason = resolve_strategy("dspark", other)
    assert strategy is None and "`llama`" in reason
    strategy, reason = resolve_strategy("dspark", {"supported": True, "strategy": "eagle3"})
    assert strategy is None and "Qwen3" in reason


def test_dspark_shape_helpers():
    from core.training.drafter import dspark_mask_token_id, dspark_target_layer_ids

    assert dspark_target_layer_ids(28) == [1, 7, 13, 19, 25]
    assert dspark_target_layer_ids(36) == [1, 9, 17, 25, 33]
    for n in (1, 2, 3, 4, 6, 8):
        ids = dspark_target_layer_ids(n)
        assert ids and ids == sorted(set(ids)) and 0 <= ids[0] and ids[-1] < n

    class Tok:
        pad_token_id = 5
        eos_token_id = 6

        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

    cfg = types.SimpleNamespace(vocab_size = 100)
    assert dspark_mask_token_id(cfg, Tok(90)) == 90
    assert dspark_mask_token_id(cfg, Tok(100)) == 5
    tok = Tok(100)
    tok.pad_token_id = 6
    assert dspark_mask_token_id(cfg, tok) == 99


def test_start_refuses_dspark_for_a_non_qwen3_target(monkeypatch):
    from fastapi import HTTPException

    from core.training import drafter
    from routes import training as training_routes

    monkeypatch.setattr(training_routes, "managed_account", lambda: False)
    req = TrainingStartRequest(**BASE, drafter = {"enabled": True, "strategy": "dspark"})
    monkeypatch.setattr(
        drafter,
        "_text_config",
        lambda name, token = None: (types.SimpleNamespace(model_type = "gemma3_text"), name),
    )
    with pytest.raises(HTTPException) as err:
        training_routes._refuse_dspark_for_other_targets(req, False)
    assert err.value.status_code == 400 and "Qwen3" in err.value.detail
    monkeypatch.setattr(
        drafter,
        "_text_config",
        lambda name, token = None: (types.SimpleNamespace(model_type = "qwen3"), name),
    )
    training_routes._refuse_dspark_for_other_targets(req, False)

    def unreadable(name, token = None):
        raise OSError("offline")

    monkeypatch.setattr(drafter, "_text_config", unreadable)
    training_routes._refuse_dspark_for_other_targets(req, False)
    auto = TrainingStartRequest(**BASE, drafter = {"enabled": True})
    training_routes._refuse_dspark_for_other_targets(auto, False)


class _Queue(list):
    def put(self, item):
        self.append(item)


class _Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeDSparkDrafter:
    built = {}

    def __init__(self, target_layer_ids, mask_token_id, block_size):
        self.target_layer_ids = list(target_layer_ids)
        self.mask_token_id = mask_token_id
        self.block_size = block_size

    @classmethod
    def from_target(
        cls,
        target_model,
        target_layer_ids,
        mask_token_id,
        num_draft_layers = 5,
        block_size = 7,
        **_,
    ):
        cls.built = dict(
            target_layer_ids = target_layer_ids,
            mask_token_id = mask_token_id,
            num_draft_layers = num_draft_layers,
            block_size = block_size,
        )
        return cls(target_layer_ids, mask_token_id, block_size)

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok = True)
        Path(path, "config.json").write_text(json.dumps({"architectures": ["Qwen3DSparkModel"]}))
        Path(path, "model.safetensors").write_bytes(b"w")


class _FakeDSparkTrainer:
    def __init__(self, model, target_model, args, train_dataset, processing_class):
        self.args = args
        self.callbacks = []
        self.state = types.SimpleNamespace(global_step = 0, max_steps = 4, log_history = [])

    def add_callback(self, cb):
        self.callbacks.append(cb)

    def train(self):
        control = types.SimpleNamespace(should_training_stop = False)
        for cb in self.callbacks:
            cb.on_train_begin(self.args, self.state, control)
        for step in range(1, 5):
            self.state.global_step = step
            logs = {"loss": 1.0 / step, "dspark_ce_loss": 2.0, "dspark_top1_0": 0.25}
            self.state.log_history.append(logs)
            for cb in self.callbacks:
                cb.on_log(self.args, self.state, control, logs = logs)
                cb.on_step_end(self.args, self.state, control)
        return types.SimpleNamespace(metrics = {"train_loss": 0.4})


@pytest.fixture
def fake_dspark(monkeypatch):
    import torch

    spec = types.ModuleType("unsloth_zoo.speculative")
    spec.DSparkTrainingArguments = _Args
    spec.Qwen3DSparkDrafter = _FakeDSparkDrafter
    spec.UnslothDSparkTrainer = _FakeDSparkTrainer
    pkg = types.ModuleType("unsloth_zoo")
    pkg.speculative = spec
    monkeypatch.setitem(sys.modules, "unsloth_zoo", pkg)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.speculative", spec)
    from core.training import drafter

    monkeypatch.setattr(
        drafter,
        "capability_in_process",
        lambda name, token = None, **_: {
            "supported": True,
            "strategy": "eagle3",
            "has_native_mtp": False,
            "vllm": True,
            "llama_cpp": True,
            "dspark": True,
        },
    )
    monkeypatch.setattr(drafter, "_mtp_family", lambda config: (None, None))
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(vocab_size = 50, num_hidden_layers = 28, model_type = "qwen3")
    model.config.get_text_config = lambda: model.config

    class Tok:
        pad_token_id = 0
        eos_token_id = 1

        def __len__(self):
            return 40

    sft = types.SimpleNamespace(
        train_dataset = [{"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]}] * 20,
        optimizer = object(),
        lr_scheduler = object(),
        eval_dataset = None,
    )
    trainer = types.SimpleNamespace(
        model = model,
        tokenizer = Tok(),
        trainer = sft,
        should_stop = False,
        is_vlm = False,
        model_name = "Qwen/Qwen3-0.6B",
    )
    return drafter, trainer


def _config(**drafter):
    return {
        "model_name": "Qwen/Qwen3-0.6B",
        "max_seq_length": 64,
        "drafter": {
            "enabled": True,
            "strategy": "dspark",
            "data_source": "dataset",
            "max_examples": 16,
            "epochs": 1,
            "learning_rate": None,
            "draft_steps": 3,
            **drafter,
        },
    }


def test_phase_trains_saves_and_reports_dspark(fake_dspark, tmp_path):
    drafter, trainer = fake_dspark
    (tmp_path / "adapter_config.json").write_text("{}")
    q = _Queue()
    manifest = drafter.run_drafter_phase(
        trainer, _config(), str(tmp_path), q, lambda eq, m: eq.put({"type": "status", "message": m})
    )
    assert manifest["strategy"] == "dspark" and manifest["files"] == ["dspark"]
    assert manifest["engines"] == {"vllm": False, "llama_cpp": True}
    assert manifest["llama_cpp"] == {"spec_type": "draft-dspark", "spec_draft_n_max": 3}
    assert "vllm" not in manifest
    assert manifest["target_layer_ids"] == [1, 7, 13, 19, 25]
    assert manifest["block_size"] == 4 and manifest["mask_token_id"] == 40
    assert _FakeDSparkDrafter.built["num_draft_layers"] == 5
    assert (tmp_path / "dspark" / "config.json").is_file()
    assert drafter.read_manifest(str(tmp_path))["strategy"] == "dspark"
    assert manifest["metrics"]["dspark_top1_0"] == 0.25
    assert manifest["metrics"]["dspark_ce_loss"] == 2.0
    assert q[-1]["type"] == "drafter_progress" and q[-1]["state"] == "done"
    assert q[-1]["top1"] == 0.25
    assert any(
        e.get("top1") == 0.25
        for e in q
        if e["type"] == "drafter_progress" and e["state"] == "training"
    )
    assert all("DSpark" in e["message"] for e in q if e["type"] == "status")
    assert not (tmp_path / "drafter_tmp").exists()
    drafter.discard_drafter_artifacts(str(tmp_path))
    assert not (tmp_path / "dspark").exists() and not (tmp_path / "drafter.json").exists()


def test_phase_refuses_dspark_without_a_qwen3_target(fake_dspark, tmp_path, monkeypatch):
    drafter, trainer = fake_dspark
    monkeypatch.setattr(
        drafter,
        "capability_in_process",
        lambda name, token = None, **_: {
            "supported": True,
            "strategy": "eagle3",
            "dspark": False,
            "dspark_reason": "DSpark drafters train only for Qwen3 targets, not `llama`.",
        },
    )
    q = _Queue()
    assert drafter.run_drafter_phase(trainer, _config(), str(tmp_path), q, lambda *a: None) is None
    assert any("`llama`" in e.get("message", "") for e in q if e["type"] == "warning")
    assert not (tmp_path / "dspark").exists()


def _training_dir(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "adapter_config.json").write_text("{}")
    manifest = {
        "strategy": "dspark",
        "base_model": "Qwen/Qwen3-0.6B",
        "draft_steps": 3,
        "metrics": {"dspark_top1_0": 0.5},
        "engines": {"vllm": False, "llama_cpp": True},
        "files": ["dspark"],
    }
    (run / "drafter.json").write_text(json.dumps(manifest))
    (run / "dspark").mkdir()
    (run / "dspark" / "config.json").write_text(json.dumps({"architectures": ["Qwen3DSparkModel"]}))
    (run / "dspark" / "model.safetensors").write_bytes(b"w")
    return run


def test_dspark_manifest_needs_its_folder(tmp_path):
    from core.export.drafter_export import training_manifest

    run = _training_dir(tmp_path)
    assert training_manifest(str(run))["strategy"] == "dspark"
    (run / "dspark" / "config.json").unlink()
    assert training_manifest(str(run)) is None


def test_merged_export_copies_the_dspark_drafter(tmp_path):
    from core.export.drafter_export import (
        clear_stale,
        export_drafter_details,
        package_lora,
        package_merged,
    )

    run = _training_dir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    info = package_merged(str(run), str(out), verifier = "me/finetune")
    assert (out / "dspark" / "model.safetensors").read_bytes() == b"w"
    assert info["strategy"] == "dspark" and info["files"] == ["dspark"]
    assert info["vllm_command"] is None and info["engines"]["vllm"] is False
    assert export_drafter_details(str(out))["strategy"] == "dspark"
    assert package_merged(str(run), str(run))["files"] == ["dspark"]
    assert (run / "dspark" / "model.safetensors").is_file()
    lora = tmp_path / "lora"
    lora.mkdir()
    assert package_lora(str(run), str(lora)) is None
    clear_stale(str(out))
    assert not (out / "dspark").exists() and not (out / "drafter.json").exists()


def test_gguf_export_converts_dspark_beside_and_the_loader_pairs_it(tmp_path, monkeypatch):
    from core.export import drafter_export
    from utils.models.model_config import detect_dspark_file

    calls = {}

    def convert(
        drafter_dir,
        target_dir,
        out_path,
        outtype = "f16",
    ):
        calls.update(drafter_dir = drafter_dir, target_dir = target_dir, outtype = outtype)
        Path(out_path).write_bytes(b"GGUF")
        return out_path

    monkeypatch.setattr(drafter_export, "convert_dspark_to_gguf", convert)
    run = _training_dir(tmp_path)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_text("{}")
    gdir = tmp_path / "gguf"
    gdir.mkdir()
    q4 = gdir / "model.Q4_K_M.gguf"
    q8 = gdir / "model.Q8_0.gguf"
    for g in (q4, q8):
        g.write_bytes(b"GGUF")
    info, files = drafter_export.package_gguf(str(run), str(merged), str(gdir), [str(q4), str(q8)])
    name = "dspark-model-F16.gguf"
    assert calls["drafter_dir"] == str(run / "dspark") and calls["target_dir"] == str(merged)
    assert (gdir / name).is_file() and str(gdir / name) in files
    assert info["strategy"] == "dspark" and info["files"] == [name]
    assert info["llama_cpp_args"] == [
        "--model-draft",
        name,
        "--spec-type",
        "draft-dspark",
        "--spec-draft-n-max",
        "3",
    ]
    assert drafter_export.gguf_drafter_sidecar(str(q4))["strategy"] == "dspark"
    assert drafter_export.eagle3_sidecar_path(str(q4)) is None
    for g in (q4, q8):
        assert Path(detect_dspark_file(str(g))).name == name
    with pytest.raises(RuntimeError):
        drafter_export.package_gguf(str(run), None, str(gdir), [str(q4)])
    drafter_export.clear_stale(str(gdir), [str(q4)])
    assert not (gdir / name).exists()


def test_dspark_gguf_name_drops_the_quant():
    from core.export.drafter_export import dspark_gguf_name

    assert dspark_gguf_name(["/x/model.Q4_K_M.gguf"]) == "dspark-model-F16.gguf"
    assert dspark_gguf_name(["/x/my-run-Q8_0.gguf"]) == "dspark-my-run-F16.gguf"
    assert dspark_gguf_name([]) == "dspark-model-F16.gguf"


@pytest.mark.parametrize("ok", [True, False])
def test_dspark_gguf_converter_non_ascii_output_under_ascii_locale(tmp_path, monkeypatch, ok):
    from core.export import drafter_export

    script = tmp_path / "convert.py"
    script.write_text(
        "import sys\n"
        "out = sys.argv[sys.argv.index('--outfile') + 1]\n"
        f"if {ok!r}:\n"
        "    open(out, 'wb').write(b'GGUF')\n"
        "print('tensor blk.0.\\u6ce8\\u610f.weight')\n"
        "sys.stdout.flush()\n"
        "sys.stdout.buffer.write(b'stray \\xfc byte\\n')\n"
        "print('tokenizer \\u00e9 missing', file = sys.stderr)\n"
        f"sys.exit(0 if {ok!r} else 1)\n",
        encoding = "utf-8",
    )
    zoo = types.ModuleType("unsloth_zoo.speculative.eagle3")
    zoo._converter_path = lambda: str(script)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.speculative.eagle3", zoo)
    for key, value in {
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("PYTHONIOENCODING", raising = False)
    out = tmp_path / "out.gguf"
    if ok:
        assert drafter_export.convert_dspark_to_gguf("d", "t", str(out)) == str(out)
        return
    with pytest.raises(RuntimeError) as err:
        drafter_export.convert_dspark_to_gguf("d", "t", str(out))
    msg = str(err.value)
    assert "blk.0.\u6ce8\u610f.weight" in msg and "stray \ufffd byte" in msg
    assert "tokenizer \u00e9 missing" in msg
