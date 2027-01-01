# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

gguf = pytest.importorskip("gguf")

from utils.models import gguf_training
from utils.models.gguf_training import (
    GGUF_TRAINABLE_ARCHITECTURES,
    gguf_training_block_reason,
    read_gguf_lora_record,
    resolve_training_gguf,
    write_gguf_lora_record,
)

_REPO = Path(__file__).resolve().parents[3]


def _write_gguf(
    path: Path,
    architecture: str,
    kind: str = "model",
) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    writer = gguf.GGUFWriter(str(path), architecture)
    writer.add_type(kind)
    writer.add_tensor("token_embd.weight", __import__("numpy").zeros((4, 8), dtype = "float32"))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(gguf_training.sys, "platform", "linux")


def _core_packed_archs():
    source = (_REPO / "unsloth" / "models" / "gguf_packed_archs.py").read_text(encoding = "utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "EXTRA_GGUF_ARCHS" for t in node.targets
        ):
            return {key.value for key in node.value.keys}
    raise AssertionError("EXTRA_GGUF_ARCHS not found")


def test_trainable_architectures_cover_the_core_packed_loader():
    if not (_REPO / "unsloth" / "models" / "gguf_packed_archs.py").exists():
        pytest.skip("Unsloth Core source not beside Studio")
    core = _core_packed_archs()
    # transformers maps qwen35 / qwen35moe itself; Core adds the rest.
    assert GGUF_TRAINABLE_ARCHITECTURES == core | {"qwen35", "qwen35moe"}


@pytest.mark.parametrize(
    "architecture", ["qwen3", "qwen35", "llama", "gemma3", "muse-glimmer", "nemochonk"]
)
def test_a_supported_model_gguf_is_trainable(tmp_path, architecture):
    path = _write_gguf(tmp_path / f"{architecture}.gguf", architecture)
    assert gguf_training_block_reason(path) is None


def test_an_unsupported_architecture_names_itself(tmp_path):
    path = _write_gguf(tmp_path / "m.gguf", "bert")
    assert gguf_training_block_reason(path) == "Training on 'bert' GGUFs is not supported yet."


def test_an_adapter_gguf_is_not_a_training_base(tmp_path):
    path = _write_gguf(tmp_path / "lora.gguf", "qwen3", kind = "adapter")
    assert "LoRA adapter" in gguf_training_block_reason(path)


def test_an_unreadable_file_is_refused(tmp_path):
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"not a gguf")
    assert gguf_training_block_reason(path) == "This GGUF file could not be read."


def test_mac_refuses_gguf_training(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_training.sys, "platform", "darwin")
    path = _write_gguf(tmp_path / "q.gguf", "qwen3")
    assert "NVIDIA or AMD GPU" in gguf_training_block_reason(path)


def test_resolve_picks_the_file_and_the_variant(tmp_path):
    folder = tmp_path / "Qwen3-0.6B-GGUF"
    q4 = _write_gguf(folder / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    q8 = _write_gguf(folder / "Qwen3-0.6B-Q8_0.gguf", "qwen3")
    assert Path(resolve_training_gguf(str(q4))) == q4.absolute()
    assert Path(resolve_training_gguf(str(folder), "Q8_0")) == q8.absolute()
    assert Path(resolve_training_gguf(str(folder), "Q4_K_M")) == q4.absolute()
    assert resolve_training_gguf(str(tmp_path / "missing")) is None


def test_record_round_trip_and_refuses_a_path_outside_the_folder(tmp_path):
    base = _write_gguf(tmp_path / "base" / "m-Q4_K_M.gguf", "qwen3")
    run = tmp_path / "run"
    run.mkdir()
    write_gguf_lora_record(
        run, base_gguf = str(base), lora_gguf = str(run / "m-lora-q8_0.gguf"), outtype = "q8_0"
    )
    record = read_gguf_lora_record(run)
    assert record["base_gguf"] == str(base.absolute())
    assert record["lora_gguf"] == "m-lora-q8_0.gguf"
    assert record["lora_gguf_path"] == str(run / "m-lora-q8_0.gguf")
    (run / gguf_training.GGUF_LORA_RECORD).write_text(
        json.dumps({"base_gguf": str(base), "lora_gguf": "../escape.gguf"})
    )
    assert read_gguf_lora_record(run) is None


def test_inventory_marks_supported_gguf_rows_trainable(tmp_path):
    from hub.services.models.common import _capabilities_for_format

    good = _write_gguf(tmp_path / "good" / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    bad = _write_gguf(tmp_path / "bad" / "bert-Q8_0.gguf", "bert")
    caps = _capabilities_for_format("gguf", "models_dir", gguf_path = good)
    assert caps.can_train and caps.train_block_reason is None and caps.can_chat
    caps = _capabilities_for_format("gguf", "models_dir", gguf_path = bad.parent)
    assert not caps.can_train and "bert" in caps.train_block_reason
    assert not _capabilities_for_format("gguf", "hf_cache", partial = True, gguf_path = good).can_train
    assert not _capabilities_for_format("gguf", "hf_cache").can_train
    assert _capabilities_for_format("safetensors", "models_dir").can_train


def test_inventory_reads_a_split_gguf_kept_in_a_quant_subfolder(tmp_path):
    # Regression: the root holds only the mmproj; the split quant is in a subfolder.
    from hub.services.models.common import _capabilities_for_format

    snapshot = tmp_path / "snapshot"
    for index in (1, 2):
        _write_gguf(
            snapshot / "UD-IQ1_S" / f"Qwen4-35B-A3B-UD-IQ1_S-0000{index}-of-00002.gguf", "qwen4exp"
        )
    _write_gguf(snapshot / "mmproj-F16.gguf", "clip")
    caps = _capabilities_for_format("gguf", "hf_cache", gguf_path = snapshot)
    assert caps.can_train and caps.train_block_reason is None, caps.train_block_reason
    other = tmp_path / "other"
    _write_gguf(other / "Q8_0" / "bert-Q8_0.gguf", "bert")
    caps = _capabilities_for_format("gguf", "hf_cache", gguf_path = other)
    assert not caps.can_train and "bert" in caps.train_block_reason
    lone = tmp_path / "lone"
    _write_gguf(lone / "sub" / "mmproj-F16.gguf", "clip")
    caps = _capabilities_for_format("gguf", "hf_cache", gguf_path = lone)
    assert caps.train_block_reason == "This GGUF could not be read."


def test_worker_gate_admits_only_a_checked_gguf():
    from core.training.worker import _untrainable_model_format_error
    assert "inference-only" in _untrainable_model_format_error({"model_format": "gguf"})
    assert (
        _untrainable_model_format_error({"model_format": "gguf", "gguf_file": "/x/m.gguf"}) is None
    )


def test_gguf_training_uses_its_own_transformers_sidecar(monkeypatch, tmp_path):
    from utils import transformers_version as tv

    assert tv.TRANSFORMERS_GGUF_VERSION == "5.18.0"
    assert f"transformers=={tv.TRANSFORMERS_GGUF_VERSION}" in tv._VENV_T5_GGUF_PACKAGES
    monkeypatch.setattr(tv, "_venv_dir_is_valid_and_undamaged", lambda *a: False)
    monkeypatch.setattr(tv, "hf_env_offline", lambda: False)
    assert tv.gguf_training_transformers_ready() == (True, "5.18.0")
    monkeypatch.setattr(tv, "hf_env_offline", lambda: True)
    ready, why = tv.gguf_training_transformers_ready()
    assert not ready and "offline" in why
    monkeypatch.setattr(tv, "_venv_dir_is_valid_and_undamaged", lambda *a: True)
    assert tv.gguf_training_transformers_ready() == (True, "5.18.0")

    sidecar = tmp_path / ".venv_t5_gguf"
    monkeypatch.setattr(tv, "_VENV_T5_GGUF_DIR", str(sidecar))
    monkeypatch.setattr(tv, "_ensure_venv_t5_gguf_exists", lambda *a: False)
    with pytest.raises(RuntimeError, match = "5.18.0"):
        tv.activate_transformers_for_gguf_training()
    monkeypatch.setattr(tv, "_ensure_venv_t5_gguf_exists", lambda *a: True)
    monkeypatch.setattr(tv.sys, "path", list(tv.sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    tv.activate_transformers_for_gguf_training()
    assert tv.sys.path[0] == str(sidecar)
    assert tv.os.environ["PYTHONPATH"].split(tv.os.pathsep)[0] == str(sidecar)


@pytest.mark.parametrize("architecture", ["inkling2", "inkling2_loop"])
def test_inkling2_ggufs_train_in_a_sidecar_that_ships_their_model_types(
    monkeypatch, tmp_path, architecture
):
    from utils import transformers_version as tv

    # 5.24 is the first transformers with every Inkling 2 model type; the 5.18 GGUF pin cannot build the model.
    assert architecture in GGUF_TRAINABLE_ARCHITECTURES
    inkling = _write_gguf(tmp_path / "Inkling-2-Mini-UD-IQ1_S.gguf", architecture)
    qwen = _write_gguf(tmp_path / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    assert tv.gguf_training_transformers_version(inkling) == "5.24.0"
    assert tv.gguf_training_transformers_version(qwen) == "5.18.0"
    assert tv.gguf_training_transformers_version(None) == "5.18.0"
    assert tv._VENV_T5_GGUF_524_PACKAGES[0] == "transformers==5.24.0"
    assert tv._VENV_T5_GGUF_524_PACKAGES[1:] == tv._VENV_T5_GGUF_PACKAGES[1:]

    checked = []
    monkeypatch.setattr(
        tv, "_venv_dir_is_valid_and_undamaged", lambda d, p: checked.append((d, p)) or False
    )
    monkeypatch.setattr(tv, "hf_env_offline", lambda: True)
    ready, why = tv.gguf_training_transformers_ready(inkling)
    assert not ready and "transformers 5.24.0" in why and "offline" in why
    assert checked[-1] == (tv._VENV_T5_GGUF_524_DIR, tv._VENV_T5_GGUF_524_PACKAGES)
    ready, why = tv.gguf_training_transformers_ready(qwen)
    assert not ready and "transformers 5.18.0" in why
    assert checked[-1] == (tv._VENV_T5_GGUF_DIR, tv._VENV_T5_GGUF_PACKAGES)
    monkeypatch.setattr(tv, "hf_env_offline", lambda: False)
    assert tv.gguf_training_transformers_ready(inkling) == (True, "5.24.0")
    # 5.24 requires Python 3.11; a 3.10 install is refused at start, the 5.18 sidecar still trains there.
    real_version = tv.sys.version_info
    monkeypatch.setattr(tv.sys, "version_info", (3, 10, 14, "final", 0))
    ready, why = tv.gguf_training_transformers_ready(inkling)
    assert not ready and "Python 3.11" in why and "Python 3.10" in why
    assert tv.gguf_training_transformers_ready(qwen) == (True, "5.18.0")
    monkeypatch.setattr(tv.sys, "version_info", real_version)

    built = []
    monkeypatch.setattr(tv, "_ensure_venv_dir", lambda d, p, label: built.append((d, p)) or True)
    monkeypatch.setattr(tv.sys, "path", list(tv.sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.delenv("USE_HUB_KERNELS", raising = False)
    tv.activate_transformers_for_gguf_training(qwen)
    assert built[-1] == (tv._VENV_T5_GGUF_DIR, tv._VENV_T5_GGUF_PACKAGES)
    assert tv.sys.path[0] == tv._VENV_T5_GGUF_DIR
    assert "USE_HUB_KERNELS" not in tv.os.environ
    tv.activate_transformers_for_gguf_training(inkling)
    assert built[-1] == (tv._VENV_T5_GGUF_524_DIR, tv._VENV_T5_GGUF_524_PACKAGES)
    assert tv.sys.path[0] == tv._VENV_T5_GGUF_524_DIR
    assert tv.os.environ["PYTHONPATH"].split(tv.os.pathsep)[0] == tv._VENV_T5_GGUF_524_DIR
    # Its loads run local_files_only, where an uncached Hub kernel would fail the load.
    assert tv.os.environ["USE_HUB_KERNELS"] == "NO"


def test_start_and_worker_pick_the_sidecar_from_the_gguf(tmp_path, monkeypatch):
    from routes import training as route
    from utils import transformers_version as tv

    path = _write_gguf(tmp_path / "Inkling-2-Mini-UD-IQ1_S.gguf", "inkling2_loop")
    asked = []
    monkeypatch.setattr(
        tv, "gguf_training_transformers_ready", lambda *a: asked.append(a) or (True, "5.24.0")
    )
    route._gguf_training_preflight(_request(model_name = str(path)), str(path), None)
    assert [Path(a[0]) for a in asked] == [path.absolute()]
    worker = (_REPO / "studio" / "backend" / "core" / "training" / "worker.py").read_text(
        encoding = "utf-8"
    )
    assert 'activate_transformers_for_gguf_training(config["gguf_file"])' in worker


def test_gguf_training_pin_runs_the_packed_load():
    from packaging.version import Version
    from utils import transformers_version as tv

    tree = ast.parse((_REPO / "unsloth" / "models" / "gguf_packed.py").read_text(encoding = "utf-8"))
    minimum = next(
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "GGUF_PACKED_MIN_TRANSFORMERS" for t in node.targets)
    )
    assert Version(tv.TRANSFORMERS_GGUF_VERSION) >= Version(minimum)
    trainer = ast.parse(
        (_REPO / "studio" / "backend" / "core" / "training" / "trainer.py").read_text(
            encoding = "utf-8"
        )
    )
    load = next(
        node
        for node in ast.walk(trainer)
        if isinstance(node, ast.FunctionDef) and node.name == "_load_gguf_model"
    )
    packed = [
        kw.value.value
        for call in ast.walk(load)
        if isinstance(call, ast.Call)
        for kw in call.keywords
        if kw.arg == "gguf_packed"
    ]
    assert packed == [True]


def _request(**overrides):
    values = dict(
        model_name = "",
        model_local_path = None,
        gguf_variant = None,
        training_type = "LoRA/QLoRA",
        use_lora = True,
        is_dataset_image = False,
        is_dataset_audio = False,
        is_embedding = False,
        is_decision = False,
        use_dora = False,
        use_loftq = False,
        drafter = None,
    )
    values.update(overrides)
    # The real request model, so fields added later get their defaults (#24022).
    from models.training import TrainingStartRequest

    return TrainingStartRequest.model_construct(**values)


def test_start_preflight_resolves_the_file_and_refuses_what_packed_cannot_do(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from routes import training as route
    from utils import transformers_version as tv

    path = _write_gguf(tmp_path / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    monkeypatch.setattr(tv, "gguf_training_transformers_ready", lambda *a: (True, "5.18.0"))
    result = route._gguf_training_preflight(_request(model_name = str(path)), str(path), None)
    assert Path(result.gguf_file) == path.absolute()

    for override, needle in (
        ({"training_type": "Full Finetuning"}, "full finetuning"),
        ({"is_dataset_image": True}, "image or audio"),
        ({"use_dora": True}, "DoRA"),
        ({"use_pissa": True}, "PiSSA"),
    ):
        with pytest.raises(HTTPException) as caught:
            route._gguf_training_preflight(
                _request(model_name = str(path), **override), str(path), None
            )
        assert caught.value.detail["code"] == "training_gguf_settings_unsupported"
        assert needle in caught.value.detail["message"]

    bad = _write_gguf(tmp_path / "b" / "bert.gguf", "bert")
    with pytest.raises(HTTPException) as caught:
        route._gguf_training_preflight(_request(model_name = str(bad)), str(bad), None)
    assert caught.value.detail["code"] == "training_gguf_unsupported"

    with pytest.raises(HTTPException) as caught:
        route._gguf_training_preflight(_request(), str(tmp_path / "nope"), None)
    assert caught.value.detail["code"] == "training_gguf_not_downloaded"

    monkeypatch.setattr(tv, "gguf_training_transformers_ready", lambda *a: (False, "offline"))
    with pytest.raises(HTTPException) as caught:
        route._gguf_training_preflight(_request(model_name = str(path)), str(path), None)
    assert caught.value.status_code == 409
    assert caught.value.detail == {"code": "training_gguf_needs_transformers", "message": "offline"}


def test_worker_config_carries_the_gguf_file():
    from core.training.training import _build_training_worker_config

    config = _build_training_worker_config(
        {"model_name": "/m", "format_type": "auto", "gguf_file": "/m/x.gguf"}
    )
    assert config["gguf_file"] == "/m/x.gguf"
    assert (
        _build_training_worker_config({"model_name": "/m", "format_type": "auto"})["gguf_file"]
        is None
    )


def test_a_gguf_run_and_its_checkpoints_name_their_base(tmp_path):
    from utils.models.gguf_training import gguf_training_base

    base = _write_gguf(tmp_path / "cache" / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    run = tmp_path / "outputs" / "run"
    (run / "checkpoint-30").mkdir(parents = True)
    (run / "adapter_config.json").write_text(json.dumps({"unsloth_gguf_file": str(base)}))
    (run / "checkpoint-30" / "adapter_config.json").write_text(json.dumps({"r": 16}))
    assert gguf_training_base(run) == str(base.absolute())
    # A Trainer checkpoint inside the run has no record of its own: the run's names the base.
    assert gguf_training_base(run / "checkpoint-30") == str(base.absolute())
    other = tmp_path / "outputs" / "other"
    other.mkdir()
    write_gguf_lora_record(other, base_gguf = str(base), lora_gguf = "x.gguf", outtype = "q8_0")
    assert gguf_training_base(other) == str(base.absolute())
    base.unlink()
    assert gguf_training_base(run) is None
    plain = tmp_path / "outputs" / "plain"
    plain.mkdir()
    (plain / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "x/y"}))
    assert gguf_training_base(plain) is None
    assert gguf_training_base(tmp_path / "missing") is None


def test_reloading_a_gguf_run_activates_the_gguf_sidecar(tmp_path, monkeypatch):
    from utils import transformers_version as tv

    base = _write_gguf(tmp_path / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    run = tmp_path / "run"
    run.mkdir()
    (run / "adapter_config.json").write_text(json.dumps({"unsloth_gguf_file": str(base)}))
    called = []
    monkeypatch.setattr(tv, "activate_transformers_for_gguf_training", called.append)
    monkeypatch.setattr(
        tv, "get_transformers_activation_tier", lambda *a, **k: pytest.fail("tier probed")
    )
    tv.activate_transformers_for_subprocess(str(run))
    # The base names the sidecar: an Inkling 2 run reloads on the newer one.
    assert called == [str(base.absolute())]


def test_an_exported_lora_gguf_is_named_after_its_base_and_recorded(tmp_path):
    from utils.models.gguf_training import record_exported_gguf_lora

    base = _write_gguf(tmp_path / "snap" / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    out = tmp_path / "export"
    out.mkdir()
    # The converter names it after the base folder: a Hub snapshot hash for a cached GGUF.
    raw = out / "50968a4468ef4233ed78cd7c3de230dd1d61a56b-lora-q8_0.gguf"
    raw.write_bytes(b"lora")
    final = record_exported_gguf_lora(out, [str(raw)], str(base), "q8_0")
    assert final == [str(out / "Qwen3-0.6B-Q4_K_M-lora-q8_0.gguf")]
    assert not raw.exists()
    record = read_gguf_lora_record(out)
    assert record["lora_gguf"] == "Qwen3-0.6B-Q4_K_M-lora-q8_0.gguf"
    assert record["base_gguf"] == str(base.absolute())
    assert record["architecture"] == "qwen3"
    split = _write_gguf(tmp_path / "snap" / "M-Q8_0-00001-of-00002.gguf", "qwen3")
    raw2 = out / "x-lora-f16.gguf"
    raw2.write_bytes(b"lora")
    assert record_exported_gguf_lora(out, [str(raw2)], str(split), "f16") == [
        str(out / "M-Q8_0-lora-f16.gguf")
    ]
    raw3 = out / "y-lora-q8_0.gguf"
    raw3.write_bytes(b"lora")
    assert record_exported_gguf_lora(out, [str(raw3)], str(base), "q8_0") == [str(raw3)]


def test_an_offline_start_trains_a_cached_gguf_repo(tmp_path, monkeypatch):
    from unittest.mock import patch

    from models.training import TrainingStartRequest
    from routes import training as route

    snapshot = tmp_path / "models--unsloth--Qwen3-0.6B-GGUF" / "snapshots" / "abc"
    path = _write_gguf(snapshot / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    monkeypatch.setattr(gguf_training, "resolve_training_gguf", lambda *_a, **_k: str(path))
    request = TrainingStartRequest(
        model_name = "unsloth/Qwen3-0.6B-GGUF",
        model_format = "gguf",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "org/dataset",
    )
    preflight = []
    with (
        patch.object(route, "hf_env_offline", return_value = True),
        patch.object(route, "cached_read_refused", return_value = False),
        patch.object(route, "_hub_unreachable", return_value = False),
        patch("core.training.training._resolve_model_snapshot", return_value = None),
        patch.object(
            route,
            "_gguf_training_preflight",
            side_effect = lambda *a, **k: preflight.append(a) or "ok",
        ),
    ):
        assert route._reject_untrainable_model_request(request) == "ok"
    assert preflight and preflight[0][1] == "unsloth/Qwen3-0.6B-GGUF"


def _trainer_methods(*names):
    import contextlib
    import logging
    import os

    source = (_REPO / "studio" / "backend" / "core" / "training" / "trainer.py").read_text(
        encoding = "utf-8"
    )
    cls = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer"
    )
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {
        "os": os,
        "json": json,
        "Path": Path,
        "contextlib": contextlib,
        "logger": logging.getLogger(__name__),
        "_bitsandbytes_allows_4bit": lambda: False,
    }
    exec(compile(ast.Module(body = fns, type_ignores = []), "trainer.py", "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def test_a_failed_lora_gguf_export_keeps_the_base_marker(tmp_path):
    base = _write_gguf(tmp_path / "base" / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    out = tmp_path / "run"
    out.mkdir()
    (out / "adapter_config.json").write_text(json.dumps({"r": 16}))

    class _Model:
        def save_pretrained_gguf(self, directory, *_a, **_k):
            # Core re-saves the PEFT config, then the converter fails (offline, no llama.cpp).
            (Path(directory) / "adapter_config.json").write_text(json.dumps({"r": 16}))
            raise RuntimeError("no llama.cpp")

    methods = _trainer_methods("_export_gguf_lora", "_patch_adapter_config")
    trainer = SimpleNamespace(
        gguf_file = str(base),
        gguf_lora_outtype = None,
        model = _Model(),
        tokenizer = None,
        load_in_4bit = False,
        is_cpt = False,
        _update_progress = lambda **_k: None,
    )
    trainer._patch_adapter_config = lambda d: methods._patch_adapter_config(trainer, d)
    methods._export_gguf_lora(trainer, str(out))
    assert gguf_training.gguf_training_base(str(out)) == str(base.absolute())


@pytest.mark.parametrize(
    "offload_layers, expected",
    [(0, None), (6, 6), ("auto", "auto")],
)
def test_a_gguf_load_forwards_a_fixed_offload_count(offload_layers, expected, monkeypatch):
    import types

    calls = []

    class _FastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs):
            calls.append(kwargs)
            return object(), "tok"

    monkeypatch.setitem(
        sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel = _FastLanguageModel)
    )
    methods = _trainer_methods("_load_gguf_model", "_offload_load_kwargs")
    trainer = SimpleNamespace(
        gguf_file = "/models/Qwen3-0.6B-Q4_K_M.gguf",
        _offload_layers = offload_layers,
        _prefetch_depth = 2,
        _offload_plan_shape = {},
    )
    trainer._offload_load_kwargs = lambda d = None: methods._offload_load_kwargs(trainer, d)
    methods._load_gguf_model(trainer, 2048, "auto", "unsloth")
    assert calls[0].get("offload_layers") == expected
    assert calls[0]["gguf_packed"] is True


def test_a_local_folder_trains_its_default_gguf_not_the_first_scan_hit(tmp_path, monkeypatch):
    from unittest.mock import patch

    from models.training import TrainingStartRequest
    from routes import training as route

    small = _write_gguf(tmp_path / "Qwen3-0.6B-Q2_K.gguf", "qwen3")
    large = _write_gguf(tmp_path / "Qwen3-0.6B-Q8_0.gguf", "qwen3")
    with open(large, "ab") as f:
        f.write(b"\0" * 4096)
    request = TrainingStartRequest(
        model_name = str(tmp_path),
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "org/dataset",
    )
    seen = []
    with (
        patch.object(route, "_detect_local_gguf", return_value = str(small)),
        patch.object(
            route,
            "_gguf_training_preflight",
            side_effect = lambda *a, **k: seen.append(k["search_path"]) or "ok",
        ),
    ):
        assert route._reject_untrainable_model_request(request) == "ok"
    assert Path(gguf_training.resolve_training_gguf(str(tmp_path), None, seen[0])) == large


def test_each_checkpoint_of_a_gguf_run_names_its_base(tmp_path):
    pytest.importorskip("transformers")
    base = _write_gguf(tmp_path / "base" / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    out = tmp_path / "run"
    checkpoint = out / "checkpoint-5"
    checkpoint.mkdir(parents = True)
    (checkpoint / "adapter_config.json").write_text(json.dumps({"r": 16}))

    methods = _trainer_methods(
        "_create_progress_callback", "_record_training_in_checkpoint", "_patch_adapter_config"
    )
    trainer = SimpleNamespace(gguf_file = str(base), load_in_4bit = False, is_cpt = False)
    trainer._patch_adapter_config = lambda d: methods._patch_adapter_config(trainer, d)
    trainer._record_training_in_checkpoint = lambda *a: methods._record_training_in_checkpoint(
        trainer, *a
    )
    callback = methods._create_progress_callback(trainer)
    callback.on_save(
        SimpleNamespace(output_dir = str(out)),
        SimpleNamespace(global_step = 5, is_world_process_zero = True),
        None,
    )
    assert gguf_training.gguf_training_base(str(checkpoint)) == str(base.absolute())


def test_a_symlinked_gguf_keeps_its_name_at_start(tmp_path, monkeypatch):
    from unittest.mock import patch

    from models.training import TrainingStartRequest
    from routes import training as route

    blob = tmp_path / "blobs" / ("a" * 64)
    blob.parent.mkdir()
    _write_gguf(tmp_path / "src.gguf", "qwen3").rename(blob)
    link = tmp_path / "snapshots" / "abc" / "Qwen3-0.6B-Q4_K_M.gguf"
    link.parent.mkdir(parents = True)
    link.symlink_to(blob)
    request = TrainingStartRequest(
        model_name = str(link),
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "org/dataset",
    )
    seen = []
    with patch.object(
        route,
        "_gguf_training_preflight",
        side_effect = lambda *a, **k: seen.append(k["search_path"]) or "ok",
    ):
        assert route._reject_untrainable_model_request(request) == "ok"
    assert gguf_training.resolve_training_gguf(str(link), None, seen[0]) == str(link)


def test_a_cached_gguf_start_ignores_a_local_path_outside_the_repo_cache(tmp_path, monkeypatch):
    from routes import training as route

    cache = tmp_path / "hub"
    mine = cache / "models--unsloth--Qwen3-0.6B-GGUF" / "snapshots" / "abc"
    other = cache / "models--someone--private-GGUF" / "snapshots" / "def"
    for snapshot in (mine, other):
        _write_gguf(snapshot / "model-Q4_K_M.gguf", "qwen3")
    from hub.utils import hf_cache_state

    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *a, **k: [cache])
    assert route._repo_cache_path("unsloth/Qwen3-0.6B-GGUF", str(other)) is None
    assert Path(route._repo_cache_path("unsloth/Qwen3-0.6B-GGUF", str(mine))) == mine.resolve()


@pytest.mark.parametrize("offline", [True, False])
def test_a_picked_gguf_trains_its_gguf_beside_safetensors(tmp_path, offline):
    from unittest.mock import patch

    from models.training import TrainingStartRequest
    from routes import training as route

    snapshot = tmp_path / "models--unsloth--Qwen3-0.6B" / "snapshots" / "abc"
    gguf = _write_gguf(snapshot / "Qwen3-0.6B-Q4_K_M.gguf", "qwen3")
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"\0" * 16)
    common = dict(training_type = "LoRA/QLoRA", format_type = "alpaca", hf_dataset = "org/dataset")
    requests = [
        TrainingStartRequest(model_name = str(snapshot), model_format = "gguf", **common),
        TrainingStartRequest(
            model_name = "unsloth/Qwen3-0.6B", model_format = "gguf", model_known_cached = True, **common
        ),
    ]
    for request in requests:
        seen = []
        with (
            patch.object(route, "hf_env_offline", return_value = offline),
            patch.object(route, "cached_read_refused", return_value = False),
            patch.object(route, "_hub_unreachable", return_value = offline),
            patch("core.training.training._resolve_model_snapshot", return_value = str(snapshot)),
            patch.object(
                route,
                "_gguf_training_preflight",
                side_effect = lambda *a, **k: seen.append(k.get("search_path")) or "ok",
            ),
        ):
            try:
                result = route._reject_untrainable_model_request(request)
            except Exception as error:  # surfaced below
                result = error
        assert result == "ok", (request.model_name, result)
        assert Path(gguf_training.resolve_training_gguf(request.model_name, None, seen[0])) == gguf


def test_reloading_a_gguf_run_whose_base_left_the_cache_activates_its_recorded_sidecar(
    tmp_path, monkeypatch
):
    """Export downloads the base again, after the transformers switch: the run's record names the sidecar."""
    from utils import transformers_version as tv
    from utils.models.gguf_training import GGUF_LORA_RECORD

    gone = tmp_path / "old_hub" / "models--unsloth--Inkling-2-Mini-GGUF" / "snapshots" / "rev1"
    run = tmp_path / "run"
    run.mkdir()
    (run / "adapter_config.json").write_text(
        json.dumps({"unsloth_gguf_file": str(gone / "Inkling-2-Mini-UD-IQ1_S.gguf")})
    )
    (run / GGUF_LORA_RECORD).write_text(
        json.dumps(
            {
                "base_gguf": str(gone / "Inkling-2-Mini-UD-IQ1_S.gguf"),
                "lora_gguf": "Inkling-2-Mini-UD-IQ1_S-lora-q8_0.gguf",
                "architecture": "inkling2",
            }
        )
    )
    called = []
    monkeypatch.setattr(
        tv,
        "activate_transformers_for_gguf_training",
        lambda gguf_file = None, architecture = None: called.append((gguf_file, architecture)),
    )
    monkeypatch.setattr(
        tv, "get_transformers_activation_tier", lambda *a, **k: pytest.fail("tier probed")
    )
    tv.activate_transformers_for_subprocess(str(run))
    assert called == [(None, "inkling2")]
    assert tv._gguf_sidecar(architecture = "inkling2")[0] == tv.TRANSFORMERS_GGUF_524_VERSION
    assert tv._gguf_sidecar(architecture = "qwen3")[0] == tv.TRANSFORMERS_GGUF_VERSION


def test_a_checkpoint_of_a_gguf_run_whose_base_left_the_cache_reads_its_run_architecture(tmp_path):
    from utils.models.gguf_training import GGUF_LORA_RECORD, gguf_training_origin

    gone = tmp_path / "old_hub" / "models--unsloth--Inkling-2-Mini-GGUF" / "snapshots" / "rev1"
    base = str(gone / "Inkling-2-Mini-UD-IQ1_S.gguf")
    run = tmp_path / "run"
    checkpoint = run / "checkpoint-10"
    checkpoint.mkdir(parents = True)
    (checkpoint / "adapter_config.json").write_text(json.dumps({"unsloth_gguf_file": base}))
    (run / GGUF_LORA_RECORD).write_text(
        json.dumps(
            {
                "base_gguf": base,
                "lora_gguf": "Inkling-2-Mini-UD-IQ1_S-lora-q8_0.gguf",
                "architecture": "inkling2",
            }
        )
    )
    origin = gguf_training_origin(checkpoint)
    assert origin["repo"] == "unsloth/Inkling-2-Mini-GGUF" and origin["revision"] == "rev1"
    assert origin["architecture"] == "inkling2"
