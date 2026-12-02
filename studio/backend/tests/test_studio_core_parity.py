# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model that finetunes in Unsloth Core must finetune through Studio's backend too.

Each case builds a tiny random checkpoint offline, then runs two arms in fresh processes
(tests/_studio_core_parity.py): Core as a notebook calls it, and Studio through its own training
worker and export worker. The arms must agree on success, on every from_pretrained /
get_peft_model kwarg (minus a short Studio-only allowlist), on which label tokens train, and on
the merged 16-bit result, which must load back with plain transformers.

CPU cases run on the CPU backend (16-bit LoRA). 4-bit cases need CUDA and are marked gpu:
    cd studio/backend && python -m pytest tests/test_studio_core_parity.py -m gpu -o addopts=
"""

from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

import _studio_core_parity as parity  # noqa: E402

needs_unsloth = pytest.mark.skipif(
    importlib.util.find_spec("unsloth_zoo") is None or importlib.util.find_spec("trl") is None,
    reason = "the arms import unsloth, which needs unsloth_zoo and trl",
)

_UNSET = "<unset>"

# Keys only Studio passes. Each maps to the values allowed here and why; any other value diverges.
STUDIO_ONLY_FROM_PRETRAINED = {
    "on_model_resolved": (
        ("<callable>",),
        "progress hook: reports the resolved repo to the download monitor",
    ),
    "token": ((None, ""), "Studio forwards the signed-in HF token; no token in these runs"),
    "use_exact_model_name": ((False,), "True only when Studio pins a cached snapshot revision"),
    "device_map": (
        ("sequential",),
        "Studio passes get_device_map(); one device gives 'sequential', the GPU loader default",
    ),
}
STUDIO_ONLY_GET_PEFT_MODEL = {
    "use_dora": ((False,), "Studio always forwards its DoRA toggle; off is the Core behaviour"),
}

# Archs the CPU subset runs in Studio backend CI; the rest run where a GPU is present.
CPU_CASES = ("llama", "qwen3")


def _arch_known(model_type: str) -> bool:
    from transformers import CONFIG_MAPPING
    return model_type in CONFIG_MAPPING


def _cases():
    params = []
    for name in [*parity.CASES, *parity.extra_cases()]:
        cpu_marks = [] if name in CPU_CASES else [pytest.mark.gpu]
        params.append(pytest.param(name, "16bit", "cpu", id = f"{name}-16bit-cpu", marks = cpu_marks))
        if name == FAULT_CASE:
            # The 4-bit request on the CPU backend: the forced 16-bit fault is caught without a GPU.
            params.append(pytest.param(name, "4bit", "cpu", id = f"{name}-4bit-cpu"))
        for mode in ("16bit", "4bit"):
            params.append(
                pytest.param(name, mode, "cuda", id = f"{name}-{mode}-cuda", marks = [pytest.mark.gpu])
            )
    return params


def _arm_env(
    arm_dir: Path,
    device: str,
    studio: bool,
    pythonpath: str | None = None,
) -> dict:
    env = dict(os.environ)
    # Knobs the backend conftest sets for in-process tests; a real Studio worker never sees them.
    for key in (
        "UNSLOTH_STUDIO_DISABLE_DEVICE_PROBE",
        "UNSLOTH_NVIDIA_LIBRARY_PROBE",
        "UNSLOTH_VULKAN_DEVICE_PROBE",
        "UNSLOTH_SETTLE_DELAY_S",
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_IS_PRESENT",
        "PYTEST_CURRENT_TEST",
    ):
        env.pop(key, None)
    if studio:
        # Set by studio/backend/run.py for every Studio process.
        env["UNSLOTH_IS_PRESENT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        ([pythonpath] if pythonpath else [])
        + [str(parity.REPO_ROOT), str(parity.BACKEND_DIR)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env.update(
        # STUDIO_PARITY_STUDIO_HOME shares one home, so transformers sidecars install once per machine.
        UNSLOTH_STUDIO_HOME = os.environ.get("STUDIO_PARITY_STUDIO_HOME")
        or str(arm_dir / "studio_home"),
        HF_HUB_OFFLINE = "1",
        HF_DATASETS_CACHE = str(arm_dir / "hf_datasets"),
        UNSLOTH_COMPILE_LOCATION = str(arm_dir / "compiled"),
        OMP_NUM_THREADS = env.get("OMP_NUM_THREADS", "2"),
        PYTHONUNBUFFERED = "1",
    )
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _launch(
    arm: str,
    label: str,
    spec: dict,
    tmp_path: Path,
    device: str,
    pythonpath = None,
):
    arm_dir = tmp_path / label
    arm_dir.mkdir(parents = True, exist_ok = True)
    spec_path = arm_dir / "spec.json"
    spec_path.write_text(json.dumps(spec))
    out_path = arm_dir / "result.json"
    log = open(arm_dir / "arm.log", "w")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(_TESTS / "_studio_core_parity.py"),
            arm,
            str(spec_path),
            str(out_path),
        ],
        env = _arm_env(arm_dir, device, studio = arm.startswith("studio"), pythonpath = pythonpath),
        cwd = str(arm_dir),
        stdout = log,
        stderr = subprocess.STDOUT,
    )
    return proc, out_path, log


def _collect(
    proc,
    out_path: Path,
    log,
    timeout: int = 900,
) -> dict:
    try:
        proc.wait(timeout = timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    log.close()
    if not out_path.exists():
        tail = Path(log.name).read_text(errors = "replace")[-4000:]
        return {
            "ok": False,
            "error": f"arm process exited {proc.returncode} without a result",
            "log": tail,
        }
    result = json.loads(out_path.read_text())
    if not result.get("ok"):
        result["log"] = Path(log.name).read_text(errors = "replace")[-4000:]
    return result


def run_arms(
    tmp_path: Path,
    case: str,
    mode: str,
    device: str,
    faults = (),
) -> dict:
    """Core, Studio training and each faulted Studio run in parallel; then Studio's export."""
    model_dir = parity.build_case(case, tmp_path / "model")
    spec = {
        "model_dir": str(model_dir),
        "dataset": str(parity.write_dataset(tmp_path / "chat.jsonl")),
        "max_seq_length": parity.MAX_SEQ_LENGTH,
        "load_in_4bit": mode == "4bit",
        "core_dir": str(tmp_path / "core" / "out"),
        "studio_dir": str(tmp_path / "studio" / "out"),
    }
    running = {"core": _launch("core", "core", spec, tmp_path, device)}
    run_id = uuid.uuid4().hex[:12]
    running["studio"] = _launch(
        "studio-train", "studio", {**spec, "output_name": f"parity_{run_id}"}, tmp_path, device
    )
    for fault in faults:
        running[fault] = _launch(
            "studio-train",
            f"fault_{fault}",
            {**spec, "fault": fault, "output_name": f"parity_{run_id}_{fault}"},
            tmp_path,
            device,
        )
    results = {label: _collect(*handle) for label, handle in running.items()}
    results["export"] = None
    results["loads"] = {}
    if results["studio"].get("ok"):
        export_spec = {**spec, "studio_lora_dir": results["studio"]["lora_dir"]}
        results["export"] = _collect(
            *_launch("studio-export", "export", export_spec, tmp_path, device)
        )
    loading = {}
    for label, result in (("Core", results["core"]), ("Studio", results["export"])):
        if result and result.get("merged_dir"):
            loading[label] = _launch(
                "load-merged",
                f"load_{label.lower()}",
                {"merged_dir": result["merged_dir"]},
                tmp_path,
                "cpu",
                pythonpath = result.get("transformers_root"),
            )
    results["loads"] = {label: _collect(*handle) for label, handle in loading.items()}
    return results


def _effective(record: dict, key: str):
    if key in record["kwargs"]:
        return record["kwargs"][key]
    return record["defaults"].get(key, _UNSET)


def kwarg_divergences(core: dict, studio: dict, studio_only: dict) -> list[str]:
    """Keys whose effective values differ, minus allowlisted Studio-only values."""
    problems = []
    if core["callable"] != studio["callable"]:
        problems.append(f"callable: Core {core['callable']} vs Studio {studio['callable']}")
    for key in sorted(set(core["kwargs"]) | set(studio["kwargs"])):
        core_value, studio_value = _effective(core, key), _effective(studio, key)
        if core_value == studio_value:
            continue
        allowed = studio_only.get(key)
        if allowed and key not in core["kwargs"] and studio_value in allowed[0]:
            continue
        problems.append(f"{key}: Core {core_value!r} vs Studio {studio_value!r}")
    return problems


def _one(result: dict, key: str) -> dict:
    records = result.get(key) or []
    assert len(records) == 1, f"expected one {key} call, got {len(records)}: {records}"
    return records[0]


def _trained(result: dict) -> collections.Counter:
    rows = result.get("trained_tokens") or []
    return collections.Counter(token for row in rows for token in row)


def _assert_adapter(folder: str, label: str) -> None:
    path = Path(folder)
    assert (path / "adapter_config.json").is_file(), f"{label}: no adapter_config.json in {path}"
    assert any(path.glob("adapter_model.*")), f"{label}: no adapter weights in {path}"


def _merged_tensors(folder: str) -> dict:
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        tensors.update({k: v.float() for k, v in load_file(str(shard)).items()})
    assert tensors, f"no safetensors in {folder}"
    return tensors


def assert_training_parity(core: dict, studio: dict) -> None:
    """Studio trained, loaded with Core's kwargs (minus the allowlist) and trained Core's label tokens."""
    assert studio.get("ok"), (
        f"Studio failed where Core trained: {studio.get('error')}\n"
        f"{studio.get('traceback', '')}\n{studio.get('log', '')}"
    )
    for result in (core, studio):
        unsloth_file = result.get("unsloth_file") or ""
        assert unsloth_file.startswith(
            str(parity.REPO_ROOT)
        ), f"imported {unsloth_file}, not this tree"

    problems = kwarg_divergences(
        _one(core, "from_pretrained"), _one(studio, "from_pretrained"), STUDIO_ONLY_FROM_PRETRAINED
    )
    problems += kwarg_divergences(
        _one(core, "get_peft_model"), _one(studio, "get_peft_model"), STUDIO_ONLY_GET_PEFT_MODEL
    )
    assert not problems, "Studio loads differently from Core:\n  " + "\n  ".join(problems)

    for label, result in (("Core", core), ("Studio", studio)):
        losses = result.get("losses") or []
        assert len(losses) >= 2, f"{label}: expected 2 logged losses, got {losses}"
        assert all(isinstance(x, float) and math.isfinite(x) for x in losses), f"{label}: {losses}"

    core_tokens, studio_tokens = _trained(core), _trained(studio)
    assert core_tokens, "Core trained no label tokens"
    assert studio_tokens == core_tokens, (
        "Studio trains different label tokens than Core's train_on_responses_only: "
        f"only Core {dict(core_tokens - studio_tokens)}, only Studio {dict(studio_tokens - core_tokens)}"
    )
    _assert_adapter(studio["lora_dir"], "Studio training output")


def assert_export_parity(mode: str, core: dict, export: dict | None, loads: dict) -> None:
    _assert_adapter(core["lora_dir"], "Core LoRA")
    assert export is not None and export.get("ok"), (
        f"Studio could not load its checkpoint for export: {(export or {}).get('error')}\n"
        f"{(export or {}).get('traceback', '')}\n{(export or {}).get('log', '')}"
    )
    assert export.get("lora_dir"), f"Studio LoRA export failed: {export.get('lora_error')}"
    _assert_adapter(export["lora_dir"], "Studio LoRA export")
    if not core.get("merged_dir"):
        # Core cannot merge this mode here either, so Studio may refuse it too.
        return
    assert export.get(
        "merged_dir"
    ), f"Studio merged 16-bit export failed where Core merged: {export.get('merged_error')}"
    for label, result in loads.items():
        assert result.get("ok"), (
            f"{label} merged 16-bit folder does not load with transformers: {result.get('error')}\n"
            f"{result.get('traceback', '')}"
        )
    core_weights = _merged_tensors(core["merged_dir"])
    studio_weights = _merged_tensors(export["merged_dir"])
    same_stack = (core.get("versions") or {}).get("transformers") == (
        export.get("versions") or {}
    ).get("transformers")
    if same_stack:
        assert core_weights.keys() == studio_weights.keys()
    if mode == "16bit" and core_weights.keys() == studio_weights.keys():
        # Same seed, rows and labels: the merged checkpoints are the same model.
        worst = max((core_weights[k] - studio_weights[k]).abs().max().item() for k in core_weights)
        assert worst < 1e-2, f"merged weights differ by up to {worst}"


# Old Studio-only behaviours replayed on the first case; the checks above must reject each.
FAULTS = {
    "16bit": ("unmasked_completions", "Studio trains different label tokens"),
    "4bit": ("forced_16bit", "load_in_4bit: Core True vs Studio False"),
}
FAULT_CASE = "llama"


@needs_unsloth
@pytest.mark.parametrize("case, mode, device", _cases())
def test_studio_trains_and_exports_what_core_does(tmp_path, case, mode, device):
    model_type = parity.case_model_type(case)
    if not _arch_known(model_type):
        import transformers
        pytest.skip(f"transformers {transformers.__version__} does not know {model_type}")
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA GPU")
    fault, expected = FAULTS[mode] if case == FAULT_CASE else (None, None)
    results = run_arms(tmp_path, case, mode, device, faults = (fault,) if fault else ())
    core, studio = results["core"], results["studio"]
    if not core.get("ok"):
        # The CI subset must really run, so a broken Core there fails instead of skipping.
        assert not (
            device == "cpu" and mode == "16bit" and case in CPU_CASES
        ), f"Core failed on a CI case: {core.get('error')}\n{core.get('traceback', '')}"
        # Studio is only held to what Core can do on this backend.
        pytest.skip(
            f"Core itself cannot train {case} ({mode}, {device}): {core.get('error')} "
            f"(Studio {'trained' if studio.get('ok') else 'failed too'})"
        )
    assert_training_parity(core, studio)
    if device == "cpu" and case in CPU_CASES:
        # The CI subset stays offline: no sidecar install, both arms on the installed transformers.
        assert (
            (studio.get("versions") or {}).get("transformers")
            == (core.get("versions") or {}).get("transformers")
        ), f"Studio tiered onto another transformers: {studio.get('versions')} vs {core.get('versions')}"
    assert_export_parity(mode, core, results["export"], results["loads"])
    if fault:
        with pytest.raises(AssertionError, match = expected):
            assert_training_parity(core, results[fault])


def test_allowlisted_keys_diverge_only_at_their_documented_values():
    core = {
        "callable": "FastLanguageModel.from_pretrained",
        "kwargs": {"load_in_4bit": True},
        "defaults": {},
    }
    studio = {
        "callable": "FastLanguageModel.from_pretrained",
        "kwargs": {
            "load_in_4bit": False,
            "device_map": "unsloth_balanced",
            "on_model_resolved": "<callable>",
        },
        "defaults": {},
    }
    problems = kwarg_divergences(core, studio, STUDIO_ONLY_FROM_PRETRAINED)
    assert problems == [
        "device_map: Core '<unset>' vs Studio 'unsloth_balanced'",
        "load_in_4bit: Core True vs Studio False",
    ]


def test_recorded_defaults_come_from_the_wrapped_loader():
    """The GPU loaders' defaults live on the subclass method the recorder replaces."""

    class Base:
        @staticmethod
        def from_pretrained(model_name = None, max_seq_length = 2048):
            return model_name

    class Loader(Base):
        @staticmethod
        def from_pretrained(
            model_name = None,
            full_finetuning = False,
            use_gradient_checkpointing = "unsloth",
        ):
            return model_name

    parity.RECORD["from_pretrained"].clear()
    parity._wrap(Loader, "from_pretrained", "from_pretrained", ("model_name",))
    try:
        Loader.from_pretrained("m")
        defaults = parity.RECORD["from_pretrained"][-1]["defaults"]
    finally:
        parity.RECORD["from_pretrained"].clear()
    assert defaults["full_finetuning"] is False
    assert defaults["use_gradient_checkpointing"] == "unsloth"
    assert defaults["max_seq_length"] == 2048
