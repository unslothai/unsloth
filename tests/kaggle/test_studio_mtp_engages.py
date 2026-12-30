# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
PAYLOAD = ROOT / "tests" / "kaggle" / "studio_gpu" / "run_studio_gpu.py"
SRC = PAYLOAD.read_text(encoding = "utf-8")
TREE = ast.parse(SRC)


def _func(name: str) -> ast.FunctionDef:
    for node in ast.walk(TREE):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is gone")


def test_the_default_mtp_model_is_one_that_auto_gives_its_drafter():
    """Below 3B Auto runs an embedded MTP head as n-gram, so a smaller default could never pass."""
    model = re.search(r'"--mtp-model", default = "([^"]+)"', SRC).group(1)
    size = float(re.search(r"-(\d+(?:\.\d+)?)B-", model).group(1))
    assert "MTP" in model
    planner = (ROOT / "studio" / "backend" / "core" / "inference" / "llama_cpp.py").read_text(
        encoding = "utf-8"
    )
    least = float(re.search(r"^_MTP_MIN_SIZE_B = ([\d.]+)$", planner, re.M).group(1))
    assert size >= least, f"{model} is below the {least}B from which Auto uses an MTP head"


def test_the_status_fields_are_read_from_the_load():
    body = ast.unparse(_func("load_model"))
    for field in ("spec_drafter_kind", "spec_fallback_reason", "llama_cpp_supports_mtp"):
        assert field in body, f"{field} is never read, so the drafter cannot be checked"


def test_a_drafter_that_never_engaged_is_a_failure():
    func = _func("assert_mtp_drafter")
    body = ast.unparse(func)
    assert "drafter_kind" in body, "the drafter kind is never compared"
    guards = [
        ast.unparse(node.test)
        for node in ast.walk(func)
        if isinstance(node, ast.If) and "drafter_kind" in ast.unparse(node.test)
    ]
    assert guards, "spec_drafter_kind appears but gates nothing"
    assert any(
        "'mtp'" in guard or '"mtp"' in guard for guard in guards
    ), "the drafter kind is read but never required to be mtp"
    appends = [
        ast.unparse(node)
        for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and "failures" in ast.unparse(node)
        and "append" in ast.unparse(node)
        and "drafter" in ast.unparse(node)
    ]
    assert appends, "a fallback is noticed but not recorded as a failure"


def _payload(**failing):
    """The real execute() on a stub: each check notes that it ran and answers True unless named."""
    spec = importlib.util.spec_from_file_location("run_studio_gpu_mtp", PAYLOAD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.wait_for_card_to_settle = lambda: None
    ran = []

    class Stub(module.Payload):
        def __init__(self):
            self.args = SimpleNamespace(
                legs = "", image_generation = False, skip_ui = True, cloudflare_check = True
            )
            self.assertions, self.failures = [], []

        def finish(self):
            return 1 if self.failures else 0

        def stop_server(self):
            pass

    def check(name):
        def run(self, *_args):
            ran.append(name)
            return self.record(
                name, name not in failing, {"failures": ["no"] if name in failing else []}
            )

        return run

    for name in ("preflight", "install_llama_cpp", "start_server", "authenticate"):
        setattr(Stub, name, lambda self: True)
    for name in dir(module.Payload):
        if name.startswith("assert_"):
            setattr(Stub, name, check(name[len("assert_") :]))
    return Stub(), ran


def test_a_missing_drafter_fails_the_run_but_hides_no_other_check():
    payload, ran = _payload(mtp_drafter = True)
    assert payload.execute() == 1, "the run passed although the drafter was missing"
    for name in ("tool_calling", "code_execution", "web_search", "server_flags", "compaction"):
        assert name in ran, f"{name} did not run"
    assert ran.index("mtp_drafter") < ran.index(
        "gpu_inference"
    ), "the checks after GPU inference need the chat model, not the one with the drafter"


def test_a_model_that_is_not_on_the_card_still_skips_what_it_would_prove():
    payload, ran = _payload(gpu_inference = True)
    assert payload.execute() == 1
    skipped = {e["name"] for e in payload.assertions if not e["passed"]}
    assert {"tool_calling", "code_execution", "web_search", "server_flags", "compaction"} <= skipped
    assert "tool_calling" not in ran and "lora_training" not in skipped


def test_the_reason_is_reported_and_not_just_the_verdict():
    func = _func("assert_mtp_drafter")
    body = ast.unparse(func)
    assert "fallback_reason" in body
    assert "supports_mtp" in body
