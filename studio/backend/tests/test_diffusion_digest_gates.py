# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Digest-gated fast paths (core/inference/diffusion_digest_gates.py): the table covers every gate, a drift against
the installed diffusers fails here naming the fast paths (instead of the path quietly keeping the stock code), and at
runtime a drifted gate warns once and shows in the status."""

import ast
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import types

import pytest

from core.inference import diffusion_digest_gates as dg

_BACKEND = pathlib.Path(__file__).resolve().parent.parent
_INFERENCE = _BACKEND / "core" / "inference"
_REQUIRE_ENV = "UNSLOTH_DIGEST_GATES_REQUIRE"
_HEX = re.compile(r"^(?:[0-9a-f]{16}|[0-9a-f]{64})$")

# Hex constants that are not stock-source digests (weights / config fingerprints).
_NOT_SOURCE_GATES = {
    ("diffusion_bg_compile", "_FLOAT_SEED_DEFAULTS"),
    ("video_ltx2", "LTX23_PROJ_OUT_BIAS_SHA"),
}


def _hex_frozenset(node):
    if (
        isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "frozenset"
        and node.args
        and isinstance(node.args[0], (ast.Set, ast.List, ast.Tuple))
    ):
        values = [e.value for e in node.args[0].elts if isinstance(e, ast.Constant)]
        if values and all(isinstance(v, str) and _HEX.match(v) for v in values):
            return values
    return None


def _digest_constants():
    """``(module, accepted)`` for every module-level frozenset of hex digests (or dict of them) in core/inference."""
    found = set()
    for path in sorted(_INFERENCE.rglob("*.py")):
        for node in ast.parse(path.read_text(encoding = "utf-8")).body:
            target = (
                node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
            )
            value = getattr(node, "value", None)
            if not isinstance(target, ast.Name) or value is None:
                continue
            if _hex_frozenset(value):
                found.add((path.stem, target.id))
            elif isinstance(value, ast.Dict):
                for key, item in zip(value.keys, value.values):
                    if isinstance(key, ast.Constant) and _hex_frozenset(item):
                        found.add((path.stem, f"{target.id}[{key.value}]"))
    return found


def test_every_digest_constant_is_a_registered_gate():
    registered = {(g.studio, g.accepted) for g in dg.GATES}
    missing = _digest_constants() - registered - _NOT_SOURCE_GATES
    assert not missing, (
        "digest-gated fast paths missing from diffusion_digest_gates.GATES (a drift there would stay silent): "
        + ", ".join(f"{m}.{a}" for m, a in sorted(missing))
    )


def test_every_gate_reads_a_non_empty_accepted_set():
    for gate in dg.GATES:
        want = dg.accepted(gate)
        assert want and all(_HEX.match(d) for d in want), gate
        assert gate.kind in ("source", "sha16", "sha64", "body"), gate
        assert gate.owner.startswith("diffusers."), gate


_AUDIT = """
import json, sys
sys.path.insert(0, sys.argv[1])
import diffusers
from core.inference import diffusion_digest_gates as dg
print(json.dumps({"version": diffusers.__version__, "rows": dg.audit(),
                  "since": [g.since for g in dg.GATES]}))
"""


def _installed_audit():
    """The table checked in a fresh interpreter: another test in this worker may have patched a slot."""
    try:
        import importlib.util
        have = importlib.util.find_spec("diffusers") is not None
    except (ImportError, ValueError):
        have = False
    if not have:
        if os.environ.get(_REQUIRE_ENV) == "1":
            pytest.fail(f"{_REQUIRE_ENV}=1 but diffusers is not installed")
        pytest.skip(
            "diffusers not installed (the Studio VAE seam guard workflow runs this on the pinned build)"
        )
    proc = subprocess.run(
        [sys.executable, "-c", _AUDIT, str(_BACKEND)],
        capture_output = True,
        text = True,
        timeout = 600,
        cwd = str(_BACKEND),
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _version_tuple(text):
    return tuple(int(p) for p in re.findall(r"\d+", text)[:3])


@pytest.mark.timeout(900)
def test_installed_diffusers_matches_every_digest_gate():
    """Fails (never skips) when a gated stock function changed: each named fast path would fall back to the stock code
    on this diffusers. Re-audit the new source, then add its digest next to the old one (or port the fast path)."""
    result = _installed_audit()
    installed = _version_tuple(result["version"])
    bad = []
    for row, since in zip(result["rows"], result["since"]):
        if row["status"] == "drift":
            bad.append(
                f"{row['path']}: {row['object']} got {row['got']}, expected {'/'.join(row['expected'])}"
            )
        elif row["status"] == "absent" and installed >= _version_tuple(since):
            bad.append(f"{row['path']}: {row['object']} missing (gated since diffusers {since})")
        elif row["status"] not in ("ok", "absent", "unavailable"):
            bad.append(f"{row['path']}: {row['object']} {row['status']} {row.get('got')}")
    assert not bad, (
        f"diffusers {result['version']}: {len(bad)} digest-gated fast path(s) would silently keep the stock code:\n  "
        + "\n  ".join(bad)
    )


# ------------------------------------------------------------------------------------------------ runtime visibility
_FAKE_OWNER = "diffusers._unsloth_test_digest_owner"


@pytest.fixture
def fake_owner(monkeypatch):
    """A diffusers-like module whose ``Model.forward`` source is not the audited one."""
    mod = types.ModuleType(_FAKE_OWNER)
    mod.__file__ = __file__
    namespace = {"__name__": _FAKE_OWNER}
    exec(
        compile("class Model:\n    def forward(self, x):\n        return x\n", __file__, "exec"),
        namespace,
    )
    mod.Model = namespace["Model"]
    monkeypatch.setitem(sys.modules, _FAKE_OWNER, mod)
    gate = dg.Gate(
        "test.fast_path",
        "diffusion_qwenimage21",
        "_FINGERPRINTS[forward]",
        _FAKE_OWNER,
        "Model.forward",
        "sha16",
    )
    monkeypatch.setattr(dg, "GATES", (gate,))
    monkeypatch.setattr(dg, "_raw_sha", lambda fn, n: "0123456789abcdef")
    dg._reset_for_tests()
    yield mod
    dg._reset_for_tests()


def test_a_drifted_gate_warns_once_and_shows_in_status(fake_owner, caplog):
    logger = logging.getLogger("test.digest_gates")
    with caplog.at_level(logging.WARNING, logger = "test.digest_gates"):
        rows = dg.audit_loaded(logger)
        again = dg.audit_loaded(logger)
    assert [r["path"] for r in rows] == ["test.fast_path"] and again == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "test.fast_path" in warnings[0] and "0123456789abcdef" in warnings[0]
    assert "7c1fd48f75efbe41" in warnings[0]
    status = dg.status()
    assert status["fast_paths_off"] == ["test.fast_path"] and status["checked"] == 1
    assert status["drifted"][0]["got"] == "0123456789abcdef"


def test_a_missing_optional_dependency_is_not_drift_or_absence(monkeypatch):
    gate = dg.Gate(
        "test.dep",
        "diffusion_qwenimage21",
        "_FINGERPRINTS[forward]",
        _FAKE_OWNER,
        "Model.forward",
        "sha16",
    )

    def fail(name, *a, **k):
        raise ModuleNotFoundError("No module named 'transformers'", name = "transformers")

    monkeypatch.setattr(dg.importlib, "import_module", fail)
    monkeypatch.setattr(dg, "accepted", lambda g: frozenset({"7c1fd48f75efbe41"}))
    assert dg.check(gate)["status"] == "unavailable"


def test_an_unimported_family_is_not_imported_or_reported(fake_owner, monkeypatch):
    monkeypatch.delitem(sys.modules, _FAKE_OWNER)
    assert dg.audit_loaded() == [] and dg.status() is None


def test_a_studio_replacement_in_the_slot_is_not_drift(fake_owner):
    def forward(self, x):
        return x

    forward.__unsloth_fast__ = True
    fake_owner.Model.forward = forward
    assert dg.audit_loaded() == []
    assert dg.status()["drifted"] == []


def test_install_stage_audits_before_patching_and_records_the_decline(fake_owner):
    from core.inference.diffusion_autoopt import patches as ap

    recorded = []

    class Audit:
        def record(self, name, status, reason):
            recorded.append((name, status, reason))

    ctx = ap.PatchContext(pipe = None, logger = None, speed_mode = "off", backend = "nothing-matches")
    ap.install_stage(ap.STAGE_LOAD, ctx, audit = Audit())
    assert ("digest:test.fast_path", "declined") in [(n, s) for n, s, _ in recorded]


def test_diffusion_status_carries_the_drift(fake_owner):
    from core.inference import diffusion
    diffusion._audit_digest_gates()
    assert diffusion._digest_gate_status()["fast_paths_off"] == ["test.fast_path"]
