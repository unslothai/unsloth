# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Signing changes every signed member's bytes, so the wheel's RECORD must be rewritten to match."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import struct
import sys
import zipfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNER_PY = REPO_ROOT / ".github" / "scripts" / "sign_wheel_binaries.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "woa-wheelhouse.yml"


@pytest.fixture(scope = "module")
def mod():
    spec = importlib.util.spec_from_file_location("_sign_wheel_binaries", SIGNER_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pe(
    machine: int = 0xAA64,
    *,
    signed: bool = False,
    plus: bool = True,
) -> bytes:
    """Smallest PE image the reader accepts, built in code instead of vendoring a binary nobody reviews."""
    header_at = 0x80
    blob = bytearray(b"\0" * 0x400)
    blob[0:2] = b"MZ"
    struct.pack_into("<I", blob, 0x3C, header_at)
    blob[header_at : header_at + 4] = b"PE\0\0"
    struct.pack_into("<H", blob, header_at + 4, machine)
    magic_at = header_at + 24
    struct.pack_into("<H", blob, magic_at, 0x20B if plus else 0x10B)
    directory_at = magic_at + (112 if plus else 96) + 4 * 8
    if signed:
        struct.pack_into("<II", blob, directory_at, 0x300, 0x40)
    return bytes(blob)


def _record(names_and_blobs) -> str:
    lines = []
    for name, blob in names_and_blobs:
        digest = base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).rstrip(b"=").decode()
        lines.append(f"{name},sha256={digest},{len(blob)}")
    return "\n".join(lines) + "\n"


def _wheel(path: Path, members: dict) -> Path:
    """A wheel whose RECORD matches its contents, the way a real one arrives."""
    dist = "demo-1.0.dist-info"
    record_name = f"{dist}/RECORD"
    body = dict(members)
    body.setdefault(f"{dist}/WHEEL", b"Wheel-Version: 1.0\nTag: cp313-cp313-win_arm64\n")
    body.setdefault(f"{dist}/METADATA", b"Name: demo\nVersion: 1.0\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, blob in body.items():
            z.writestr(name, blob)
        z.writestr(record_name, _record(list(body.items())) + f"{record_name},,\n")
    return path


@pytest.fixture
def fake_signer(tmp_path):
    """Fake for trusted-signing-cli: appends a certificate table, the only thing the caller checks."""
    script = tmp_path / "fake_signer.py"
    script.write_text(
        "import struct, sys\n"
        "from pathlib import Path\n"
        "p = Path(sys.argv[1]); d = bytearray(p.read_bytes())\n"
        "h = struct.unpack_from('<I', d, 0x3C)[0]\n"
        "magic_at = h + 24\n"
        "magic = struct.unpack_from('<H', d, magic_at)[0]\n"
        "at = magic_at + (112 if magic == 0x20b else 96) + 4 * 8\n"
        "struct.pack_into('<II', d, at, len(d), 0x40)\n"
        "d += b'CERTIFICATE'\n"
        "p.write_bytes(bytes(d))\n",
        encoding = "utf-8",
    )
    return [sys.executable, str(script)]


class TestWhatCountsAsAPeImage:
    def test_a_pe_is_recognised(self, mod):
        assert mod.pe_machine(_pe()) == 0xAA64

    @pytest.mark.parametrize(
        "blob, why",
        [
            (b"", "empty"),
            (b"not a pe at all, just text in a wheel", "plain data"),
            (b"MZ" + b"\0" * 8, "an MZ header too short to hold an offset"),
            (b"MZ" + b"\0" * 0x200, "an MZ header whose PE offset points at zeros"),
        ],
    )
    def test_everything_else_is_not(self, mod, blob, why):
        assert mod.pe_machine(blob) is None, why

    def test_an_unsigned_image_reads_as_unsigned(self, mod):
        assert mod.is_signed(_pe()) is False

    @pytest.mark.parametrize("plus", [True, False], ids = ["PE32+", "PE32"])
    def test_a_signed_image_reads_as_signed(self, mod, plus):
        """PE32 and PE32+ put the data directory at different offsets; a reader that assumed
        one would call every 32-bit signed DLL unsigned and re-sign somebody else's binary."""
        assert mod.is_signed(_pe(signed = True, plus = plus)) is True


class TestSigningAWheel:
    def test_every_unsigned_binary_is_signed(self, mod, tmp_path, fake_signer):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/__init__.py": b"x = 1\n",
                "demo/_core.cp313-win_arm64.pyd": _pe(),
                "demo/helper.dll": _pe(),
            },
        )
        out, signed, skipped = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        assert sorted(signed) == ["demo/_core.cp313-win_arm64.pyd", "demo/helper.dll"]
        assert skipped == []
        with zipfile.ZipFile(out) as z:
            for name in signed:
                assert mod.is_signed(z.read(name)), name

    def test_an_already_signed_binary_is_left_alone(self, mod, tmp_path, fake_signer):
        """Vendored Microsoft DLLs arrive signed; re-signing would replace their signature."""
        original = _pe(signed = True)
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(),
                "demo.libs/msvcp140-abcdef.dll": original,
            },
        )
        out, signed, skipped = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        assert signed == ["demo/_core.cp313-win_arm64.pyd"]
        assert skipped == ["demo.libs/msvcp140-abcdef.dll"]
        with zipfile.ZipFile(out) as z:
            assert z.read("demo.libs/msvcp140-abcdef.dll") == original, "byte-for-byte untouched"

    def test_the_wheel_keeps_its_name(self, mod, tmp_path, fake_signer):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        out, _, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        assert out.name == wheel.name, "the index and every pin name the wheel by filename"

    def test_non_binary_members_are_carried_through_unchanged(self, mod, tmp_path, fake_signer):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/__init__.py": b"x = 1\n",
                "demo/data.json": b'{"a": 1}',
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        out, _, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        with zipfile.ZipFile(out) as z:
            assert z.read("demo/__init__.py") == b"x = 1\n"
            assert z.read("demo/data.json") == b'{"a": 1}'

    def test_member_order_is_preserved(self, mod, tmp_path, fake_signer):
        members = {
            "demo/__init__.py": b"x = 1\n",
            "demo/_core.cp313-win_arm64.pyd": _pe(),
            "demo/zzz.py": b"pass\n",
        }
        wheel = _wheel(tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl", members)
        with zipfile.ZipFile(wheel) as z:
            before = z.namelist()
        out, _, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        with zipfile.ZipFile(out) as z:
            assert z.namelist() == before, "a diff should show signatures and nothing else"


class TestTheRecordIsRegenerated:
    """Signing appends a certificate table, so every signed member's digest and length move.
    A wheel shipped with its original RECORD is one `pip check` away from reading as corrupt."""

    @staticmethod
    def _rows(wheel: Path) -> dict:
        with zipfile.ZipFile(wheel) as z:
            record = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
            rows = {}
            for line in z.read(record).decode().splitlines():
                if line.strip():
                    parts = line.split(",")
                    rows[parts[0]] = (parts[1], parts[2])
            return rows

    def test_every_member_digest_matches_the_bytes_shipped(self, mod, tmp_path, fake_signer):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/__init__.py": b"x = 1\n",
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        out, _, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        rows = self._rows(out)
        with zipfile.ZipFile(out) as z:
            for name in z.namelist():
                if name.endswith(".dist-info/RECORD"):
                    continue
                blob = z.read(name)
                expected = base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).rstrip(b"=")
                assert rows[name] == (f"sha256={expected.decode()}", str(len(blob))), name

    def test_the_signed_binary_digest_actually_changed(self, mod, tmp_path, fake_signer):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        before = self._rows(wheel)["demo/_core.cp313-win_arm64.pyd"]
        out, _, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        after = self._rows(out)["demo/_core.cp313-win_arm64.pyd"]
        assert (
            before != after
        ), "the fixture did not really change the bytes, so this proves nothing"

    def test_record_names_itself_without_a_digest(self, mod, tmp_path, fake_signer):
        """RECORD cannot hash itself (PEP 376); a digest makes the file contradict itself."""
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        out, _, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer)
        assert self._rows(out)["demo-1.0.dist-info/RECORD"] == ("", "")


class TestItRefusesRatherThanShipSomethingWrong:
    def test_a_foreign_architecture_is_refused(self, mod, tmp_path, fake_signer):
        """0x8664 is x64. A win_arm64 filename says nothing about what was linked in, and
        signing one would publish a correctly signed wheel that cannot load."""
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(machine = 0x8664),
            },
        )
        with pytest.raises(SystemExit, match = "0x8664"):
            mod.sign_wheel(wheel, tmp_path / "out", fake_signer)

    def test_a_foreign_architecture_is_allowed_when_asked(self, mod, tmp_path, fake_signer):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_amd64.whl",
            {
                "demo/_core.cp313-win_amd64.pyd": _pe(machine = 0x8664),
            },
        )
        _, signed, _ = mod.sign_wheel(wheel, tmp_path / "out", fake_signer, require_machine = None)
        assert signed == ["demo/_core.cp313-win_amd64.pyd"]

    def test_a_wheel_with_no_binaries_is_refused(self, mod, tmp_path, fake_signer):
        """Nothing to sign means the build produced a pure-Python wheel where a native one was
        expected. Publishing it silently is how an unsigned wheelhouse comes back."""
        wheel = _wheel(tmp_path / "demo-1.0-py3-none-win_arm64.whl", {"demo/__init__.py": b"x\n"})
        with pytest.raises(SystemExit, match = "no PE images"):
            mod.sign_wheel(wheel, tmp_path / "out", fake_signer)

    def test_a_signer_that_fails_fails_the_run(self, mod, tmp_path):
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        failing = [sys.executable, "-c", "import sys; sys.exit(3)"]
        with pytest.raises(SystemExit, match = "signing failed"):
            mod.sign_wheel(wheel, tmp_path / "out", failing)

    def test_a_signer_that_silently_does_nothing_fails_the_run(self, mod, tmp_path):
        """A signer that exits 0 but leaves the file untouched would publish an unsigned wheel."""
        wheel = _wheel(
            tmp_path / "demo-1.0-cp313-cp313-win_arm64.whl",
            {
                "demo/_core.cp313-win_arm64.pyd": _pe(),
            },
        )
        noop = [sys.executable, "-c", "import sys"]
        with pytest.raises(SystemExit, match = "no certificate after signing"):
            mod.sign_wheel(wheel, tmp_path / "out", noop)


class TestTheWorkflowUsesTheProcedureTheDesktopReleaseUses:
    """One signing procedure, one definition. A second copy of the endpoint or the identity
    drifts, and the drift is invisible until a release is signed by the wrong certificate."""

    @pytest.fixture(scope = "class")
    def text(self):
        return WORKFLOW.read_text(encoding = "utf-8")

    def test_it_delegates_to_the_shared_signing_helper(self, text):
        assert "studio/src-tauri/windows/sign-with-trusted-signing.ps1" in text
        assert "codesigning.azure.net" not in text, "the endpoint belongs to the helper only"

    def test_the_signing_cli_is_digest_pinned(self, text):
        assert "TRUSTED_SIGNING_CLI_SHA256" in text
        desktop = (REPO_ROOT / ".github" / "workflows" / "release-desktop.yml").read_text(
            encoding = "utf-8"
        )
        import re

        pinned = re.findall(r'TRUSTED_SIGNING_CLI_SHA256:\s*"([0-9a-f]{64})"', text)
        assert pinned, "no digest pin"
        assert pinned[0] in desktop, "the two workflows pin different signing binaries"

    def test_the_secrets_are_gated_by_an_environment(self, text):
        assert "environment: release-signing" in text, (
            "without an environment there is nowhere to hang a required reviewer, so anyone "
            "who can dispatch this can sign under our identity"
        )

    def test_only_the_signing_job_reads_the_azure_secrets(self, text):
        import yaml
        data = yaml.safe_load(text)
        for name, job in data["jobs"].items():
            uses_azure = "AZURE_" in yaml.safe_dump(job)
            if uses_azure:
                assert name == "sign", f"{name} reads the signing secrets"
                assert job.get("environment") == "release-signing"

    def test_it_cannot_be_reached_from_a_pull_request(self, text):
        import yaml

        data = yaml.safe_load(text)
        triggers = data[True] if True in data else data["on"]
        assert set(triggers) == {
            "workflow_dispatch"
        }, "this job holds signing credentials and writes a release"

    def test_publishing_is_opt_in(self, text):
        import yaml

        data = yaml.safe_load(text)
        publish = data[True]["workflow_dispatch"]["inputs"]["publish"]
        assert publish["default"] is False, "a dispatch must not publish unless asked"
        assert "inputs.publish" in str(data["jobs"]["publish"]["if"])

    def test_write_permission_is_scoped_to_the_publish_job(self, text):
        import yaml

        data = yaml.safe_load(text)
        assert data["permissions"] == {"contents": "read"}, "the default must be read"
        assert data["jobs"]["publish"]["permissions"] == {"contents": "write"}
        for name, job in data["jobs"].items():
            if name != "publish":
                assert "permissions" not in job or job["permissions"].get("contents") != "write"

    def test_the_published_set_is_checked_before_signing(self, text):
        """A short matrix leg would otherwise publish a wheelhouse missing an interpreter,
        which reads downstream as 'no wheel for this Python' rather than as a failed build."""
        assert "expected 9 wheels" in text


def test_the_pandas_copy_changes_only_its_version():
    path = SIGNER_PY.with_name("pandas_for_woa.py")
    spec = importlib.util.spec_from_file_location("_pandas_for_woa", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    info, data = "pandas-3.1.2.dist-info", io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("pandas/_libs/indexing.pyd", b"MZ library")
        z.writestr(f"{info}/METADATA", "Name: pandas\nVersion: 3.1.2\nRequires-Dist: numpy\n")
        z.writestr(f"{info}/RECORD", "old\n")
    with zipfile.ZipFile(io.BytesIO(tool.as_post1(data.getvalue(), "3.1.2"))) as z:
        files = {name: z.read(name) for name in z.namelist()}
    info = "pandas-3.1.2.post1.dist-info"
    assert set(files) == {"pandas/_libs/indexing.pyd", f"{info}/METADATA", f"{info}/RECORD"}
    assert files["pandas/_libs/indexing.pyd"] == b"MZ library"
    assert b"\nVersion: 3.1.2.post1\nRequires-Dist: numpy\n" in files[f"{info}/METADATA"]
    rows = files[f"{info}/RECORD"].decode().splitlines()
    assert len(rows) == 3 and rows[-1] == f"{info}/RECORD,," and "indexing.pyd,sha256=" in rows[0]


def test_check_names_what_is_still_unsigned(mod, tmp_path, capsys):
    signed = _wheel(
        tmp_path / "a-1.0-py3-none-win_amd64.whl", {"a/x.dll": _pe(0x8664, signed = True)}
    )
    linux = _wheel(tmp_path / "a-1.0-py3-none-manylinux_2_28_x86_64.whl", {"a/x.so": b"\x7fELF"})
    assert mod.main(["--check", str(signed), str(linux)]) == 0
    unsigned = _wheel(tmp_path / "b-1.0-py3-none-win_amd64.whl", {"b/y.dll": _pe(0x8664)})
    assert mod.main(["--check", str(signed), str(unsigned)]) == 1
    assert "b-1.0-py3-none-win_amd64.whl: b/y.dll" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name", ["prebuilt-int8-gemm.yml", "prebuilt-cuda-wheels.yml", "prebuilt-triton-helper.yml"]
)
def test_the_prebuilt_wheels_are_signed_for_windows_too(name):
    """Sigstore signs the wheel. Smart App Control refused the unsigned DLL inside it."""
    import yaml

    jobs = yaml.safe_load((WORKFLOW.parent / name).read_text(encoding = "utf-8"))["jobs"]
    action = "./.github/actions/sign-windows-wheels"
    assert [j for j in jobs if "AZURE_" in yaml.safe_dump(jobs[j])] == ["sign-windows"]
    assert jobs["sign-windows"]["environment"] == "release-signing"
    assert action in [step.get("uses") for step in jobs["sign-windows"]["steps"]]
    assert "sign-windows" in jobs["sign"]["needs"]
    checks = [
        i for i, s in enumerate(jobs["sign"]["steps"]) if "--check wheels/" in s.get("run", "")
    ]
    sigstore = [i for i, s in enumerate(jobs["sign"]["steps"]) if "sigstore" in s.get("uses", "")]
    assert checks and checks[0] < sigstore[0]


@pytest.mark.parametrize(
    "platforms, windows", [("", True), ("win_arm64", True), ("linux_x86_64", False)]
)
def test_windows_signing_follows_the_resolved_platforms(tmp_path, platforms, windows):
    """An empty input builds the default platforms, win_amd64 among them."""
    import os
    import subprocess

    import yaml

    jobs = yaml.safe_load(
        (WORKFLOW.parent / "prebuilt-cuda-wheels.yml").read_text(encoding = "utf-8")
    )["jobs"]
    for job in ("sign-windows", "sign"):
        assert "contains(needs.plan.outputs.matrix, 'win_')" in jobs[job]["if"]
    out = tmp_path / "out"
    torch = "2.15.0" if platforms == "win_arm64" else "2.14.0"
    env = dict(
        os.environ,
        GITHUB_OUTPUT = str(out),
        UW_PLATFORMS = platforms,
        UW_PACKAGES = "causal-conv1d",
        UW_TORCH_VERSIONS = torch,
        UW_PYTHON_VERSIONS = "3.13",
    )
    script = REPO_ROOT / ".github" / "scripts" / "prebuilt_wheels.py"
    subprocess.run(
        [sys.executable, str(script), "matrix", "--github"],
        env = env,
        check = True,
        capture_output = True,
    )
    [matrix] = [l for l in out.read_text(encoding = "utf-8").splitlines() if l.startswith("matrix=")]
    assert ("win_" in matrix) is windows


def test_every_signing_job_pins_the_same_client():
    import re

    action = REPO_ROOT / ".github" / "actions" / "sign-windows-wheels" / "action.yml"
    pins = {
        re.search(r'TRUSTED_SIGNING_CLI_SHA256:\s*"([0-9a-f]{64})"', f.read_text(encoding = "utf-8"))[
            1
        ]
        for f in (action, WORKFLOW, WORKFLOW.parent / "release-desktop.yml")
    }
    assert len(pins) == 1
