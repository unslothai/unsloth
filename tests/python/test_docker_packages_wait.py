# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The Docker images only take PyPI packages that have been public for three days."""

import importlib.util
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

DOCKER = Path(__file__).resolve().parents[2] / "docker"
DOCKERFILES = sorted(p.name for p in DOCKER.glob("Dockerfile*"))
NOW = datetime(2026, 12, 31, tzinfo = timezone.utc)


def _runs(name):
    """Each RUN's shell statements, without comments and line continuations."""
    text = (DOCKER / name).read_text(encoding = "utf-8")
    text = re.sub(r"^\s*#.*\n", "", text, flags = re.M).replace("\\\n", " ")
    for line in re.findall(r"^RUN (.*)$", text, re.M):
        yield from re.split(r"&&|\|\||;", line)


@pytest.fixture
def uv_wait():
    spec = importlib.util.spec_from_file_location("uv_wait", DOCKER / "uv_wait.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pypi(module, monkeypatch, releases):
    """releases: {"name/version": (age in days, requirements)}"""

    def fetch(url):
        key = re.sub(r"https://pypi.org/pypi/(.*)/json", r"\1", url)
        if key not in releases:
            return ""
        age, requires = releases[key]
        stamp = (NOW - timedelta(days = age)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        return json.dumps(
            {"urls": [{"upload_time_iso_8601": stamp}], "info": {"requires_dist": requires}}
        )

    monkeypatch.setattr(module, "fetch", fetch)


def test_the_four_dockerfiles_are_checked():
    assert DOCKERFILES == [
        "Dockerfile",
        "Dockerfile.rocm",
        "Dockerfile.studio",
        "Dockerfile.studio-rocm",
    ]


@pytest.mark.parametrize("name", DOCKERFILES)
def test_every_install_waits(name):
    seen = 0
    for run in _runs(name):
        if re.search(r"(bin/uv|\buv|\$UV|\$\{UV\}) pip (install|compile|sync)\b", run):
            waits = "uv_wait.py" in run or "$UV_WAIT " in run
            # Such an install never reads PyPI, and most vendor indexes give no upload times.
            assert waits or re.search(r"\s--index-url\s", run), run
        elif re.search(r"\bpip3? install\b", run):
            assert re.search(r'pip install "uv==[0-9.]+"\s*$', run), run
        elif "install.sh" in run and "bash" in run:
            assert re.search(r"uv_wait\.py .* -- bash install\.sh", run), run
        else:
            continue
        seen += 1
    assert seen


@pytest.mark.parametrize("name", DOCKERFILES)
def test_the_wait_stays_out_of_the_finished_image(name):
    text = (DOCKER / name).read_text(encoding = "utf-8")
    assert not re.search(r"UV_EXCLUDE_NEWER|UV_CONFIG_FILE|PIP_UPLOADED_PRIOR_TO", text)
    final = text[text.rindex("\nFROM ") :]
    assert not re.search(r"^(COPY|ADD) .*uv_wait", final, re.M)


def test_only_a_young_release_that_a_pin_names_is_let_through(uv_wait, monkeypatch, capsys):
    _pypi(
        uv_wait,
        monkeypatch,
        {
            "transformers/5.30.0": (1, ["tokenizers<=0.30,>=0.25.0", "regex"]),
            "tokenizers/0.25.0": (2, []),
            "trl/1.0.0": (90, ["evil>=1.0"]),
            "evil/1.0": (0, []),
        },
    )
    pins = uv_wait.pins(
        '"unsloth>=2026.12.1"\n"transformers[torch]>=5.30.0,!=5.31"\n"trl!=0.9,>=1.0.0"'
    )
    assert ("trl", "1.0.0") in pins and ("trl", "0.9") not in pins
    cutoffs = uv_wait.young_releases(pins, NOW)
    span = uv_wait.UPLOAD_SPAN
    assert cutoffs == {
        "transformers": NOW - timedelta(days = 1) + span,
        "tokenizers": NOW - timedelta(days = 2) + span,
    }
    assert "WAIT LIFTED: transformers 5.30.0" in capsys.readouterr().err


def test_our_own_packages_never_wait_and_only_amds_index_is_exempt(uv_wait):
    plain, _ = uv_wait.uv_config(["uv"], {})
    assert 'exclude-newer = "P3D"' in plain
    assert '"unsloth" = false' in plain and '"unsloth-zoo" = false' in plain
    other = ["uv", "--extra-index-url", "https://download.pytorch.org/whl/rocm7.2", "torch"]
    assert uv_wait.uv_config(other, {}) == (plain, other)
    url = "https://repo.amd.com/rocm/whl/gfx1151/"
    text, command = uv_wait.uv_config(["uv", "--extra-index-url", url, "torch"], {})
    assert command == ["uv", "torch"]
    assert text == plain + f'[[index]]\nurl = "{url}"\nexclude-newer = false\n'


def test_a_failed_install_fails_once_and_never_lifts_the_wait(uv_wait, monkeypatch, tmp_path):
    _pypi(uv_wait, monkeypatch, {})
    log = tmp_path / "log"
    code = (
        "import os, sys; config = os.environ['UV_CONFIG_FILE'];"
        f"open({str(log)!r}, 'a').write(config + '\\n' + open(config).read()"
        " + os.environ['PIP_UPLOADED_PRIOR_TO'] + '\\n'); sys.exit(7)"
    )
    assert uv_wait.main(["--", sys.executable, "-c", code]) == 7
    config, *rest = log.read_text().splitlines()
    assert rest[0] == 'exclude-newer = "P3D"' and rest[-1] == "P3D" and len(rest) == 3
    assert not Path(config).exists()


def test_our_pins_are_read_from_files_and_from_our_repositories(uv_wait, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(uv_wait, "fetch", lambda url: asked.append(url) or '"peft>=0.20.0"')
    stack = tmp_path / "stack.in"
    stack.write_text(
        "# numpy==9.9\nzoo @ git+https://github.com/unslothai/unsloth-zoo@abc\naddict==2.4.0\n"
    )
    assert uv_wait.read_pins([], ["uv", "-r", str(stack)]) == {
        ("peft", "0.20.0"),
        ("addict", "2.4.0"),
    }
    assert asked == ["https://raw.githubusercontent.com/unslothai/unsloth-zoo/abc/pyproject.toml"]


@pytest.mark.parametrize("name", DOCKERFILES)
def test_no_download_is_run_unchecked(name):
    text = (DOCKER / name).read_text(encoding = "utf-8").replace("\\\n", " ")
    text = re.sub(r"^\s*#.*\n", "", text, flags = re.M)
    assert not re.search(r"\b(curl|wget)\b[^|;&]*\|\s*(sudo )?(ba|da)?sh\b", text)


def test_the_rocm_stack_is_resolved_again_without_the_first_lock():
    """uv prefers the versions of an existing output file, and steps back where a vendor index has them undated."""
    runs = list(_runs("Dockerfile.rocm"))
    compiles = [i for i, run in enumerate(runs) if "-o /tmp/stack.lock" in run]
    assert len(compiles) == 2
    assert any("rm /tmp/stack.lock" in run for run in runs[slice(*compiles)])
