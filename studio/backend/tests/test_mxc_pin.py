# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

import pytest

from core.inference import mxc_runtime

# A sibling test may put this directory on sys.path and import this file top-level.
try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse


@pytest.fixture(autouse = True)
def _no_npm_registry_env(monkeypatch):
    for name in ("UNSLOTH_NPM_REGISTRY", "NPM_CONFIG_REGISTRY", "npm_config_registry"):
        monkeypatch.delenv(name, raising = False)


_SHA256 = re.compile(r"[0-9a-f]{64}")
_PRIMARY = mxc_runtime.PRIMARY_PIN
_LEGACY = mxc_runtime.LEGACY_PIN
_PREVIOUS = mxc_runtime.BASE_CONTAINER_PINS[1]
_INSTALLED_PIN = mxc_runtime._installed_pin


@pytest.mark.parametrize(
    "pin", [_PRIMARY, _PREVIOUS, _LEGACY], ids = ["primary", "previous", "legacy"]
)
def test_each_pin_is_well_formed(pin):
    assert re.fullmatch(r"\d+\.\d+\.\d+", pin.version)
    assert re.fullmatch(r"[0-9a-f]{40}", pin.revision)
    assert pin.archive_size > 0 and _SHA256.fullmatch(pin.archive_sha256)
    assert pin.url == f"https://registry.npmjs.org/@microsoft/mxc-sdk/-/mxc-sdk-{pin.version}.tgz"
    for architecture in ("x86_64", "arm64"):
        member, size, sha256 = pin.artifacts[(architecture, "exec")]
        folder = "x64" if architecture == "x86_64" else "arm64"
        assert member == f"package/bin/{folder}/wxc-exec.exe"
        assert size > 0 and _SHA256.fullmatch(sha256)
    for (architecture, kind), (member, size, sha256) in pin.artifacts.items():
        names = {"exec": "wxc-exec.exe", "prep": "wxc-host-prep.exe", "ffi": "mxc_ffi.dll"}
        assert architecture in ("x86_64", "arm64") and kind in names
        folder = "x64" if architecture == "x86_64" else "arm64"
        assert member == f"package/bin/{folder}/{names[kind]}"
        assert size > 0 and _SHA256.fullmatch(sha256)


def test_only_the_legacy_pin_ships_host_preparation():
    # 1.1.0 removed the AppContainer + DACL tier and wxc-host-prep (microsoft/mxc#1558).
    assert not _PRIMARY.has_host_prep
    assert _LEGACY.has_host_prep
    assert {key for key in _LEGACY.artifacts if key[1] == "prep"} == {
        ("x86_64", "prep"),
        ("arm64", "prep"),
    }


def test_the_primary_pin_is_newer_than_the_legacy_one():
    def parse(version):
        return tuple(int(part) for part in version.split("."))

    assert parse(_PRIMARY.version) > parse(_LEGACY.version)
    assert mxc_runtime.MXC_SCHEMA_VERSION == "1.0.0"  # the config shape both pins accept


def _windows(
    monkeypatch,
    release,
    *,
    demoted = None,
    api = None,
):
    monkeypatch.delenv(mxc_runtime.PIN_ENV, raising = False)
    monkeypatch.setattr(mxc_runtime.sys, "platform", "win32")
    monkeypatch.setattr(mxc_runtime, "_windows_release", lambda: release)
    # The built-in container API set: None = it could not be asked, so the documented floors decide.
    monkeypatch.setattr(mxc_runtime, "builtin_container_api_present", lambda: api)
    monkeypatch.setattr(
        mxc_runtime,
        "demoted_versions",
        lambda _release = None: frozenset({_PRIMARY.version} if demoted else ()),
    )
    # Nothing installed unless a test puts files there: no runtime of the test host's own is seen.
    monkeypatch.setattr(mxc_runtime, "_installed_pin", lambda: None)


@pytest.mark.parametrize(
    ("release", "pin"),
    [
        ((1, 26100, 9278), _PRIMARY),  # Windows 11 24H2 at the first update with the container
        ((1, 26100, 9277), _LEGACY),
        ((1, 26200, 9457), _PRIMARY),  # 25H2
        ((1, 26200, 100), _LEGACY),
        ((1, 26300, 9549), _LEGACY),
        ((1, 26300, 9550), _PRIMARY),
        ((1, 28000, 2804), _PRIMARY),
        ((1, 28000, 2803), _LEGACY),
        ((1, 29000, 1), _PRIMARY),  # newer than the table
        ((1, 26150, 1), _PRIMARY),  # Insider build between rows: the installer's probe decides
        ((1, 22631, 4000), _LEGACY),  # Windows 11 23H2
        ((3, 26100, 9999), _LEGACY),  # Windows Server 2025
        ((2, 26100, 9999), _LEGACY),  # domain controller
        ((3, 20348, 2000), _LEGACY),  # Windows Server 2022
        (None, _PRIMARY),  # unreadable: the installer's probe decides
        ((1, 26100, -1), _PRIMARY),  # only the update revision unreadable: the probe decides
        ((3, 26100, -1), _LEGACY),  # ...but Windows Server is still known
        ((1, 22631, -1), _LEGACY),  # ...and so is a release older than the table
    ],
)
def test_without_the_api_set_the_documented_floors_pick_the_pin(monkeypatch, release, pin):
    _windows(monkeypatch, release)
    assert mxc_runtime.selected_pin() is pin


_X64_ARM64 = pytest.mark.parametrize("architecture", ["x86_64", "arm64"])


# (product type, build, UBR), what IsApiSetImplemented answers, the pin. The API set is what every MXC
# release checks before it reports the base-container tier, so it wins over the build table both ways.
_MATRIX = [
    ((3, 20348, 6019), False, _LEGACY),  # Windows Server 2022: below build 26100
    ((3, 20348, 6019), True, _LEGACY),  # ...below the floor whatever it reports
    ((1, 22631, 4000), False, _LEGACY),  # Windows 11 23H2
    ((1, 26100, 9277), False, _LEGACY),  # 24H2 one update below the documented floor
    ((1, 26100, 9278), True, _PRIMARY),  # 24H2 at the floor
    ((1, 26100, 9278), False, _LEGACY),  # ...but Windows has not enabled the API set
    ((1, 26100, 4000), True, _PRIMARY),  # ...or has it below the documented floor
    ((3, 26100, 34034), False, _LEGACY),  # Windows Server 2025 (windows-latest)
    ((1, 26200, 9168), False, _LEGACY),  # the RTX 5090 desktop
    ((1, 26200, 9278), True, _PRIMARY),
    ((1, 26200, 10251), True, _PRIMARY),  # windows-11-arm, AMD CI Windows 11
    ((1, 26200, 10251), False, _LEGACY),  # a missing feature beats the build
    ((1, 26300, 9549), False, _LEGACY),  # 26H2 / Insider below its floor
    ((1, 26300, 9550), True, _PRIMARY),
    ((1, 26300, 8000), True, _PRIMARY),  # an Insider flight that already has it
    ((1, 28000, 3086), True, _PRIMARY),  # 26H1, the RTX Spark laptop
    ((1, 28000, 2803), False, _LEGACY),
    ((1, 29000, 1), True, _PRIMARY),  # newer than the table
    ((1, 29000, 1), False, _LEGACY),
    (None, True, _PRIMARY),  # an unreadable release: the API set still answers
    (None, False, _LEGACY),
]


@_X64_ARM64
@pytest.mark.parametrize(("release", "api", "pin"), _MATRIX)
def test_the_selector_picks_one_pin_from_the_os_facts(monkeypatch, release, api, pin, architecture):
    monkeypatch.setattr(mxc_runtime, "_expected_architecture", lambda: architecture)
    chosen, reason = mxc_runtime.choose_pin(release, api)
    assert chosen is pin
    assert reason
    # The pick ships for this architecture, so the installer downloads exactly one package.
    assert (architecture, "exec") in chosen.artifacts
    _windows(monkeypatch, release, api = api)
    assert mxc_runtime.target_pin() is pin
    assert mxc_runtime.selected_pin() is pin


@pytest.mark.parametrize("api", [True, None])
def test_a_release_the_probe_demoted_gets_the_fallback_whatever_the_api_set_says(monkeypatch, api):
    chosen, reason = mxc_runtime.choose_pin((1, 26200, 10251), api, frozenset({_PRIMARY.version}))
    assert chosen is _LEGACY
    assert reason.startswith("the built-in container failed its probe on ")


def test_the_selector_never_picks_an_older_base_container_pin():
    # They share one OS requirement: the answer is the newest one, or 1.0.1.
    picks = {
        mxc_runtime.choose_pin(release, api, demoted)[0]
        for release, api, _pin in _MATRIX
        for demoted in (frozenset(), frozenset({_PRIMARY.version}), frozenset({_PREVIOUS.version}))
    }
    picks |= {
        mxc_runtime.choose_pin((1, build, ubr), None)[0]
        for build in (20348, 22000, 22631, 26100, 26150, 26200, 26300, 27000, 28000, 29000)
        for ubr in (-1, 0, 2803, 2804, 9277, 9278, 9549, 9550, 99999)
    }
    assert picks == {_PRIMARY, _LEGACY}


def test_the_api_set_is_asked_only_on_windows(monkeypatch):
    monkeypatch.setattr(mxc_runtime.sys, "platform", "linux")
    mxc_runtime.builtin_container_api_present.cache_clear()
    try:
        assert mxc_runtime.builtin_container_api_present() is None
    finally:
        mxc_runtime.builtin_container_api_present.cache_clear()


def test_the_api_set_name_is_the_one_mxc_checks():
    # secenv.rs SECURITY_ENVIRONMENT_API_SET, identical in MXC 1.0.1, 1.1.0, 1.2.0 and 1.3.0.
    assert (
        mxc_runtime.SECURITY_ENVIRONMENT_API_SET
        == "api-win-appmodel-processmodel~securityenvironment"
    )


@pytest.mark.skipif(sys.platform != "win32", reason = "asks this Windows itself")
def test_the_api_set_answers_on_windows():
    mxc_runtime.builtin_container_api_present.cache_clear()
    assert mxc_runtime.builtin_container_api_present() in (True, False)


def _managed_files(
    monkeypatch,
    tmp_path,
    pin,
    *,
    prep = True,
    architecture = "x86_64",
):
    """Files of ``pin``'s sizes (sparse, never hashed) in a fresh managed folder."""
    monkeypatch.setattr(mxc_runtime, "_expected_architecture", lambda: architecture)
    monkeypatch.setattr(mxc_runtime, "_installed_package_root", lambda: tmp_path)
    monkeypatch.setattr(mxc_runtime, "_installed_pin", _INSTALLED_PIN)
    for kind, name in mxc_runtime._ARTIFACT_NAMES.items():
        if (architecture, kind) in pin.artifacts and (kind == "exec" or prep):
            with open(tmp_path / name, "wb") as handle:
                extend_sparse(handle, pin.artifacts[(architecture, kind)][1])


@pytest.mark.parametrize("architecture", ["x86_64", "arm64"])
def test_mxc_1_0_1_keeps_running_after_windows_gains_the_container(
    monkeypatch, tmp_path, architecture
):
    # A Windows update moved this PC across the floor; its runtime is still 1.0.1 until the next install.
    _windows(monkeypatch, (1, 26200, 9999))
    _managed_files(monkeypatch, tmp_path, _LEGACY, architecture = architecture)
    assert mxc_runtime.target_pin() is _PRIMARY  # what the installer puts here next
    assert mxc_runtime.selected_pin() is _LEGACY  # what Studio runs meanwhile


@pytest.mark.parametrize(
    "installed",
    ["primary", "none", "legacy-without-prep"],
)
def test_only_a_complete_mxc_1_0_1_install_is_kept(monkeypatch, tmp_path, installed):
    _windows(monkeypatch, (1, 26200, 9999))
    if installed == "primary":
        _managed_files(monkeypatch, tmp_path, _PRIMARY)
    elif installed == "legacy-without-prep":
        _managed_files(monkeypatch, tmp_path, _LEGACY, prep = False)
    else:
        _managed_files(monkeypatch, tmp_path, _PRIMARY, prep = False)
        (tmp_path / "wxc-exec.exe").unlink()
    assert mxc_runtime.selected_pin() is _PRIMARY


@pytest.mark.parametrize("architecture", ["x86_64", "arm64"])
def test_an_installed_older_rung_keeps_running_until_the_installer_replaces_it(
    monkeypatch, tmp_path, architecture
):
    # Studio updated to a newer primary pin: the 1.1.0 already in place keeps working meanwhile.
    _windows(monkeypatch, (1, 26200, 9999))
    _managed_files(monkeypatch, tmp_path, _PREVIOUS, architecture = architecture, prep = False)
    assert mxc_runtime.target_pin() is _PRIMARY
    assert mxc_runtime.selected_pin() is _PREVIOUS


def test_an_installed_base_container_pin_demoted_on_this_release_is_not_kept(monkeypatch, tmp_path):
    _windows(monkeypatch, (1, 26200, 9999), demoted = True)
    _managed_files(monkeypatch, tmp_path, _PRIMARY, prep = False)
    assert mxc_runtime.selected_pin() is _LEGACY


def test_a_forced_pin_ignores_what_is_installed(monkeypatch, tmp_path):
    _windows(monkeypatch, (1, 26200, 9999))
    _managed_files(monkeypatch, tmp_path, _LEGACY)
    monkeypatch.setenv(mxc_runtime.PIN_ENV, _PRIMARY.version)
    assert mxc_runtime.selected_pin() is _PRIMARY


@pytest.mark.parametrize("api", [True, None])
def test_a_probe_demotion_moves_a_supported_looking_windows_to_the_fallback(monkeypatch, api):
    _windows(monkeypatch, (1, 29000, 1), demoted = True, api = api)
    assert mxc_runtime.selected_pin() is _LEGACY


def test_the_compatibility_table_is_newest_first_and_ends_at_the_legacy_pin():
    assert [pin for pin, _builtin in mxc_runtime.COMPATIBILITY] == list(mxc_runtime.PINS)
    assert [builtin for _pin, builtin in mxc_runtime.COMPATIBILITY] == [True, True, True, False]
    versions = [
        tuple(int(part) for part in pin.version.split("."))
        for pin in mxc_runtime.BASE_CONTAINER_PINS
    ]
    assert versions == sorted(versions, reverse = True)
    assert mxc_runtime.BASE_CONTAINER_PINS[0] is _PRIMARY
    assert mxc_runtime.PINS == (*mxc_runtime.BASE_CONTAINER_PINS, _LEGACY)
    assert not any(pin.has_host_prep for pin in mxc_runtime.BASE_CONTAINER_PINS)


@pytest.mark.parametrize(
    ("demoted", "expected"),
    [
        ([], "primary"),
        (["primary"], "legacy"),
        (["primary", "previous"], "legacy"),
        (["primary", "previous", "oldest"], "legacy"),
        # A marker an older Studio wrote: any BaseContainer pin failing means they all would.
        (["previous"], "legacy"),
        (["oldest"], "legacy"),
        (["1.0.9"], "primary"),
    ],
)
def test_a_demotion_marker_picks_the_fallback_in_one_step(monkeypatch, tmp_path, demoted, expected):
    pins = {
        "primary": _PRIMARY,
        "previous": _PREVIOUS,
        "oldest": mxc_runtime.BASE_CONTAINER_PINS[-1],
        "legacy": _LEGACY,
    }
    monkeypatch.delenv(mxc_runtime.PIN_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mxc_runtime.sys, "platform", "win32")
    monkeypatch.setattr(mxc_runtime, "_windows_release", lambda: (1, 26200, 9999))
    monkeypatch.setattr(mxc_runtime, "builtin_container_api_present", lambda: True)
    if demoted:
        mxc_runtime.record_probe_demotion(
            "tier: None",
            versions = tuple(pins[name].version if name in pins else name for name in demoted),
        )
    assert mxc_runtime.target_pin() is pins[expected]


@pytest.mark.parametrize("version", [pin.version for pin in mxc_runtime.PINS])
@pytest.mark.parametrize("api", [True, False])
def test_the_environment_can_force_any_pin(monkeypatch, version, api):
    _windows(monkeypatch, (3, 26100, 1), api = api)
    monkeypatch.setenv(mxc_runtime.PIN_ENV, version)
    assert mxc_runtime.selected_pin().version == version
    assert mxc_runtime.selection()[1] == f"{mxc_runtime.PIN_ENV}={version}"


def test_an_unknown_forced_version_is_ignored(monkeypatch):
    _windows(monkeypatch, (3, 26100, 1))
    monkeypatch.setenv(mxc_runtime.PIN_ENV, "0.8.0")
    assert mxc_runtime.selected_pin() is _LEGACY


def test_the_demotion_marker_is_keyed_on_the_windows_release(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mxc_runtime, "_windows_release", lambda: (1, 26150, 7))
    assert not mxc_runtime.demoted_by_probe()
    mxc_runtime.record_probe_demotion("tier: None")
    assert mxc_runtime.demoted_by_probe()
    monkeypatch.setattr(mxc_runtime, "_windows_release", lambda: (1, 26150, 8))
    assert not mxc_runtime.demoted_by_probe()
    # A marker left by an older primary pin never demotes a newer one.
    marker = tmp_path / "mxc-runtime" / "pin-demoted.json"
    marker.write_text(json.dumps({"windows": "1:26150.8", "from": "1.0.9"}), encoding = "utf-8")
    assert not mxc_runtime.demoted_by_probe()
    (tmp_path / "mxc-runtime" / "pin-demoted.json").write_text("not json", encoding = "utf-8")
    assert not mxc_runtime.demoted_by_probe((1, 26150, 7))


def test_a_fallback_recorded_on_an_unreadable_release_keeps_applying(monkeypatch, tmp_path):
    monkeypatch.delenv(mxc_runtime.PIN_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mxc_runtime.sys, "platform", "win32")
    monkeypatch.setattr(mxc_runtime, "_windows_release", lambda: None)
    monkeypatch.setattr(mxc_runtime, "builtin_container_api_present", lambda: None)
    assert mxc_runtime.selected_pin() is _PRIMARY
    mxc_runtime.record_probe_demotion("tier: None")
    assert mxc_runtime.selected_pin() is _LEGACY
    assert mxc_runtime.demoted_versions() == {
        pin.version for pin in mxc_runtime.BASE_CONTAINER_PINS
    }


def test_an_unreadable_update_revision_keeps_the_product_type_and_build(monkeypatch):
    from types import SimpleNamespace
    import builtins

    real_import = builtins.__import__

    def no_winreg(name, *args, **kwargs):
        if name == "winreg":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(
        mxc_runtime.sys,
        "getwindowsversion",
        lambda: SimpleNamespace(build = 26100, product_type = 3),
        raising = False,
    )
    monkeypatch.setattr(builtins, "__import__", no_winreg)
    mxc_runtime._windows_release.cache_clear()
    try:
        assert mxc_runtime._windows_release() == (3, 26100, -1)
    finally:
        mxc_runtime._windows_release.cache_clear()


def test_the_demotion_marker_is_written_whole(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mxc_runtime, "_windows_release", lambda: (1, 26150, 7))
    mxc_runtime.record_probe_demotion("tier: None")
    assert [path.name for path in (tmp_path / "mxc-runtime").iterdir()] == ["pin-demoted.json"]


def test_host_preparation_is_never_asked_of_the_primary_pin(monkeypatch):
    monkeypatch.setattr(mxc_runtime, "selected_pin", lambda: _PRIMARY)
    monkeypatch.setattr(
        mxc_runtime, "_run_wxc_probe", lambda *_a, **_k: pytest.fail("probed for host preparation")
    )
    assert mxc_runtime.probe_host_prep_steps() == ()


@pytest.mark.parametrize(
    ("stdout", "code", "tier"),
    [
        ('{"tier": "base-container", "warnings": []}', 0, "base-container"),
        ('{"tier": "appcontainer-dacl"}', 0, "appcontainer-dacl"),
        ('{"warnings": []}', 0, None),  # 1.1.0 on Windows Server: exit 0, no tier
        ('{"tier": ""}', 0, None),
    ],
)
def test_probe_tier_reads_the_tier_wxc_reports(monkeypatch, tmp_path, stdout, code, tier):
    from types import SimpleNamespace

    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(returncode = code, stdout = stdout, stderr = "")

    monkeypatch.setattr(mxc_runtime, "_run_wxc_probe", run)
    assert mxc_runtime.probe_tier(tmp_path, pin = _PRIMARY) == tier
    # The tier needs no journal, and the installer may be elevated: Studio's is never replayed here.
    assert calls[0]["replay_journal"] is False and calls[0]["pin"] is _PRIMARY


@pytest.mark.parametrize(
    ("stdout", "code"),
    [("not json", 0), ("[]", 0), ('{"tier": "base-container"}', 1), ("", 0xC0000005)],
)
def test_a_probe_without_a_report_is_no_verdict(monkeypatch, tmp_path, stdout, code):
    from types import SimpleNamespace
    monkeypatch.setattr(
        mxc_runtime,
        "_run_wxc_probe",
        lambda *_a, **_k: SimpleNamespace(returncode = code, stdout = stdout, stderr = "boom"),
    )
    with pytest.raises(mxc_runtime.MxcRuntimeUnavailable):
        mxc_runtime.probe_tier(tmp_path)


@pytest.mark.skipif(
    os.environ.get("UNSLOTH_MXC_PIN_NETWORK") != "1",
    reason = "set UNSLOTH_MXC_PIN_NETWORK=1 to compare the pins with the npm registry",
)
def test_the_pins_match_the_npm_registry():
    request = urllib.request.Request(
        "https://registry.npmjs.org/@microsoft/mxc-sdk",
        headers = {"User-Agent": "unsloth-studio-mxc-pin-check"},
    )
    with urllib.request.urlopen(request, timeout = 30) as response:
        registry = json.load(response)
    latest = registry["dist-tags"]["latest"]
    assert (
        _PRIMARY.version == latest
    ), f"MXC {latest} is on npm; the primary pin is {_PRIMARY.version}"
    for pin in (_PRIMARY, _LEGACY):
        dist = registry["versions"][pin.version]["dist"]
        assert dist["tarball"] == pin.url
        assert dist.get("unpackedSize", 0) > 0
