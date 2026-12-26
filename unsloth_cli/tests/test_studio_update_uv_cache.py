# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _studio():
    from unsloth_cli.commands import studio as _studio_mod
    return _studio_mod


def _setup_tree(tmp_path: Path) -> Path:
    repo_root = tmp_path / "repo"
    (repo_root / "studio").mkdir(parents = True, exist_ok = True)
    (repo_root / "studio" / "setup.sh").write_text("")
    (repo_root / "studio" / "setup.ps1").write_text("")
    return repo_root


def _fill(
    cache_dir: Path,
    *,
    bucket: str = "archive-v0",
    name: str = "payload.so",
) -> Path:
    leaf = cache_dir / bucket / "pkg"
    leaf.mkdir(parents = True, exist_ok = True)
    (leaf / name).write_bytes(b"\0" * 16)
    return cache_dir


@pytest.fixture
def caches(monkeypatch, tmp_path):
    studio = _studio()
    monkeypatch.delenv("UV_CACHE_DIR", raising = False)
    studio_home = tmp_path / "StudioHome"
    default_cache = tmp_path / "default-uv"
    monkeypatch.setattr(studio, "STUDIO_HOME", studio_home)
    monkeypatch.setattr(studio, "_uv_default_cache_dir", lambda cwd = None: default_cache)
    return studio_home / "cache" / "uv", default_cache


class _Result:
    returncode = 0


def _run_posix(monkeypatch, tmp_path: Path) -> dict:
    studio = _studio()
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")
    seen: dict = {}

    def _fake_run(
        argv,
        env = None,
        **kwargs,
    ):
        seen["argv"] = list(argv)
        seen["env"] = env
        return _Result()

    monkeypatch.setattr(studio.subprocess, "run", _fake_run)
    studio._run_setup_script(repo_root = _setup_tree(tmp_path))
    return seen


def test_the_update_uses_the_studio_cache_when_the_caller_set_none(monkeypatch, tmp_path, caches):
    studio_cache, _default = caches
    _fill(studio_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"] is not None, "env must be materialised, not left as inherit-everything"
    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_uv_cache_dir_counts_as_unset(monkeypatch, tmp_path, caches, blank):
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.setenv("UV_CACHE_DIR", blank)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_an_explicit_uv_cache_dir_still_wins(monkeypatch, tmp_path, caches):
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "caller cache"))
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"] is None or seen["env"]["UV_CACHE_DIR"] == str(
        tmp_path / "caller cache"
    ), seen["env"]


def test_verbose_keeps_its_own_flag_alongside_the_cache(monkeypatch, tmp_path, caches):
    studio = _studio()
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")
    seen: dict = {}

    def _fake_run(
        argv,
        env = None,
        **kwargs,
    ):
        seen["env"] = env
        return _Result()

    monkeypatch.setattr(studio.subprocess, "run", _fake_run)
    studio._run_setup_script(verbose = True, repo_root = _setup_tree(tmp_path))

    assert seen["env"]["UNSLOTH_VERBOSE"] == "1", seen["env"].get("UNSLOTH_VERBOSE")
    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache)


def test_the_windows_branch_gets_the_same_cache(monkeypatch, tmp_path, caches):
    studio = _studio()
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.setattr(studio.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        studio._studio_runtime_gate, "resolve_windows_powershell", lambda: "powershell.exe"
    )
    monkeypatch.setattr(studio, "_probe_profile_proxy_defaults", lambda hosts: None)
    monkeypatch.setattr(studio, "_wait_for_windows_setup_process", lambda process: 0)
    seen: dict = {}

    class _Process:
        pass

    def _fake_popen(
        argv,
        env = None,
        **kwargs,
    ):
        seen["env"] = env
        return _Process()

    monkeypatch.setattr(studio.subprocess, "Popen", _fake_popen)
    studio._run_setup_script(repo_root = _setup_tree(tmp_path))

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache)


def test_a_unicode_digit_version_is_not_a_bucket(monkeypatch, tmp_path, caches):
    """str.isdigit() accepts Unicode digits, but uv writes ASCII."""
    studio = _studio()
    assert studio._uv_is_bucket_name("archive-v0")
    assert not studio._uv_is_bucket_name("archive-v\u0661")
    assert not studio._uv_is_bucket_name("archive-v\u00b2")


def test_a_bucket_lookalike_is_not_warmth_for_the_update_either(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(studio_cache)
    default_cache.mkdir(parents = True, exist_ok = True)
    (default_cache / "archive-v0.backup" / "pkg").mkdir(parents = True)
    (default_cache / "archive-v0.backup" / "pkg" / "payload.so").write_text("x")
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_windows_keeps_uv_s_default_when_both_are_warm_and_unmarked(monkeypatch, tmp_path, caches):
    studio = _studio()
    studio_cache, default_cache = caches
    _fill(studio_cache)
    _fill(default_cache)
    monkeypatch.setattr(studio.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        studio._studio_runtime_gate, "resolve_windows_powershell", lambda: "powershell.exe"
    )
    monkeypatch.setattr(studio, "_probe_profile_proxy_defaults", lambda hosts: None)
    monkeypatch.setattr(studio, "_wait_for_windows_setup_process", lambda process: 0)
    seen: dict = {}

    class _Process:
        pass

    def _fake_popen(
        argv,
        env = None,
        **kwargs,
    ):
        seen["env"] = env
        return _Process()

    monkeypatch.setattr(studio.subprocess, "Popen", _fake_popen)
    studio._run_setup_script(repo_root = _setup_tree(tmp_path))

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_the_seeding_does_not_leak_into_this_process(monkeypatch, tmp_path, caches):
    """A leaked UV_CACHE_DIR looks like a caller override to a later in-process `unsloth studio`."""
    studio_cache, _default = caches
    _fill(studio_cache)
    _run_posix(monkeypatch, tmp_path)

    assert "UV_CACHE_DIR" not in os.environ, os.environ.get("UV_CACHE_DIR")


def test_a_shared_mode_install_keeps_the_cache_that_actually_has_the_wheels(
    monkeypatch, tmp_path, caches
):
    _studio_cache, default_cache = caches
    _fill(default_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_value_is_replaced_even_when_the_default_cache_wins(
    monkeypatch, tmp_path, caches, blank
):
    """A blank UV_CACHE_DIR makes uv exit 2."""
    _studio_cache, default_cache = caches
    _fill(default_cache)
    monkeypatch.setenv("UV_CACHE_DIR", blank)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_the_chosen_cache_is_named_rather_than_left_to_the_child(monkeypatch, tmp_path, caches):
    """setup.sh changes directory, so a uv.toml cache must be passed explicitly."""
    studio_cache, default_cache = caches
    for warm, expected in ((default_cache, default_cache), (studio_cache, studio_cache)):
        # Reset caches and marker each iteration, or the previous run decides.
        for cache in (studio_cache, default_cache):
            shutil.rmtree(cache, ignore_errors = True)
        _fill(warm)
        (tmp_path / "StudioHome" / "cache" / "uv-cache-dir").unlink(missing_ok = True)
        seen = _run_posix(monkeypatch, tmp_path)
        assert seen["env"]["UV_CACHE_DIR"] == str(expected), seen["env"].get("UV_CACHE_DIR")


def test_a_studio_mode_install_wins_over_a_cold_default(monkeypatch, tmp_path, caches):
    studio_cache, _default = caches
    _fill(studio_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_two_warm_caches_and_no_marker_keep_uv_s_default(monkeypatch, tmp_path, caches):
    """A shared install may have split wheels, so uv's default wins."""
    studio_cache, default_cache = caches
    _fill(studio_cache)
    _fill(default_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_warm_studio_cache_still_wins_when_the_default_is_cold(monkeypatch, tmp_path, caches):
    studio_cache, _default_cache = caches
    _fill(studio_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_stale_marker_is_no_more_evidence_than_no_marker(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(studio_cache)
    _fill(default_cache)
    _record(tmp_path / "StudioHome", tmp_path / "deleted-cache")
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_cold_recorded_cache_that_still_exists_keeps_losing(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(studio_cache)
    _fill(default_cache)
    cold = tmp_path / "coldrec"
    cold.mkdir()
    _record(tmp_path / "StudioHome", cold)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_marker_still_settles_two_warm_caches(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(studio_cache)
    _fill(default_cache)
    _record(tmp_path / "StudioHome", studio_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_two_cold_caches_still_go_to_the_studio_one(monkeypatch, tmp_path, caches):
    """The Studio root holds the bytes, so uninstall reclaims them (#10193)."""
    studio_cache, _default = caches
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


@pytest.mark.parametrize("metadata", ["resolve.msgpack", "wheel.http", "pkg.lock", "x.rev"])
def test_a_metadata_only_default_cache_is_not_warm(monkeypatch, tmp_path, caches, metadata):
    """wheels-v6 holds only metadata on uv 0.10, which must not read as warm (#10204)."""
    studio_cache, default_cache = caches
    _fill(default_cache, bucket = "wheels-v6", name = metadata)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_default_cache_uv_cannot_name_does_not_block_the_redirect(monkeypatch, tmp_path, caches):
    studio = _studio()
    studio_cache, _default = caches
    monkeypatch.setattr(studio, "_uv_default_cache_dir", lambda cwd = None: None)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_no_cache_mode_neither_seeds_nor_records(monkeypatch, tmp_path, caches, value):
    studio = _studio()
    studio_cache, default_cache = caches
    _fill(default_cache)
    monkeypatch.setenv("UV_NO_CACHE", value)
    monkeypatch.setattr(
        studio,
        "_uv_default_cache_dir",
        lambda cwd = None: pytest.fail("the probe ran under --no-cache"),
    )
    seen = _run_posix(monkeypatch, tmp_path)

    assert "UV_CACHE_DIR" not in (seen["env"] or {}), seen["env"]
    assert not _marker(tmp_path).exists()


@pytest.mark.parametrize("value", ["0", "false", "", "maybe"])
def test_a_non_true_no_cache_value_changes_nothing(monkeypatch, tmp_path, caches, value):
    """An unparseable UV_NO_CACHE makes uv refuse to run."""
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.setenv("UV_NO_CACHE", value)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_package_bytes_beside_metadata_count_as_warm(tmp_path):
    studio = _studio()
    cache = tmp_path / "uv"
    _fill(cache, bucket = "wheels-v6", name = "resolve.msgpack")
    _fill(cache, bucket = "wheels-v6", name = "torch.whl")

    assert studio._uv_cache_has_packages(cache) is True


@pytest.mark.parametrize("bucket", ["archive-v0", "builds-v0", "built-wheels-v3", "sdists-v9"])
def test_every_bucket_uv_has_used_counts(tmp_path, bucket):
    """install.sh must scan the same bucket set."""
    studio = _studio()
    cache = tmp_path / bucket.split("-")[0]
    _fill(cache, bucket = bucket)

    assert studio._uv_cache_has_packages(cache) is True


def test_an_absent_cache_is_not_warm(tmp_path):
    studio = _studio()

    assert studio._uv_cache_has_packages(tmp_path / "nope") is False


def _record(studio_home: Path, value) -> None:
    marker = studio_home / "cache"
    marker.mkdir(parents = True, exist_ok = True)
    (marker / "uv-cache-dir").write_text(f"{value}\n", encoding = "utf-8")


def test_the_recorded_install_cache_beats_both_guesses(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(studio_cache, name = "some_runtime_wheel.whl")
    _fill(default_cache)
    _record(tmp_path / "StudioHome", default_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_an_emptied_recorded_cache_does_not_outrank_a_warm_one(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(default_cache)
    _record(tmp_path / "StudioHome", studio_cache)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(default_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_reinstall_into_a_custom_cache_is_not_shadowed_by_the_old_marker(
    monkeypatch, tmp_path, caches
):
    studio_cache, _default = caches
    custom = tmp_path / "caller cache"
    _fill(studio_cache)
    _fill(custom)
    _record(tmp_path / "StudioHome", custom)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(custom), seen["env"].get("UV_CACHE_DIR")


@pytest.mark.parametrize("spelling", ["trailing ", " leading", "  both  "])
def test_a_recorded_path_keeps_its_whitespace(monkeypatch, tmp_path, caches, spelling):
    _studio_cache, _default = caches
    odd = tmp_path / spelling
    _fill(odd)
    _record(tmp_path / "StudioHome", odd)
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(odd), seen["env"].get("UV_CACHE_DIR")


def test_a_marker_written_by_windows_powershell_is_read_back(monkeypatch, tmp_path, caches):
    """PowerShell 5.1 writes `-Encoding utf8` with a BOM."""
    studio_cache, default_cache = caches
    _fill(studio_cache)
    _fill(default_cache)
    marker = tmp_path / "StudioHome" / "cache"
    marker.mkdir(parents = True, exist_ok = True)
    (marker / "uv-cache-dir").write_bytes(b"\xef\xbb\xbf" + f"{studio_cache}\r\n".encode("utf-8"))
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_relative_marker_is_resolved_before_it_is_handed_over(monkeypatch, tmp_path, caches):
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.chdir(tmp_path)
    _record(tmp_path / "StudioHome", "StudioHome/cache/uv")
    seen = _run_posix(monkeypatch, tmp_path)

    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache), seen["env"].get("UV_CACHE_DIR")


def test_a_recorded_path_containing_a_newline_survives_the_round_trip(
    monkeypatch, tmp_path, caches
):
    """A POSIX path may hold a newline, so the record must not be split on lines."""
    studio = _studio()
    studio_cache, _default = caches
    _fill(studio_cache)
    weird = tmp_path / "two\nline cache"
    _fill(weird)
    _record(tmp_path / "StudioHome", weird)

    env = studio._with_studio_uv_cache({})

    assert env["UV_CACHE_DIR"] == str(weird)


def _marker(tmp_path: Path) -> Path:
    return tmp_path / "StudioHome" / "cache" / "uv-cache-dir"


def test_a_legacy_install_records_what_the_update_worked_out(monkeypatch, tmp_path, caches):
    _studio_cache, default_cache = caches
    _fill(default_cache)
    _run_posix(monkeypatch, tmp_path)

    assert _marker(tmp_path).read_text(encoding = "utf-8").strip() == str(default_cache)


def test_a_failed_update_records_nothing(monkeypatch, tmp_path, caches):
    studio = _studio()
    _studio_cache, default_cache = caches
    _fill(default_cache)
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")

    class _Failed:
        returncode = 1

    monkeypatch.setattr(studio.subprocess, "run", lambda argv, **kw: _Failed())
    with pytest.raises(studio.typer.Exit):
        studio._run_setup_script(repo_root = _setup_tree(tmp_path))

    assert not _marker(tmp_path).exists(), _marker(tmp_path).read_text(encoding = "utf-8")


def test_a_live_marker_is_not_overwritten_by_the_update(monkeypatch, tmp_path, caches):
    studio_cache, _default = caches
    _fill(studio_cache)
    _record(tmp_path / "StudioHome", studio_cache)
    _run_posix(monkeypatch, tmp_path)

    assert _marker(tmp_path).read_text(encoding = "utf-8").strip() == str(studio_cache)


def test_a_stale_marker_is_replaced_once_the_fallback_works(monkeypatch, tmp_path, caches):
    studio_cache, default_cache = caches
    _fill(default_cache)
    _record(tmp_path / "StudioHome", studio_cache)
    _run_posix(monkeypatch, tmp_path)

    assert _marker(tmp_path).read_text(encoding = "utf-8").strip() == str(default_cache)


def test_a_caller_supplied_cache_is_never_promoted_to_the_marker(monkeypatch, tmp_path, caches):
    studio_cache, _default = caches
    _fill(studio_cache)
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "caller cache"))
    _run_posix(monkeypatch, tmp_path)

    assert not _marker(tmp_path).exists()


def test_a_staged_update_parks_its_choice_in_the_stage(monkeypatch, tmp_path, caches):
    """STUDIO_HOME is the live install even in a staged child."""
    studio = _studio()
    _studio_cache, default_cache = caches
    _fill(default_cache)
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setenv(studio._studio_stage.STAGE_ROOT_ENV, str(stage))
    _run_posix(monkeypatch, tmp_path)

    assert not _marker(tmp_path).exists()
    assert (stage / "uv-cache-dir").read_text(encoding = "utf-8").strip() == str(default_cache)


def test_a_marker_holding_a_null_byte_reads_as_a_cold_cache(monkeypatch, tmp_path, caches):
    """A NUL makes scandir raise ValueError, not OSError."""
    studio = _studio()
    studio_cache, _default = caches
    _fill(studio_cache)
    _record(tmp_path / "StudioHome", "/nul\x00cache")

    env = studio._with_studio_uv_cache({})

    assert env["UV_CACHE_DIR"] == str(studio_cache)


def test_the_backfill_replaces_a_symlink_rather_than_its_target(monkeypatch, tmp_path, caches):
    _studio_cache, default_cache = caches
    _fill(default_cache)
    victim = tmp_path / "someone elses file"
    victim.write_text("do not clobber", encoding = "utf-8")
    marker = _marker(tmp_path)
    marker.parent.mkdir(parents = True, exist_ok = True)
    marker.symlink_to(victim)
    _run_posix(monkeypatch, tmp_path)

    assert victim.read_text(encoding = "utf-8") == "do not clobber"
    assert not marker.is_symlink()
    assert marker.read_text(encoding = "utf-8").strip() == str(default_cache)


@pytest.mark.skipif(os.name != "posix", reason = "POSIX filesystem byte semantics")
def test_a_cache_path_that_is_not_utf_8_is_recorded_and_read_back(monkeypatch, tmp_path):
    """Undecodable POSIX paths raise UnicodeEncodeError, not OSError."""
    studio = _studio()
    weird = (tmp_path / os.fsdecode(b"caf\xe9-cache")).resolve()
    try:
        _fill(weird)
    except OSError:
        pytest.skip("this filesystem refuses non-UTF-8 names (APFS)")
    monkeypatch.setattr(studio, "STUDIO_HOME", tmp_path / "StudioHome")
    monkeypatch.setattr(studio, "_uv_default_cache_dir", lambda cwd = None: weird)
    monkeypatch.delenv("UV_CACHE_DIR", raising = False)

    studio._backfill_uv_cache_marker({"UV_CACHE_DIR": str(weird)})

    assert _marker(tmp_path).read_bytes().strip() == os.fsencode(str(weird))
    assert studio._recorded_install_uv_cache() == weird
    # The tmp_path reaper cannot always delete a name it cannot decode.
    shutil.rmtree(weird, ignore_errors = True)


def _probe_kwargs(
    monkeypatch,
    stdout: str = "/cache/uv\n",
    cwd = None,
) -> dict:
    studio = _studio()
    monkeypatch.setattr(studio.shutil, "which", lambda name: "/usr/bin/uv")
    seen: dict = {}

    class _Completed:
        returncode = 0

    def _fake_run(argv, **kwargs):
        seen.update(kwargs)
        seen["argv"] = list(argv)
        completed = _Completed()
        completed.stdout = stdout
        return completed

    monkeypatch.setattr(studio.subprocess, "run", _fake_run)
    seen["result"] = studio._uv_default_cache_dir(cwd)
    return seen


def test_the_probe_asks_from_the_directory_setup_will_ask_from(monkeypatch, tmp_path):
    seen = _probe_kwargs(monkeypatch, stdout = "relcache\n", cwd = tmp_path / "studio")

    assert seen["cwd"] == str(tmp_path / "studio")
    assert seen["result"] == tmp_path / "studio" / "relcache", seen["result"]


def test_the_windows_handoff_probes_from_the_directory_it_hands_the_child(monkeypatch, tmp_path):
    """setup.ps1 never changes directory."""
    studio = _studio()
    repo_root = tmp_path / "repo"
    (repo_root / "studio").mkdir(parents = True)
    (repo_root / "studio" / "setup.ps1").write_text("", encoding = "utf-8")
    monkeypatch.setattr(studio.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        studio._studio_runtime_gate, "resolve_windows_powershell", lambda: "powershell.exe"
    )
    monkeypatch.setattr(studio, "_probe_profile_proxy_defaults", lambda hosts: None)
    monkeypatch.setattr(studio, "_backfill_uv_cache_marker", lambda env: None)
    monkeypatch.delenv("UV_CACHE_DIR", raising = False)
    seen: dict = {}
    monkeypatch.setattr(
        studio, "_with_studio_uv_cache", lambda env, cwd = None: seen.update(cwd = cwd) or env
    )

    class _Process:
        def wait(self):
            return 0

    monkeypatch.setattr(studio.subprocess, "Popen", lambda argv, **kw: _Process())

    studio._run_setup_script(repo_root = repo_root)

    assert seen["cwd"] is None, seen


def test_the_posix_handoff_probes_from_the_setup_script_directory(monkeypatch, tmp_path):
    studio = _studio()
    repo_root = tmp_path / "repo"
    (repo_root / "studio").mkdir(parents = True)
    (repo_root / "studio" / "setup.sh").write_text("", encoding = "utf-8")
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")
    monkeypatch.setattr(studio, "_backfill_uv_cache_marker", lambda env: None)
    monkeypatch.delenv("UV_CACHE_DIR", raising = False)
    seen: dict = {}
    monkeypatch.setattr(
        studio, "_with_studio_uv_cache", lambda env, cwd = None: seen.update(cwd = cwd) or env
    )
    monkeypatch.setattr(
        studio.subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop"))
    )

    with pytest.raises(RuntimeError, match = "stop"):
        studio._run_setup_script(repo_root = repo_root)

    assert seen["cwd"] == repo_root / "studio", seen


def test_the_probe_keeps_whitespace_uv_reported(monkeypatch):
    seen = _probe_kwargs(monkeypatch, stdout = "/spaced cache/uv  \n")

    assert seen["result"] == Path("/spaced cache/uv  "), seen["result"]


def test_a_relative_uv_working_dir_anchors_to_the_probe_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("UV_WORKING_DIR", "uvdir")
    seen = _probe_kwargs(monkeypatch, stdout = "relcache\n", cwd = tmp_path / "studio")

    assert seen["result"] == tmp_path / "studio" / "uvdir" / "relcache", seen["result"]


def test_the_probe_decodes_utf8_whatever_the_console_codec_is(monkeypatch):
    seen = _probe_kwargs(monkeypatch)

    assert seen["encoding"] == "utf-8", seen.get("encoding")
    assert seen["errors"] == "replace", seen.get("errors")


def test_the_probe_is_hidden_like_every_other_spawn(monkeypatch):
    studio = _studio()
    monkeypatch.setattr(studio, "_should_hide_windows_subprocesses", lambda: True)
    monkeypatch.setattr(studio.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising = False)
    seen = _probe_kwargs(monkeypatch)

    expected = studio._windows_hidden_subprocess_kwargs()
    for key, value in expected.items():
        assert key in seen, f"{key} missing from the probe call"
    assert seen.get("creationflags") == expected.get("creationflags")


def test_the_probe_absolutises_a_relative_answer(monkeypatch, tmp_path):
    monkeypatch.delenv("UV_WORKING_DIR", raising = False)
    monkeypatch.chdir(tmp_path)
    seen = _probe_kwargs(monkeypatch, stdout = "relcache\n")

    assert seen["result"] == tmp_path / "relcache", seen["result"]


def test_the_probe_resolves_against_uvs_working_directory(monkeypatch, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("UV_WORKING_DIR", str(elsewhere))
    monkeypatch.chdir(tmp_path)
    seen = _probe_kwargs(monkeypatch, stdout = "relcache\n")

    assert seen["result"] == elsewhere / "relcache", seen["result"]


def test_the_probe_leaves_uvs_tilde_alone(monkeypatch, tmp_path):
    """uv treats a tilde in cache-dir as a literal directory."""
    monkeypatch.delenv("UV_WORKING_DIR", raising = False)
    monkeypatch.chdir(tmp_path)
    seen = _probe_kwargs(monkeypatch, stdout = "~/.myuv\n")

    assert seen["result"] == tmp_path / "~" / ".myuv", seen["result"]


def test_a_probe_that_blows_up_costs_a_preference_not_the_update(monkeypatch, tmp_path):
    studio = _studio()
    monkeypatch.setattr(studio.shutil, "which", lambda name: "/usr/bin/uv")
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def _boom(argv, **kwargs):
        raise TypeError("object does not support the context manager protocol")

    monkeypatch.setattr(studio.subprocess, "run", _boom)

    assert studio._uv_default_cache_dir() == tmp_path / "uv"


def test_a_malformed_uv_toml_beside_the_caller_does_not_hide_the_cache(monkeypatch, tmp_path):
    studio = _studio()
    monkeypatch.setattr(studio.shutil, "which", lambda name: "/usr/bin/uv")
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    class _Failed:
        returncode = 2
        stdout = ""

    monkeypatch.setattr(studio.subprocess, "run", lambda argv, **kw: _Failed())

    assert studio._uv_default_cache_dir() == tmp_path / "uv"


@pytest.mark.parametrize(
    ("system", "env", "expected"),
    [
        ("Linux", {"XDG_CACHE_HOME": "/xdg"}, Path("/xdg/uv")),
        ("Linux", {"HOME": "/home/someone"}, Path("/home/someone/.cache/uv")),
        ("Darwin", {"HOME": "/Users/someone"}, Path("/Users/someone/.cache/uv")),
        ("Windows", {"LOCALAPPDATA": "/local"}, Path("/local/uv/cache")),
    ],
)
def test_the_platform_default_matches_the_installers(monkeypatch, system, env, expected):
    """macOS uses XDG/HOME as the installers do, not ~/Library/Caches."""
    studio = _studio()
    monkeypatch.setattr(studio.platform, "system", lambda: system)
    for key in ("XDG_CACHE_HOME", "HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(key, raising = False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    assert studio._uv_platform_cache_dir() == expected


def test_no_platform_default_is_better_than_a_guess(monkeypatch):
    studio = _studio()
    monkeypatch.setattr(studio.platform, "system", lambda: "Linux")
    for key in ("XDG_CACHE_HOME", "HOME"):
        monkeypatch.delenv(key, raising = False)

    assert studio._uv_platform_cache_dir() is None


def test_the_probe_reads_the_last_nonblank_line(monkeypatch):
    seen = _probe_kwargs(monkeypatch, stdout = "warning: something\n/real/cache/uv\n\n")

    assert seen["result"] == Path("/real/cache/uv"), seen["result"]


def test_the_probe_hides_uv_cache_dir_from_uv(monkeypatch):
    """uv would echo a set UV_CACHE_DIR back, and exits 2 on a blank one."""
    monkeypatch.setenv("UV_CACHE_DIR", "")
    seen = _probe_kwargs(monkeypatch)

    assert "UV_CACHE_DIR" not in seen["env"], seen["env"].get("UV_CACHE_DIR")


def test_files_outside_a_bucket_are_not_warm(tmp_path):
    studio = _studio()
    cache = tmp_path / "uv"
    cache.mkdir()
    (cache / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55")
    (cache / ".gitignore").write_text("*")
    (cache / "simple-v20").mkdir()
    (cache / "simple-v20" / "index.msgpack").write_bytes(b"\0")

    assert studio._uv_cache_has_packages(cache) is False


@pytest.mark.skipif(
    os.name != "posix", reason = "POSIX mode bits; chmod(0o555) denies nothing on Windows"
)
def test_a_recorded_cache_that_is_no_longer_writable_loses_to_the_studio_cache(
    monkeypatch, tmp_path, caches
):
    """Setup trusts a recorded cache unprobed."""
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root can write anywhere")
    studio = _studio()
    studio_cache, _default = caches
    recorded = tmp_path / "shared-uv"
    _fill(recorded)
    _fill(studio_cache)
    (studio.STUDIO_HOME / "cache").mkdir(parents = True, exist_ok = True)
    (studio.STUDIO_HOME / "cache" / "uv-cache-dir").write_text(f"{recorded}\n", encoding = "utf-8")
    recorded.chmod(0o555)
    try:
        seen = _run_posix(monkeypatch, tmp_path)
    finally:
        recorded.chmod(0o755)
    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache)
    recorded.chmod(0o755)
    seen = _run_posix(monkeypatch, tmp_path)
    assert seen["env"]["UV_CACHE_DIR"] == str(recorded)


@pytest.mark.skipif(
    os.name != "posix", reason = "POSIX mode bits; chmod(0o555) denies nothing on Windows"
)
def test_an_unwritable_studio_cache_is_not_forced_on_setup(monkeypatch, tmp_path, caches):
    """Inherited UV_CACHE_DIR skips setup's write probe."""
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root can write anywhere")
    studio = _studio()
    studio_cache, _default = caches
    studio_cache.parent.mkdir(parents = True, exist_ok = True)
    studio_cache.mkdir(parents = True, exist_ok = True)
    studio_cache.chmod(0o555)
    try:
        seen = _run_posix(monkeypatch, tmp_path)
    finally:
        studio_cache.chmod(0o755)
    assert "UV_CACHE_DIR" not in seen["env"], seen["env"].get("UV_CACHE_DIR")

    seen = _run_posix(monkeypatch, tmp_path)
    assert seen["env"]["UV_CACHE_DIR"] == str(studio_cache)


@pytest.mark.skipif(
    os.name != "posix", reason = "POSIX mode bits; chmod(0o555) denies nothing on Windows"
)
def test_a_store_with_a_two_digit_version_is_probed(tmp_path):
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root can write anywhere")
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    (cache / "simple-v24").mkdir()
    (cache / "simple-v24").chmod(0o555)
    try:
        assert studio._uv_cache_is_writable(cache) is False
    finally:
        (cache / "simple-v24").chmod(0o755)
    assert studio._uv_cache_is_writable(cache) is True


def test_a_mistyped_studio_home_is_not_materialised_by_the_probe(monkeypatch, tmp_path):
    """Creating the cache under a missing STUDIO_HOME would let setup.sh's guard pass."""
    studio = _studio()
    missing = tmp_path / "typo studio home"
    monkeypatch.setattr(studio, "STUDIO_HOME", missing)
    monkeypatch.delenv("UV_CACHE_DIR", raising = False)
    monkeypatch.setattr(studio, "_uv_default_cache_dir", lambda cwd = None: tmp_path / "no default")

    env = studio._with_studio_uv_cache(None)

    assert not missing.exists(), sorted(p.name for p in tmp_path.iterdir())
    assert env["UV_CACHE_DIR"] == str(missing / "cache" / "uv")


def test_a_file_where_a_store_belongs_makes_the_cache_unusable(tmp_path):
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    blocked = cache / "interpreter-v4"
    blocked.write_bytes(b"")
    assert studio._uv_cache_is_writable(cache) is False
    blocked.unlink()
    assert studio._uv_cache_is_writable(cache) is True


def test_a_dangling_symlink_where_a_store_belongs_is_rejected(tmp_path):
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    (cache / "simple-v24").symlink_to(tmp_path / "gone")
    assert studio._uv_cache_is_writable(cache) is False


@pytest.mark.skipif(
    os.name != "posix", reason = "POSIX mode bits; chmod(0o555) denies nothing on Windows"
)
def test_a_case_folded_store_name_is_probed(monkeypatch, tmp_path):
    """APFS and NTFS fold case; the fold is stubbed for ext4."""
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root can write anywhere")
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    odd = cache / "Interpreter-V4"
    odd.mkdir()
    odd.chmod(0o555)
    try:
        monkeypatch.setattr(studio, "_uv_cache_folds_case", lambda cache_dir: False)
        assert studio._uv_cache_is_writable(cache) is True, "case-sensitive: not uv's path"
        monkeypatch.setattr(studio, "_uv_cache_folds_case", lambda cache_dir: True)
        assert studio._uv_cache_is_writable(cache) is False, "folding: uv opens this one"
    finally:
        odd.chmod(0o755)


def test_the_fold_probe_leaves_nothing_behind(tmp_path):
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    before = sorted(p.name for p in cache.iterdir())
    studio._uv_cache_folds_case(cache)
    assert sorted(p.name for p in cache.iterdir()) == before


def test_a_lock_that_is_not_a_regular_file_makes_the_cache_unusable(tmp_path):
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    lock = cache / ".lock"
    lock.mkdir()
    assert studio._uv_cache_is_writable(cache) is False
    lock.rmdir()
    assert studio._uv_cache_is_writable(cache) is True
    (tmp_path / "lock target").mkdir()
    lock.symlink_to(tmp_path / "lock target")
    assert studio._uv_cache_is_writable(cache) is False
    lock.unlink()
    assert studio._uv_cache_is_writable(cache) is True


@pytest.mark.skipif(
    os.name != "posix", reason = "POSIX mode bits; chmod(0o555) denies nothing on Windows"
)
@pytest.mark.parametrize(
    "store", ["binaries-v0", "osv-v0", "environments-v2", "python-v0", "flat-index-v2"]
)
def test_a_store_pip_install_never_writes_does_not_condemn_the_cache(tmp_path, store):
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root can write anywhere")
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    (cache / store).mkdir()
    (cache / store).chmod(0o555)
    try:
        assert studio._uv_cache_is_writable(cache) is True
    finally:
        (cache / store).chmod(0o755)


@pytest.mark.skipif(
    os.name != "posix", reason = "POSIX mode bits; chmod(0o555) denies nothing on Windows"
)
@pytest.mark.parametrize("store", ["archive-v0", "git-v0", "builds-v0"])
def test_a_store_pip_install_does_write_still_condemns_it(tmp_path, store):
    """A `git+` requirement writes both git-v0 and builds-v0."""
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root can write anywhere")
    studio = _studio()
    cache = tmp_path / "shared-uv"
    _fill(cache)
    (cache / store).mkdir(exist_ok = True)
    (cache / store).chmod(0o555)
    try:
        assert studio._uv_cache_is_writable(cache) is False
    finally:
        (cache / store).chmod(0o755)


def _simulate_case_folding(monkeypatch):
    """A symlink cannot simulate this: a folding filesystem has one entry."""
    real = Path.samefile

    def folding_samefile(self, other):
        if str(self).lower() == str(other).lower():
            return True
        return real(self, other)

    monkeypatch.setattr(Path, "samefile", folding_samefile)


def test_a_folded_bucket_name_counts_as_warmth(tmp_path, monkeypatch):
    studio = _studio()
    cache = tmp_path / "shared-uv"
    (cache / "Archive-V0" / "pkg").mkdir(parents = True)
    (cache / "Archive-V0" / "pkg" / "torch.whl").write_bytes(b"\0" * 8)

    if (cache / "archive-v0").exists():
        assert studio._uv_cache_has_packages(cache) is True
        return
    assert studio._uv_cache_has_packages(cache) is False
    _simulate_case_folding(monkeypatch)
    assert studio._uv_cache_has_packages(cache) is True


def test_a_folded_lookalike_is_still_not_a_bucket(tmp_path, monkeypatch):
    studio = _studio()
    cache = tmp_path / "shared-uv"
    (cache / "Archive-V0.backup" / "pkg").mkdir(parents = True)
    (cache / "Archive-V0.backup" / "pkg" / "torch.whl").write_bytes(b"\0" * 8)
    _simulate_case_folding(monkeypatch)
    assert studio._uv_cache_has_packages(cache) is False


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_no_cache_mode_removes_a_blank_inherited_cache_dir(monkeypatch, tmp_path, caches, blank):
    studio = _studio()
    monkeypatch.setenv("UV_CACHE_DIR", blank)
    monkeypatch.setenv("UV_NO_CACHE", "1")
    seen = _run_posix(monkeypatch, tmp_path)
    assert seen["env"] is not None, "inheriting os.environ would keep the blank value"
    assert "UV_CACHE_DIR" not in seen["env"], seen["env"].get("UV_CACHE_DIR")


def test_no_cache_mode_still_leaves_a_real_caller_value_alone(monkeypatch, tmp_path, caches):
    studio = _studio()
    chosen = str(tmp_path / "caller cache")
    monkeypatch.setenv("UV_CACHE_DIR", chosen)
    monkeypatch.setenv("UV_NO_CACHE", "1")
    seen = _run_posix(monkeypatch, tmp_path)
    assert seen["env"] is None or seen["env"]["UV_CACHE_DIR"] == chosen
