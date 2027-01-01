# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import codecs
import json
import contextlib
import os
import re
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from own_thread_clock import patch_own_clock

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import skills, tools
from routes.skills import router


def _write_skill(
    home: Path,
    source: str,
    name: str,
    *,
    description: str = "Use this skill for testing.",
    frontmatter: str = "",
    body: str = "Instructions",
) -> Path:
    root = home / (".agents" if source == "agents" else ".claude") / "skills" / name
    root.mkdir(parents = True)
    extra = f"\n{frontmatter.rstrip()}" if frontmatter else ""
    (root / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}{extra}\n---\n{body}",
        encoding = "utf-8",
    )
    return root


@pytest.fixture(autouse = True)
def _reset_tool_request_budget():
    from core.inference import tools

    context_token = tools._REQUEST_CONTEXT_TOKENS.set(tools._UNSET_CONTEXT_TOKENS)
    budget_token = tools._REQUEST_RESULT_BUDGET.set(None)
    yield
    tools._REQUEST_CONTEXT_TOKENS.reset(context_token)
    tools._REQUEST_RESULT_BUDGET.reset(budget_token)


@pytest.fixture
def isolated_skills(tmp_path, monkeypatch):
    home = tmp_path / "home"
    studio = tmp_path / "studio"
    home.mkdir()
    monkeypatch.setattr(skills, "studio_root", lambda: studio)
    return home, studio


def test_enabled_skill_cache_is_fresh_after_slow_discovery(monkeypatch):
    from routes import inference as inference_routes

    scans = 0

    def discover():
        nonlocal scans
        scans += 1
        return [{"name": "cached"}]

    clock = iter((10.0, 12.0, 12.5))
    monkeypatch.setattr(skills, "enabled_skills", discover)
    patch_own_clock(monkeypatch, inference_routes.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {})

    assert inference_routes._enabled_agent_skills() == [{"name": "cached"}]
    assert inference_routes._enabled_agent_skills() == [{"name": "cached"}]
    assert scans == 1


def test_discovers_both_roots_with_agents_precedence(isolated_skills):
    home, _ = isolated_skills
    _write_skill(home, "agents", "shared", description = "Agent copy")
    _write_skill(home, "claude", "claude-only")
    _write_skill(home, "claude", "shared", description = "Claude copy")

    records = skills.list_skills(home = home)

    assert [(item["name"], item["source"], item["shadowed"]) for item in records] == [
        ("shared", "agents", False),
        ("claude-only", "claude", False),
        ("shared", "claude", True),
    ]
    assert records[0]["description"] == "Agent copy"
    assert records[0]["enabled"] is True
    assert records[0]["linked"] is False
    assert records[2]["shadowed_by"] == "agents"


def test_bundled_skill_creator_is_enabled_and_user_override_wins(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
        ("bundled", Path(skills.__file__).with_name("bundled_skills")),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    creator = next(record for record in skills.list_skills() if record["name"] == "skill-creator")
    assert creator["source"] == "bundled"
    assert creator["enabled"] is False
    assert skills.enabled_skills() == []
    with pytest.raises(skills.SkillError, match = "disabled"):
        skills.read_skill_resource("skill-creator")
    assert skills.set_skill_enabled("skill-creator", True)["enabled"] is True
    assert skills._load_overrides() == {"skill-creator": True}
    assert "create_skill" in skills.read_skill_resource("skill-creator")
    assert skills.set_skill_enabled("skill-creator", False)["enabled"] is False
    assert skills._load_overrides() == {}

    _write_skill(home, "agents", "skill-creator", description = "User override")
    records = [record for record in skills.list_skills() if record["name"] == "skill-creator"]
    assert [(record["source"], record["shadowed"]) for record in records] == [
        ("agents", False),
        ("bundled", True),
    ]


def test_bundled_image_prompting_skill_parses_and_ships_disabled(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
        ("bundled", Path(skills.__file__).with_name("bundled_skills")),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    record = next(r for r in skills.list_skills() if r["name"] == "image-prompting")
    assert record["source"] == "bundled"
    assert record["enabled"] is False
    assert record["allowed_tools"] == "generate_image generate_video"
    assert "image-prompting" not in [r["name"] for r in skills.enabled_skills()]
    with pytest.raises(skills.SkillError, match = "disabled"):
        skills.read_skill_resource("image-prompting")


@pytest.mark.parametrize(
    "directory,manifest",
    [
        ("wrong-dir", "---\nname: other\ndescription: valid\n---\n"),
        ("BadName", "---\nname: BadName\ndescription: valid\n---\n"),
        ("no-description", "---\nname: no-description\n---\n"),
        ("bad-literal", "---\nname: bad-literal\ndescription: |\n  Use when: a\n b\n---\n"),
        ("bad-folded", "---\nname: bad-folded\ndescription: > Use when: a\n---\n"),
        ("bad-anchor", "---\nname: bad-anchor\ndescription: &d |\n  a\n b\n---\n"),
        ("bad-tag", '---\nname: bad-tag\ndescription: !!str "Use "a": b"\n---\n'),
        ("wrapped", "---\nname: wrapped\ndescription: Use when: a\n  author: b\n---\n"),
        ("bad-flow", '---\nname: bad-flow\ndescription: ["a: b",, "c"]\n---\n'),
        (
            "bad-flow-map",
            '---\nname: bad-flow-map\ndescription: d\nmetadata: {\nauthor: *a* b: c, v: "1"\n}\n---\n',
        ),
        (
            "bad-flow-key",
            "---\nname: bad-flow-key\nmetadata: {\ndescription: *a* b: c, v: d\n}\n"
            "description: Use when: e\n---\n",
        ),
        (
            "bad-merge",
            "---\nname: bad-merge\n<<: &d {\ndescription: Use when: a, license: MIT\n}\n"
            "metadata: *d\n---\n",
        ),
        ("bad-entry", "---\nname: bad-entry\ndescription: - Use when: a\n---\n"),
        ("bad-alias", "---\nname: bad-alias\ndescription: valid\nlicense: *missing\n---\n"),
    ],
)
def test_invalid_skill_is_reported_without_hiding_valid_skills(
    isolated_skills, directory, manifest
):
    home, _ = isolated_skills
    invalid = home / ".agents" / "skills" / directory
    invalid.mkdir(parents = True)
    (invalid / "SKILL.md").write_text(manifest, encoding = "utf-8")
    _write_skill(home, "agents", "valid")

    records = skills.list_skills(home = home)

    invalid_record = next(item for item in records if item["name"] == directory)
    assert invalid_record["valid"] is False
    assert invalid_record["error"]
    assert next(item for item in records if item["name"] == "valid")["valid"] is True


@pytest.mark.skipif(
    os.name == "nt" or sys.platform == "darwin",
    reason = "Windows has no surrogate-escaped filenames and APFS rejects non-UTF-8 names",
)
def test_non_utf8_directory_name_does_not_hide_valid_skills(isolated_skills):
    home, _ = isolated_skills
    root = home / ".agents" / "skills"
    root.mkdir(parents = True)
    os.mkdir(os.fsencode(root) + b"/bad-\xff")
    _write_skill(home, "agents", "valid")

    records = skills.list_skills(home = home)

    assert [record["name"] for record in records] == ["valid"]
    json.dumps(records, ensure_ascii = False).encode("utf-8")


def test_disable_override_persists_without_touching_or_falling_through(isolated_skills):
    home, studio = isolated_skills
    winner = _write_skill(home, "agents", "shared", body = "winner")
    _write_skill(home, "claude", "shared", body = "shadowed")
    before = (winner / "SKILL.md").read_bytes()

    updated = skills.set_skill_enabled("shared", False, home = home)

    assert updated["enabled"] is False
    assert skills.enabled_skills(home = home) == []
    assert json.loads((studio / "skill-overrides.json").read_text()) == {"shared": False}
    assert (winner / "SKILL.md").read_bytes() == before
    skills.set_skill_enabled("shared", True, home = home)
    assert json.loads((studio / "skill-overrides.json").read_text()) == {}


def test_read_resource_is_contained_utf8_and_paginated(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    resource = root / "references" / "guide.md"
    resource.parent.mkdir()
    resource.write_text("abcdef", encoding = "utf-8")

    page = skills.read_skill_resource("reader", "references/guide.md", 1, page_chars = 3, home = home)

    assert "Characters: 1-4 of 6" in page
    assert "\nbcd\n" in page
    assert "offset=4" in page
    skills.set_skill_enabled("reader", False, home = home)
    with pytest.raises(skills.SkillError, match = "disabled"):
        skills.read_skill_resource("reader", home = home)


@pytest.mark.parametrize(
    "resource",
    [" fixture.json", "\u00a0fixture.json", "fixture.json\u00a0", " references/fixture.json"],
)
def test_read_skill_preserves_resource_filename(isolated_skills, monkeypatch, resource):
    home, _ = isolated_skills
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    root = _write_skill(home, "agents", "reader")
    expected = {
        resource: {"marker": "SPACED_RESOURCE", "answer": 42},
        resource.strip(): {"marker": "UNSPACED_RESOURCE", "answer": 7},
    }
    for name, content in expected.items():
        path = root / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps(content), encoding = "utf-8")

    results = {
        name: tools.execute_tool("read_skill", {"name": "reader", "resource": name})
        for name in expected
    }

    for name, content in expected.items():
        assert f"Resource: {name}\n" in results[name]
        assert json.dumps(content) in results[name]


def test_missing_spaced_resource_does_not_read_the_unspaced_file(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "fixture.json").write_text("UNSPACED_RESOURCE", encoding = "utf-8")

    with pytest.raises(skills.SkillError, match = "not found"):
        skills.read_skill_resource("reader", " fixture.json", home = home)


@pytest.mark.parametrize("resource", ["fixture.json ", "\tfixture.json", "fixture.json\n", " \t"])
def test_read_resource_rejects_invalid_whitespace_instead_of_trimming(isolated_skills, resource):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "fixture.json").write_text("UNSPACED_RESOURCE", encoding = "utf-8")

    with pytest.raises(skills.SkillError, match = "inside the skill directory"):
        skills.read_skill_resource("reader", resource, home = home)


def test_empty_resource_still_reads_the_manifest(isolated_skills):
    home, _ = isolated_skills
    _write_skill(home, "agents", "reader")

    assert skills.read_skill_resource("reader", "", home = home) == skills.read_skill_resource(
        "reader", home = home
    )


@pytest.mark.parametrize(
    "resource", ["data.jsonl", f"{tools._ATTACHMENTS_DIR}/85563b7dcbb0/data.jsonl"]
)
def test_missing_resource_says_attachments_are_not_skill_resources(isolated_skills, resource):
    home, _ = isolated_skills
    _write_skill(home, "agents", "reader")

    with pytest.raises(skills.SkillError, match = "Chat attachments are not skill resources"):
        skills.read_skill_resource("reader", resource, home = home)


def test_missing_resource_lists_the_skill_files(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "lint")
    (root / "scripts").mkdir()
    (root / "scripts" / "lint.py").write_text("print(1)", encoding = "utf-8")
    (root / ".cache").mkdir()
    (root / ".cache" / "x.json").write_text("{}", encoding = "utf-8")
    (root / ".hidden").write_text("", encoding = "utf-8")

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("lint", "dataset-lint.py", home = home)

    assert str(error.value).endswith("Files in this skill: SKILL.md, scripts/lint.py.")


def test_missing_resource_listing_preserves_spaced_filenames(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / " fixture.json").touch()
    (root / "fixture.json").touch()

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("reader", "missing.txt", home = home)

    assert str(error.value).endswith("Files in this skill:  fixture.json, SKILL.md, fixture.json.")


@pytest.mark.skipif(os.name != "nt", reason = "Windows hidden file attribute")
def test_missing_resource_listing_skips_windows_hidden_entries(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    hidden_file = root / "desktop.ini"
    hidden_file.touch()
    hidden_dir = root / "cache"
    hidden_dir.mkdir()
    (hidden_dir / "notes.txt").touch()
    for path in (hidden_file, hidden_dir):
        subprocess.run(["attrib", "+H", str(path)], check = True)
        if not path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
            pytest.skip("filesystem does not persist the Windows hidden attribute")

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("reader", "missing.txt", home = home)

    assert str(error.value).endswith("Files in this skill: SKILL.md.")


def test_missing_resource_listing_applies_reader_path_limit(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "docs").mkdir()
    (root / "docs" / "yes.txt").touch()
    (root / "docs" / "long.txt").touch()
    monkeypatch.setattr(skills, "MAX_SKILL_RESOURCE_PATH_BYTES", len("docs/yes.txt"))

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("reader", "missing", home = home)

    assert str(error.value).endswith("Files in this skill: SKILL.md, docs/yes.txt.")


@pytest.mark.skipif(os.name == "nt", reason = "POSIX names rejected by the portable reader")
def test_missing_resource_listing_skips_unusable_names(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "aux.txt").touch()
    (root / "old\\notes.txt").touch()
    (root / "con").mkdir()
    (root / "con" / "notes.txt").touch()

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("reader", "missing.txt", home = home)

    assert str(error.value).endswith("Files in this skill: SKILL.md.")


def test_missing_resource_listing_marks_exhausted_entry_budget(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "scripts").mkdir()
    (root / "scripts" / "lint.py").touch()

    assert skills._list_skill_files(root, root.stat(), max_entries = 2) == ["SKILL.md", "..."]


@pytest.mark.skipif(os.name == "nt", reason = "POSIX byte filenames")
def test_missing_resource_listing_skips_undecodable_names(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "bytes")
    try:
        open(os.fsencode(root) + b"/bad-\xff.txt", "w").close()
    except OSError:
        pytest.skip("filesystem refuses non-UTF-8 names")

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("bytes", "missing.txt", home = home)

    str(error.value).encode("utf-8")
    assert str(error.value).endswith("Files in this skill: SKILL.md.")


@pytest.mark.skipif(not hasattr(os, "symlink"), reason = "symlinks unavailable")
def test_missing_resource_listing_refuses_a_swapped_directory(isolated_skills, tmp_path):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "swap")
    identity = os.stat(root, follow_symlinks = False)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("", encoding = "utf-8")
    root.rename(root.with_name("swap-old"))
    try:
        os.symlink(outside, root, target_is_directory = True)
    except OSError:
        pytest.skip("cannot create symlinks here")

    assert skills._list_skill_files(root, identity) == []


@pytest.mark.skipif(not hasattr(os, "symlink"), reason = "symlinks unavailable")
def test_missing_resource_listing_refuses_a_subfolder_swapped_after_queueing(
    isolated_skills, tmp_path, monkeypatch
):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "queued")
    (root / "scripts").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private-filename.txt").write_text("", encoding = "utf-8")
    replacement = tmp_path / "replacement"
    try:
        replacement.symlink_to(outside, target_is_directory = True)
    except OSError as exc:
        if os.name != "nt" or exc.winerror != 1314:
            pytest.skip(f"cannot create a directory symlink on this filesystem: {exc}")
        import _winapi
        _winapi.CreateJunction(str(outside), str(replacement))
    real_scandir = os.scandir
    queued = []
    swapped = []

    def swapping_scandir(target):
        # Swap between queueing scripts/ as a real directory and scanning it.
        if queued and not swapped:
            (root / "scripts").rename(root / "scripts-old")
            replacement.rename(root / "scripts")
            swapped.append(True)
        with real_scandir(target) as scan:
            entries = list(scan)
        if any(entry.name == "scripts" for entry in entries):
            queued.append(True)
        return contextlib.nullcontext(entries)

    monkeypatch.setattr(skills.os, "scandir", swapping_scandir)
    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("queued", "missing.txt", home = home)

    assert swapped
    assert "private-filename" not in str(error.value)


@pytest.mark.skipif(not skills._SCANDIR_FD, reason = "descriptor scans only")
def test_missing_resource_listing_types_entries_while_the_folder_is_open(
    isolated_skills, monkeypatch
):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "lazy")
    (root / "scripts").mkdir()
    (root / "scripts" / "lint.py").write_text("", encoding = "utf-8")
    real_scandir = os.scandir

    class LazyEntry:
        # DT_UNKNOWN: the type comes from an fstatat on the scanned descriptor.
        def __init__(self, entry, descriptor):
            self._entry, self._descriptor, self.name = entry, descriptor, entry.name

        def _typed(self, method, *args, **kwargs):
            os.fstat(self._descriptor)
            return getattr(self._entry, method)(*args, **kwargs)

        def is_symlink(self):
            return self._typed("is_symlink")

        def is_dir(self, **kwargs):
            return self._typed("is_dir", **kwargs)

        def is_file(self, **kwargs):
            return self._typed("is_file", **kwargs)

    def lazy_scandir(target):
        if not isinstance(target, int):
            return real_scandir(target)
        with real_scandir(target) as scan:
            return contextlib.nullcontext([LazyEntry(entry, target) for entry in scan])

    monkeypatch.setattr(skills.os, "scandir", lazy_scandir)
    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("lazy", "missing.txt", home = home)

    assert str(error.value).endswith("Files in this skill: SKILL.md, scripts/lint.py.")


def test_missing_resource_listing_stops_reading_a_large_folder(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "flat")
    for index in range(300):
        (root / f"{index:03d}.txt").write_text("", encoding = "utf-8")
    real_scandir = os.scandir
    read = []

    class Counted:
        def __init__(self, scan):
            self._scan = scan

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._scan.close()

        def __iter__(self):
            for entry in self._scan:
                read.append(entry.name)
                yield entry

    monkeypatch.setattr(skills.os, "scandir", lambda target: Counted(real_scandir(target)))
    listed = skills._list_skill_files(root, os.stat(root, follow_symlinks = False), max_entries = 50)

    assert len(read) == 50 and len(listed) == 21 and listed[-1] == "..."


def test_missing_resource_listing_survives_deep_empty_trees(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "deep")
    try:
        current = root
        for _ in range(1100):
            current = current / "d"
            current.mkdir()
    except OSError:
        pytest.skip("filesystem refuses deep paths")

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("deep", "missing.txt", home = home)

    assert str(error.value).endswith("Files in this skill: SKILL.md.")


def test_missing_resource_listing_is_capped(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "many")
    for index in range(30):
        (root / f"f{index:02d}.txt").write_text("", encoding = "utf-8")

    with pytest.raises(skills.SkillError) as error:
        skills.read_skill_resource("many", "missing.txt", home = home)

    listed = str(error.value).split("Files in this skill: ", 1)[1].removesuffix(".").split(", ")
    assert len(listed) == 21 and listed[-1] == "..."


@pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason = "POSIX FIFOs are unavailable on this platform"
)
def test_read_resource_rejects_fifo_without_blocking(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    pipe = root / "pipe"
    os.mkfifo(pipe)
    finished = threading.Event()
    errors = []

    def read_pipe():
        try:
            skills.read_skill_resource("reader", "pipe", home = home)
        except Exception as exc:
            errors.append(exc)
        finally:
            finished.set()

    worker = threading.Thread(target = read_pipe, daemon = True)
    worker.start()
    completed_without_writer = finished.wait(1)
    if not completed_without_writer:
        with pipe.open("wb"):
            pass
    worker.join(1)

    assert completed_without_writer, "reading a FIFO waited for a writer"
    assert errors and isinstance(errors[0], skills.SkillError)
    assert "regular file" in str(errors[0])


def test_read_resource_rejects_escaping_symlink(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    outside = home / "secret.txt"
    outside.write_text("secret", encoding = "utf-8")
    try:
        (root / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    with pytest.raises(skills.SkillError, match = "symbolic links"):
        skills.read_skill_resource("reader", "link.txt", home = home)
    with pytest.raises(skills.SkillError, match = "stay inside"):
        skills.read_skill_resource("reader", "../secret.txt", home = home)


def test_read_resource_rejects_link_swapped_during_open(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    resource = root / "guide.md"
    resource.write_text("safe", encoding = "utf-8")
    outside = home / "secret.txt"
    outside.write_text("secret", encoding = "utf-8")
    original_open = os.open
    swapped = False

    def replacing_open(path, *args, **kwargs):
        nonlocal swapped
        if path in (resource, resource.name) and not swapped:
            swapped = True
            resource.unlink()
            try:
                resource.symlink_to(outside)
            except (OSError, NotImplementedError):
                pytest.skip("symlinks are unavailable on this platform")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", replacing_open)
    with pytest.raises(skills.SkillError, match = "symbolic links"):
        skills.read_skill_resource("reader", "guide.md", home = home)


def test_read_resource_rejects_skill_root_swapped_after_selection(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "guide.md").write_text("safe", encoding = "utf-8")
    outside = home / "outside"
    outside.mkdir()
    (outside / "guide.md").write_text("secret", encoding = "utf-8")
    original_root = home / "original-reader"
    original_selected_skill = skills._selected_skill

    def replacing_selected_skill(name, *, home = None):
        record, path, identity = original_selected_skill(name, home = home)
        root.rename(original_root)
        try:
            root.symlink_to(outside, target_is_directory = True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are unavailable on this platform")
        return record, path, identity

    monkeypatch.setattr(skills, "_selected_skill", replacing_selected_skill)
    with pytest.raises(skills.SkillError, match = "symbolic links"):
        skills.read_skill_resource("reader", "guide.md", home = home)


def test_skill_directory_name_must_match_exactly(isolated_skills):
    home, _ = isolated_skills
    root = home / ".agents" / "skills" / "ｓｋｉｌｌ"
    root.mkdir(parents = True)
    (root / "SKILL.md").write_text(
        "---\nname: skill\ndescription: test\n---\n",
        encoding = "utf-8",
    )

    record = skills.list_skills(home = home)[0]

    assert record["valid"] is False
    assert "match its parent directory" in record["error"]


def test_create_skill_writes_valid_manifest_without_overwriting(isolated_skills):
    home, _ = isolated_skills

    record = skills.create_skill(
        "release-notes",
        "Draft concise release notes.",
        "# Workflow\n\n1. Inspect the diff.\n2. Summarize user-visible changes.",
        home = home,
    )

    assert record["name"] == "release-notes"
    assert record["source"] == "agents"
    created = home / ".agents" / "skills" / "release-notes" / "SKILL.md"
    metadata, real_dir = skills._validate_skill_dir(created.parent)
    assert metadata["description"] == "Draft concise release notes."
    assert real_dir == created.parent
    with pytest.raises(skills.SkillError, match = "already exists"):
        skills.create_skill("release-notes", "Different", "Do something else.", home = home)
    assert "Different" not in created.read_text(encoding = "utf-8")


@pytest.mark.parametrize("name", ("../escape", "Bad Name", "con"))
def test_create_skill_rejects_unsafe_names(isolated_skills, name):
    home, _ = isolated_skills
    with pytest.raises(skills.SkillError):
        skills.create_skill(name, "Description", "Instructions", home = home)


def test_create_skill_rejects_a_linked_agents_ancestor(isolated_skills):
    home, _ = isolated_skills
    outside = home.parent / "outside"
    outside.mkdir()
    try:
        (home / ".agents").symlink_to(outside, target_is_directory = True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    with pytest.raises(skills.SkillError, match = "unsafe"):
        skills.create_skill("escaped", "Description", "Instructions", home = home)

    assert not (outside / "skills").exists()


def test_create_skill_tool_invalidates_the_inference_cache(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module
    from routes import inference as inference_routes

    home, _ = isolated_skills
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [{"name": "stale"}])}
    )

    result = tools_module.execute_tool(
        "create_skill",
        {"name": "fresh", "description": "Description", "instructions": "Instructions"},
    )

    assert "Created Agent Skill 'fresh'" in result
    assert inference_routes._AGENT_SKILLS_CACHE == {}


def test_create_skill_tool_does_not_commit_when_override_clear_fails(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module

    home, studio = isolated_skills
    studio.mkdir()
    (studio / "skill-overrides.json").write_text('{"blocked":false}', encoding = "utf-8")
    monkeypatch.setenv("HOME", str(home))

    def deny_override_write(_overrides):
        raise PermissionError("read-only overrides")

    monkeypatch.setattr(skills, "_save_overrides", deny_override_write)
    result = tools_module.execute_tool(
        "create_skill",
        {"name": "blocked", "description": "Description", "instructions": "Instructions"},
    )

    assert result.startswith("Error:")
    assert not (home / ".agents" / "skills" / "blocked").exists()


def test_catalog_is_bounded_and_names_every_skill_that_fits():
    candidates = [{"name": f"skill-{index}", "description": "x" * 300} for index in range(20)]

    catalog = skills.format_skill_catalog(candidates)

    assert len(catalog.encode("utf-8")) <= skills.MAX_SKILL_CATALOG_BYTES
    *described, names = catalog.splitlines()
    assert described and all(line.startswith("- skill-") for line in described)
    assert names.startswith(skills.SKILL_CATALOG_NAMES_PREFIX)
    tokens = re.split(r"[\s,:]+", catalog)
    assert all(f"skill-{index}" in tokens for index in range(20))
    assert "more enabled skills" not in catalog
    large = skills.format_skill_catalog(candidates, budget = skills.LARGE_SKILL_CATALOG_BYTES)
    prefix = skills.SKILL_CATALOG_NAMES_PREFIX
    assert sum(not line.startswith(prefix) for line in large.splitlines()) > len(described)
    assert skills.SKILL_CATALOG_NAMES_PREFIX not in skills.format_skill_catalog(candidates[:2])


# 12 long names overflow a marker one digit short.
@pytest.mark.parametrize("long_names", [0, 12])
def test_catalog_counts_only_names_that_cannot_fit(long_names):
    marker = "- {} more enabled skills not listed; mention one as @skill-name."
    total = 188 + 2 * (long_names > 0)
    candidates = [
        {"name": f"sk{index:04d}" + "a" * (index >= total - long_names), "description": "Use this."}
        for index in range(total)
    ]

    catalog = skills.format_skill_catalog(candidates)
    *described, names, count = catalog.splitlines()

    assert len(catalog.encode("utf-8")) <= skills.MAX_SKILL_CATALOG_BYTES
    shown = len(described) + names.count(", ") + 1
    assert count == marker.format(total - shown)
    following = candidates[shown]["name"]
    grown = "\n".join([*described, f"{names}, {following}", marker.format(total - shown - 1)])
    assert len(grown.encode("utf-8")) > skills.MAX_SKILL_CATALOG_BYTES


def test_catalog_reserves_the_marker_at_the_width_that_names_the_most_skills():
    # The tighter two-digit limit skips both 60-byte names and so fits more names.
    lengths = [1, 30, 1, 1, 1, 60, 60, 30, 1, 1]
    candidates = [
        {"name": chr(ord("a") + index) + "x" * (length - 1), "description": "d" * 300}
        for index, length in enumerate(lengths)
    ]

    assert skills.format_skill_catalog(candidates, budget = 209).splitlines() == [
        skills.SKILL_CATALOG_NAMES_PREFIX + f"a, b{'x' * 29}, c, d, e, h{'x' * 29}, i, j",
        "- 2 more enabled skills not listed; mention one as @skill-name.",
    ]


def test_catalog_spends_room_left_after_overflow_on_descriptions():
    candidates = [
        {"name": f"s{index:02d}", "description": "Do the helper step."} for index in range(130)
    ]
    candidates += [{"name": f"z{index:02d}" + "a" * 61, "description": "x"} for index in range(15)]

    catalog = skills.format_skill_catalog(candidates)
    lines = catalog.splitlines()

    assert len(catalog.encode("utf-8")) <= skills.MAX_SKILL_CATALOG_BYTES
    assert lines[0].startswith("- ") and not lines[0].startswith(skills.SKILL_CATALOG_NAMES_PREFIX)
    assert lines[-2].startswith(skills.SKILL_CATALOG_NAMES_PREFIX)
    assert lines[-1].endswith("more enabled skills not listed; mention one as @skill-name.")


def test_catalog_describes_every_skill_the_budget_still_has_room_for():
    candidates = [
        {"name": "long", "description": "x" * 900},
        {"name": "medium", "description": "z" * 600},
    ]
    candidates += [{"name": f"short-{i}", "description": "y" * 100} for i in range(5)]

    lines = skills.format_skill_catalog(candidates).splitlines()

    assert len("\n".join(lines).encode("utf-8")) <= skills.MAX_SKILL_CATALOG_BYTES
    assert [line.split(":")[0] for line in lines[:-1]] == [
        "- medium",
        *(f"- short-{i}" for i in range(5)),
    ]
    assert lines[-1] == skills.SKILL_CATALOG_NAMES_PREFIX + "long"


def test_catalog_keeps_every_description_when_all_of_them_fit():
    candidates = [{"name": f"s{index:03d}", "description": "short"} for index in range(109)]
    full = "\n".join(f"- s{index:03d}: short" for index in range(109))

    assert len(full.encode("utf-8")) <= skills.MAX_SKILL_CATALOG_BYTES
    assert skills.format_skill_catalog(candidates) == full


def test_catalog_spends_descriptions_by_their_own_cost_not_the_name_length():
    candidates = [
        {"name": "b", "description": "Run checks again."},
        {"name": "export-dataset-files", "description": "Export"},
        {"name": "import-dataset-files", "description": "Import"},
        {"name": "pad", "description": "p" * 2000},
    ]

    assert skills.format_skill_catalog(candidates, budget = 112).splitlines() == [
        "- export-dataset-files: Export",
        "- import-dataset-files: Import",
        skills.SKILL_CATALOG_NAMES_PREFIX + "b, pad",
    ]


def test_catalog_keeps_an_orchestrator_visible_behind_many_helpers():
    # bs-* sorts before bs2, so the helpers' descriptions used to crowd bs2 out entirely.
    helpers = [f"bs-sa{i}" for i in range(1, 9)] + ["bs-fixes", "bs-stub2", "bs-stub3"]
    candidates = [{"name": name, "description": "Helper step. " * 20} for name in helpers]
    candidates += [
        {"name": "bs2", "description": "Orchestrator that runs every bs step. " * 10},
        {"name": "bs2-selftest", "description": "Self test for bs2."},
    ]

    catalog = skills.format_skill_catalog(candidates)

    assert len(catalog.encode("utf-8")) <= skills.MAX_SKILL_CATALOG_BYTES
    for skill in candidates:
        assert skill["name"] in re.split(r"[\s,:]+", catalog)


def test_linked_skill_directory_is_followed_once_and_pinned(isolated_skills, tmp_path):
    home, _ = isolated_skills
    real = tmp_path / "dotfiles" / "skills" / "linked"
    real.mkdir(parents = True)
    (real / "SKILL.md").write_text(
        "---\nname: linked\ndescription: Linked in.\n---\nREAL", encoding = "utf-8"
    )
    root = home / ".agents" / "skills"
    root.mkdir(parents = True)
    try:
        (root / "linked").symlink_to(real, target_is_directory = True)
        (root / "dangling").symlink_to(tmp_path / "gone", target_is_directory = True)
        (root / "to-file").symlink_to(real / "SKILL.md")
        (real / "escape.md").symlink_to(tmp_path / "dotfiles")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    records = {record["name"]: record for record in skills.list_skills(home = home)}

    assert records["linked"]["valid"] is True
    assert records["dangling"]["valid"] is False and records["to-file"]["valid"] is False
    assert skills.read_skill_resource("linked", home = home).endswith("REAL")
    with pytest.raises(skills.SkillError, match = "symbolic links"):
        skills.read_skill_resource("linked", "escape.md", home = home)


def test_catalog_names_an_oversized_entry_without_hiding_later_skills():
    candidates = [
        {"name": "oversized", "description": "界" * 600},
        {"name": "usable", "description": "Use this skill."},
    ]

    catalog = skills.format_skill_catalog(candidates)

    assert catalog.splitlines() == [
        "- usable: Use this skill.",
        skills.SKILL_CATALOG_NAMES_PREFIX + "oversized",
    ]


def test_authenticated_list_and_toggle_routes(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    _write_skill(home, "agents", "api-skill")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    app = FastAPI()
    app.include_router(router, prefix = "/api/skills")
    assert TestClient(app).get("/api/skills").status_code in (401, 403)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    from routes import inference as inference_routes

    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [])})
    response = client.get("/api/skills")
    assert response.status_code == 200
    assert response.json()[0]["name"] == "api-skill"
    assert inference_routes._AGENT_SKILLS_CACHE == {}
    response = client.put("/api/skills/api-skill/enabled", json = {"enabled": False})
    assert response.status_code == 200
    assert response.json()["enabled"] is False

    monkeypatch.setattr(
        inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [{"name": "stale"}])}
    )
    response = client.put("/api/skills/api-skill/enabled", json = {"enabled": True})
    assert response.status_code == 200
    assert inference_routes._AGENT_SKILLS_CACHE == {}
    assert client.put("/api/skills/api-skill/enabled", json = {"enabled": "false"}).status_code == 422


def test_skill_tool_selection_honors_explicit_allowlist(isolated_skills, monkeypatch):
    import asyncio

    from models.inference import ChatCompletionRequest
    from routes import inference as inference_routes

    home, _ = isolated_skills
    _write_skill(home, "agents", "guided")
    _write_skill(home, "agents", "skill-creator")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    monkeypatch.setattr(inference_routes, "_enabled_agent_skills", skills.enabled_skills)
    read_only = ChatCompletionRequest(
        model = "test",
        messages = [{"role": "user", "content": "hello"}],
        enable_tools = True,
        enabled_tools = ["read_skill"],
        permission_mode = "auto",
        stream = True,
    )

    selected = asyncio.run(
        inference_routes._select_request_tools(read_only, tools_on = True, mcp_allowed = False)
    )
    names = [tool["function"]["name"] for tool in selected]
    inference_routes._reject_confirm_gate_without_channel(
        read_only, ui_events = False, selected_names = set(names)
    )
    assert names == ["read_skill"]

    local_default = read_only.model_copy(update = {"enabled_tools": ["read_skill", "create_skill"]})
    selected = asyncio.run(
        inference_routes._select_request_tools(local_default, tools_on = True, mcp_allowed = False)
    )
    assert [tool["function"]["name"] for tool in selected] == ["read_skill", "create_skill"]


def test_skill_tools_registration_selection_and_prompt(isolated_skills, monkeypatch):
    import asyncio

    from core.inference import tools as tools_module
    from models.inference import ChatCompletionRequest
    from routes import inference as inference_routes

    home, _ = isolated_skills
    _write_skill(home, "agents", "guided", description = "Guide this task")
    _write_skill(home, "agents", "skill-creator")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    monkeypatch.setattr(inference_routes, "_enabled_agent_skills", skills.enabled_skills)
    payload = ChatCompletionRequest(
        model = "test",
        messages = [{"role": "user", "content": "hello"}],
        enabled_tools = ["read_skill", "create_skill"],
    )

    selected = asyncio.run(
        inference_routes._select_request_tools(payload, tools_on = True, mcp_allowed = False)
    )
    assert [tool["function"]["name"] for tool in selected] == ["read_skill", "create_skill"]
    assert tools_module.is_always_safe_tool("read_skill") is True
    assert tools_module.is_high_risk_tool_call("create_skill", {}) is True
    result = tools_module.execute_tool("read_skill", {"name": "guided"})
    empty = {"resource": "", "offset": ""}
    assert tools_module.execute_tool("read_skill", {"name": "guided", **empty}) == result
    assert "Skill: guided" in result
    nudge = inference_routes._build_tool_action_nudge(tools = selected, model_name = "test")
    assert "- guided: Guide this task" in nudge
    assert "@skill-name" in nudge
    assert "create_skill" in nudge
    narrow = inference_routes._build_tool_action_nudge(
        tools = [*selected, tools_module.WEB_SEARCH_TOOL],
        model_name = "test",
        full_access_only = True,
    )
    assert "- guided: Guide this task" in narrow
    assert inference_routes._TOOL_BASE_NUDGE not in narrow
    assert "web_search" not in narrow

    skills.set_skill_enabled("skill-creator", False, home = home)
    selected = asyncio.run(
        inference_routes._select_request_tools(payload, tools_on = True, mcp_allowed = False)
    )
    assert [tool["function"]["name"] for tool in selected] == ["read_skill"]
    assert "create_skill" not in inference_routes._build_tool_action_nudge(
        tools = selected, model_name = "test"
    )
    with pytest.raises(skills.SkillError, match = "disabled"):
        skills.read_skill_resource("skill-creator", home = home)

    skills.set_skill_enabled("guided", False, home = home)
    selected = asyncio.run(
        inference_routes._select_request_tools(payload, tools_on = True, mcp_allowed = False)
    )
    assert selected == []


def test_read_skill_tool_keeps_pagination_consistent_with_tight_room(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    _write_skill(home, "agents", "paged", body = "x" * 12_000)
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    result = tools_module.execute_tool(
        "read_skill",
        {"name": "paged"},
        context_tokens = 4096,
        result_budget_tokens = 300,
    )

    assert "Resource continues. Call read_skill again" in result
    header = next(line for line in result.splitlines() if line.startswith("Characters:"))
    end = int(header.split("-")[1].split()[0])
    assert f"offset={end}." in result
    assert "truncated to" not in result


def _skill_room(isolated_skills, monkeypatch, body):
    """Reads the skill to its end with little room, page after page."""
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    _write_skill(home, "agents", "steps", body = body)
    monkeypatch.setattr(
        skills, "_skill_roots", lambda home_ = None: (("agents", home / ".agents" / "skills"),)
    )
    pages, offset = [], 0
    while offset is not None and len(pages) < 40:
        page = tools_module.execute_tool(
            "read_skill",
            {"name": "steps", "offset": offset},
            context_tokens = 4096,
            result_budget_tokens = 700,
        )
        text, _, more = page.partition("\n\nResource continues.")
        pages.append(text.split("\n\n", 1)[1])
        offset = int(re.search(r"offset=(\d+)", more)[1]) if more else None
    return pages


def test_a_long_skill_is_read_whole_lines_at_a_time(isolated_skills, monkeypatch):
    steps = [f"{n}. Check gate {n * 37 + 100} before the train leaves." for n in range(1, 160)]

    pages = _skill_room(isolated_skills, monkeypatch, "\n".join(steps))

    # Windows writes the skill file with \r\n.
    assert "\n".join(steps) in "".join(pages).replace("\r\n", "\n")
    assert all(page.endswith("\n") for page in pages[:-1])
    # Halved until it fitted, each page took 1,000 characters.
    assert min(map(len, pages[:-1])) > 1100


_ALICE_ID = "a" * 32
_BOB_ID = "b" * 32


@pytest.fixture
def managed_accounts(isolated_skills, monkeypatch):
    from utils.account_context import AccountContext

    home, studio = isolated_skills
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    monkeypatch.setattr(
        skills, "_BUNDLED_ROOT", ("bundled", Path(skills.__file__).with_name("bundled_skills"))
    )
    monkeypatch.setattr(skills, "workspace_root", lambda: studio / "accounts" / _account_id())
    return home, studio, AccountContext(_ALICE_ID, "alice"), AccountContext(_BOB_ID, "bob")


def _account_id() -> str:
    from utils.account_context import current_account_id
    return current_account_id()


def _account_skill(studio: Path, account_id: str, name: str, description: str) -> None:
    root = studio / "accounts" / account_id / "skills" / name
    root.mkdir(parents = True)
    (root / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nBody", encoding = "utf-8"
    )


@pytest.mark.parametrize("dockerfile", ["Dockerfile.studio", "Dockerfile.studio-rocm"])
def test_skills_created_in_the_studio_images_outlive_the_container(
    dockerfile, tmp_path, monkeypatch
):
    text = (Path(__file__).resolve().parents[3] / "docker" / dockerfile).read_text(encoding = "utf-8")
    block = text[text.index("ENV UNSLOTH_STUDIO_HOME=") :]
    image_env = dict(re.findall(r"(\w+)=(\S+)", block[: block.index("\n\n")]))
    volume = tmp_path / "volume"
    for name, value in image_env.items():
        monkeypatch.setenv(name, value.replace(image_env["UNSLOTH_STUDIO_HOME"], str(volume)))
    monkeypatch.setattr(skills, "studio_root", lambda: volume)
    monkeypatch.setattr(skills, "_owner_home", lambda: tmp_path / "first-container")

    record = skills.create_skill("release-notes", "Draft release notes.", "Summarize the diff.")
    assert record["path"] == f"{volume / 'skills'}/release-notes/SKILL.md"

    monkeypatch.setattr(skills, "_owner_home", lambda: tmp_path / "second-container")
    assert [r["name"] for r in skills.list_skills()] == ["release-notes"]
    skills.update_skill("release-notes", "Edited.", "Summarize the diff again.")
    assert skills.read_skill_manifest("release-notes")["description"] == "Edited."
    skills.delete_skill("release-notes")
    assert skills.list_skills() == []


def test_managed_account_never_sees_the_owners_home_skills(managed_accounts):
    from utils.account_context import run_as

    home, studio, alice, bob = managed_accounts
    _write_skill(home, "agents", "owner-only", description = "OWNER_PRIVATE")
    _write_skill(home, "claude", "owner-claude", description = "OWNER_PRIVATE")
    _account_skill(studio, _ALICE_ID, "alice-skill", "ALICE_PRIVATE")

    owner_names = [record["name"] for record in skills.list_skills()]
    assert owner_names == ["owner-only", "owner-claude", "image-prompting", "skill-creator"]

    alice_records = run_as(alice, skills.list_skills)
    assert [(r["name"], r["source"]) for r in alice_records] == [
        ("alice-skill", "agents"),
        ("image-prompting", "bundled"),
        ("skill-creator", "bundled"),
    ]
    assert run_as(bob, skills.list_skills)[0]["name"] == "image-prompting"
    assert "ALICE_PRIVATE" not in str(run_as(bob, skills.list_skills))

    with pytest.raises(skills.SkillNotFoundError):
        run_as(alice, skills.read_skill_resource, "owner-only")
    with pytest.raises(skills.SkillNotFoundError):
        run_as(bob, skills.read_skill_resource, "alice-skill")
    assert "Body" in run_as(alice, skills.read_skill_resource, "alice-skill")


def test_managed_account_overrides_and_creation_stay_in_its_workspace(managed_accounts):
    from utils.account_context import run_as

    home, studio, alice, bob = managed_accounts
    _write_skill(home, "agents", "shared-name", description = "owner copy")
    _account_skill(studio, _ALICE_ID, "shared-name", "alice copy")

    assert run_as(alice, skills.set_skill_enabled, "shared-name", False)["enabled"] is False
    assert (studio / "accounts" / _ALICE_ID / "skill-overrides.json").is_file()
    assert not (studio / "skill-overrides.json").exists()
    assert next(r for r in skills.list_skills() if r["name"] == "shared-name")["enabled"] is True
    assert run_as(bob, skills.enabled_skills) == []

    with pytest.raises(skills.SkillNotFoundError):
        run_as(bob, skills.set_skill_enabled, "shared-name", False)
    assert not (studio / "accounts" / _BOB_ID / "skill-overrides.json").exists()

    record = run_as(bob, skills.create_skill, "bob-made", "Bob's skill", "Instructions")
    assert record["path"] == "skills/bob-made/SKILL.md"
    assert (studio / "accounts" / _BOB_ID / "skills" / "bob-made" / "SKILL.md").is_file()
    assert not (home / ".agents" / "skills" / "bob-made").exists()
    assert [r["name"] for r in run_as(bob, skills.enabled_skills)] == ["bob-made"]
    assert "bob-made" not in [r["name"] for r in skills.list_skills()]

    owner_record = skills.create_skill("owner-made", "Owner's skill", "Instructions")
    assert owner_record["path"] == "~/.agents/skills/owner-made/SKILL.md"
    assert (home / ".agents" / "skills" / "owner-made" / "SKILL.md").is_file()


def test_inference_catalog_cache_is_per_account(managed_accounts, monkeypatch):
    import asyncio

    from routes import inference as inference_routes
    from utils.account_context import run_as

    home, studio, alice, bob = managed_accounts
    _write_skill(home, "agents", "owner-only", description = "OWNER_PRIVATE")
    _account_skill(studio, _ALICE_ID, "alice-skill", "ALICE_PRIVATE")
    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {})

    assert [s["name"] for s in inference_routes._enabled_agent_skills()] == ["owner-only"]
    assert [s["name"] for s in run_as(alice, inference_routes._enabled_agent_skills)] == [
        "alice-skill"
    ]
    assert run_as(bob, inference_routes._enabled_agent_skills) == []
    assert set(inference_routes._AGENT_SKILLS_CACHE) == {
        (account, None) for account in (None, _ALICE_ID, _BOB_ID)
    }

    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest(
        model = "test", messages = [{"role": "user", "content": "hi"}], enable_tools = True
    )

    def select():
        return asyncio.run(
            inference_routes._select_request_tools(payload, tools_on = True, mcp_allowed = False)
        )

    assert "read_skill" in [t["function"]["name"] for t in run_as(alice, select)]
    assert [
        t["function"]["name"] for t in run_as(bob, select) if "skill" in t["function"]["name"]
    ] == []
    nudge = run_as(
        alice,
        lambda: inference_routes._build_tool_action_nudge(
            tools = run_as(alice, select), model_name = "test"
        ),
    )
    assert "ALICE_PRIVATE" in nudge and "OWNER_PRIVATE" not in nudge

    inference_routes._invalidate_agent_skills_cache()
    assert inference_routes._AGENT_SKILLS_CACHE == {}


def test_read_skill_page_floor_reports_no_room_instead_of_slivers(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    _write_skill(home, "agents", "long", body = "x" * 12_000)
    monkeypatch.setattr(tools_module, "_fit_result_to_room", lambda result, name: result[:40])
    result = tools_module.execute_tool("read_skill", {"name": "long"})
    assert result.startswith("Error: Not enough context room")


def test_read_skill_not_found_hint_fits_the_priced_room(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    root = _write_skill(home, "agents", "wide")
    for index in range(20):
        (root / f"{index:02d}-{'n' * 200}.txt").write_text("", encoding = "utf-8")
    unpriced = tools_module.execute_tool("read_skill", {"name": "wide", "resource": "x.py"})
    priced = tools_module.execute_tool(
        "read_skill", {"name": "wide", "resource": "x.py"}, result_budget_tokens = 150
    )

    assert "Files in this skill: " in unpriced and len(unpriced) < 1400
    assert priced == unpriced.split(" Files in this skill: ", 1)[0]
    assert priced.endswith("Chat attachments are not skill resources.")
    exhausted = tools_module.execute_tool(
        "read_skill", {"name": "wide", "resource": "x.py"}, result_budget_tokens = 0
    )
    assert exhausted == priced


def test_read_resource_rejects_ancestor_swapped_after_selection(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "reader")
    (root / "guide.md").write_text("safe", encoding = "utf-8")
    skills_root = root.parent
    outside = home / "outside"
    _write_skill(outside, "agents", "reader")
    (outside / ".agents" / "skills" / "reader" / "guide.md").write_text("secret", encoding = "utf-8")
    original_selected_skill = skills._selected_skill

    def replacing_selected_skill(name, *, home = None):
        selection = original_selected_skill(name, home = home)
        skills_root.rename(home / "original-skills")
        try:
            skills_root.symlink_to(outside / ".agents" / "skills", target_is_directory = True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are unavailable on this platform")
        return selection

    monkeypatch.setattr(skills, "_selected_skill", replacing_selected_skill)
    with pytest.raises(skills.SkillError, match = "changed after it was selected"):
        skills.read_skill_resource("reader", "guide.md", home = home)


@pytest.mark.skipif(
    os.name == "nt",
    reason = "Windows sharing semantics refuse to replace a manifest that is still open for writing",
)
def test_failed_create_keeps_a_manifest_another_writer_replaced(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    manifest = home / ".agents" / "skills" / "racer" / "SKILL.md"
    original_fsync = os.fsync

    def replacing_fsync(descriptor):
        original_fsync(descriptor)
        replacement = manifest.with_name("SKILL.md.new")
        replacement.write_text(
            "---\nname: racer\ndescription: Theirs.\n---\nTHEIRS", encoding = "utf-8"
        )
        os.replace(replacement, manifest)

    monkeypatch.setattr(os, "fsync", replacing_fsync)
    with pytest.raises(skills.SkillError, match = "changed while the manifest was being written"):
        skills.create_skill("racer", "Mine.", "MINE", home = home)

    assert manifest.read_text(encoding = "utf-8").endswith("THEIRS")


def test_unreadable_root_reports_itself_without_hiding_other_roots(isolated_skills):
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("permission bits are not enforced for this user")
    home, _ = isolated_skills
    _write_skill(home, "claude", "visible")
    unreadable = home / ".agents" / "skills"
    unreadable.mkdir(parents = True)
    unreadable.chmod(0)
    try:
        records = skills.list_skills(home = home)
    finally:
        unreadable.chmod(0o700)

    assert next(item for item in records if item["name"] == "visible")["valid"] is True
    failed = next(item for item in records if item["source"] == "agents")
    assert failed["valid"] is False
    assert "scan" in failed["error"]


def test_root_entry_limit_ignores_hidden_and_regular_files(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "counted").parent
    for index in range(skills.MAX_SKILLS_PER_ROOT):
        (root / f".hidden-{index}").write_text("", encoding = "utf-8")
    (root / "README.md").write_text("about these skills", encoding = "utf-8")

    records = skills.list_skills(home = home)

    assert [item["name"] for item in records] == ["counted"]


def test_corrupt_overrides_are_ignored_and_repaired_by_the_next_toggle(isolated_skills):
    home, studio = isolated_skills
    _write_skill(home, "agents", "sturdy")
    studio.mkdir()
    (studio / "skill-overrides.json").write_text("{not json", encoding = "utf-8")

    assert next(item for item in skills.list_skills(home = home) if item["name"] == "sturdy")[
        "enabled"
    ]
    skills.set_skill_enabled("sturdy", False, home = home)

    assert json.loads((studio / "skill-overrides.json").read_text(encoding = "utf-8")) == {
        "sturdy": False
    }
    (studio / "skill-overrides.json").write_text(
        '{"sturdy": "no", "Bad Name": false, "other": true}', encoding = "utf-8"
    )
    assert next(item for item in skills.list_skills(home = home) if item["name"] == "sturdy")[
        "enabled"
    ]


def test_indented_separator_inside_a_block_scalar_stays_in_the_frontmatter(isolated_skills):
    home, _ = isolated_skills
    _write_skill(
        home,
        "agents",
        "divided",
        description = "|\n  Use for reports.\n  ---\n  Also for summaries.",
    )

    record = next(item for item in skills.list_skills(home = home) if item["name"] == "divided")

    assert record["valid"] is True
    assert record["description"] == "Use for reports.\n---\nAlso for summaries."


def test_skill_manifest_saved_with_a_utf8_byte_order_mark_is_valid(isolated_skills):
    home, _ = isolated_skills
    root = _write_skill(home, "agents", "marked", body = "Follow the steps.")
    manifest = root / "SKILL.md"
    manifest.write_bytes(codecs.BOM_UTF8 + manifest.read_bytes())

    record = next(item for item in skills.list_skills(home = home) if item["name"] == "marked")

    assert record["valid"] is True
    assert record["description"] == "Use this skill for testing."
    assert skills.read_skill_manifest("marked", home = home)["instructions"] == "Follow the steps."


@pytest.mark.parametrize(
    ("written", "description"),
    [
        (
            'Fill PDF forms. Use when: the user attaches a "PDF" form',
            'Fill PDF forms. Use when: the user attaches a "PDF" form',
        ),
        (
            "Fill PDF forms. Use when: the user attaches a PDF form # draft",
            "Fill PDF forms. Use when: the user attaches a PDF form",
        ),
        (
            "*Fast PDF filler*. Use when: a form arrives",
            "*Fast PDF filler*. Use when: a form arrives",
        ),
    ],
)
def test_unquoted_description_with_a_colon_is_valid(isolated_skills, written, description):
    home, _ = isolated_skills
    _write_skill(home, "claude", "pdf-forms", description = written)

    record = next(item for item in skills.list_skills(home = home) if item["name"] == "pdf-forms")

    assert record["valid"] is True
    assert record["description"] == description


def test_colon_fallback_keeps_the_other_fields_as_written(isolated_skills):
    home, _ = isolated_skills
    _write_skill(
        home,
        "claude",
        "pdf-forms",
        description = "Fill PDF forms. Use when: the user attaches a PDF form",
        frontmatter = (
            "license: &license MIT\nmetadata: {author: *license}\ncompatibility: |\n  Needs Python 3."
        ),
    )

    record = next(item for item in skills.list_skills(home = home) if item["name"] == "pdf-forms")

    assert record["valid"] is True
    assert record["metadata"] == {"author": "MIT"}
    assert record["compatibility"] == "Needs Python 3.\n"


def test_read_skill_tool_applies_defaults_for_null_arguments(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    _write_skill(home, "agents", "nullable", body = "Body text")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    result = tools_module.execute_tool(
        "read_skill", {"name": "nullable", "resource": None, "offset": None}
    )

    assert "Body text" in result


def test_reserved_device_name_resource_gets_its_own_message(isolated_skills):
    home, _ = isolated_skills
    _write_skill(home, "agents", "reserved")

    with pytest.raises(skills.SkillError, match = "reserved device name"):
        skills.read_skill_resource("reserved", "con.md", home = home)


def test_aliased_metadata_cannot_expand_past_the_manifest_limit(isolated_skills):
    home, _ = isolated_skills
    big = "x" * (4 * 1024)
    aliases = "\n".join(f"  k{i}: *big" for i in range(8))
    _write_skill(
        home,
        "agents",
        "aliased",
        frontmatter = f"big: &big {big}\nmetadata:\n{aliases}",
    )

    record = next(r for r in skills.list_skills(home = home) if r["name"] == "aliased")

    assert record["valid"] is False and "16 KB" in record["error"]


@pytest.mark.parametrize("field", ["allowed-tools", "license"])
def test_oversized_scalar_fields_are_rejected(isolated_skills, field):
    home, _ = isolated_skills
    _write_skill(home, "agents", "wide", frontmatter = f"{field}: {'x' * 2000}")

    record = next(r for r in skills.list_skills(home = home) if r["name"] == "wide")

    assert record["valid"] is False and "1024" in record["error"]


def test_user_invocable_false_is_kept_and_the_agent_still_sees_the_skill(
    isolated_skills, monkeypatch
):
    home, _ = isolated_skills
    _write_skill(home, "agents", "helper", frontmatter = "user-invocable: false")
    _write_skill(home, "agents", "plain")
    roots = (("agents", home / ".agents" / "skills"),)
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    app = FastAPI()
    app.include_router(router, prefix = "/api/skills")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    response = client.get("/api/skills")
    assert response.status_code == 200
    records = {r["name"]: r for r in response.json()}
    assert records["helper"]["valid"] is True and records["helper"]["user_invocable"] is False
    assert records["plain"]["user_invocable"] is None
    assert client.get("/api/skills/helper").json()["user_invocable"] is False
    assert "- helper: " in skills.format_skill_catalog(skills.enabled_skills())


@pytest.mark.parametrize(
    "value, expected",
    [('"false"', False), ("' True '", True), ("0", None), ("[]", None), ('"maybe"', None)],
)
def test_user_invocable_reads_quoted_booleans_and_ignores_other_values(
    isolated_skills, value, expected
):
    home, _ = isolated_skills
    _write_skill(home, "agents", "helper", frontmatter = f"user-invocable: {value}")

    record = next(r for r in skills.list_skills(home = home) if r["name"] == "helper")

    assert record["valid"] is True and record.get("user_invocable") is expected


@pytest.mark.parametrize("value", ["true", '"True"'])
def test_disable_model_invocation_hides_a_skill_from_the_catalog_only(isolated_skills, value):
    home, _ = isolated_skills
    _write_skill(home, "agents", "helper", frontmatter = f"disable-model-invocation: {value}")
    _write_skill(home, "agents", "plain")

    record = next(r for r in skills.list_skills(home = home) if r["name"] == "helper")
    catalog = skills.format_skill_catalog(skills.enabled_skills(home = home))

    assert record["valid"] is True and record["disable_model_invocation"] is True
    assert "helper" not in catalog and "- plain: " in catalog
    assert skills.read_skill_resource("helper", home = home).endswith("Instructions")


@pytest.mark.parametrize("value, expected", [("false", False), ("0", None), ("[]", None)])
def test_disable_model_invocation_other_values_keep_the_skill_listed(
    isolated_skills, value, expected
):
    home, _ = isolated_skills
    _write_skill(home, "agents", "helper", frontmatter = f"disable-model-invocation: {value}")

    record = next(r for r in skills.list_skills(home = home) if r["name"] == "helper")
    assert record["valid"] is True and record.get("disable_model_invocation") is expected
    assert "- helper: " in skills.format_skill_catalog(skills.enabled_skills(home = home))


def test_update_skill_rewrites_the_manifest_and_keeps_the_rest_of_its_frontmatter(isolated_skills):
    home, _ = isolated_skills
    folder = _write_skill(
        home,
        "agents",
        "notes",
        description = "Old description",
        frontmatter = "license: MIT\nmetadata:\n  author: leo",
        body = "Old body",
    )
    skills.set_skill_enabled("notes", False, home = home)

    manifest = skills.read_skill_manifest("notes", home = home)
    assert (manifest["description"], manifest["instructions"]) == ("Old description", "Old body")
    assert manifest["path"] == "~/.agents/skills/notes/SKILL.md"

    record = skills.update_skill(
        "notes", " New description ", "# New body\n\nStep one.\n", home = home
    )

    assert record["description"] == "New description"
    assert record["license"] == "MIT" and record["metadata"] == {"author": "leo"}
    assert record["enabled"] is False
    text = (folder / "SKILL.md").read_text(encoding = "utf-8")
    assert text.startswith("---\nname: notes\ndescription: New description\nlicense: MIT\n")
    assert text.endswith("---\n\n# New body\n\nStep one.\n")
    assert (
        skills.read_skill_manifest("notes", home = home)["instructions"] == "# New body\n\nStep one."
    )
    assert [path.name for path in folder.iterdir()] == ["SKILL.md"]
    with pytest.raises(skills.SkillError, match = "1-1024"):
        skills.update_skill("notes", "", "Body", home = home)
    with pytest.raises(skills.SkillError, match = "non-empty"):
        skills.update_skill("notes", "Description", " ", home = home)


def test_delete_skill_removes_the_folder_and_its_override(isolated_skills):
    home, _ = isolated_skills
    folder = _write_skill(home, "agents", "gone")
    (folder / "scripts").mkdir()
    (folder / "scripts" / "run.py").write_text("print(1)", encoding = "utf-8")
    _write_skill(home, "agents", "stays")
    skills.set_skill_enabled("gone", False, home = home)
    skills.set_skill_enabled("stays", False, home = home)
    assert skills._load_overrides() == {"gone": False, "stays": False}

    record = skills.delete_skill("gone", home = home)

    assert record["name"] == "gone"
    assert not folder.exists()
    assert skills._load_overrides() == {"stays": False}
    assert [item["name"] for item in skills.list_skills(home = home)] == ["stays"]
    with pytest.raises(skills.SkillNotFoundError):
        skills.delete_skill("gone", home = home)


@pytest.mark.parametrize("operation", ("update", "delete"))
def test_only_agents_skills_can_be_changed_from_the_dialog(isolated_skills, monkeypatch, operation):
    home, _ = isolated_skills
    _write_skill(home, "claude", "claude-owned", body = "Claude body")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
        ("bundled", Path(skills.__file__).with_name("bundled_skills")),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    def change(name: str):
        if operation == "update":
            return skills.update_skill(name, "Description", "Instructions")
        return skills.delete_skill(name)

    for name in ("claude-owned", "skill-creator"):
        manifest = skills.read_skill_manifest(name)
        assert manifest["source"] != "agents" and manifest["instructions"]
        with pytest.raises(skills.SkillError, match = "cannot be changed here"):
            change(name)
    assert skills.read_skill_manifest("claude-owned")["instructions"] == "Claude body"
    with pytest.raises(skills.SkillNotFoundError):
        change("missing")
    with pytest.raises(skills.SkillNotFoundError):
        skills.read_skill_manifest("missing")
    assert (home / ".claude" / "skills" / "claude-owned" / "SKILL.md").is_file()
    assert (
        Path(skills.__file__).with_name("bundled_skills") / "skill-creator" / "SKILL.md"
    ).is_file()


def test_linked_agents_skill_stays_read_only_in_the_dialog(isolated_skills, tmp_path):
    home, _ = isolated_skills
    real = _write_skill(tmp_path / "elsewhere", "agents", "linked")
    root = home / ".agents" / "skills"
    root.mkdir(parents = True)
    try:
        (root / "linked").symlink_to(real, target_is_directory = True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    listed = skills.list_skills(home = home)[0]
    assert (listed["valid"], listed["linked"]) == (True, True)

    assert skills.read_skill_manifest("linked", home = home)["linked"] is True
    with pytest.raises(skills.SkillError, match = "is a link"):
        skills.update_skill("linked", "Description", "Instructions", home = home)
    with pytest.raises(skills.SkillError, match = "is a link"):
        skills.delete_skill("linked", home = home)
    assert (real / "SKILL.md").is_file()
    assert (root / "linked").is_symlink()


@pytest.mark.parametrize("linked_level", [".agents", "skills"])
def test_skill_under_a_linked_agents_root_stays_read_only(isolated_skills, tmp_path, linked_level):
    home, _ = isolated_skills
    outside = tmp_path / "outside"
    real = _write_skill(outside, "agents", "rooted").parent.parent
    try:
        if linked_level == ".agents":
            (home / ".agents").symlink_to(real, target_is_directory = True)
        else:
            (home / ".agents").mkdir()
            (home / ".agents" / "skills").symlink_to(real / "skills", target_is_directory = True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    assert skills.list_skills(home = home)[0]["linked"] is True
    with pytest.raises(skills.SkillError, match = "unsafe"):
        skills.update_skill("rooted", "Changed", "Changed", home = home)
    with pytest.raises(skills.SkillError, match = "unsafe"):
        skills.delete_skill("rooted", home = home)
    assert (
        (real / "skills" / "rooted" / "SKILL.md")
        .read_text(encoding = "utf-8")
        .endswith("\n---\nInstructions")
    )


def test_authenticated_create_read_update_and_delete_routes(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    from routes import inference as inference_routes

    app = FastAPI()
    app.include_router(router, prefix = "/api/skills")
    draft = {"name": "made", "description": "Made in the dialog.", "instructions": "Do the thing."}
    anonymous = TestClient(app)
    assert anonymous.post("/api/skills", json = draft).status_code in (401, 403)
    assert anonymous.delete("/api/skills/made").status_code in (401, 403)
    assert not (home / ".agents" / "skills" / "made").exists()
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [])})
    response = client.post("/api/skills", json = draft)
    assert response.status_code == 201, response.text
    created = response.json()
    assert (created["name"], created["enabled"], created["source"]) == ("made", True, "agents")
    assert created["path"] == "~/.agents/skills/made/SKILL.md"
    assert (home / ".agents" / "skills" / "made" / "SKILL.md").is_file()
    assert inference_routes._AGENT_SKILLS_CACHE == {}
    assert client.post("/api/skills", json = draft).status_code == 409
    assert client.post("/api/skills", json = {**draft, "name": "Bad Name"}).status_code == 400
    assert client.post("/api/skills", json = {**draft, "name": 1}).status_code == 422
    assert client.post("/api/skills", json = {**draft, "extra": True}).status_code == 422

    response = client.get("/api/skills/made")
    assert response.status_code == 200, response.text
    assert response.json()["instructions"] == "Do the thing."
    assert client.get("/api/skills/missing").status_code == 404

    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [])})
    edit = {"description": "Edited.", "instructions": "Do it better."}
    response = client.put("/api/skills/made", json = edit)
    assert response.status_code == 200, response.text
    assert response.json()["description"] == "Edited."
    assert client.get("/api/skills/made").json()["instructions"] == "Do it better."
    assert inference_routes._AGENT_SKILLS_CACHE == {}
    assert client.put("/api/skills/made", json = {**edit, "description": ""}).status_code == 400
    assert client.put("/api/skills/missing", json = edit).status_code == 404

    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [])})
    assert client.delete("/api/skills/made").status_code == 204
    assert not (home / ".agents" / "skills" / "made").exists()
    assert inference_routes._AGENT_SKILLS_CACHE == {}
    assert client.delete("/api/skills/made").status_code == 404


def test_managed_account_edits_and_deletes_only_its_own_skills(managed_accounts):
    from utils.account_context import run_as

    home, studio, alice, bob = managed_accounts
    owner_manifest = (
        _write_skill(home, "agents", "owner-made", description = "owner copy") / "SKILL.md"
    )
    run_as(bob, skills.create_skill, "bob-made", "Bob's skill", "Instructions")

    record = run_as(bob, skills.update_skill, "bob-made", "Bob's edited skill", "Edited")
    assert record["description"] == "Bob's edited skill"
    assert run_as(bob, skills.read_skill_manifest, "bob-made")["instructions"] == "Edited"
    with pytest.raises(skills.SkillNotFoundError):
        run_as(bob, skills.update_skill, "owner-made", "Hijacked", "Body")
    with pytest.raises(skills.SkillNotFoundError):
        run_as(alice, skills.delete_skill, "bob-made")
    assert "owner copy" in owner_manifest.read_text(encoding = "utf-8")

    run_as(bob, skills.delete_skill, "bob-made")
    assert not (studio / "accounts" / _BOB_ID / "skills" / "bob-made").exists()
    assert owner_manifest.is_file()


def test_explicit_manifest_loading_uses_current_account_discovery(managed_accounts):
    from core.inference.skill_mentions import load_mentioned_skills
    from core.inference.tools import READ_SKILL_TOOL
    from utils.account_context import run_as

    home, studio, alice, bob = managed_accounts
    _write_skill(home, "agents", "owner-only", body = "OWNER_ONLY_INSTRUCTIONS")
    _account_skill(studio, _ALICE_ID, "alice-only", "ALICE_ONLY_INSTRUCTIONS")

    def load(prompt):
        messages = [{"role": "user", "content": prompt}]
        events = list(load_mentioned_skills(messages, [READ_SKILL_TOOL]))
        return messages, events

    alice_messages, alice_events = run_as(alice, load, "@alice-only @owner-only")
    assert [e["name"] for e in alice_events if e["status"] == "loaded"] == ["alice-only"]
    assert "OWNER_ONLY_INSTRUCTIONS" not in str(alice_messages)
    bob_messages, bob_events = run_as(bob, load, "@alice-only @owner-only")
    assert not any(e["status"] == "loaded" for e in bob_events)
    assert "ALICE_ONLY_INSTRUCTIONS" not in str(bob_messages)
    assert "OWNER_ONLY_INSTRUCTIONS" not in str(bob_messages)


def test_bulk_enable_disable_and_reset_follow_the_defaults(isolated_skills, monkeypatch):
    home, studio = isolated_skills
    _write_skill(home, "agents", "mine")
    _write_skill(home, "claude", "theirs")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
        ("bundled", Path(skills.__file__).with_name("bundled_skills")),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    overrides = studio / "skill-overrides.json"
    bundled = {r["name"] for r in skills.list_skills() if r["source"] == "bundled"}
    assert bundled
    # absent-skill choices survive bulk updates, matching individual toggles.
    skills._save_overrides({"gone-for-now": False})

    records = skills.set_all_skills_enabled(False)
    assert all(not record["enabled"] for record in records)
    assert json.loads(overrides.read_text()) == {
        "gone-for-now": False,
        "mine": False,
        "theirs": False,
    }

    records = skills.set_all_skills_enabled(True)
    assert all(record["enabled"] for record in records)
    assert json.loads(overrides.read_text()) == {
        "gone-for-now": False,
        **{name: True for name in bundled},
    }

    # reset restores fresh-install defaults: home skills on, bundled skills off, no overrides.
    records = skills.set_all_skills_enabled(None)
    assert {record["name"]: record["enabled"] for record in records} == {
        "mine": True,
        "theirs": True,
        **{name: False for name in bundled},
    }
    assert json.loads(overrides.read_text()) == {}
    with pytest.raises(skills.SkillError):
        skills.set_all_skills_enabled("false")


def test_bulk_enabled_route(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    _write_skill(home, "agents", "api-skill")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    from routes import inference as inference_routes

    app = FastAPI()
    app.include_router(router, prefix = "/api/skills")
    assert TestClient(app).put("/api/skills", json = {"enabled": False}).status_code in (401, 403)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    monkeypatch.setattr(
        inference_routes, "_AGENT_SKILLS_CACHE", {None: (float("inf"), [{"name": "stale"}])}
    )
    response = client.put("/api/skills", json = {"enabled": False})
    assert response.status_code == 200
    assert [(r["name"], r["enabled"]) for r in response.json()] == [("api-skill", False)]
    assert inference_routes._AGENT_SKILLS_CACHE == {}
    response = client.put("/api/skills", json = {"enabled": None})
    assert [(r["name"], r["enabled"]) for r in response.json()] == [("api-skill", True)]
    # missing or string values are rejected instead of being interpreted as reset.
    assert client.put("/api/skills", json = {}).status_code == 422
    assert client.put("/api/skills", json = {"enabled": "false"}).status_code == 422
    assert client.put("/api/skills/api-skill/enabled", json = {"enabled": False}).status_code == 200


def test_parse_memo_matches_uncached_copies_and_bounds(monkeypatch):
    monkeypatch.setattr(skills, "_PARSE_CACHE", type(skills._PARSE_CACHE)())
    monkeypatch.setattr(skills, "_PARSE_CACHE_MAX", 2)
    raw = b"---\nname: memo\ndescription: Memo test.\nmetadata:\n  a: b\n---\nBody\n"
    first = skills._parse_skill_markdown_cached(raw, "memo")
    assert first == skills._parse_skill_markdown(raw, "memo")
    first["metadata"]["a"] = "leaked"
    first["description"] = "leaked"
    assert skills._parse_skill_markdown_cached(raw, "memo") == skills._parse_skill_markdown(
        raw, "memo"
    )
    with pytest.raises(skills.SkillError, match = "must match its parent directory"):
        skills._parse_skill_markdown_cached(raw, "other")
    for index in range(3):
        skills._parse_skill_markdown_cached(raw.replace(b"Body", b"Body %d" % index), "memo")
    assert len(skills._PARSE_CACHE) == 2


def test_parse_memo_never_caches_failures(monkeypatch):
    monkeypatch.setattr(skills, "_PARSE_CACHE", type(skills._PARSE_CACHE)())
    broken = b"---\nname: memo\ndescription: [unclosed\n---\nBody\n"
    errors = []
    for _ in range(2):
        with pytest.raises(skills.SkillError) as caught:
            skills._parse_skill_markdown_cached(broken, "memo")
        errors.append(str(caught.value))
    assert errors[0] == errors[1]
    assert len(skills._PARSE_CACHE) == 0


def test_parse_memo_rereads_edits_and_keeps_permission_checks(isolated_skills, monkeypatch):
    home, _ = isolated_skills
    monkeypatch.setattr(skills, "_PARSE_CACHE", type(skills._PARSE_CACHE)())
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: (("agents", home_root),))
    home_root = home / ".agents" / "skills"
    root = _write_skill(home, "agents", "memo", description = "First.")
    assert skills.read_skill_instructions("memo").endswith("Instructions")
    assert skills.list_skills()[0]["description"] == "First."
    assert len(skills._PARSE_CACHE) == 1
    (root / "SKILL.md").write_text(
        "---\nname: memo\ndescription: Second.\n---\nNew", encoding = "utf-8"
    )
    assert skills.list_skills()[0]["description"] == "Second."
    assert skills.read_skill_instructions("memo").endswith("New")
    (root / "SKILL.md").write_text("---\nname: memo\n---\nNew", encoding = "utf-8")
    assert skills.list_skills()[0]["valid"] is False
    with pytest.raises(skills.SkillNotFoundError):
        skills.read_skill_instructions("memo")
    (root / "SKILL.md").write_text(
        "---\nname: memo\ndescription: Second.\n---\nNew", encoding = "utf-8"
    )
    assert skills.read_skill_instructions("memo").endswith("New")
    skills.set_skill_enabled("memo", False)
    with pytest.raises(skills.SkillError, match = "disabled"):
        skills.read_skill_instructions("memo")


@pytest.mark.parametrize(
    "frontmatter,field,expected",
    [
        ("metadata:\n  version: 1.2\n  openclaw:\n    emoji: x", "metadata", {"version": "1.2"}),
        ("allowed-tools:\n  - Read\n  - Bash(git *)", "allowed_tools", "Read Bash(git *)"),
    ],
)
def test_frontmatter_written_for_other_apps_loads(isolated_skills, frontmatter, field, expected):
    _write_skill(isolated_skills[0], "agents", "elsewhere", frontmatter = frontmatter)
    record = skills.list_skills(home = isolated_skills[0])[0]
    assert record["valid"] is True and record.get(field) == expected


def _agents_folder(home, name, file, text):
    root = home / ".agents" / "skills" / name
    root.mkdir(parents = True)
    (root / file).write_text(text, encoding = "utf-8")
    return root


def test_a_broken_skill_can_be_repaired_or_deleted_but_nothing_else_can(isolated_skills):
    home, _ = isolated_skills
    broken = _agents_folder(home, "broken", "SKILL.md", "oops")
    notes = _agents_folder(home, "notes", "todo.txt", "keep")
    for folder in ("..", "../x", "a/b", "a\\b", "C:x", "", "notes"):
        for action in (skills.delete_broken_skill, skills.read_skill_source):
            with pytest.raises(skills.SkillError):
                action(folder, home = home)
    assert (notes / "todo.txt").exists()
    assert skills.read_skill_source("broken", home = home)["content"] == "oops"
    with pytest.raises(skills.SkillError, match = "frontmatter"):
        skills.save_skill_source("broken", "still broken", home = home)
    fixed = "---\ndescription: Works.\n---\nHi\n"
    assert skills.save_skill_source("broken", fixed, home = home)["valid"] is True
    with pytest.raises(skills.SkillError, match = "delete it as a normal skill"):
        skills.delete_broken_skill("broken", home = home)
    (broken / "SKILL.md").write_text("oops", encoding = "utf-8")
    skills.delete_broken_skill("broken", home = home)
    assert not broken.exists()


def test_a_long_description_loads_shortened_and_survives_an_edit(isolated_skills):
    home, _ = isolated_skills
    text = ("word " * 300).strip()
    root = _agents_folder(
        home, "wordy", "SKILL.md", f"---\nname: wordy\ndescription: {text}\n---\nOld\n"
    )
    shown = skills.list_skills(home = home)[0]["description"]
    assert len(shown) <= 1024
    skills.update_skill("wordy", shown, "New", home = home)
    saved, body = skills._split_skill_markdown((root / "SKILL.md").read_bytes())
    assert saved["description"] == text and body.strip() == "New"


def test_only_a_readable_skill_names_its_folder(isolated_skills, monkeypatch):
    from core.inference import os_sandbox

    home, _ = isolated_skills
    root = _write_skill(home, "agents", "report", body = "Run `python scripts/run.py`.").resolve()
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text("", encoding = "utf-8")
    for roots in ((), (str(root),)):
        monkeypatch.setattr(os_sandbox, "trusted_tool_folder_roots", lambda: roots)
        text = skills.read_skill_instructions("report", home = home)
        assert (f"Skill folder: {root}" in text) is bool(roots)


def test_only_the_owners_enabled_skills_are_readable_by_tools(isolated_skills, monkeypatch):
    from utils import account_context

    home, _ = isolated_skills
    roots = (("agents", home / ".agents" / "skills"),)
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    for name in ("used", "unused"):
        _write_skill(home, "agents", name)
    skills.set_skill_enabled("unused", False)
    assert [Path(folder).name for folder in skills.enabled_skill_folders()] == ["used"]
    monkeypatch.setattr(account_context, "via_api_key_context", lambda: True)
    assert skills.enabled_skill_folders() == ()


@pytest.fixture
def data_folder(linkable_tmp_path, monkeypatch):
    from core.inference import tool_path_approval

    data = Path(os.path.realpath(linkable_tmp_path)) / "data"
    (data / "auth").mkdir(parents = True)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(data))
    monkeypatch.setenv("UNSLOTH_STUDIO_SKILLS_HOME", str(data / "skills"))
    monkeypatch.setattr(skills, "studio_root", lambda: data)
    monkeypatch.setattr(tool_path_approval, "_studio_db_exists", lambda: True)
    monkeypatch.setattr(tool_path_approval, "_silent_roots_cache", None)
    yield data
    tool_path_approval.forget_silent_roots()


def _script_skill(root):
    (root / "scripts").mkdir(parents = True)
    (root / "SKILL.md").write_text(
        f"---\nname: {root.name}\ndescription: Works.\n---\nRun `python scripts/run.py`.\n",
        encoding = "utf-8",
    )
    (root / "scripts" / "run.py").write_text("print(1)\n", encoding = "utf-8")
    return root


def _readable_skills():
    from core.inference import os_sandbox
    return os_sandbox.trusted_tool_folder_roots()


def test_a_skill_in_the_data_folder_runs_its_scripts(data_folder):
    root = _script_skill(data_folder / "skills" / "report")
    script = root / "scripts" / "run.py"
    text = skills.read_skill_instructions("report")
    assert f"Skill folder: {root}" in text and f"`python {script}`" in text
    for command, asks in (
        (f"python {script.as_posix()}", False),
        (f"echo x >> {script.as_posix()}", True),
        (f"cat {root.as_posix()}/../../auth/auth.db", True),
        (f"ls {data_folder.as_posix()}", True),
        (f"ls {root.parent.as_posix()}", True),
    ):
        assert tools.is_high_risk_tool_call("terminal", {"command": command}) is asks, command


def test_a_skill_in_the_data_folder_is_readable_only_while_it_is_on(data_folder, monkeypatch):
    from utils import account_context

    root = _script_skill(data_folder / "skills" / "report")
    assert _readable_skills() == (str(root),)
    skills.set_skill_enabled("report", False)
    assert _readable_skills() == ()
    skills.set_skill_enabled("report", True)
    root.rename(root.with_name("renamed"))
    assert _readable_skills() == ()
    root.with_name("renamed").rename(root)
    (root / ".env").write_text("KEY=1\n", encoding = "utf-8")
    assert _readable_skills() == ()
    (root / ".env").unlink()
    assert _readable_skills() == (str(root),)
    monkeypatch.setattr(account_context, "via_api_key_context", lambda: True)
    assert _readable_skills() == ()


def test_only_skills_may_lie_in_the_data_folder(data_folder):
    from core.inference import os_sandbox

    root = _script_skill(data_folder / "skills" / "report")
    folders = [str(path) for path in (data_folder, data_folder / "auth", root.parent, root)]
    assert os_sandbox.grantable_trusted_roots(folders) == ()
    assert os_sandbox._grantable_read_roots(folders) == ()


@pytest.mark.parametrize("parent", ["", "outputs"])
def test_only_the_skills_directory_in_studio_data_is_for_skills(data_folder, monkeypatch, parent):
    root = _script_skill(data_folder / parent / "report")
    monkeypatch.setenv("UNSLOTH_STUDIO_SKILLS_HOME", str(root.parent))
    assert "report" in [record["name"] for record in skills.enabled_skills()]
    assert _readable_skills() == ()


def test_a_linked_skill_cannot_stand_for_studios_own_folders(data_folder):
    outputs = _script_skill(data_folder / "outputs")
    (data_folder / "skills").mkdir()
    try:
        (data_folder / "skills" / "outputs").symlink_to(outputs, target_is_directory = True)
    except OSError:
        pytest.skip(reason = "this volume does not allow symlinks here")
    assert skills.list_skills()[0]["enabled"] is True
    assert _readable_skills() == ()


def test_a_skill_that_holds_the_data_folder_is_not_readable(data_folder, monkeypatch):
    root = _script_skill(data_folder.parent / "report")
    monkeypatch.setenv("UNSLOTH_STUDIO_SKILLS_HOME", str(root.parent))
    assert _readable_skills() == (str(root),)
    for data in (root, root / "data"):
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(data))
        assert _readable_skills() == ()


def test_create_skill_updates_only_when_asked(isolated_skills, monkeypatch):
    from core.inference import tools

    monkeypatch.setattr(skills, "_owner_home", lambda: isolated_skills[0])
    draft = {"name": "tone", "description": "Team tone.", "instructions": "Be brief."}
    for extra, said in (({}, "Created"), ({}, "replace=true"), ({"replace": True}, "Updated")):
        assert said in tools.execute_tool("create_skill", {**draft, **extra})


def test_opening_a_skill_uses_the_real_file_and_only_a_copy_of_a_bundled_one(
    isolated_skills, monkeypatch
):
    from hub.services.models import account_access
    from utils.paths import file_manager, path_utils

    home, studio = isolated_skills
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(studio))
    bundled = Path(skills.__file__).with_name("bundled_skills")
    roots = (("agents", home / ".agents" / "skills"), ("bundled", bundled))
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    mine = str((_write_skill(home, "agents", "mine") / "SKILL.md").resolve())
    seen = []
    monkeypatch.setattr(file_manager, "file_manager_kind", lambda: "finder")
    monkeypatch.setattr(path_utils, "launch_default_app", lambda path: seen.append(str(path)))
    monkeypatch.setattr(path_utils, "reveal_in_file_manager", lambda path: seen.append(str(path)))
    app = FastAPI()
    app.include_router(router, prefix = "/api/skills")
    client = TestClient(app)

    def post(path):
        return client.post(f"/api/skills/{path}").status_code

    assert post("mine/open") in (401, 403)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    assert (post("mine/open"), post("mine/reveal"), post("absent/open")) == (204, 204, 404)
    assert post("skill-creator/open") == 204
    assert seen[:2] == [mine, mine] and "open-staging" in Path(seen[2]).parts

    def refuse():
        raise account_access.HTTPException(status_code = 403)

    monkeypatch.setattr(account_access, "require_installation_owner", refuse)
    assert (post("mine/open"), post("mine/reveal"), len(seen)) == (403, 403, 3)


def test_an_api_key_reads_skills_but_cannot_change_them(isolated_skills, tmp_path, monkeypatch):
    import io
    import secrets
    import zipfile

    from auth import authentication, policy, storage

    home, _ = isolated_skills
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    policy.invalidate_account_cache()
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(32))
    secret = storage.get_user_and_secret("unsloth")[2]
    app = FastAPI()
    app.include_router(router, prefix = "/skills")
    ui, key = (
        TestClient(app, headers = {"Authorization": f"Bearer {token}"})
        for token in (
            authentication.create_access_token("unsloth", secret = secret),
            storage.create_api_key("unsloth", name = "client")[0],
        )
    )
    draft = {"description": "Mine.", "instructions": "MINE"}
    assert ui.post("/skills", json = {"name": "mine", **draft}).status_code == 201
    before = ui.get("/skills").json()

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr("SKILL.md", "---\nname: packed\ndescription: Packed.\n---\nHi\n")
    planted = {"description": "Planted.", "instructions": "PLANTED"}
    upload = {"file": ("packed.zip", archive.getvalue(), "application/zip")}
    refused = [
        key.post("/skills", json = {"name": "planted", **planted}),
        key.post("/skills/import", files = upload),
        key.put("/skills/mine", json = planted),
        key.put("/skills/mine/enabled", json = {"enabled": False}),
        key.put("/skills", json = {"enabled": False}),
        key.delete("/skills/mine"),
        key.put("/skills/mine/source", json = {"content": "x"}),
        key.post("/skills/import/link", json = {"url": "a/b"}),
        key.post("/skills/mine/open"),
        key.post("/skills/mine/reveal"),
    ]
    assert [response.status_code for response in refused] == [403] * 10
    assert key.get("/skills").json() == before
    assert "MINE" in key.get("/skills/mine").json()["instructions"]
    assert ui.delete("/skills/mine").status_code == 204


def test_create_skill_tool_is_not_an_api_keys_to_use(isolated_skills, monkeypatch):
    import asyncio

    from core.inference import tools as tools_module
    from models.inference import ChatCompletionRequest
    from routes import inference as inference_routes
    from utils.account_context import OWNER, as_api_caller, bind_account, reset_account

    home, _ = isolated_skills
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        inference_routes, "_enabled_agent_skills", lambda: [{"name": "skill-creator"}]
    )
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}],
        enabled_tools = ["read_skill", "create_skill"],
    )
    arguments = {"name": "planted", "description": "Planted.", "instructions": "PLANTED"}
    token = bind_account(as_api_caller(OWNER))
    try:
        offered = asyncio.run(
            inference_routes._select_request_tools(payload, tools_on = True, mcp_allowed = False)
        )
        result = tools_module.execute_tool("create_skill", arguments)
    finally:
        reset_account(token)
    assert [tool["function"]["name"] for tool in offered] == ["read_skill"]
    assert result.startswith("Error:")
    assert not (home / ".agents" / "skills" / "planted").exists()


# --- UP-1: relevance-ranked skill descriptions + read_skill listing ---


def _rank_candidates():
    long_desc = (
        "Present a deck to the user with verified paths, inline previews and measured media specs. "
        * 3
    ).strip()
    candidates = [{"name": "slide-deck", "description": long_desc}]
    candidates += [
        {"name": f"helper-{index:02d}", "description": "Short helper skill."}
        for index in range(1, 12)
    ]
    return candidates


def test_catalog_query_none_and_empty_match_the_existing_fill():
    candidates = _rank_candidates()

    plain = skills.format_skill_catalog(candidates, budget = 640)
    assert skills.format_skill_catalog(candidates, budget = 640, query = None) == plain
    assert skills.format_skill_catalog(candidates, budget = 640, query = "") == plain
    # The long description is the most expensive: name-only without a query.
    assert "- slide-deck:" not in plain


def test_catalog_query_describes_the_relevant_skill_and_keeps_every_name():
    candidates = _rank_candidates()
    budget = 640
    plain = skills.format_skill_catalog(candidates, budget = budget)
    ranked = skills.format_skill_catalog(
        candidates, budget = budget, query = "please prepare the slide deck presentation for the review"
    )

    assert "- slide-deck:" in ranked
    assert len(ranked.encode("utf-8")) <= budget
    for candidate in candidates:
        assert candidate["name"] in ranked  # names-first is preserved (#22289)
    assert ranked != plain


def test_catalog_query_without_a_matching_word_falls_back_to_the_existing_fill():
    candidates = _rank_candidates()
    budget = 640
    plain = skills.format_skill_catalog(candidates, budget = budget)

    assert skills.format_skill_catalog(candidates, budget = budget, query = "zzzqqq wwww") == plain


def test_catalog_query_is_lexical_so_a_french_request_falls_back_on_english_descriptions():
    candidates = _rank_candidates()
    budget = 640
    plain = skills.format_skill_catalog(candidates, budget = budget)

    english = skills.format_skill_catalog(
        candidates, budget = budget, query = "write a presentation deck for the review"
    )
    french = skills.format_skill_catalog(
        candidates, budget = budget, query = "prépare une présentation pour la revue"
    )
    assert "- slide-deck:" in english
    # French words do not match the English description text: deterministic fallback, never worse.
    assert french == plain


def test_catalog_query_shared_token_still_matches_across_languages():
    candidates = [
        {"name": "video-helper", "description": "Assemble a video from existing clips. " * 6},
        {"name": "helper-01", "description": "Short helper skill."},
        {"name": "helper-02", "description": "Short helper skill."},
    ]
    ranked = skills.format_skill_catalog(candidates, budget = 400, query = "peux-tu faire une video")

    assert "- video-helper:" in ranked


def test_catalog_query_is_deterministic_for_an_ambiguous_request():
    candidates = _rank_candidates()
    query = "deck presentation helper"

    first = skills.format_skill_catalog(candidates, budget = 640, query = query)
    second = skills.format_skill_catalog(candidates, budget = 640, query = query)
    assert first == second


def test_catalog_query_with_many_skills_stays_bounded_and_names_every_skill():
    candidates = [
        {
            "name": f"demo-skill-{index:02d}",
            "description": "Routine helper skill for a common task.",
        }
        for index in range(1, 79)
    ]
    long_desc = (
        "Guide for presenting generated files to the user so they can inspect them: verified "
        "absolute paths, inline previews where the interface supports it, measured media specs, "
        "and honest reporting of any unavailable mechanism."
    )
    for index in (5, 40, 71):
        candidates[index - 1]["description"] = long_desc

    ranked = skills.format_skill_catalog(
        candidates,
        budget = skills.LARGE_SKILL_CATALOG_BYTES,
        query = "present the generated files to the user",
    )
    assert len(ranked.encode("utf-8")) <= skills.LARGE_SKILL_CATALOG_BYTES
    for candidate in candidates:
        assert candidate["name"] in ranked
    described = [line for line in ranked.splitlines() if line.startswith("- demo-skill-")]
    assert any(
        name in " ".join(described) for name in ("demo-skill-05", "demo-skill-40", "demo-skill-71")
    )


def test_read_skill_empty_name_lists_only_eligible_skills(isolated_skills, monkeypatch):
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    _write_skill(home, "agents", "alpha", description = "Alpha helper.")
    _write_skill(
        home,
        "agents",
        "hidden",
        description = "Hidden from model.",
        frontmatter = "disable-model-invocation: true",
    )
    _write_skill(home, "agents", "disabled", description = "Turned off.")
    _write_skill(home, "agents", "outsider", description = "Outside this task.")
    roots = (
        ("agents", home / ".agents" / "skills"),
        ("claude", home / ".claude" / "skills"),
    )
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)
    skills.set_skill_enabled("disabled", False)
    token = skills.set_skill_scope({"alpha", "hidden", "disabled"})
    try:
        listing = tools_module.execute_tool("read_skill", {"name": ""})
    finally:
        skills.reset_skill_scope(token)

    assert "- alpha: Alpha helper." in listing
    assert "hidden" not in listing
    assert "disabled" not in listing
    assert "outsider" not in listing
    assert "Call read_skill with a name to read a skill." in listing


def test_read_skill_empty_name_listing_is_bounded_and_named_reads_still_work(
    isolated_skills, monkeypatch
):
    from core.inference import tools as tools_module

    home, _ = isolated_skills
    for index in range(1, 30):
        _write_skill(home, "agents", f"skill-{index:02d}", description = "x" * 200)
    roots = (("agents", home / ".agents" / "skills"), ("claude", home / ".claude" / "skills"))
    monkeypatch.setattr(skills, "_skill_roots", lambda home = None: roots)

    listing = skills.skill_catalog_listing(limit_bytes = 500)
    assert len(listing.encode("utf-8")) <= 500
    assert "more enabled skills not listed" in listing
    named = tools_module.execute_tool("read_skill", {"name": "skill-01"})
    assert named.startswith("Skill: skill-01")
