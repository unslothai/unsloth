# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ZIP import of REWARD.md files: bounded, link and traversal free, and all-or-nothing."""

import io
import stat
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.training import rewards
from routes.rewards import router


def _md(name, body = "type: length\nmax_chars: 10"):
    return f"---\nname: {name}\nkind: rule\n---\n{body}"


def _zip(*entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in entries:
            if isinstance(entry, zipfile.ZipInfo):
                archive.writestr(entry, "target")
            else:
                archive.writestr(*entry)
    return buffer.getvalue()


@pytest.fixture
def user_root(tmp_path, monkeypatch):
    root = tmp_path / "rewards"
    monkeypatch.setattr(rewards, "_user_root", lambda: root)
    return root


@pytest.fixture
def client(user_root):
    app = FastAPI()
    app.include_router(router, prefix = "/api/rewards")
    app.dependency_overrides[get_current_subject] = lambda: "test"
    return TestClient(app)


def test_zip_round_trip_imports_every_reward(client, user_root):
    data = _zip(
        ("a/REWARD.md", _md("a")),
        ("b/REWARD.md", _md("b")),
        ("__MACOSX/a/REWARD.md", "junk"),
        ("notes.txt", "ignored"),
    )
    response = client.post("/api/rewards/import-zip", content = data)
    assert response.status_code == 201, response.text
    assert [r["name"] for r in response.json()] == ["a", "b"]
    assert sorted(p.name for p in user_root.iterdir()) == ["a", "b"]


def test_one_invalid_definition_writes_nothing(client, user_root):
    data = _zip(("a/REWARD.md", _md("a")), ("b/REWARD.md", _md("b", "type: nope")))
    response = client.post("/api/rewards/import-zip", content = data)
    assert response.status_code == 400
    assert not user_root.exists() or not any(user_root.iterdir())


def test_a_failed_write_restores_the_rewards_written_before_it(user_root):
    rewards.import_reward(_md("a", "type: length\nmax_chars: 1"))
    # A plain file where "c" goes passes every check, then fails its write.
    (user_root / "c").write_text("not a folder")
    data = _zip(("a/REWARD.md", _md("a")), ("b/REWARD.md", _md("b")), ("c/REWARD.md", _md("c")))
    with pytest.raises(OSError):
        rewards.import_reward_zip(data, overwrite = True)
    assert rewards.get_reward("a")["rule"]["max_chars"] == 1
    assert not (user_root / "b").exists()


def test_existing_names_need_explicit_replace(client, user_root):
    rewards.import_reward(_md("a", "type: length\nmax_chars: 1"))
    data = _zip(("a/REWARD.md", _md("a")), ("b/REWARD.md", _md("b")))
    refused = client.post("/api/rewards/import-zip", content = data)
    assert refused.status_code == 409
    assert "a" in refused.json()["detail"]
    assert not (user_root / "b").exists()
    replaced = client.post("/api/rewards/import-zip?overwrite=true", content = data)
    assert replaced.status_code == 201
    assert rewards.get_reward("a")["rule"]["max_chars"] == 10


@pytest.mark.parametrize("name", ["../a/REWARD.md", "/abs/REWARD.md", "C:/x/REWARD.md"])
def test_paths_outside_the_archive_are_refused(user_root, name):
    with pytest.raises(rewards.RewardError, match = "outside"):
        rewards.import_reward_zip(_zip((name, _md("a"))))


def test_links_are_refused(user_root):
    link = zipfile.ZipInfo("a/REWARD.md")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(rewards.RewardError, match = "link"):
        rewards.import_reward_zip(_zip(link))


def test_sizes_are_bounded_while_inflating(user_root, monkeypatch):
    big = _md("a", "type: length\nmax_chars: 10\n" + "#" * rewards.MAX_REWARD_MD_BYTES)
    with pytest.raises(rewards.RewardError, match = "64 KB"):
        rewards.import_reward_zip(_zip(("a/REWARD.md", big)))
    monkeypatch.setattr(rewards, "MAX_REWARD_ZIP_BYTES", 64)
    with pytest.raises(rewards.RewardError, match = "larger"):
        rewards.import_reward_zip(_zip(("a/REWARD.md", _md("a"))))


def test_duplicates_aliases_and_junk_are_refused(user_root):
    with pytest.raises(rewards.RewardError, match = "twice"):
        rewards.import_reward_zip(_zip(("a/REWARD.md", _md("a")), ("more/a/REWARD.md", _md("a"))))
    alias = "---\nname: a\nkind: rule\n---\ntype: length\nmax_chars: &n 10\nx: *n"
    with pytest.raises(rewards.RewardError, match = "aliases"):
        rewards.import_reward_zip(_zip(("a/REWARD.md", alias)))
    with pytest.raises(rewards.RewardError, match = "no REWARD.md"):
        rewards.import_reward_zip(_zip(("readme.txt", "x")))
    with pytest.raises(rewards.RewardError, match = "not a valid ZIP"):
        rewards.import_reward_zip(b"not a zip")


def test_a_corrupt_member_is_refused_not_a_server_error(client, user_root):
    data = bytearray(
        _zip(("a/REWARD.md", _md("a", "type: length\nmax_chars: 10\n# " + "pad " * 200)))
    )
    # The compressed bytes follow the 30 byte local header and the member name.
    start = 30 + len("a/REWARD.md")
    data[start : start + 4] = b"\xff" * 4
    response = client.post("/api/rewards/import-zip", content = bytes(data))
    assert response.status_code == 400, response.text
    assert "could not be read" in response.json()["detail"]
    assert not user_root.exists() or not any(user_root.iterdir())


def test_an_oversized_upload_is_refused_before_parsing(client, monkeypatch):
    import routes.rewards as route

    monkeypatch.setattr(route, "MAX_REWARD_ZIP_BYTES", 8)
    response = client.post("/api/rewards/import-zip", content = b"x" * 64)
    assert response.status_code == 413


def test_zip_with_a_bundled_name_needs_overwrite(user_root):
    data = _zip(("exact-answer/REWARD.md", _md("exact-answer")))
    with pytest.raises(rewards.RewardExistsError, match = "exact-answer"):
        rewards.import_reward_zip(data)
    assert not user_root.exists() or not any(user_root.iterdir())
    [record] = rewards.import_reward_zip(data, overwrite = True)
    assert record["name"] == "exact-answer" and record["source"] == "user"


def test_a_zip_with_too_many_entries_is_refused_before_parsing(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        for i in range(rewards._MAX_ZIP_ENTRIES + 1):
            archive.writestr(f"{i}", b"")
    monkeypatch.setattr(
        rewards.zipfile, "ZipFile", lambda *a, **k: pytest.fail("parsed the whole directory")
    )
    with pytest.raises(rewards.RewardError, match = "more than 2000 files"):
        rewards.import_reward_zip(buf.getvalue())


def test_a_zip_without_an_end_record_is_not_a_zip():
    with pytest.raises(rewards.RewardError, match = "not a valid ZIP"):
        rewards.import_reward_zip(b"PK\x03\x04 not really a zip")


def test_a_zip_that_understates_its_entry_count_is_still_refused(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        for i in range(rewards._MAX_ZIP_ENTRIES + 1):
            archive.writestr(f"{i}", b"")
    data = bytearray(buf.getvalue())
    end = data.rfind(b"PK\x05\x06")
    data[end + 8 : end + 12] = b"\x00\x00\x00\x00"  # both entry counts claim 0
    monkeypatch.setattr(
        rewards.zipfile, "ZipFile", lambda *a, **k: pytest.fail("parsed the whole directory")
    )
    with pytest.raises(rewards.RewardError, match = "more than 2000 files"):
        rewards.import_reward_zip(bytes(data))


def test_an_exported_bundled_reward_imports_back_without_shadowing_it(client, user_root):
    data = _zip(
        ("exact-answer/REWARD.md", rewards.export_reward("exact-answer")),
        ("mine/REWARD.md", _md("mine")),
    )
    response = client.post("/api/rewards/import-zip", content = data)
    assert response.status_code == 201, response.text
    assert [(r["name"], r["source"]) for r in response.json()] == [
        ("exact-answer", "bundled"),
        ("mine", "user"),
    ]
    assert sorted(p.name for p in user_root.iterdir()) == ["mine"]
    # A changed copy of a bundled reward still needs overwrite.
    edited = rewards.export_reward("exact-answer").replace("match: 2.0", "match: 3.0")
    with pytest.raises(rewards.RewardExistsError, match = "exact-answer"):
        rewards.import_reward_zip(_zip(("exact-answer/REWARD.md", edited)))


def test_a_reward_one_folder_deep_takes_its_folder_name(user_root):
    nameless = "---\nkind: rule\n---\ntype: length\nmax_chars: 10"
    [record] = rewards.import_reward_zip(_zip(("short/REWARD.md", nameless)))
    assert record["name"] == "short"
    with pytest.raises(rewards.RewardError, match = "does not match folder"):
        rewards.import_reward_zip(_zip(("other/REWARD.md", _md("a"))))


def test_a_member_whose_header_understates_its_size_is_cut_off(user_root):
    limit = rewards.MAX_REWARD_MD_BYTES
    big = _md("a", "type: length\nmax_chars: 10\n" + "#" * (4 * limit))

    def lying(size):
        # Uncompressed size sits at offset 22 of the local header and 24 of the central record.
        data = bytearray(_zip(("a/REWARD.md", big)))
        local, central = data.index(b"PK\x03\x04"), data.index(b"PK\x01\x02")
        data[local + 22 : local + 26] = size.to_bytes(4, "little")
        data[central + 24 : central + 28] = size.to_bytes(4, "little")
        return bytes(data)

    # Under the limit: inflation stops at the stated size and the CRC check refuses the member.
    with pytest.raises(rewards.RewardError, match = "could not be read"):
        rewards.import_reward_zip(lying(10))
    # Over it but far below the real size: the read cap stops at limit + 1 bytes.
    with pytest.raises(rewards.RewardError, match = "64 KB"):
        rewards.import_reward_zip(lying(limit + 50))


def test_an_exported_bundled_reward_md_imports_back_without_shadowing_it(client, user_root):
    markdown = rewards.export_reward("exact-answer")
    response = client.post("/api/rewards", json = {"markdown": markdown})
    assert response.status_code in (200, 201), response.text
    assert (response.json()["name"], response.json()["source"]) == ("exact-answer", "bundled")
    assert not user_root.exists() or not any(user_root.iterdir())
    edited = markdown.replace("match: 2.0", "match: 3.0")
    with pytest.raises(rewards.RewardExistsError):
        rewards.import_reward(edited)
