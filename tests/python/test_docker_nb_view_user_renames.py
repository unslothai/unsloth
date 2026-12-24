# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

# The view is built inside the Linux image from symlinks and POSIX permission bits.
pytestmark = pytest.mark.skipif(os.name != "posix", reason = "needs POSIX filesystem semantics")

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEW_PATH = REPO_ROOT / "docker" / "unsloth_nb_view.py"

README = (
    "### Main Notebooks\n"
    "[Llama](nb/Llama3_2_%281B_and_3B%29_Conversational.ipynb)\n"
    "### Gemma\n"
    "[Gemma](nb/Gemma3_%284B%29.ipynb)\n"
    "[Gemma3N](nb/Gemma3N_%284B%29-Audio.ipynb)\n"
)
NAMES = (
    "Llama3_2_(1B_and_3B)_Conversational.ipynb",
    "Gemma3_(4B).ipynb",
    "Gemma3N_(4B)-Audio.ipynb",
)


@pytest.fixture(scope = "module")
def view_mod():
    spec = importlib.util.spec_from_file_location("unsloth_nb_view_renames", VIEW_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tree(tmp_path: Path):
    dest = tmp_path / "unsloth-notebooks"
    view = tmp_path / "Unsloth Notebooks"
    (dest / "nb").mkdir(parents = True)
    for name in NAMES:
        (dest / "nb" / name).write_text("{}", encoding = "utf-8")
    (dest / "README.md").write_text(README, encoding = "utf-8")
    return dest, view


def entries(view: Path) -> list[str]:
    return sorted(str(p.relative_to(view)) for p in view.rglob("*.ipynb"))


def test_a_renamed_notebook_keeps_its_new_name_after_a_rebuild(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    old = view / "02 Gemma" / "Gemma3_(4B).ipynb"
    new = view / "02 Gemma" / "My Gemma work.ipynb"
    os.rename(old, new)

    view_mod.build_view(str(dest), str(view))

    assert os.path.islink(new)
    assert os.path.realpath(new) == os.path.realpath(dest / "nb" / "Gemma3_(4B).ipynb")
    assert not os.path.lexists(old)
    view_mod.build_view(str(dest), str(view))
    assert os.path.islink(new) and not os.path.lexists(old)


def test_a_notebook_moved_to_another_folder_stays_there(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    old = view / "02 Gemma" / "Gemma3N_(4B)-Audio.ipynb"
    new = view / "01 Main Notebooks" / "Gemma3N_(4B)-Audio.ipynb"
    os.rename(old, new)

    view_mod.build_view(str(dest), str(view))

    assert os.path.islink(new) and not os.path.lexists(old)


def test_a_deleted_entry_still_comes_back(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    first = entries(view)
    os.remove(view / "02 Gemma" / "Gemma3_(4B).ipynb")

    view_mod.build_view(str(dest), str(view))

    assert entries(view) == first


def test_a_renamed_entry_is_dropped_when_upstream_removes_the_notebook(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    new = view / "02 Gemma" / "Mine.ipynb"
    os.rename(view / "02 Gemma" / "Gemma3_(4B).ipynb", new)
    (dest / "nb" / "Gemma3_(4B).ipynb").unlink()

    view_mod.build_view(str(dest), str(view))

    assert not os.path.lexists(new)


def test_a_view_from_an_older_image_is_rebuilt_from_scratch(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    first = entries(view)
    for manifest in view.glob(".*"):
        manifest.unlink()
    os.rename(view / "02 Gemma" / "Gemma3_(4B).ipynb", view / "02 Gemma" / "Old.ipynb")

    view_mod.build_view(str(dest), str(view))

    assert entries(view) == first


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason = "root ignores the read-only mode"
)
def test_a_manifest_left_by_root_still_follows_category_changes(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    os.chmod(view / ".unsloth_view_links", 0o444)
    gemma = "[Gemma](nb/Gemma3_%284B%29.ipynb)\n"
    for section in ("Vision", "Audio"):
        (dest / "README.md").write_text(
            README.replace(gemma, "") + f"### {section}\n" + gemma, encoding = "utf-8"
        )
        view_mod.build_view(str(dest), str(view))
        assert os.path.islink(view / f"03 {section}" / "Gemma3_(4B).ipynb")
    assert "03 Vision/Gemma3_(4B).ipynb" not in entries(view)


def test_renaming_one_copy_of_a_cross_listed_notebook_keeps_the_others(view_mod, tree):
    dest, view = tree
    (dest / "README.md").write_text(
        README + "### Vision\n[Gemma](nb/Gemma3_%284B%29.ipynb)\n", encoding = "utf-8"
    )
    view_mod.build_view(str(dest), str(view))
    other = view / "03 Vision" / "Gemma3_(4B).ipynb"
    assert os.path.islink(other)
    os.rename(view / "02 Gemma" / "Gemma3_(4B).ipynb", view / "02 Gemma" / "Mine.ipynb")

    view_mod.build_view(str(dest), str(view))
    view_mod.build_view(str(dest), str(view))

    assert os.path.islink(view / "02 Gemma" / "Mine.ipynb")
    assert os.path.islink(other)
    assert not os.path.lexists(view / "02 Gemma" / "Gemma3_(4B).ipynb")


def test_an_extra_user_link_does_not_remove_the_generated_one(view_mod, tree):
    dest, view = tree
    view_mod.build_view(str(dest), str(view))
    gen = view / "02 Gemma" / "Gemma3_(4B).ipynb"
    extra = view / "02 Gemma" / "copy.ipynb"
    os.symlink(os.readlink(gen), extra)

    view_mod.build_view(str(dest), str(view))

    assert os.path.islink(gen) and os.path.islink(extra)


def test_a_cross_listed_copy_survives_when_its_section_is_renumbered(view_mod, tree):
    dest, view = tree
    vision = "### Vision\n[Gemma](nb/Gemma3_%284B%29.ipynb)\n"
    (dest / "README.md").write_text(README + vision, encoding = "utf-8")
    view_mod.build_view(str(dest), str(view))
    os.rename(view / "02 Gemma" / "Gemma3_(4B).ipynb", view / "02 Gemma" / "Mine.ipynb")
    (dest / "README.md").write_text(
        README + "### Audio\n[Gemma3N](nb/Gemma3N_%284B%29-Audio.ipynb)\n" + vision,
        encoding = "utf-8",
    )

    view_mod.build_view(str(dest), str(view))

    assert os.path.islink(view / "02 Gemma" / "Mine.ipynb")
    assert os.path.islink(view / "04 Vision" / "Gemma3_(4B).ipynb")
    assert not os.path.lexists(view / "02 Gemma" / "Gemma3_(4B).ipynb")
