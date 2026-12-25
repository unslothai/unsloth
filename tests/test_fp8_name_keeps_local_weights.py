# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""load_in_fp8 loads the FP8 repo of Qwen3.8-Flash-Next, but never instead of weights that are already here. No GPU."""

import pytest
import unsloth  # noqa: F401
from unsloth.models import loader_utils

FP8 = "unsloth/Qwen3.8-Flash-Next-FP8"
SIXTEEN = "unsloth/Qwen3.8-Flash-Next"


@pytest.fixture(autouse = True)
def _online(monkeypatch):
    monkeypatch.setattr(loader_utils, "_env_says_offline", lambda: False)
    monkeypatch.setattr(loader_utils, "_new_mapper_tables", lambda: ({}, {}, {}, {}, {}))


def _resolve(
    name,
    load_in_fp8 = True,
    **kwargs,
):
    return loader_utils.get_model_name(name, load_in_4bit = False, load_in_fp8 = load_in_fp8, **kwargs)


@pytest.mark.parametrize("mode", [True, "block"])
@pytest.mark.parametrize("name", [SIXTEEN, "Qwen/Qwen3.8-Flash-Next", SIXTEEN.lower()])
def test_load_in_fp8_takes_the_fp8_repo(name, mode):
    assert _resolve(name, mode) == FP8


@pytest.mark.parametrize("name", [SIXTEEN, "Qwen/Qwen3.8-Flash-Next", FP8])
@pytest.mark.parametrize("load_in_4bit", [True, False])
def test_other_loads_keep_the_name(name, load_in_4bit):
    # The FP8 repo most of all: a standard table entry would send it to the 16bit repo, twice the download.
    assert loader_utils.get_model_name(name, load_in_4bit = load_in_4bit) == name


@pytest.mark.parametrize(
    "cached, expected",
    [({SIXTEEN}, SIXTEEN), ({SIXTEEN, FP8}, FP8), ({FP8}, FP8), (set(), FP8)],
)
@pytest.mark.parametrize("by_env", [True, False])
def test_offline_uses_what_is_cached(monkeypatch, cached, expected, by_env):
    monkeypatch.setattr(
        loader_utils, "_complete_in_cache", lambda repo, *args, **kwargs: repo in cached
    )
    monkeypatch.setattr(loader_utils, "_env_says_offline", lambda: by_env)
    assert _resolve(SIXTEEN, local_files_only = not by_env) == expected


def test_offline_checks_the_requested_revision(monkeypatch):
    monkeypatch.setattr(
        loader_utils,
        "_complete_in_cache",
        lambda repo, cache_dir = None, revision = None: (repo, revision) == (SIXTEEN, "pinned"),
    )
    assert _resolve(SIXTEEN, local_files_only = True, revision = "pinned") == SIXTEEN
    assert _resolve(SIXTEEN, local_files_only = True) == FP8


def test_a_local_folder_of_that_name_is_used(tmp_path, monkeypatch):
    (tmp_path / SIXTEEN).mkdir(parents = True)
    monkeypatch.chdir(tmp_path)
    assert _resolve(SIXTEEN) == SIXTEEN
    assert _resolve(str(tmp_path / SIXTEEN)) == str(tmp_path / SIXTEEN)
