# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re

import pytest

from utils.notebooks import catalog

_COLAB = "https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/"

README = f"""
| **Gemma 4 (E2B)** | Vision | [![Open in Colab](x.svg)]({_COLAB}Gemma4_%28E2B%29-Vision.ipynb) |
| **Llama3.1** **(8B)** | Alpaca | <a href="{_COLAB}Llama3.1_(8B)-Alpaca.ipynb" target="_blank"><img src="y"></a> |
| **Again** | Alpaca | <a href="{_COLAB}Llama3.1_(8B)-Alpaca.ipynb"></a> |
| Kaggle | <a href="{_COLAB}Kaggle-Llama3.1_(8B)-Alpaca.ipynb"></a> |
| AMD | <a href="{_COLAB}AMD-Llama3.1_(8B)-Alpaca.ipynb"></a> |
| Other repo | [x](https://colab.research.google.com/github/someone/else/blob/main/nb/Foo.ipynb) |
| Drive | [x](https://colab.research.google.com/drive/1abc) |
"""


def test_readme_parser_keeps_public_unsloth_notebooks_only():
    assert catalog.parse_readme_notebooks(README) == [
        "Gemma4_(E2B)-Vision.ipynb",
        "Llama3.1_(8B)-Alpaca.ipynb",
    ]


@pytest.fixture
def fresh_cache(monkeypatch):
    monkeypatch.setattr(catalog, "_cached_files", None)
    monkeypatch.setattr(catalog, "_cache_until", 0.0)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising = False)


def test_catalog_uses_readme_index(monkeypatch, fresh_cache):
    monkeypatch.setattr(
        catalog, "_fetch_repo_notebook_files", lambda: catalog.parse_readme_notebooks(README)
    )
    entries = {entry["notebook_file"]: entry for entry in catalog.build_notebook_catalog()}
    assert set(entries) == {"Gemma4_(E2B)-Vision.ipynb", "Llama3.1_(8B)-Alpaca.ipynb"}
    gemma = entries["Gemma4_(E2B)-Vision.ipynb"]
    assert gemma["featured"] is True
    assert gemma["category"] == "vision"
    assert gemma["colab_url"] == _COLAB + "Gemma4_(E2B)-Vision.ipynb"


def test_catalog_falls_back_to_local_metadata_when_fetch_fails(monkeypatch, fresh_cache):
    monkeypatch.setattr(catalog, "_fetch_repo_notebook_files", lambda: None)
    files = {entry["notebook_file"] for entry in catalog.build_notebook_catalog()}
    assert set(catalog._load_overrides()) <= files
    assert files


def test_offline_mode_never_fetches(monkeypatch, fresh_cache):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def fail():
        raise AssertionError("fetched while offline")

    monkeypatch.setattr(catalog, "_fetch_repo_notebook_files", fail)
    assert catalog.build_notebook_catalog()


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3_(4B)-GRPO.ipynb",
        "gpt_oss_(20B)_Reinforcement_Learning_2048_Game.ipynb",
        "NeMo-Gym-Sudoku.ipynb",
        "Zephyr_(7B)-DPO.ipynb",
        "Llama3_(8B)-ORPO.ipynb",
        "Llama3.2_(1B)-PPO.ipynb",
        "Qwen3_(4B)-KTO.ipynb",
    ],
)
def test_rl_and_preference_recipes_are_not_sft(name):
    # The frontend keys "Use in Studio" off this category: Studio trains SFT / CPT only.
    assert catalog._category(name) == "grpo"


@pytest.mark.parametrize("name", ["Llama3.1_(8B)-Alpaca.ipynb", "Mistral_Nemo_(12B)-Alpaca.ipynb"])
def test_sft_recipes_stay_sft(name):
    assert catalog._category(name) == "sft"


@pytest.mark.parametrize("name", ["Gemma3N_(4B)-Audio.ipynb", "Gemma4_(E2B)-Audio.ipynb"])
def test_audio_recipes_are_audio(name):
    assert catalog._category(name) == "audio"


@pytest.mark.parametrize(
    "name",
    ["Qwen3_(4B)-Tool_Calling.ipynb", "FunctionGemma_(270M)-Multi-Turn-Tool-Calling.ipynb"],
)
def test_tool_calling_recipes_are_code(name):
    assert catalog._category(name) == "code"


def test_transient_hf_offline_guard_still_fetches(monkeypatch, fresh_cache):
    from utils.utils import force_hf_offline

    monkeypatch.setattr(
        catalog, "_fetch_repo_notebook_files", lambda: catalog.parse_readme_notebooks(README)
    )
    with force_hf_offline():
        files = {entry["notebook_file"] for entry in catalog.build_notebook_catalog()}
    assert files == {"Gemma4_(E2B)-Vision.ipynb", "Llama3.1_(8B)-Alpaca.ipynb"}


def test_every_studio_model_has_its_own_defaults():
    # Use in Studio prefills from the model's defaults YAML; Colab-only RL recipes don't use it.
    import yaml

    from utils.models.model_config import load_model_defaults

    default = yaml.safe_load(
        (catalog._CONFIG_DIR / "model_defaults" / "default.yaml").read_text(encoding = "utf-8")
    )
    models = {
        name: fields["studio_model"]
        for name, fields in catalog._load_overrides().items()
        if fields.get("studio_model") and catalog._category(name) != "grpo"
    }
    assert len(models) >= 60
    assert models["Llama3.1_(8B)-Alpaca.ipynb"] == "unsloth/Meta-Llama-3.1-8B-bnb-4bit"
    assert [name for name, model in models.items() if load_model_defaults(model) == default] == []


def test_studio_methods_only_on_text_rl_recipes():
    overrides = catalog._load_overrides()
    methods = {name: f["studio_method"] for name, f in overrides.items() if "studio_method" in f}
    assert methods["Llama3.1_(8B)-GRPO.ipynb"] == "grpo"
    assert methods["Zephyr_(7B)-DPO.ipynb"] == "dpo"
    assert methods["Llama3_(8B)-ORPO.ipynb"] == "orpo"
    for name, method in methods.items():
        assert method in catalog._STUDIO_METHODS
        assert catalog._category(name) == "grpo"
        assert overrides[name].get("studio_model")
        # Studio's GRPO takes text prompts with built-in rewards: no vision, game or tool setups.
        assert not re.search(
            r"vision|_vl_|game|sudoku|wordle|minesweeper|nemo|tool|fp8", name.lower()
        )


def test_entry_drops_unknown_studio_method():
    entry = catalog._entry("X_GRPO.ipynb", {"X_GRPO.ipynb": {"studio_method": "ppo"}})
    assert entry["studio_method"] is None
    assert catalog._entry("Y.ipynb", {})["studio_method"] is None


def test_route_model_keeps_studio_method():
    from routes.notebooks import NotebookCatalogEntry
    entry = catalog._entry("Zephyr_(7B)-DPO.ipynb", catalog._load_overrides())
    assert NotebookCatalogEntry(**entry).model_dump()["studio_method"] == "dpo"
