# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from pathlib import Path

import pytest
import yaml

from utils.models.model_config import load_model_defaults

_DEFAULTS_DIR = Path(__file__).parent.parent / "assets" / "configs" / "model_defaults"
_ALSO_APPLIES_RE = re.compile(r"^#\s*Also applies to:\s*(.+)$", re.MULTILINE)

_DEFAULT_CONFIG = yaml.safe_load((_DEFAULTS_DIR / "default.yaml").read_text(encoding = "utf-8"))


def _configs():
    return sorted(p.name for p in _DEFAULTS_DIR.rglob("*.yaml") if p.name != "default.yaml")


def _claimed_aliases():
    for path in sorted(_DEFAULTS_DIR.rglob("*.yaml")):
        if path.name == "default.yaml":
            continue
        header = path.read_text(encoding = "utf-8")[:1000]
        match = _ALSO_APPLIES_RE.search(header)
        if match is None:
            continue
        for alias in match.group(1).split(","):
            alias = alias.strip().strip('"').strip()
            if alias and " " not in alias:
                yield path.name, alias


_CONFIGS = _configs()
_CLAIMED = list(_claimed_aliases())


def _primary_name(config_name):
    return config_name[: -len(".yaml")].replace("_", "/", 1)


def _on_disk(model_id):
    return f"/home/u/.lmstudio/models/{model_id}"


def _load_tuned(model_id, config_name):
    config = load_model_defaults(model_id)
    assert config and config != _DEFAULT_CONFIG, (
        f"{model_id} got default.yaml, not {config_name}: it reaches its config through "
        f"neither MODEL_NAME_MAPPING nor the org/model -> org_model.yaml convention"
    )
    return config


def test_the_fixtures_are_not_empty():
    assert len(_CONFIGS) > 20, f"only found {len(_CONFIGS)} defaults files"
    assert len(_CLAIMED) > 20, f"only found {len(_CLAIMED)} claimed aliases"


@pytest.mark.parametrize("config_name", _CONFIGS, ids = lambda v: v)
def test_config_loads_under_its_own_name(config_name):
    primary = _primary_name(config_name)
    own = _load_tuned(primary, config_name)
    assert _load_tuned(_on_disk(primary), config_name) == own


@pytest.mark.parametrize("config_name, alias", _CLAIMED, ids = lambda v: v)
def test_claimed_alias_loads_its_own_defaults(config_name, alias):
    own = _load_tuned(_primary_name(config_name), config_name)
    assert _load_tuned(alias, config_name) == own
    assert _load_tuned(_on_disk(alias), config_name) == own


@pytest.mark.parametrize(
    "model_id",
    [
        "LiquidAI/LFM2-1.2B",
        "unsloth/LFM2-1.2B-unsloth-bnb-4bit",
    ],
)
def test_lfm2_supported_ids_use_all_linear_defaults(model_id):
    config = _load_tuned(model_id, "unsloth_LFM2-1.2B.yaml")
    assert config["lora"]["target_modules"] == ["all-linear"]


def test_lfm3_omni_uses_all_linear_defaults():
    for name in (
        "LiquidAI/LFM3-Omni-2B",
        "LiquidAI/LFM3-1.7B",
        "LiquidAI/LFM3-1.7B-Base",
        "LiquidAI/LFM3-VL-2B",
        "LiquidAI/LFM3-Audio-2B",
    ):
        config = _load_tuned(name, "LiquidAI_LFM3-Omni-2B.yaml")
        assert config["lora"]["target_modules"] == ["all-linear"]


_QWEN35_SIZES = ["0.8B", "2B", "4B", "9B", "27B", "35B-A3B"]


@pytest.mark.parametrize(
    "model_id",
    [
        f"{org}/Qwen3.5-{size}{suffix}"
        for size in _QWEN35_SIZES
        for org in ("unsloth", "Qwen")
        for suffix in (("",) if size == "27B" else ("", "-Base"))
    ],
)
def test_qwen35_ids_use_all_linear_defaults(model_id):
    # default.yaml's q/k/v/o list misses GatedDeltaNet layers and the vision tower.
    config = _load_tuned(model_id, "unsloth_Qwen3.5.yaml")
    assert config["lora"]["target_modules"] == ["all-linear"]


@pytest.mark.parametrize("size", _QWEN35_SIZES)
def test_qwen35_yaml_keeps_family_sampling(size):
    from utils.inference.inference_config import load_inference_config
    assert load_inference_config(f"unsloth/Qwen3.5-{size}") == load_inference_config(
        f"unsloth/Qwen3.5-{size}-GGUF"
    )
