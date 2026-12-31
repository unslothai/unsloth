# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rerankers and classifiers carry the tags of an embedding model, but their score comes from a head
that a run as embedding model drops."""

import json
from pathlib import Path

REFUSAL = (
    "This model is a reranker or a classifier. Studio would train it as an embedding model and "
    "the saved model would lose the head that makes its scores. Choose an embedding model instead."
)

_HEADS = ("ForSequenceClassification", "ForRanking")
_EMBEDDING_TASKS = ("sentence-similarity", "feature-extraction")
_CLASSIFIER_TASKS = ("text-classification", "zero-shot-classification")


def _has_scoring_head(config) -> bool:
    names = config.get("architectures") if isinstance(config, dict) else None
    return any(str(name).endswith(_HEADS) for name in names if name) if names else False


def is_reranker_repo(info) -> bool:
    """From the Hub's description of the repository."""
    task = getattr(info, "pipeline_tag", None)
    if task == "text-ranking":
        return True
    files = {getattr(file, "rfilename", None) for file in getattr(info, "siblings", None) or ()}
    has_modules = "modules.json" in files
    if has_modules and task in _EMBEDDING_TASKS:
        return False
    return _has_scoring_head(getattr(info, "config", None)) or (
        task in _CLASSIFIER_TASKS and not has_modules
    )


def is_reranker_folder(path) -> bool:
    """The same for a model on disk."""

    def read(name) -> dict:
        try:
            config = json.loads((Path(path) / name).read_text(encoding = "utf-8-sig"))
        except (OSError, ValueError):
            return {}
        return config if isinstance(config, dict) else {}

    # Sentence Transformers 5 writes modules.json for a CrossEncoder too, and its kind here.
    kind = read("config_sentence_transformers.json").get("model_type")
    if kind == "CrossEncoder":
        return True
    return not (Path(path) / "modules.json").is_file() and _has_scoring_head(read("config.json"))
