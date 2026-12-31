# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the export of an embedding (Sentence Transformers) model can write."""

import json
import os
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

_KIND_FILE = "config_sentence_transformers.json"

# model_type values that Studio trains and llama.cpp's converter does not know.
_NOT_IN_LLAMA_CPP = {
    "mpnet": "MPNet",
    "albert": "ALBERT",
    "electra": "ELECTRA",
    "deberta": "DeBERTa",
    "deberta-v2": "DeBERTa",
}

MERGED_REFUSAL = "An embedding model exports as a merged model in 16-bit only. Choose 16-bit."
GGUF_ADAPTER_REFUSAL = (
    "A GGUF adapter is not available for an embedding model. Export the merged model to GGUF, or "
    "the adapter as safetensors."
)


def _read_json(file) -> dict:
    try:
        with open(file, encoding = "utf-8") as text:
            config = json.load(text)
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _in_folder(path, name) -> str:
    return os.path.join(os.path.expanduser(str(path)), name)


def _on_hub(repo, name, hf_token) -> str:
    """The path in the cache, empty if the repository has no such file. Raises if that is unknown."""
    from core.export.reap import hub_file_exists
    from huggingface_hub import hf_hub_download

    if not hub_file_exists(str(repo), name, hf_token):
        return ""
    return hf_hub_download(str(repo), name, token = hf_token)


def _makes_embeddings(file) -> bool:
    """Rerankers have a modules.json too, and theirs can be a language model that needs its head."""
    return _read_json(file).get("model_type", "SentenceTransformer") == "SentenceTransformer"


def is_embedding_folder(path) -> bool:
    return (
        bool(path)
        and os.path.isfile(_in_folder(path, "modules.json"))
        and _makes_embeddings(_in_folder(path, _KIND_FILE))
    )


def is_embedding_repo(repo, hf_token = None) -> bool:
    """The same for a model picked by its Hub name."""
    try:
        from core.export.reap import hub_file_exists
        from utils.paths import is_local_path
        return (
            not is_local_path(str(repo))
            and hub_file_exists(str(repo), "modules.json", hf_token)
            and _makes_embeddings(_on_hub(repo, _KIND_FILE, hf_token))
        )
    except Exception as error:
        logger.warning(f"{repo} is exported as a language model: {error}")
        return False


def trained_max_length(path, hf_token = None) -> Optional[int]:
    """The text length of the model: without it a Qwen3 or Gemma encoder gets the longest its config allows."""
    from utils.paths import is_local_path

    name = "sentence_bert_config.json"
    file = _in_folder(path, name)
    if not os.path.isfile(file) and not is_local_path(str(path)):
        try:
            file = _on_hub(path, name, hf_token)
        except Exception:
            return None
    length = _read_json(file).get("max_seq_length")
    return length if type(length) is int and length > 0 else None


def gguf_refusal(model_type: Optional[str]) -> Optional[str]:
    family = _NOT_IN_LLAMA_CPP.get(model_type or "")
    if family is None:
        return None
    return (
        f"llama.cpp cannot convert {family} embedding models to GGUF. Export the merged model "
        "in 16-bit instead."
    )


def embedding_export_limits(checkpoint_path: str) -> Optional[dict]:
    """The methods this run cannot use, for the export page. Reads local and cached files only."""
    if not is_embedding_folder(checkpoint_path):
        return None
    from utils.models.diffusion_lm import _local_adapter_base
    from utils.models.model_config import _read_raw_config_json

    try:
        source = _local_adapter_base(checkpoint_path) or checkpoint_path
        refusal = gguf_refusal(_read_raw_config_json(source, None, True, None)["model_type"])
    except Exception:
        # The base left the cache or is unreadable: the export itself says what is wrong.
        return None
    if refusal is None:
        return None
    return {"profile": "embedding", "disabled_methods": ["gguf"], "reason": refusal}
