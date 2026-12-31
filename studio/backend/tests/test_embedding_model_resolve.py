# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path
import sys
import time
import types as _types


_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.settings as settings


@pytest.fixture(autouse = True)
def _only_the_test_cache(monkeypatch):
    """The machine's own Hub caches must not answer for the test's."""
    from core.inference import model_cache_search
    monkeypatch.setattr(model_cache_search, "search_other_locations", lambda *_: None)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "validate_embedding_model", lambda v: v)
    monkeypatch.setattr(settings, "_resolves_as_local_gguf", lambda m: False)
    monkeypatch.setattr(settings, "_local_gguf_backend_error", lambda m: None)

    app = FastAPI()
    app.include_router(settings.router)
    app.dependency_overrides[settings.get_current_subject] = lambda: "admin"
    app.dependency_overrides[settings.allow_ambient_hf_token] = lambda: True
    return TestClient(app, raise_server_exceptions = False)


def _resolve(c, model = "unsloth/bge-small-en-v1.5"):
    return c.get("/embedding-model/resolve", params = {"model": model})


def test_sentence_transformers_backend_points_at_the_model_repo(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: True)
    monkeypatch.setattr(
        settings, "_cached_st_source", lambda m: ("unsloth/bge-small-en-v1.5", Path("/snap"))
    )

    body = _resolve(client).json()
    assert body["backend"] == "sentence-transformers"
    assert body["download_repo"] == "unsloth/bge-small-en-v1.5"
    assert body["cached"] is True
    assert body["files"] is None
    assert body["error"] is None


def test_uncached_sentence_transformers_plan_reports_snapshot_size(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_hf_snapshot_size", lambda repo, token: 987_654)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: ["model.safetensors"])
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    body = _resolve(client, "org/uncached-st").json()
    assert body["backend"] == "sentence-transformers"
    assert body["cached"] is False
    assert body["size_bytes"] == 987_654


def test_a_repo_with_no_loadable_checkpoint_is_refused_not_offered(client, monkeypatch):
    """A GGUF-only feature-extraction repo passes the tag gate but ST cannot open it."""
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    body = _resolve(client, "org/gguf-only").json()
    assert body["backend"] == "sentence-transformers"
    assert body["download_repo"] is None
    assert body["cached"] is False
    assert "no checkpoint this backend can load" in body["error"]


def test_resolution_selects_the_backend_for_the_new_model_not_the_old_one(client, monkeypatch):
    seen = []
    monkeypatch.setattr(
        settings,
        "_llama_backend_active",
        lambda model = None, token = None: seen.append(model) or False,
    )
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda model: True)
    body = _resolve(client, "org/new-model").json()

    assert seen == ["org/new-model"]
    assert body["backend"] == "sentence-transformers"


@pytest.mark.parametrize(
    "runtime_available, can_load",
    # ST cannot run at all, or it runs but cannot open this model (saved by a newer major).
    [(False, True), (True, False)],
)
def test_runtime_st_failure_is_planned_as_a_managed_gguf_download(
    client, monkeypatch, runtime_available, can_load
):
    from core.rag import embeddings

    monkeypatch.setattr(embeddings.config, "EMBED_BACKEND", "auto")
    monkeypatch.setattr(embeddings, "_forced_backends", {})
    monkeypatch.setattr(
        embeddings,
        "_resolve_auto_for_model",
        lambda model = None: "sentence-transformers",
    )
    monkeypatch.setattr(
        embeddings, "sentence_transformers_runtime_available", lambda: runtime_available
    )
    monkeypatch.setattr(
        embeddings, "sentence_transformers_can_load", lambda model, token = None: can_load
    )
    monkeypatch.setattr(embeddings, "_llama_server_runtime_available", lambda: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["embed-F16.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda repo, files, token: 1234)

    body = _resolve(client, "org/embed").json()

    assert body["backend"] == "llama"
    assert body["download_repo"] == "org/embed-GGUF"
    assert body["files"] == ["embed-F16.gguf"]
    assert body["size_bytes"] == 1234


def test_request_token_reaches_the_backend_loadability_probe(client, monkeypatch):
    from core.rag import embeddings

    seen = []
    monkeypatch.setattr(embeddings.config, "EMBED_BACKEND", "auto")
    monkeypatch.setattr(embeddings, "_forced_backends", {})
    monkeypatch.setattr(
        embeddings, "_resolve_auto_for_model", lambda model = None: "sentence-transformers"
    )
    monkeypatch.setattr(embeddings, "sentence_transformers_runtime_available", lambda: True)
    monkeypatch.setattr(
        embeddings,
        "sentence_transformers_can_load",
        lambda model, token = None: seen.append((model, token)) or False,
    )
    monkeypatch.setattr(embeddings, "_llama_server_runtime_available", lambda: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["embed-F16.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda repo, files, token: 1234)

    body = client.get(
        "/embedding-model/resolve",
        params = {"model": "org/private-embed"},
        headers = {"X-Unsloth-HF-Token": "hf_request"},
    ).json()

    assert seen == [("org/private-embed", "hf_request")]
    assert body["backend"] == "llama"


def test_sentence_transformers_local_path_is_already_present(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    local = tmp_path / "embedder"
    local.mkdir()
    (local / "modules.json").write_text("[]")
    (local / "model.safetensors").write_bytes(b"ST")

    body = _resolve(client, str(local)).json()
    assert body["backend"] == "sentence-transformers"
    assert body["cached"] is True
    assert body["download_repo"] is None


def test_uncached_gguf_names_the_one_file_the_loader_would_open(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["bge-small-en-v1.5-F16.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda repo, files, token: 133_000_000)

    body = _resolve(client).json()
    assert body["backend"] == "llama"
    assert body["download_repo"] == "unsloth/bge-small-en-v1.5-GGUF"
    assert body["files"] == ["bge-small-en-v1.5-F16.gguf"]
    assert body["cached"] is False
    assert body["size_bytes"] == 133_000_000
    assert body["error"] is None


def test_only_the_preferred_repo_counts_a_quant_already_on_disk(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    seen = []

    def _family(model, repo):
        seen.append((model, repo))
        return None

    monkeypatch.setattr(settings, "_cached_embedding_gguf_family", _family)
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["embed-F16.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda *a: 10)

    body = _resolve(client, "acme/embed").json()
    assert seen == [("acme/embed", "acme/embed-GGUF")]
    assert body["cached"] is False
    assert body["files"] == ["embed-F16.gguf"]


def test_cached_gguf_asks_for_no_download(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(
        settings,
        "_cached_embedding_gguf_family",
        lambda model, repo: ["embed-F16.gguf"],
    )
    monkeypatch.setattr(settings, "_cached_embedding_gguf_family_size", lambda repo, files: 10)

    def _unreachable(*args, **kwargs):  # pragma: no cover - the point of the test
        raise AssertionError("a cached model must not be listed against the hub")

    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", _unreachable)

    body = _resolve(client).json()
    assert body["cached"] is True
    assert body["files"] is None
    assert body["size_bytes"] == 10


def test_the_search_fallback_finds_an_off_convention_name(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", lambda candidates, token: None)
    monkeypatch.setattr(
        settings,
        "_search_hub_for_gguf",
        lambda m, token: (
            "unsloth/embeddinggemma-300m-GGUF",
            ["embeddinggemma-300M-F16.gguf"],
        ),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda repo, files, token: None)

    body = _resolve(client, "unsloth/embeddinggemma-300m-qat-q8_0-unquantized").json()
    assert body["download_repo"] == "unsloth/embeddinggemma-300m-GGUF"
    assert body["files"] == ["embeddinggemma-300M-F16.gguf"]
    assert body["error"] is None


def test_the_search_never_leaves_the_model_owner(monkeypatch):
    """A repo name is not proof of provenance, so third-party "X-GGUF" repos are not accepted."""
    seen: dict = {}

    class _Hit:
        def __init__(self, repo_id):
            self.id = repo_id

    class _Api:
        def list_models(self, **kwargs):
            seen.update(kwargs)
            return [_Hit("someone-else/Qwen3-Embedding-8B-GGUF"), _Hit("unsloth/unrelated")]

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: ["x.gguf"])

    assert settings._search_hub_for_gguf("unsloth/Qwen3-Embedding-8B", None) is None
    assert seen["author"] == "unsloth"


def test_the_search_requires_an_exact_conversion_name(monkeypatch):
    class _Hit:
        def __init__(self, repo_id):
            self.id = repo_id

    class _Api:
        def list_models(self, **kwargs):
            return [_Hit("acme/foo-bar-GGUF"), _Hit("acme/foo-GGUF")]

    import huggingface_hub
    import utils.utils as utils

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: ["foo-F16.gguf"])
    monkeypatch.setattr(
        utils,
        "call_with_deadline",
        lambda fn, timeout, name: fn(),
    )

    assert settings._search_hub_for_gguf("acme/foo", None) == ("acme/foo-GGUF", ["foo-F16.gguf"])


@pytest.mark.parametrize(
    "repo, override, expected",
    [
        ("unsloth/embeddinggemma-2-GGUF", None, "Q8_0"),
        ("Unsloth/EmbeddingGemma-2-GGUF", None, "Q8_0"),
        ("unsloth/embeddinggemma-2-GGUF", "F16", "F16"),
        ("other/embeddinggemma-2-finetune-GGUF", None, "Q8_0"),
    ],
)
def test_remote_plan_prefers_q8_0_for_embeddinggemma(monkeypatch, repo, override, expected):
    from core.rag import config as rag_config

    if override is None:
        monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
    else:
        monkeypatch.setenv("RAG_EMBED_GGUF_VARIANT", override)
    monkeypatch.setattr(rag_config, "EMBED_GGUF_VARIANT", override or "F16")
    monkeypatch.setattr(
        settings,
        "_list_repo_files_bounded",
        lambda repo, token: [
            "embeddinggemma-2-F16.gguf",
            "embeddinggemma-2-BF16.gguf",
            "embeddinggemma-2-Q8_0.gguf",
        ],
    )

    assert settings._remote_embedding_gguf_plan([repo], None) == (
        repo,
        [f"embeddinggemma-2-{expected}.gguf"],
    )


def test_split_gguf_plan_contains_every_shard():
    names = [
        "F16/embed-00002-of-00002.gguf",
        "F16/embed-00001-of-00002.gguf",
        "Q8/embed-Q8_0.gguf",
    ]
    assert settings._pick_downloadable_gguf(names) == [
        "F16/embed-00001-of-00002.gguf",
        "F16/embed-00002-of-00002.gguf",
    ]


def test_repo_file_listing_uses_a_deadline(monkeypatch):
    import huggingface_hub
    import utils.utils as utils

    seen = {}
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo, token = None: [repo])

    def _bounded(fn, timeout, name):
        seen.update(timeout = timeout, name = name)
        return fn()

    monkeypatch.setattr(utils, "call_with_deadline", _bounded)
    assert settings._list_repo_files_bounded("acme/embed", None) == ["acme/embed"]
    assert seen == {
        "timeout": settings._GGUF_LIST_DEADLINE_S,
        "name": "embed-settings-repo-listing",
    }


def test_resolution_shares_one_deadline_across_every_remote_fallback(monkeypatch):
    import huggingface_hub
    import utils.utils as utils

    now = [100.0]
    timeouts = []

    class _Api:
        def list_models(self, **kwargs):
            return []

    def _bounded(fn, timeout, name):
        timeouts.append(timeout)
        result = fn()
        now[0] += 6.0
        return result

    monkeypatch.setattr(settings.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(utils, "call_with_deadline", _bounded)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: [])
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    # the test host has no llama-server binary
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    monkeypatch.setattr(settings, "_resolves_as_local_gguf", lambda model: False)
    monkeypatch.setattr(settings, "_local_gguf_backend_error", lambda model: None)
    monkeypatch.setattr(
        settings,
        "_embedding_gguf_candidates",
        lambda model: ["acme/one", "acme/two", "acme/three"],
    )
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda model: False)

    plan = settings._resolve_embedding_model_plan("acme/embed", None)

    assert plan.error is not None
    assert timeouts == pytest.approx([20.0, 14.0, 8.0, 2.0])


def _no_gguf_anywhere(monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", lambda candidates, token: None)
    monkeypatch.setattr(settings, "_search_hub_for_gguf", lambda m, token: None)
    from core.rag import embeddings

    monkeypatch.setattr(
        embeddings, "sentence_transformers_can_load", lambda model, token = None: True
    )


def test_no_gguf_falls_back_to_the_models_own_safetensors(client, monkeypatch):
    _no_gguf_anywhere(monkeypatch)
    monkeypatch.setattr(settings, "_safetensors_plan", lambda m, token: (m, ["model.safetensors"]))
    monkeypatch.setattr(settings, "_hf_snapshot_size", lambda repo, token: 4096)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    body = _resolve(client, "unsloth/Qwen3-Embedding-8B").json()
    assert body["backend"] == "sentence-transformers"
    assert body["download_repo"] == "unsloth/Qwen3-Embedding-8B"
    # no file list: ST needs the config and tokenizer too, not just the weights
    assert body["files"] is None
    assert body["size_bytes"] == 4096
    assert body["error"] is None


def test_sentence_transformers_weight_probe_ignores_companion_bins(monkeypatch):
    monkeypatch.setattr(
        settings,
        "_list_repo_files_bounded",
        lambda model, token: ["tokenizer.bin", "assets/vocab.bin"],
    )
    assert settings._st_weight_files("acme/not-a-checkpoint", None) is None

    monkeypatch.setattr(
        settings,
        "_list_repo_files_bounded",
        lambda model, token: ["tokenizer.bin", "weights/pytorch_model-00001-of-00001.bin"],
    )
    assert settings._st_weight_files("acme/checkpoint", None) == [
        "weights/pytorch_model-00001-of-00001.bin"
    ]


def test_sentence_transformers_size_matches_the_full_snapshot_download(monkeypatch):
    import huggingface_hub

    siblings = [
        _types.SimpleNamespace(rfilename = "config.json", size = 10),
        _types.SimpleNamespace(rfilename = "tokenizer.json", size = 20),
        _types.SimpleNamespace(rfilename = "tokenizer.bin", size = 30),
        _types.SimpleNamespace(rfilename = "model.safetensors", size = 100),
        _types.SimpleNamespace(rfilename = "pytorch_model.bin", size = 110),
        _types.SimpleNamespace(rfilename = "old.gguf", size = 1_000),
        _types.SimpleNamespace(rfilename = "consolidated.00.pth", size = 2_000),
    ]
    monkeypatch.setattr(
        huggingface_hub,
        "model_info",
        lambda repo, files_metadata, token: _types.SimpleNamespace(siblings = siblings),
    )

    assert settings._hf_snapshot_size("acme/embedder", None) == 160


def test_explicit_llama_policy_does_not_offer_safetensors(client, monkeypatch):
    _no_gguf_anywhere(monkeypatch)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda model: False)
    monkeypatch.setattr(
        settings,
        "_safetensors_plan",
        lambda *a: (_ for _ in ()).throw(AssertionError("ST fallback must not be probed")),
    )
    body = _resolve(client, "acme/safetensors-only").json()
    assert body["backend"] == "llama"
    assert body["error"].startswith("No GGUF weights found")


def test_no_safetensors_fallback_for_a_model_st_cannot_open(client, monkeypatch):
    from core.rag import embeddings

    _no_gguf_anywhere(monkeypatch)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda model: True)
    monkeypatch.setattr(
        embeddings, "sentence_transformers_can_load", lambda model, token = None: False
    )
    monkeypatch.setattr(
        settings,
        "_safetensors_plan",
        lambda *a: (_ for _ in ()).throw(AssertionError("ST fallback must not be probed")),
    )
    body = _resolve(client, "acme/st6-embedder").json()
    assert body["backend"] == "llama"
    assert body["download_repo"] is None
    assert "needs a newer sentence-transformers or transformers" in body["error"]


def test_a_spent_budget_does_not_undo_a_proven_incompatibility(client, monkeypatch):
    """The check after a spent budget cannot run and must not answer "loadable"."""
    from core.rag import embeddings

    monkeypatch.setattr(embeddings.config, "EMBED_BACKEND", "auto")
    monkeypatch.setattr(embeddings, "_forced_backends", {})
    monkeypatch.setattr(
        embeddings, "_resolve_auto_for_model", lambda model = None: "sentence-transformers"
    )
    monkeypatch.setattr(embeddings, "sentence_transformers_runtime_available", lambda: True)
    monkeypatch.setattr(embeddings, "_llama_server_runtime_available", lambda: True)
    st6_modules = [{"type": "sentence_transformers.no_such_module.transformer.Transformer"}]
    monkeypatch.setattr(
        embeddings,
        "_repo_json",
        lambda name, filename, token: st6_modules if filename == "modules.json" else {},
    )
    pytest.importorskip("sentence_transformers")

    def _search_spends_the_budget(candidates, token):
        settings._EMBEDDING_RESOLVE_DEADLINE.set(time.monotonic() - 1)
        return None

    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", _search_spends_the_budget)
    monkeypatch.setattr(settings, "_search_hub_for_gguf", lambda m, token: None)
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda model: True)
    monkeypatch.setattr(settings, "_safetensors_plan", lambda m, token: (m, ["model.safetensors"]))

    body = _resolve(client, "acme/st6-embedder").json()
    assert body["backend"] == "llama"
    assert body["download_repo"] is None
    assert "needs a newer sentence-transformers or transformers" in body["error"]
    # Kept for that resolution only: a fixed folder or another caller's access must be asked afresh.
    assert embeddings.sentence_transformers_known_unloadable("acme/st6-embedder") is False


def test_st_load_check_keeps_the_plan_once_the_resolve_budget_is_spent(monkeypatch):
    from core.rag import embeddings

    monkeypatch.setattr(
        embeddings,
        "sentence_transformers_can_load",
        lambda model, token = None: (_ for _ in ()).throw(
            AssertionError("must not probe past the budget")
        ),
    )
    marker = settings._EMBEDDING_RESOLVE_DEADLINE.set(time.monotonic() - 1)
    try:
        assert settings._sentence_transformers_can_load("acme/st6-embedder") is True
    finally:
        settings._EMBEDDING_RESOLVE_DEADLINE.reset(marker)


def test_the_fallback_stays_in_the_models_own_repo(monkeypatch):
    monkeypatch.setattr(settings, "_st_backend_available", lambda: True)
    monkeypatch.setattr(
        settings,
        "_st_weight_files",
        lambda m, token: ["model.safetensors"] if m == "acme/embedder" else None,
    )
    assert settings._safetensors_plan("acme/embedder", None) == (
        "acme/embedder",
        ["model.safetensors"],
    )
    assert settings._safetensors_plan("acme/no-weights", None) is None


def test_a_gguf_only_install_is_not_offered_safetensors(monkeypatch):
    monkeypatch.setattr(settings, "_st_backend_available", lambda: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, token: ["model.safetensors"])
    assert settings._safetensors_plan("acme/embedder", None) is None


def test_nothing_anywhere_still_reports_the_save_reason(client, monkeypatch):
    _no_gguf_anywhere(monkeypatch)
    monkeypatch.setattr(settings, "_safetensors_plan", lambda m, token: None)
    body = _resolve(client, "unsloth/nothing-like-this").json()
    assert body["download_repo"] is None
    assert body["files"] is None
    assert body["cached"] is False
    assert body["error"].startswith("No GGUF weights found")


def test_a_local_gguf_is_already_the_artifact(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    monkeypatch.setattr(settings, "_resolves_as_local_gguf", lambda m: True)

    body = _resolve(client, "/models/my-embedder.gguf").json()
    assert body["cached"] is True
    assert body["download_repo"] is None
    assert body["error"] is None


def test_candidates_follow_the_loader_order(monkeypatch):
    assert settings._embedding_gguf_candidates("acme/embedder") == [
        "acme/embedder-GGUF",
        "acme/embedder",
    ]


def test_stored_off_convention_repo_is_the_preferred_candidate(monkeypatch):
    import utils.embedding_model_settings as ems
    monkeypatch.setattr(
        ems,
        "get_stored_gguf_repo",
        lambda model: "acme/special-conversion" if model == "acme/embedder" else None,
    )
    assert settings._embedding_gguf_candidates("acme/embedder") == [
        "acme/special-conversion",
        "acme/embedder-GGUF",
        "acme/embedder",
    ]


def test_explicit_gguf_repo_disables_stored_and_discovered_mirrors(monkeypatch):
    from core.rag import config as rag_config
    import utils.embedding_model_settings as ems

    monkeypatch.setenv("RAG_EMBED_GGUF_REPO", "deploy/pinned-embedder")
    monkeypatch.setattr(rag_config, "EMBED_GGUF_REPO", "deploy/pinned-embedder")
    monkeypatch.setattr(ems, "get_stored_gguf_repo", lambda model: "acme/old-mirror")

    assert settings._embedding_gguf_candidates("acme/embedder") == ["deploy/pinned-embedder"]
    assert settings._search_hub_for_gguf("acme/embedder", None) is None


def test_resolved_mirror_reports_its_exact_downloaded_files_as_cached(client, monkeypatch):
    _no_gguf_anywhere(monkeypatch)
    monkeypatch.setattr(
        settings,
        "_search_hub_for_gguf",
        lambda model, token: ("acme/embedder_gguf", ["embed-F16.gguf"]),
    )
    monkeypatch.setattr(
        settings,
        "_cached_embedding_gguf_files",
        lambda repo, files: repo == "acme/embedder_gguf" and files == ["embed-F16.gguf"],
    )

    body = _resolve(client, "acme/embedder").json()
    assert body["download_repo"] == "acme/embedder_gguf"
    assert body["cached"] is True
    assert body["files"] == ["embed-F16.gguf"]
    assert settings._embedding_gguf_candidates("acme/embedder-GGUF") == ["acme/embedder-GGUF"]
    # unsloth's unquantized re-uploads keep their GGUF on the base name
    assert settings._embedding_gguf_candidates(
        "unsloth/embeddinggemma-300m-qat-q8_0-unquantized"
    ) == [
        "unsloth/embeddinggemma-300m-qat-q8_0-unquantized-GGUF",
        "unsloth/embeddinggemma-300m-GGUF",
        "unsloth/embeddinggemma-300m-qat-q8_0-unquantized",
    ]


def test_the_resolved_repo_is_what_the_loader_opens(monkeypatch):
    """Other owners' conversions follow no naming rule, so they are stored, not re-derived."""
    import storage.studio_db as db

    store: dict = {}
    monkeypatch.setattr(
        db, "get_app_settings", lambda keys: {k: store[k] for k in keys if k in store}
    )
    monkeypatch.setattr(db, "upsert_app_settings", lambda s: store.update(s) or store)

    import utils.embedding_model_settings as ems
    from core.rag import config as rag_config

    ems._invalidate_cache()
    ems.set_rag_embedding_model(
        "unsloth/Qwen3-Embedding-4B", gguf_repo = "Qwen/Qwen3-Embedding-4B-GGUF"
    )
    assert rag_config.effective_gguf_repo() == "Qwen/Qwen3-Embedding-4B-GGUF"

    store[ems.EMBEDDING_GGUF_SETTING_KEY] = "Qwen/Qwen3-Embedding-4B-GGUF"
    ems._invalidate_cache()
    assert ems.get_stored_gguf_repo("unsloth/bge-m3") is None
    ems._invalidate_cache()


def test_the_chosen_backend_is_read_back_by_the_loader(monkeypatch):
    import storage.studio_db as db

    store: dict = {}
    monkeypatch.setattr(
        db, "get_app_settings", lambda keys: {k: store[k] for k in keys if k in store}
    )
    monkeypatch.setattr(db, "upsert_app_settings", lambda s: store.update(s) or store)

    import utils.embedding_model_settings as ems
    from core.rag import embeddings as rag_embeddings

    ems._invalidate_cache()
    ems.set_rag_embedding_model("unsloth/Qwen3-Embedding-8B", backend = "sentence-transformers")
    assert ems.get_stored_backend("unsloth/Qwen3-Embedding-8B") == "sentence-transformers"
    assert rag_embeddings._resolve_auto_for_model() == "sentence-transformers"

    store[ems.EMBEDDING_MODEL_SETTING_KEY] = "unsloth/bge-m3"
    store[ems.EMBEDDING_RESOLUTION_SETTING_KEY] = {
        "model": "unsloth/bge-m3",
        "gguf_repo": None,
        "backend": "llama-server",
    }
    ems._invalidate_cache()
    assert ems.get_stored_backend("unsloth/never-resolved") is None
    # the memo is keyed per model, so Qwen keeps its own earlier resolution
    assert ems.get_stored_backend("unsloth/Qwen3-Embedding-8B") == "sentence-transformers"
    ems._resolved_gguf_memo.clear()
    assert ems.get_stored_backend("unsloth/Qwen3-Embedding-8B") is None
    ems._invalidate_cache()


def test_the_token_is_a_header_not_a_query_parameter(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(
        settings, "_cached_embedding_gguf", lambda candidates, require_variant: None
    )
    seen: dict = {}

    def _plan(candidates, token):
        seen["token"] = token
        return candidates[0], ["model-F16.gguf"]

    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", _plan)
    monkeypatch.setattr(settings, "_hf_files_size", lambda repo, files, token: None)

    client.get(
        "/embedding-model/resolve",
        params = {"model": "acme/gated-embedder"},
        headers = {"X-Unsloth-HF-Token": "hf_secret"},
    )
    assert seen["token"] == "hf_secret"


def test_a_local_gguf_is_not_reported_as_a_ready_sentence_transformers_model(
    client, monkeypatch, tmp_path
):
    """Covers an explicit sentence-transformers setting; `auto` routes a local .gguf to llama-server."""
    gguf = tmp_path / "embed.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    assert settings._local_sentence_transformer_is_present(str(gguf)) is False
    folder = tmp_path / "st-model"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"ST")
    assert settings._local_sentence_transformer_is_present(str(folder)) is True

    body = _resolve(client, str(gguf)).json()
    assert body["cached"] is False
    assert "no checkpoint this backend can load" in body["error"]


def test_a_cached_gguf_only_repo_is_not_reported_as_a_ready_st_model(client, monkeypatch, tmp_path):
    """hf_cache_snapshot_is_loadable counts .gguf, which is wrong for ST."""
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model-Q8_0.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: True)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir", lambda m: snapshot)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir_for_repo", lambda m: snapshot)

    assert settings._cached_snapshot_has_st_weights("org/gguf-only") is False

    body = _resolve(client, "org/gguf-only").json()
    assert body["cached"] is False
    assert "no checkpoint this backend can load" in body["error"]

    (snapshot / "model.safetensors").write_bytes(b"ST")
    assert settings._cached_snapshot_has_st_weights("org/gguf-only") is True
    body = _resolve(client, "org/real-st").json()
    assert body["cached"] is True
    assert body["error"] is None


def test_a_cached_safetensors_model_is_selectable_offline(client, monkeypatch, tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"ST")
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_st_backend_available", lambda: True)
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda m: True)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", lambda c, t: None)
    monkeypatch.setattr(settings, "_search_hub_for_gguf", lambda m, t: None)
    monkeypatch.setattr(settings, "_cached_embedding_gguf", lambda c, require_variant = True: None)
    monkeypatch.setattr(settings, "_hf_snapshot_size", lambda repo, token: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: True)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir", lambda m: snapshot)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir_for_repo", lambda m: snapshot)

    assert settings._safetensors_plan("org/st-only", None) == ("org/st-only", ["model.safetensors"])

    body = _resolve(client, "org/st-only").json()
    assert body["backend"] == "sentence-transformers"
    assert body["download_repo"] == "org/st-only"
    assert body["cached"] is True
    assert body["error"] is None


def test_a_local_dir_without_weights_is_not_already_present(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    empty = tmp_path / "metadata-only"
    empty.mkdir()
    (empty / "modules.json").write_text("[]")
    (empty / "config.json").write_text("{}")
    assert settings._local_sentence_transformer_is_present(str(empty)) is False

    body = _resolve(client, str(empty)).json()
    assert body["cached"] is False
    assert "no checkpoint this backend can load" in body["error"]

    # modules.json must declare the subtree: the dir is judged by the layout it announces
    module = empty / "0_Transformer"
    module.mkdir()
    (module / "model.safetensors").write_bytes(b"ST")
    (empty / "modules.json").write_text('[{"idx": 0, "name": "0", "path": "0_Transformer"}]')
    assert settings._local_sentence_transformer_is_present(str(empty)) is True


def test_a_slashless_alias_resolves_under_the_sentence_transformers_namespace(client, monkeypatch):
    """A slashless name resolves under sentence-transformers/, as st_repo_id_candidates encodes."""
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    listed = []

    def _files(repo, token):
        listed.append(repo)
        return ["model.safetensors"] if repo == "sentence-transformers/all-MiniLM-L6-v2" else None

    monkeypatch.setattr(settings, "_st_weight_files", _files)
    monkeypatch.setattr(settings, "_hf_snapshot_size", lambda repo, token: 90_000_000)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    body = _resolve(client, "all-MiniLM-L6-v2").json()
    assert body["error"] is None
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert body["download_repo"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert listed == ["all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"]


def test_a_bare_checkpoint_file_is_not_a_local_sentence_transformer(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    bare = tmp_path / "model.safetensors"
    bare.write_bytes(b"ST")
    assert settings._local_sentence_transformer_is_present(str(bare)) is False

    body = _resolve(client, str(bare)).json()
    assert body["cached"] is False
    assert "no checkpoint this backend can load" in body["error"]


def test_a_tokenizer_bin_is_not_mistaken_for_a_checkpoint(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_is_loadable", lambda m: False)

    local = tmp_path / "partial"
    local.mkdir()
    (local / "modules.json").write_text("[]")
    (local / "tokenizer.bin").write_bytes(b"NOT WEIGHTS")
    assert settings._local_sentence_transformer_is_present(str(local)) is False

    body = _resolve(client, str(local)).json()
    assert body["cached"] is False
    assert "no checkpoint this backend can load" in body["error"]

    (local / "pytorch_model.bin").write_bytes(b"ST")
    assert settings._local_sentence_transformer_is_present(str(local)) is True


def test_the_cached_snapshot_probe_uses_the_same_filename_family(monkeypatch, tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer.bin").write_bytes(b"NOT WEIGHTS")
    import utils.utils as utils

    monkeypatch.setattr(utils, "hf_cache_snapshot_dir", lambda m: snapshot)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir_for_repo", lambda m: snapshot)
    assert settings._cached_snapshot_has_st_weights("org/partial") is False
    assert settings._cached_st_weight_names(snapshot) == []

    (snapshot / "model.safetensors").write_bytes(b"ST")
    assert settings._cached_snapshot_has_st_weights("org/partial") is True
    assert settings._cached_st_weight_names(snapshot) == ["model.safetensors"]


def test_a_cached_alias_names_the_namespace_it_is_filed_under(client, monkeypatch, tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"ST")
    import utils.utils as utils

    _snapshot_of = (
        lambda repo: snapshot if repo == "sentence-transformers/all-MiniLM-L6-v2" else None
    )
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir", _snapshot_of)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir_for_repo", _snapshot_of)
    monkeypatch.setattr(settings, "_st_backend_available", lambda: True)
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)

    assert utils.cached_st_source("all-MiniLM-L6-v2")[0] == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings._safetensors_plan("all-MiniLM-L6-v2", None) == (
        "sentence-transformers/all-MiniLM-L6-v2",
        ["model.safetensors"],
    )
    assert settings._safetensors_plan("org/uncached", None) is None


def test_a_stale_literal_cache_does_not_hide_a_complete_alias_snapshot(
    client, monkeypatch, tmp_path
):
    literal = tmp_path / "literal"
    literal.mkdir()
    (literal / "config.json").write_text("{}")
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "config.json").write_text("{}")
    (alias / "model.safetensors").write_bytes(b"ST")
    import utils.utils as utils

    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    _snapshot_of = (
        lambda repo: alias if repo == "sentence-transformers/all-MiniLM-L6-v2" else literal
    )
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir", _snapshot_of)
    monkeypatch.setattr(utils, "hf_cache_snapshot_dir_for_repo", _snapshot_of)
    monkeypatch.setattr(
        utils,
        "hf_cache_snapshot_is_loadable",
        lambda repo: repo == "sentence-transformers/all-MiniLM-L6-v2",
    )
    monkeypatch.setattr(settings, "_st_weight_files", lambda m, t: None)

    body = _resolve(client, "all-MiniLM-L6-v2").json()
    assert body["cached"] is True
    assert body["error"] is None


def test_a_remote_gguf_repo_is_served_by_llama_server_on_an_st_host(monkeypatch):
    from core.rag import embeddings as rag_embeddings
    import utils.embedding_model_settings as ems

    ems._resolved_gguf_memo.clear()
    ems._invalidate_cache()
    monkeypatch.setattr(rag_embeddings, "_resolve_auto", lambda: "sentence-transformers")
    # the forced save recorded no backend, as a failed plan does
    monkeypatch.setattr(ems, "get_stored_backend", lambda model: None)

    assert rag_embeddings._resolve_auto_for_model("unsloth/bge-m3-GGUF") == "llama-server"
    assert rag_embeddings._resolve_auto_for_model("unsloth/bge-m3") == "sentence-transformers"


def test_a_local_directory_named_gguf_is_still_a_sentence_transformers_model(monkeypatch, tmp_path):
    from core.rag import embeddings as rag_embeddings
    import utils.embedding_model_settings as ems

    local = tmp_path / "my-gguf"
    local.mkdir()
    (local / "model.safetensors").write_bytes(b"\x00")
    ems._resolved_gguf_memo.clear()
    ems._invalidate_cache()
    monkeypatch.setattr(rag_embeddings, "_resolve_auto", lambda: "sentence-transformers")
    monkeypatch.setattr(ems, "get_stored_backend", lambda model: None)

    assert rag_embeddings._resolve_auto_for_model(str(local)) == "sentence-transformers"


def test_a_gguf_only_model_is_refused_when_llama_server_is_missing(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: False)

    body = _resolve(client, "unsloth/bge-m3-GGUF").json()
    assert body["download_repo"] is None
    assert "no llama-server binary was found" in body["error"]


def test_a_safetensors_model_still_falls_back_when_llama_server_is_missing(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: False)
    monkeypatch.setattr(settings, "_resolves_as_local_gguf", lambda m: False)
    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", lambda *a, **k: None)
    monkeypatch.setattr(settings, "_search_hub_for_gguf", lambda *a, **k: None)
    monkeypatch.setattr(settings, "_cached_embedding_gguf", lambda *a, **k: None)
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda m: True)
    monkeypatch.setattr(
        settings, "_safetensors_plan", lambda m, t: ("org/st-only", ["model.safetensors"])
    )
    monkeypatch.setattr(settings, "_cached_snapshot_has_st_weights", lambda m: True)

    body = _resolve(client, "org/st-only").json()
    assert body["error"] is None
    assert body["backend"] == "sentence-transformers"


def test_a_cached_alias_is_verified_under_the_namespace_it_is_filed_under(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    monkeypatch.setattr(
        settings,
        "_cached_st_source",
        lambda m: ("sentence-transformers/all-MiniLM-L6-v2", Path("/snap")),
    )

    body = _resolve(client, "all-MiniLM-L6-v2").json()
    assert body["cached"] is True
    assert body["download_repo"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert body["error"] is None


def test_a_validated_backend_outranks_the_gguf_name_heuristic(monkeypatch):
    from core.rag import embeddings as rag_embeddings
    import utils.embedding_model_settings as ems

    ems._resolved_gguf_memo.clear()
    ems._invalidate_cache()
    monkeypatch.setattr(rag_embeddings, "_resolve_auto", lambda: "llama-server")
    monkeypatch.setattr(ems, "get_stored_backend", lambda model: "sentence-transformers")

    assert rag_embeddings._resolve_auto_for_model("org/torn-GGUF") == "sentence-transformers"
    monkeypatch.setattr(ems, "get_stored_backend", lambda model: None)
    assert rag_embeddings._resolve_auto_for_model("org/torn-GGUF") == "llama-server"


def test_a_torn_local_checkpoint_is_not_reported_as_present(client, monkeypatch, tmp_path):
    """One matching filename must not let half a shard family pass."""
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    torn = tmp_path / "half-copied"
    torn.mkdir()
    (torn / "config.json").write_text("{}")
    (torn / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "model-00001-of-00002.safetensors",'
        ' "b": "model-00002-of-00002.safetensors"}}'
    )
    (torn / "model-00001-of-00002.safetensors").write_bytes(b"ST")

    assert settings._local_sentence_transformer_is_present(str(torn)) is False

    (torn / "model-00002-of-00002.safetensors").write_bytes(b"ST")
    assert settings._local_sentence_transformer_is_present(str(torn)) is True


def test_a_declared_module_the_directory_lacks_is_not_present(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: False)
    partial = tmp_path / "missing-module"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    (partial / "model.safetensors").write_bytes(b"ST")
    (partial / "modules.json").write_text(
        '[{"idx": 0, "name": "0", "path": ""}, {"idx": 1, "name": "1", "path": "1_Pooling"}]'
    )

    assert settings._local_sentence_transformer_is_present(str(partial)) is False

    (partial / "1_Pooling").mkdir()
    assert settings._local_sentence_transformer_is_present(str(partial)) is True


def test_an_explicit_llama_policy_refuses_any_model_without_the_binary(client, monkeypatch):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: False)
    monkeypatch.setattr(settings, "_sentence_transformers_fallback_allowed", lambda model: False)
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no plan may be offered")),
    )

    body = _resolve(client, "org/embedder").json()
    assert body["download_repo"] is None
    assert "no llama-server binary was found" in body["error"]


def test_a_whole_segment_gguf_name_routes_to_llama_server(monkeypatch):
    from core.rag import embeddings as rag_embeddings
    import utils.embedding_model_settings as ems

    ems._resolved_gguf_memo.clear()
    ems._invalidate_cache()
    monkeypatch.setattr(rag_embeddings, "_resolve_auto", lambda: "sentence-transformers")
    monkeypatch.setattr(ems, "get_stored_backend", lambda model: None)

    for model in ("owner/GGUF-model", "owner/model-GGUF-Q8", "owner/model-GGUF"):
        assert rag_embeddings._resolve_auto_for_model(model) == "llama-server", model
    assert rag_embeddings._resolve_auto_for_model("owner/bigguf") == "sentence-transformers"


def test_a_model_on_disk_reports_the_size_of_its_file(monkeypatch, tmp_path):
    from core.rag.embed_llama_server import LlamaServerBackend

    path = tmp_path / "embed-F16.gguf"
    path.write_bytes(b"x" * 7)
    monkeypatch.setattr(
        LlamaServerBackend, "_resolve_cached_gguf", staticmethod(lambda repo, **_: str(path))
    )
    assert settings._cached_embedding_gguf_size("org/embed") == 7


def _hf_cache_with(monkeypatch, tmp_path, repo, files):
    """A real hub cache layout (refs/main -> snapshot) holding the given GGUF files."""
    import utils.embedding_model_settings as ems
    import utils.hf_cache_settings as hf_cache_settings

    snapshot = tmp_path / f"models--{repo.replace('/', '--')}" / "snapshots" / "rev1"
    for name, size in files.items():
        target = snapshot / name
        target.parent.mkdir(parents = True, exist_ok = True)
        target.write_bytes(b"\0" * size)
    (snapshot.parent.parent / "refs").mkdir(parents = True, exist_ok = True)
    (snapshot.parent.parent / "refs" / "main").write_text("rev1", encoding = "utf-8")
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(ems, "get_stored_gguf_repo", lambda model: None)
    monkeypatch.setattr(ems, "get_stored_gguf_files", lambda model: None)
    return snapshot


def _offline_hub(monkeypatch):
    def _unreachable(*args, **kwargs):  # pragma: no cover - the point of the tests
        raise AssertionError("a quant already on disk must not be listed against the hub")

    monkeypatch.setattr(settings, "_remote_embedding_gguf_plan", _unreachable)
    monkeypatch.setattr(settings, "_search_hub_for_gguf", _unreachable)


def test_a_downloaded_quant_counts_when_the_configured_variant_is_missing(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
    _hf_cache_with(
        monkeypatch,
        tmp_path,
        "Qwen/Qwen3-Embedding-8B-GGUF",
        {"Qwen3-Embedding-8B-Q4_K_M.gguf": 11},
    )
    _offline_hub(monkeypatch)

    body = _resolve(client, "Qwen/Qwen3-Embedding-8B-GGUF").json()
    assert body["error"] is None
    assert body["cached"] is True
    assert body["download_repo"] == "Qwen/Qwen3-Embedding-8B-GGUF"
    assert body["files"] == ["Qwen3-Embedding-8B-Q4_K_M.gguf"]
    assert body["size_bytes"] == 11

    saved = {}
    monkeypatch.setattr(
        settings, "set_rag_embedding_model", lambda model, **fields: saved.update(fields)
    )
    response = client.put(
        "/embedding-model", json = {"embedding_model": "Qwen/Qwen3-Embedding-8B-GGUF"}
    )
    assert response.status_code == 200
    assert saved["gguf_files"] == ["Qwen3-Embedding-8B-Q4_K_M.gguf"]
    assert saved["download_pending"] is False


def test_the_configured_variant_wins_when_several_quants_are_on_disk(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
    _hf_cache_with(
        monkeypatch,
        tmp_path,
        "acme/embed-GGUF",
        {"embed-Q8.gguf": 5, "embed-F16.gguf": 9},
    )
    _offline_hub(monkeypatch)

    body = _resolve(client, "acme/embed").json()
    assert body["cached"] is True
    # Unnamed, so saving it does not outrank a RAG_EMBED_GGUF_VARIANT set later.
    assert body["files"] is None
    assert body["size_bytes"] == 9


def test_the_quant_saved_for_the_model_wins_over_the_configured_variant(
    client, monkeypatch, tmp_path
):
    import utils.embedding_model_settings as ems

    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
    _hf_cache_with(
        monkeypatch,
        tmp_path,
        "acme/embed-GGUF",
        {"Q4_K_M/embed-Q4_K_M.gguf": 5, "embed-F16.gguf": 9},
    )
    monkeypatch.setattr(ems, "get_stored_gguf_repo", lambda model: "acme/embed-GGUF")
    monkeypatch.setattr(ems, "get_stored_gguf_files", lambda model: ["Q4_K_M/embed-Q4_K_M.gguf"])
    _offline_hub(monkeypatch)

    body = _resolve(client, "acme/embed").json()
    assert body["cached"] is True
    assert body["files"] == ["Q4_K_M/embed-Q4_K_M.gguf"]
    assert body["size_bytes"] == 5


@pytest.mark.parametrize("pending", [False, True])
def test_the_saved_model_reports_the_quant_its_loader_would_open(
    client, monkeypatch, tmp_path, pending
):
    """With its F16 deleted the loader fetches F16 again, unless the download is still pending."""
    from core.rag import config as rag_config
    from core.rag.embed_llama_server import LlamaServerBackend
    import utils.embedding_model_settings as ems

    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
    _hf_cache_with(monkeypatch, tmp_path, "acme/embed-GGUF", {"embed-Q4_K_M.gguf": 5})
    monkeypatch.setattr(ems, "get_stored_gguf_repo", lambda model: "acme/embed-GGUF")
    monkeypatch.setattr(ems, "get_stored_gguf_files", lambda model: ["embed-F16.gguf"])
    monkeypatch.setattr(ems, "get_stored_download_pending", lambda model: pending)
    monkeypatch.setattr(rag_config, "effective_embedding_model", lambda: "acme/embed")
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["embed-F16.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda *a: 20)
    monkeypatch.setattr(
        LlamaServerBackend, "_resolve_uncached_model_path", lambda *a: "fetched/embed-F16.gguf"
    )

    body = _resolve(client, "acme/embed").json()
    assert body["cached"] is pending
    opened = LlamaServerBackend()._resolve_model_path("acme/embed")
    assert body["files"] == [Path(opened).name]


def test_a_split_quant_counts_only_with_every_shard(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
    snapshot = _hf_cache_with(
        monkeypatch,
        tmp_path,
        "acme/embed-GGUF",
        {"embed-Q8_0-00001-of-00002.gguf": 3},
    )
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["embed-F16.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda *a: 20)

    body = _resolve(client, "acme/embed").json()
    assert body["cached"] is False
    assert body["files"] == ["embed-F16.gguf"]

    (snapshot / "embed-Q8_0-00002-of-00002.gguf").write_bytes(b"\0" * 4)
    body = _resolve(client, "acme/embed").json()
    assert body["cached"] is True
    assert body["files"] == ["embed-Q8_0-00001-of-00002.gguf", "embed-Q8_0-00002-of-00002.gguf"]
    assert body["size_bytes"] == 7


@pytest.mark.parametrize("repo", ["acme/embed-GGUF", "unsloth/embeddinggemma-300m-GGUF"])
def test_a_strict_variant_still_offers_its_own_download(client, monkeypatch, tmp_path, repo):
    from core.rag import config as rag_config
    import utils.embedding_model_settings as ems

    monkeypatch.setattr(settings, "_llama_backend_active", lambda *_: True)
    monkeypatch.setattr(settings, "_llama_runtime_available", lambda: True)
    if repo == "acme/embed-GGUF":
        monkeypatch.setenv("RAG_EMBED_GGUF_VARIANT", "Q8_0")
        monkeypatch.setattr(rag_config, "EMBED_GGUF_VARIANT", "Q8_0")
        on_disk = "embed-Q4_K_M.gguf"
    else:
        monkeypatch.delenv("RAG_EMBED_GGUF_VARIANT", raising = False)
        on_disk = "embeddinggemma-300M-F16.gguf"
    _hf_cache_with(monkeypatch, tmp_path, repo, {on_disk: 5})
    monkeypatch.setattr(ems, "get_stored_gguf_repo", lambda model: repo)
    monkeypatch.setattr(ems, "get_stored_gguf_files", lambda model: [on_disk])
    monkeypatch.setattr(
        settings,
        "_remote_embedding_gguf_plan",
        lambda candidates, token: (candidates[0], ["wanted-Q8_0.gguf"]),
    )
    monkeypatch.setattr(settings, "_hf_files_size", lambda *a: 20)

    body = _resolve(client, repo).json()
    assert body["cached"] is False
    assert body["files"] == ["wanted-Q8_0.gguf"]
