# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The ModelScope adapter answers the Hub routes huggingface_hub and the browser use."""

from __future__ import annotations

from pathlib import Path
import sys
import types as _types

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hub.modelscope import upstream
from hub.modelscope.router import build_router

SHA = "a" * 40
TAG = "b" * 40
GONE = "f" * 40


def _pkt(line: str) -> bytes:
    return f"{len(line) + 4:04x}".encode() + line.encode()


REFS = (
    _pkt("# service=git-upload-pack\n")
    + b"0000"
    + _pkt(f"{SHA} HEAD\0multi_ack\n")
    + _pkt(f"{SHA} refs/heads/master\n")
    + _pkt(f"{TAG} refs/tags/v1\n")
    + b"0000"
)
MODEL_FILES = [
    {"Path": "config.json", "Size": 659, "Sha256": "c" * 64, "IsLFS": False},
    {"Path": "model.safetensors", "Size": 1000, "Sha256": "d" * 64, "IsLFS": True},
    {"Path": "sub", "Type": "tree"},
    {"Path": "sub/tokenizer.json", "Size": 5, "Sha256": "e" * 64, "IsLFS": False},
]
DATASET_FILES = [
    {"Path": "dataset_infos.json", "Size": 9, "Sha256": "f" * 64, "IsLFS": False},
    {"Path": "data.jsonl", "Size": 90, "Sha256": "9" * 64, "IsLFS": False},
]
ITEM = {
    "id": "Qwen/Tiny",
    "downloads": 7,
    "likes": 2,
    "params": 494032768,
    "last_modified": "2025-02-26T18:24:53Z",
    "tags": [
        "model_type:qwen2",
        "library:transformer",
        "library:safetensors",
        "task:text-generation",
    ],
    "tasks": ["text-generation"],
}


def _upstream(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path in ("/Qwen/Tiny.git/info/refs", "/datasets/org/ds.git/info/refs"):
        return httpx.Response(200, content = REFS)
    if path.endswith(".git/info/refs"):
        return httpx.Response(500 if "boom" in path else 404)
    if request.url.params.get("Revision") == GONE:
        return httpx.Response(404)
    if path == "/api/v1/models/Qwen/Tiny/repo/files":
        return httpx.Response(200, json = {"Data": {"Files": MODEL_FILES}})
    if path == "/api/v1/datasets/org/ds/repo/tree":
        return httpx.Response(200, json = {"Data": {"Files": DATASET_FILES}})
    if path == "/openapi/v1/models/Qwen/Tiny":
        return httpx.Response(200, json = {"data": ITEM})
    if path == f"/models/Qwen/Tiny/resolve/{SHA}/config.json":
        return httpx.Response(200, content = b'{"model_type": "qwen2"}')
    if path == "/openapi/v1/models":
        return httpx.Response(200, json = {"data": {"models": [ITEM], "total_count": 120}})
    return httpx.Response(404)


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.setattr(upstream, "transport", httpx.MockTransport(_upstream))
    monkeypatch.setattr(upstream, "_clients", upstream.weakref.WeakKeyDictionary())
    upstream._cache.clear()
    app = FastAPI()
    app.include_router(build_router(browser = False))
    return TestClient(app, follow_redirects = False)


def test_search_answers_in_hub_shape_with_absolute_paging(hub):
    response = hub.get("/api/models", params = {"search": "tiny", "sort": "downloads"})
    [entry] = response.json()
    assert entry["id"] == "Qwen/Tiny" and entry["lastModified"] == "2025-02-26T18:24:53Z"
    assert entry["library_name"] == "transformers" and entry["pipeline_tag"] == "text-generation"
    assert entry["safetensors"]["total"] == 494032768 and entry["config"] == {"model_type": "qwen2"}
    assert response.headers["link"] == (
        '<http://testserver/api/models?search=tiny&sort=downloads&p=2>; rel="next"'
    )
    assert hub.get("/api/models", params = {"filter": "gguf"}).json() == []
    assert len(hub.get("/api/models", params = {"pipeline_tag": "Text-Generation"}).json()) == 1
    assert hub.get("/api/models", params = {"pipeline_tag": "image-classification"}).json() == []


def test_newest_first_re_sorts_a_last_modified_window_by_creation(hub, monkeypatch):
    # A re-upload of an old repo leads last_modified; created_at puts the new repo first.
    pages = {
        1: [
            {
                "id": "unsloth/Old-GGUF",
                "created_at": "2025-01-01T00:00:00Z",
                "last_modified": "2026-12-08T00:00:00Z",
            },
            {
                "id": "unsloth/Mid-GGUF",
                "created_at": "2026-11-01T00:00:00Z",
                "last_modified": "2026-12-07T00:00:00Z",
            },
        ],
        2: [
            {
                "id": "unsloth/New-GGUF",
                "created_at": "2026-12-06T00:00:00Z",
                "last_modified": "2026-12-06T00:00:00Z",
            }
        ],
        3: [
            {
                "id": "unsloth/A-GGUF",
                "created_at": "2024-03-01T00:00:00Z",
                "last_modified": "2026-12-05T00:00:00Z",
            }
        ],
        4: [
            {
                "id": "unsloth/B-GGUF",
                "created_at": "2024-02-01T00:00:00Z",
                "last_modified": "2026-12-04T00:00:00Z",
            }
        ],
        6: [
            {
                "id": "unsloth/Tail-GGUF",
                "created_at": "2024-01-01T00:00:00Z",
                "last_modified": "2024-01-01T00:00:00Z",
            }
        ],
    }
    calls = []

    async def search(kind, query, author, sort, page):
        calls.append((sort, page))
        return pages.get(page, []), 50 * 6

    monkeypatch.setattr(upstream, "search", search)
    response = hub.get("/api/models", params = {"author": "unsloth", "sort": "createdAt"})
    assert [e["id"] for e in response.json()] == [
        "unsloth/New-GGUF",
        "unsloth/Mid-GGUF",
        "unsloth/Old-GGUF",
        "unsloth/A-GGUF",
        "unsloth/B-GGUF",
    ]
    assert calls == [("last_modified", page) for page in (1, 2, 3, 4)]
    assert "p=5" in response.headers["link"]
    calls.clear()
    assert [
        e["id"] for e in hub.get("/api/models", params = {"sort": "createdAt", "p": "6"}).json()
    ] == ["unsloth/Tail-GGUF"]
    assert calls == [("last_modified", 6)]


def test_info_names_the_commit_and_files(hub):
    body = hub.get("/api/models/Qwen/Tiny").json()
    assert body["sha"] == SHA
    assert {
        "rfilename": "model.safetensors",
        "size": 1000,
        "blobId": "d" * 64,
        "lfs": {"sha256": "d" * 64, "size": 1000, "pointerSize": 134},
    } in body["siblings"]
    assert hub.get("/api/models/Qwen/Tiny/revision/v1").json()["sha"] == TAG
    for path, code in [
        ("/api/models/Qwen/Tiny/revision/nope", "RevisionNotFound"),
        ("/api/models/no/one", "RepoNotFound"),
        ("/api/models/no/one/auth-check", "RepoNotFound"),
    ]:
        response = hub.get(path)
        assert (response.status_code, response.headers.get("x-error-code")) == (404, code)


def test_resolve_describes_then_redirects_to_the_pinned_file(hub):
    head = hub.head("/Qwen/Tiny/resolve/main/model.safetensors")
    assert head.headers["x-repo-commit"] == SHA
    assert (
        head.headers["location"]
        == f"https://www.modelscope.cn/models/Qwen/Tiny/resolve/{SHA}/model.safetensors"
    )
    assert (
        head.headers["x-linked-etag"] == f'"{"d" * 64}"' and head.headers["x-linked-size"] == "1000"
    )
    get = hub.get("/Qwen/Tiny/resolve/main/sub/tokenizer.json")
    assert get.status_code == 302
    assert (
        get.headers["location"]
        == f"https://www.modelscope.cn/models/Qwen/Tiny/resolve/{SHA}/sub/tokenizer.json"
    )
    missing = hub.head("/Qwen/Tiny/resolve/main/nope.json")
    assert (missing.status_code, missing.headers["x-error-code"]) == (404, "EntryNotFound")


def test_browser_resolve_relays_to_a_session_and_redirects_anyone_else(hub, monkeypatch):
    import hub.modelscope.router as router

    seen = []
    monkeypatch.setattr(
        upstream,
        "transport",
        httpx.MockTransport(lambda request: seen.append(request) or _upstream(request)),
    )
    signed_in = False

    async def session(_request) -> bool:
        return signed_in

    monkeypatch.setattr(router, "signed_in", session)
    app = FastAPI()
    app.include_router(build_router(browser = True))
    browser = TestClient(app, follow_redirects = False)
    response = browser.get("/datasets/org/ds/resolve/main/img/a.png")
    assert (
        response.headers["location"]
        == "https://www.modelscope.cn/datasets/org/ds/resolve/master/img/a.png"
    )
    assert seen == []
    assert (
        browser.get(
            "/Qwen/Tiny/resolve/main/config.json", headers = {"Authorization": "Bearer stale"}
        ).status_code
        == 401
    )
    signed_in = True
    relayed = browser.get("/Qwen/Tiny/resolve/main/config.json")
    assert (relayed.status_code, relayed.json()) == (200, {"model_type": "qwen2"})
    assert relayed.headers["x-repo-commit"] == SHA


def test_tree_and_paths_info_walk_the_listing(hub):
    top = hub.get(f"/api/models/Qwen/Tiny/tree/{SHA}").json()
    assert [(e["path"], e["type"]) for e in top] == [
        ("config.json", "file"),
        ("model.safetensors", "file"),
        ("sub", "directory"),
    ]
    assert "sub/tokenizer.json" in [
        e["path"] for e in hub.get("/api/models/Qwen/Tiny/tree/main?recursive=1").json()
    ]
    found = hub.post(
        "/api/models/Qwen/Tiny/paths-info/main", data = {"paths": ["config.json", "sub", "nope"]}
    )
    assert [e["path"] for e in found.json()] == ["config.json", "sub"]


def test_modelscope_dataset_metadata_is_hidden_from_datasets(hub):
    assert [e["path"] for e in hub.get("/api/datasets/org/ds/tree/main").json()] == ["data.jsonl"]
    assert hub.head("/datasets/org/ds/resolve/main/dataset_infos.json").status_code == 404
    assert hub.head("/datasets/org/ds/resolve/main/data.jsonl").status_code == 302


def test_an_aliased_repo_is_served_under_its_hugging_face_id(hub, monkeypatch):
    assert upstream.upstream_id("dataset", "OpenAI/GSM8K") == "AI-ModelScope/gsm8k"
    assert upstream.upstream_id("dataset", "Rowan/hellaswag") == "evalscope/hellaswag"
    monkeypatch.setattr(
        upstream,
        "_ALIAS_INDEX",
        {"model": {"hf/tiny": "Qwen/Tiny"}, "dataset": {"hf/ds": "org/ds"}},
    )
    body = hub.get("/api/models/HF/Tiny").json()
    assert (body["id"], body["sha"], len(body["siblings"])) == ("HF/Tiny", SHA, 3)
    location = hub.head("/HF/Tiny/resolve/main/config.json").headers["location"]
    assert location == f"https://www.modelscope.cn/models/Qwen/Tiny/resolve/{SHA}/config.json"
    assert hub.get("/HF/Tiny").headers["location"] == "https://www.modelscope.cn/models/Qwen/Tiny"
    assert [e["path"] for e in hub.get("/api/datasets/hf/ds/tree/main").json()] == ["data.jsonl"]
    assert (
        hub.get("/datasets/hf/ds").headers["location"]
        == "https://www.modelscope.cn/datasets/org/ds"
    )


def test_an_org_alias_maps_its_models_except_aliased_and_kept_ones(hub, monkeypatch):
    assert upstream.upstream_id("model", "ZAI-ORG/New-Model") == "ZhipuAI/New-Model"
    assert upstream.upstream_id("dataset", "nvidia/New-Set") == "nvidia/New-Set"
    assert upstream.upstream_id("model", "zai-org/cogvlm-chat-hf") == "zai-org/cogvlm-chat-hf"
    assert upstream.upstream_id("model", "tencent/Hy3-preview") == "Tencent-Hunyuan/Hy3-preview"
    assert upstream.upstream_id("model", "zai-org") == "zai-org"
    links = upstream.page_links()
    assert links["orgs"]["zai-org"] == "ZhipuAI"
    assert links["aliases"]["model"]["zai-org/cogvlm-chat-hf"] == "zai-org/cogvlm-chat-hf"
    monkeypatch.setattr(upstream, "_ORG_INDEX", {"hf": "Qwen"})
    body = hub.get("/api/models/HF/Tiny").json()
    assert (body["id"], body["sha"]) == ("HF/Tiny", SHA)
    assert hub.get("/HF/Tiny").headers["location"] == "https://www.modelscope.cn/models/Qwen/Tiny"


def test_a_listed_hugging_face_pin_is_served_from_the_matching_modelscope_commit(hub, monkeypatch):
    dac = ("model", "ibm-research/DAC.speech.v1.0", "1ea7f64cd0678415e2d8c32d67b190722cb9b149")
    assert upstream.upstream_commit(*dac) == "3268c083add6c07ae3c4a36650863eb2c3bb6717"
    monkeypatch.setattr(upstream, "_PINNED_COMMITS", {("model", "qwen/tiny", "c" * 40): SHA})
    head = hub.head(f"/Qwen/Tiny/resolve/{'C' * 40}/config.json")
    assert head.headers["x-repo-commit"] == "c" * 40
    assert head.headers["location"].endswith(f"/Qwen/Tiny/resolve/{SHA}/config.json")
    assert hub.get(f"/api/models/Qwen/Tiny/revision/{'c' * 40}").json()["sha"] == "c" * 40
    assert upstream.branch_url("model", "Qwen/Tiny", "c" * 40, "a").endswith(f"/{SHA}/a")
    assert upstream.upstream_commit("model", "Qwen/Tiny", "D" * 40) == "d" * 40


def test_every_error_reader_names_a_repo_missing_on_modelscope(hub, monkeypatch):
    from datasets.exceptions import DatasetNotFoundError
    from huggingface_hub.errors import RepositoryNotFoundError
    from huggingface_hub.utils import _http as hf_http, hf_raise_for_status
    from hub.utils import download_registry
    from hub.utils.hf_errors import modelscope_missing, not_on_modelscope
    from utils.utils import format_error_message

    sentence = not_on_modelscope("o/tiny.en-GGUF")
    answer = hub.get("/api/models/o/tiny.en-GGUF")
    response = hf_http.httpx.Response(
        answer.status_code,
        headers = answer.headers,
        content = answer.content,
        request = hf_http.httpx.Request("GET", str(answer.url)),
    )
    missing = pytest.raises(RepositoryNotFoundError, hf_raise_for_status, response)
    wrapped = RuntimeError("load failed")
    wrapped.__cause__, wrapped.__context__ = Exception("unrelated"), missing.value
    assert modelscope_missing(wrapped) == sentence
    wrapped.__cause__, wrapped.__context__ = missing.value, None
    assert format_error_message(wrapped, "unsloth/orpheus-3b-0.1-ft") == sentence
    assert download_registry.humanize_worker_error(f"Error: {missing.value}") == sentence
    lost = DatasetNotFoundError("Dataset 'org/ds' doesn't exist on the Hub")
    monkeypatch.delenv("UNSLOTH_STUDIO_HUB_SOURCE", raising = False)
    assert modelscope_missing(lost, "org/ds") is None
    monkeypatch.setenv("UNSLOTH_STUDIO_HUB_SOURCE", "modelscope")
    assert modelscope_missing(lost, "org/ds") == not_on_modelscope("org/ds")


def test_a_commit_modelscope_lacks_is_a_missing_revision_not_a_missing_repo(hub):
    from huggingface_hub.errors import RevisionNotFoundError
    from huggingface_hub.utils import _http as hf_http, hf_raise_for_status
    from hub.utils.hf_errors import modelscope_missing

    for path in (
        f"/Qwen/Tiny/resolve/{GONE}/config.json",
        f"/api/models/Qwen/Tiny/revision/{GONE}",
        f"/api/datasets/org/ds/tree/{GONE}",
    ):
        answer = hub.head(path) if "/resolve/" in path else hub.get(path)
        assert (answer.status_code, answer.headers["x-error-code"]) == (404, "RevisionNotFound")
    response = hf_http.httpx.Response(
        answer.status_code,
        headers = answer.headers,
        content = answer.content,
        request = hf_http.httpx.Request("GET", str(answer.url)),
    )
    missing = pytest.raises(RevisionNotFoundError, hf_raise_for_status, response)
    assert modelscope_missing(missing.value) is None
    gone = hub.get(f"/api/models/no/one/revision/{GONE}")
    assert (gone.status_code, gone.headers["x-error-code"]) == (404, "RepoNotFound")


def test_every_decision_gguf_pin_has_its_modelscope_commit():
    from core.systemone.catalog import GGUF_COMPANIONS
    for name, companion in GGUF_COMPANIONS.items():
        mapped = upstream.upstream_commit("model", companion.repo, companion.revision)
        assert mapped != companion.revision, f"{name}: add its ModelScope commit to _PINNED_COMMITS"


def test_writes_bad_ids_and_upstream_failures(hub):
    assert hub.post("/api/repos/create", json = {}).status_code == 403
    assert hub.get("/api/models/a/b..c").status_code == 400
    assert hub.get("/Qwen/Tiny/resolve/main/sub/%2E%2E/config.json").status_code == 400
    assert hub.get("/api/models/boom/repo/auth-check").status_code == 502


def test_cache_gate_asks_hugging_face_while_modelscope_serves(monkeypatch):
    import huggingface_hub.utils as hf_utils
    from hub.modelscope.router import internal_endpoint
    from hub.utils import hf_tokens
    from utils import hub_settings

    asked = []

    class Session:
        def get(self, url, **_k):
            asked.append(url)
            return hf_http_response(401, url)

    def hf_http_response(status, url):
        return httpx.Response(status, request = httpx.Request("GET", url))

    monkeypatch.setattr(hf_utils, "get_session", lambda: Session())
    monkeypatch.setattr(hub_settings, "hugging_face_endpoint", lambda: "https://hf.example")
    monkeypatch.setenv("HF_ENDPOINT", internal_endpoint())
    monkeypatch.setenv(hub_settings.SOURCE_ENV, hub_settings.MODELSCOPE)
    refused = hf_tokens.cached_read_refused(
        "hf_junk", repo_id = "victim/secret-model", is_cached = lambda: True
    )
    assert refused is True
    assert asked and all(url.startswith("https://hf.example/api/") for url in asked)


def test_a_dataset_tree_past_the_page_cap_is_an_error_not_a_truncated_listing(hub, monkeypatch):
    import asyncio

    monkeypatch.setattr(upstream, "_TREE_MAX_PAGES", 2)
    monkeypatch.setattr(upstream, "_TREE_PAGE", len(DATASET_FILES))
    with pytest.raises(upstream.UpstreamError):
        asyncio.run(upstream._file_entries("dataset", "org/ds", SHA))
    monkeypatch.setattr(upstream, "_TREE_PAGE", len(DATASET_FILES) + 1)
    assert asyncio.run(upstream._file_entries("dataset", "org/ds", SHA)) == DATASET_FILES
