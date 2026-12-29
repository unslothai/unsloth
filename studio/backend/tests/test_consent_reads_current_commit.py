# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextvars
import hashlib
import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

import huggingface_hub.constants as hf_constants
import huggingface_hub.file_download as file_download
import huggingface_hub.hf_api as hf_api
import huggingface_hub.utils as hf_utils
from utils import hf_cache_settings
from utils.models import model_config
from utils.security import consent
from utils.security import remote_code_scan as rcs

PLAIN = json.dumps({"model_type": "llama"})
CODE = json.dumps({"model_type": "x", "auto_map": {"AutoModel": "modeling_x.M"}})
NESTED = json.dumps({"model_type": "x", "text_config": {"auto_map": {"AutoModel": "modeling_x.M"}}})
RIGHTS = "Bearer hf_rights"

TEXT = {"config.json": PLAIN, "tokenizer_config.json": "{}", "model.safetensors": "w"}
VISION = {**TEXT, "preprocessor_config.json": "{}", "video_preprocessor_config.json": "{}"}
LORA = {
    "adapter_config.json": json.dumps({"base_model_name_or_path": "org/text"}),
    "adapter_model.safetensors": "w",
    "tokenizer_config.json": "{}",
}
GGUF = {"README.md": "x", "model-Q4_K_M.gguf": "w", "model-Q8_0.gguf": "w"}


# huggingface_hub 0.36 reads the offline flag only when it opens a session.
_new_sessions = getattr(hf_utils, "reset_sessions", lambda: None)


def _go_offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    _new_sessions()


class _Hub:
    def __init__(self):
        self.repos: dict[str, dict[str, str]] = {}
        self.gated: set[str] = set()
        self.private: set[str] = set()
        self.api_status = 200
        self.names_commit = True
        self.before_answer = lambda _number: None
        self.padding: list[str] = []
        self.asked: list[tuple[str, str, str]] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def answer(
                self,
                status,
                body = b"",
                **headers,
            ):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self):
                path = unquote(urlsplit(self.path).path)
                auth = self.headers.get("Authorization") or ""
                is_file = "/resolve/" in path
                if is_file or path.startswith("/api/models/"):
                    hub.asked.append((self.command, path, auth))
                    hub.before_answer(len(hub.asked))
                repo = path.partition("/resolve/")[0].strip("/") if is_file else path[12:]
                files = hub.repos.get(repo)
                if files is None or (repo in hub.private and auth != RIGHTS):
                    return self.answer(404, X_Error_Code = "RepoNotFound")
                commit = hub.commit(repo)
                named = {"X_Repo_Commit": commit} if hub.names_commit else {}
                if not is_file:
                    if hub.api_status != 200:
                        return self.answer(hub.api_status)
                    listing = {
                        "id": repo,
                        "sha": commit,
                        "private": repo in hub.private,
                        "gated": "manual" if repo in hub.gated else False,
                        "siblings": [
                            {"rfilename": name} for name in (hub.padding + sorted(files))[:100_000]
                        ],
                    }
                    return self.answer(
                        200, json.dumps(listing).encode(), Content_Type = "application/json"
                    )
                if repo in hub.gated and auth != RIGHTS:
                    return self.answer(401, X_Error_Code = "GatedRepo")
                name = path.partition("/resolve/")[2].partition("/")[2]
                if name not in files:
                    return self.answer(404, X_Error_Code = "EntryNotFound", **named)
                body = files[name].encode()
                etag = f'"{hashlib.sha1(body).hexdigest()}"'
                self.answer(200, body, ETag = etag, **named)

            do_HEAD = do_GET

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target = self.server.serve_forever, daemon = True).start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"

    def commit(self, repo):
        return hashlib.sha1(json.dumps(self.repos[repo], sort_keys = True).encode()).hexdigest()

    def requests(self, run):
        del self.asked[:]
        result = run()
        return result, list(self.asked)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    fake = _Hub()
    cache = str(tmp_path / "hub")
    monkeypatch.setitem(hf_cache_settings._EXPLICIT_CACHE_ENV, "HF_HUB_CACHE", cache)
    monkeypatch.setenv("HF_HUB_CACHE", cache)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", cache)
    monkeypatch.setenv("HF_ENDPOINT", fake.endpoint)
    monkeypatch.setattr(hf_constants, "ENDPOINT", fake.endpoint)
    monkeypatch.setattr(hf_api.api, "endpoint", fake.endpoint)
    template = fake.endpoint + "/{repo_id}/resolve/{revision}/{filename}"
    # huggingface_hub 0.36 binds the template in file_download, too.
    for module in (hf_constants, file_download):
        monkeypatch.setattr(module, "HUGGINGFACE_CO_URL_TEMPLATE", template, raising = False)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(hf_constants, "HF_TOKEN_PATH", str(tmp_path / "no-token"))
    fake.cache = Path(cache)
    yield fake
    _new_sessions()
    fake.server.shutdown()
    fake.server.server_close()


def _publish(
    hub,
    repo,
    files,
    *,
    on_disk = True,
):
    hub.repos[repo] = dict(files)
    if on_disk:
        folder = hub.cache / f"models--{repo.replace('/', '--')}"
        snapshot = folder / "snapshots" / hub.commit(repo)
        for name, text in files.items():
            (snapshot / name).parent.mkdir(parents = True, exist_ok = True)
            (snapshot / name).write_text(text, encoding = "utf-8")
        (folder / "refs").mkdir(exist_ok = True)
        (folder / "refs" / "main").write_text(hub.commit(repo), encoding = "utf-8")
        return snapshot


def _verdict(
    repo,
    token = None,
    **kwargs,
):
    return consent._config_has_auto_map(repo, token, **kwargs)


def _verdict_file_by_file(repo, token = None):
    declared = False
    names = list(rcs.remote_code_config_paths())
    for name in names:
        try:
            path = rcs.hub_config_path(repo, name, token)
        except Exception:
            return None
        if path is not None:
            config = json.loads(Path(path).read_text(encoding = "utf-8"))
            declared = declared or rcs.config_declares_auto_map(config)
            names.extend(rcs.versioned_config_paths(name, config))
    return declared


def _files(asked):
    return [path.rpartition("/")[2] for _method, path, _auth in asked]


def _in_one_request(run):
    def request():
        model_config.keep_commit_listings()
        run()

    contextvars.copy_context().run(request)


@pytest.mark.parametrize(
    "files, absent",
    [(TEXT, 3), (VISION, 1), (LORA, 4), (GGUF, 5)],
    ids = ["text", "vision", "lora", "gguf"],
)
def test_a_repo_on_disk_costs_one_question_and_one_per_absent_file(hub, files, absent):
    _publish(hub, "org/repo", files)
    verdict, asked = hub.requests(lambda: _verdict("org/repo"))
    assert verdict is False
    assert _files(asked)[0] == "config.json"
    assert len(asked) == absent + ("config.json" in files)
    assert not [path for _m, path, _a in asked if path.startswith("/api/")]


@pytest.mark.parametrize(
    "files", [TEXT, VISION, LORA, GGUF], ids = ["text", "vision", "lora", "gguf"]
)
def test_the_listing_of_the_same_request_answers_for_absent_files(hub, files):
    _publish(hub, "org/repo", files)

    def run():
        model_config._hub_model_info("org/repo")
        verdict, asked = hub.requests(lambda: _verdict("org/repo"))
        assert verdict is False
        assert asked == [("HEAD", "/org/repo/resolve/main/config.json", "")]

    _in_one_request(run)


def test_a_listing_is_kept_for_its_commit_its_credential_and_its_request_only(hub):
    _publish(hub, "org/repo", TEXT)
    commit = hub.commit("org/repo")

    def run():
        model_config._hub_model_info("org/repo", "hf_a")
        assert model_config.commit_listing("org/repo", "hf_a", commit) == set(TEXT)
        assert model_config.commit_listing("org/repo", "hf_b", commit) is None
        assert model_config.commit_listing("org/repo", None, commit) is None
        assert model_config.commit_listing("org/repo", "hf_a", "f" * 40) is None
        model_config.keep_commit_listings()
        assert model_config.commit_listing("org/repo", "hf_a", commit) is None

    _in_one_request(run)
    model_config._hub_model_info("org/repo", "hf_a")
    assert model_config.commit_listing("org/repo", "hf_a", commit) is None


def test_the_scan_route_asks_once_for_all_its_passes(hub):
    _publish(hub, "org/repo", TEXT)

    def passes():
        with rcs.shared_config_reads():
            return rcs.external_auto_map_repos("org/repo"), _verdict("org/repo")

    result, asked = hub.requests(passes)
    assert result == (set(), False)
    assert len(asked) == 4


@pytest.mark.parametrize("on_disk", [True, False], ids = ["older_copy", "nothing"])
def test_a_repo_not_on_disk_never_costs_more_than_before(hub, on_disk):
    counts = []
    for check in (_verdict, _verdict_file_by_file):
        shutil.rmtree(hub.cache, ignore_errors = True)
        _publish(hub, "org/repo", TEXT, on_disk = on_disk)
        hub.repos["org/repo"]["config.json"] = CODE
        verdict, asked = hub.requests(lambda check = check: check("org/repo"))
        assert verdict is True
        counts.append(len(asked))
    assert counts[0] <= counts[1]


@pytest.mark.parametrize(
    "config, verdict",
    [(PLAIN, False), (CODE, True), (NESTED, True)],
    ids = ["none", "root", "nested"],
)
def test_the_verdict_of_a_config(hub, config, verdict):
    _publish(hub, "org/repo", {**TEXT, "config.json": config})
    assert _verdict("org/repo") is _verdict_file_by_file("org/repo") is verdict


@pytest.mark.parametrize("name", rcs.REMOTE_CODE_CONFIG_FILES)
def test_code_named_by_any_config_is_found(hub, name):
    _publish(hub, "org/repo", {**TEXT, name: CODE})
    assert _verdict("org/repo") is True


def test_a_versioned_config_and_a_subfolder_are_followed(hub):
    root = json.dumps({"configuration_files": ["config.4.0.0.json"]})
    _publish(hub, "org/versioned", {**TEXT, "config.json": root, "config.4.0.0.json": CODE})
    assert _verdict("org/versioned") is True
    _publish(hub, "org/nested", {**TEXT, "LLM/config.json": CODE})
    assert _verdict("org/nested") is False
    assert _verdict("org/nested", load_subdirs = ("LLM",)) is True


def test_code_added_by_a_newer_commit_is_found(hub):
    _publish(hub, "org/repo", TEXT)
    assert _verdict("org/repo") is False
    hub.repos["org/repo"]["processor_config.json"] = CODE
    assert _verdict("org/repo") is True


def test_an_adapter_and_its_base_each_answer_for_themselves(hub):
    _publish(hub, "org/lora", LORA)
    _publish(hub, "org/text", {**TEXT, "config.json": CODE})
    assert [_verdict("org/lora"), _verdict("org/text")] == [False, True]
    hub.repos["org/text"]["config.json"] = PLAIN
    hub.repos["org/lora"]["tokenizer_config.json"] = CODE
    assert [_verdict("org/lora"), _verdict("org/text")] == [True, False]


def test_a_change_between_two_checks_is_seen_with_a_listing_kept(hub):
    _publish(hub, "org/repo", TEXT)

    def run():
        with model_config.shared_hub_model_info():
            model_config._hub_model_info("org/repo")
            assert _verdict("org/repo") is False
            hub.repos["org/repo"]["processor_config.json"] = CODE
            assert _verdict("org/repo") is True

    _in_one_request(run)


def test_a_commit_pushed_during_a_check_is_read_from_then_on(hub):
    _publish(hub, "org/repo", {"config.json": PLAIN, "video_preprocessor_config.json": "{}"})

    def push(number):
        if number == 2:
            hub.repos["org/repo"]["video_preprocessor_config.json"] = CODE

    hub.before_answer = push
    verdict, asked = hub.requests(lambda: _verdict("org/repo"))
    assert verdict is True
    assert _files(asked)[:2] == ["config.json", "tokenizer_config.json"]


def test_a_download_that_lands_on_a_newer_commit_ends_the_reads_from_the_older_one(hub):
    snapshot = _publish(hub, "org/repo", {**TEXT, "preprocessor_config.json": "{}"})
    (snapshot / "tokenizer_config.json").unlink()

    def push(number):
        if number == 3:
            hub.repos["org/repo"]["preprocessor_config.json"] = CODE

    hub.before_answer = push
    verdict, asked = hub.requests(lambda: _verdict("org/repo"))
    assert verdict is True
    assert _files(asked)[:3] == ["config.json", "tokenizer_config.json", "tokenizer_config.json"]


def test_the_commit_judged_online_is_the_one_an_offline_load_reads(hub, monkeypatch):
    _publish(hub, "org/repo", {**TEXT, "config.json": CODE})
    refs = hub.cache / "models--org--repo" / "refs" / "main"
    older = refs.read_text(encoding = "utf-8")
    _publish(hub, "org/repo", TEXT)
    refs.write_text(older, encoding = "utf-8")
    assert _verdict("org/repo") is False
    assert refs.read_text(encoding = "utf-8") == hub.commit("org/repo")
    _go_offline(monkeypatch)
    assert _verdict("org/repo") is False


def test_a_listing_the_hub_cut_short_does_not_prove_a_file_absent(hub):
    _publish(hub, "org/repo", TEXT)
    hub.repos["org/repo"]["processor_config.json"] = CODE
    hub.padding = [f"a/{number}" for number in range(100_000)]

    def run():
        assert len(model_config._hub_model_info("org/repo").siblings) == 100_000
        assert _verdict("org/repo") is True

    _in_one_request(run)


def test_a_ref_named_like_the_commit_does_not_lead_to_another_one(hub):
    old = _publish(hub, "org/repo", TEXT)
    _publish(hub, "org/repo", {**TEXT, "tokenizer_config.json": CODE})
    refs = old.parent.parent / "refs"
    (refs / hub.commit("org/repo")).write_text(old.name, encoding = "utf-8")
    assert _verdict("org/repo") is True


@pytest.mark.parametrize("missing", ["config.json", "tokenizer_config.json"])
def test_a_listed_file_the_snapshot_lacks_is_fetched(hub, missing):
    snapshot = _publish(hub, "org/repo", {**TEXT, missing: CODE})
    (snapshot / missing).unlink()
    assert _verdict("org/repo") is True


@pytest.mark.parametrize("token", [None, "hf_other"])
def test_a_gated_repo_without_rights_is_not_called_free_of_code(hub, token):
    """Its listing is public, but only an allowed caller learns what the files say or that one is absent."""
    hub.gated.add("org/gated")
    _publish(hub, "org/gated", TEXT)
    assert _verdict("org/gated", token) is _verdict_file_by_file("org/gated", token) is None


@pytest.mark.parametrize("config", [PLAIN, CODE], ids = ["none", "code"])
def test_a_gated_repo_without_rights_whose_configs_are_all_on_disk(hub, config):
    hub.gated.add("org/gated")
    _publish(hub, "org/gated", {name: config for name in rcs.REMOTE_CODE_CONFIG_FILES})
    assert _verdict("org/gated") is _verdict_file_by_file("org/gated")


def test_a_listing_does_not_speak_for_a_caller_without_rights(hub):
    hub.gated.add("org/gated")
    _publish(hub, "org/gated", TEXT)

    def run():
        model_config._hub_model_info("org/gated")
        assert _verdict("org/gated") is None

    _in_one_request(run)


def test_a_gated_repo_with_rights_is_asked_for_with_the_callers_token(hub):
    hub.gated.add("org/gated")
    _publish(hub, "org/gated", TEXT)
    verdict, asked = hub.requests(lambda: _verdict("org/gated", "hf_rights"))
    assert verdict is False
    assert {auth for _m, _p, auth in asked} == {RIGHTS}
    assert len(asked) == 4


def test_a_private_repo_is_asked_for_with_each_callers_own_token(hub):
    hub.private.add("org/private")
    _publish(hub, "org/private", {**TEXT, "config.json": CODE})
    assert _verdict("org/private", "hf_rights") is True
    for token in (None, "hf_other"):
        assert _verdict("org/private", token) is _verdict_file_by_file("org/private", token)


@pytest.mark.parametrize("config", [PLAIN, CODE], ids = ["none", "code"])
def test_a_mirror_that_names_no_commit_is_asked_for_every_file(hub, config):
    _publish(hub, "org/repo", {**TEXT, "config.json": config})
    hub.names_commit = False
    verdict, asked = hub.requests(lambda: _verdict("org/repo"))
    before, asked_before = hub.requests(lambda: _verdict_file_by_file("org/repo"))
    assert verdict is before
    assert asked == asked_before


@pytest.mark.parametrize("status", [404, 500])
def test_a_failing_api_changes_nothing(hub, status):
    _publish(hub, "org/repo", {**TEXT, "processor_config.json": CODE})
    hub.api_status = status
    assert _verdict("org/repo") is True


@pytest.mark.parametrize("config", [PLAIN, CODE], ids = ["none", "code"])
def test_offline_is_as_before(hub, monkeypatch, config):
    _publish(hub, "org/repo", {**TEXT, "config.json": config})
    _go_offline(monkeypatch)
    verdict, asked = hub.requests(lambda: _verdict("org/repo"))
    assert asked == []
    assert verdict is _verdict_file_by_file("org/repo")


def test_a_local_folder_and_a_gguf_file_ask_nothing(hub, tmp_path):
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "config.json").write_text(CODE, encoding = "utf-8")
    verdicts, asked = hub.requests(
        lambda: [_verdict(str(tmp_path / "local")), _verdict("org/repo/model-Q4_K_M.gguf")]
    )
    assert verdicts == [True, False]
    assert asked == []
