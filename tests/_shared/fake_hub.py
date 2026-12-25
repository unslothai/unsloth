# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A Hugging Face Hub on 127.0.0.1 that counts requests: repos with commits, refs, tokens and gating, all in memory."""

import hashlib
import json
import os
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit


class FakeHub:
    def __init__(self):
        self.repos = {}
        self.requests = []
        self.api = True  # False: a mirror or a token that answers files but not /api
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _answer(self):
                path = unquote(urlsplit(self.path).path)
                token = (self.headers.get("Authorization") or "").removeprefix("Bearer ") or None
                status, headers, body = hub._route(path, token)
                if path != "/api/agent-harnesses":  # huggingface_hub's own, once a day
                    hub.requests.append((self.command, path, token, status))
                self.send_response(status)
                for key, value in {"Content-Length": str(len(body)), **headers}.items():
                    self.send_header(key, value)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            do_GET = do_HEAD = _answer

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.endpoint = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target = self._server.serve_forever, daemon = True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def commit(
        self,
        repo,
        files,
        ref = "main",
        token = None,
        gated = False,
    ):
        """Point `ref` of `repo` at a new commit holding exactly `files` ({name: bytes}); returns its hash."""
        sha = hashlib.sha1(repr(sorted(files.items())).encode()).hexdigest()
        entry = self.repos.setdefault(repo, {"commits": {}, "refs": {}})
        entry["commits"][sha] = dict(files)
        entry["refs"][ref] = sha
        entry.update(token = token, gated = gated)
        return sha

    def take(self):
        """The requests since the last call, as "METHOD path"."""
        seen, self.requests = self.requests, []
        return [f"{method} {path}" for method, path, _, _ in seen]

    def _route(self, path, token):
        def error(status, code, message):
            return status, {"X-Error-Code": code, "X-Error-Message": message}, b"{}"

        if path == "/api/agent-harnesses":
            return 200, {}, b'{"standardEnvVars": [], "harnesses": {}}'
        api = re.fullmatch(
            r"/api/models/([^/]+/[^/]+)(?:/(revision|tree)/([^/]+)(?:/(.+))?)?", path
        )
        file = re.fullmatch(r"/([^/]+/[^/]+)/resolve/([^/]+)/(.+)", path)
        name = (api or file) and (api or file)[1]
        repo = self.repos.get(name)
        if repo is None or repo["token"] not in (None, token):
            return error(401, "RepoNotFound", "Repository not found")
        if api and not self.api:
            return error(403, "", "Forbidden")
        ref = (api and api[3]) or (file and file[2]) or "main"
        sha = repo["refs"].get(ref, ref)
        files = repo["commits"].get(sha)
        if files is None:
            return error(404, "RevisionNotFound", f"Invalid rev id: {ref}")
        if api and api[2] == "tree":
            prefix = f"{api[4]}/" if api[4] else ""
            found = [f for f in sorted(files) if f.startswith(prefix)]
            if prefix and not found:
                return error(404, "EntryNotFound", "not found")
            tree = [
                {"type": "file", "path": f, "size": len(files[f]), "oid": "0" * 40} for f in found
            ]
            return 200, {"Content-Type": "application/json"}, json.dumps(tree).encode()
        if api:
            info = {
                "_id": "1",
                "id": name,
                "modelId": name,
                "sha": sha,
                "tags": [],
                "private": False,
            }
            info["siblings"] = [{"rfilename": f} for f in sorted(files)]
            return 200, {"Content-Type": "application/json"}, json.dumps(info).encode()
        if repo["gated"]:
            return error(403, "GatedRepo", f"Access to model {name} is restricted")
        commit = {"X-Repo-Commit": sha}
        if file[3] not in files:
            status, headers, body = error(404, "EntryNotFound", "Entry not found")
            return status, {**headers, **commit}, body
        body = files[file[3]]
        return 200, {**commit, "ETag": f'"{hashlib.sha1(body).hexdigest()}"'}, body


def hub_for_this_process():
    """(hub, home): this process and its children talk to a new FakeHub, with an empty cache in `home`. Call before
    huggingface_hub is imported: it reads HF_ENDPOINT and the cache folder then."""
    hub, home = FakeHub(), tempfile.mkdtemp()
    for key in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TRANSFORMERS_CACHE"):
        os.environ.pop(key, None)
    os.environ.update(
        HF_ENDPOINT = hub.endpoint,
        HF_HOME = home,
        HF_HUB_CACHE = f"{home}/hub",
        HUGGINGFACE_HUB_CACHE = f"{home}/hub",
        HF_HUB_DISABLE_XET = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
    )
    from huggingface_hub import constants

    assert constants.HF_HUB_CACHE == f"{home}/hub"
    return hub, home
