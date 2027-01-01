# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import types
from pathlib import Path

import pytest

import unsloth  # noqa: F401
from unsloth.models import loader_utils

REPO = Path(__file__).parents[2]
SHA = "0123456789abcdef0123456789abcdef01234567"

hub = pytest.importorskip("huggingface_hub")
ResolvedRevision = getattr(hub, "ResolvedRevision", None)
needs_resolved = pytest.mark.skipif(
    ResolvedRevision is None or loader_utils._hub_resolve_revision is None,
    reason = "transformers < 5.18 / huggingface_hub without ResolvedRevision",
)


def _in_load(fn):
    return loader_utils._load_probe_memo_scope(fn)()


@pytest.fixture
def resolver(monkeypatch):
    calls = []

    def _fake(
        name,
        revision = None,
        *,
        token = None,
        local_files_only = False,
        cache_dir = None,
    ):
        calls.append((name, revision, token, local_files_only, cache_dir))
        if name == "org/missing":
            return revision
        return ResolvedRevision(resolved = SHA, initial = revision, repo_id = name)

    monkeypatch.setattr(loader_utils, "_hub_resolve_revision", _fake)
    return calls


@needs_resolved
def test_one_resolve_per_repo_and_ref(resolver):
    def load():
        first = loader_utils._resolved_revision("org/model", None, None)
        again = [loader_utils._resolved_revision("org/model", None, None) for _ in range(4)]
        assert all(r is first for r in again)
        assert isinstance(first, ResolvedRevision) and first.resolved == SHA
        loader_utils._resolved_revision("org/model", "dev", None)
        loader_utils._resolved_revision("org/model", None, "hf_x")
        loader_utils._resolved_revision("org/model", None, None, True)
        loader_utils._resolved_revision("org/model", None, None, False, "/tmp/other_cache")
        loader_utils._resolved_revision("org/other", None, None)

    _in_load(load)
    assert len(resolver) == 6
    assert resolver[0] == ("org/model", None, None, False, None)


@needs_resolved
def test_next_load_resolves_again(resolver):
    _in_load(lambda: loader_utils._resolved_revision("org/model", None, None))
    _in_load(lambda: loader_utils._resolved_revision("org/model", None, None))
    assert len(resolver) == 2


@needs_resolved
def test_offline_env_is_part_of_the_key(resolver, monkeypatch):
    def load():
        loader_utils._resolved_revision("org/model", None, None)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        loader_utils._resolved_revision("org/model", None, None)

    _in_load(load)
    assert len(resolver) == 2


@needs_resolved
def test_outside_a_load_local_paths_and_resolved_input_pass_through(resolver, tmp_path):
    assert loader_utils._resolved_revision("org/model", "main", None) == "main"
    assert type(loader_utils._resolved_revision("org/model", None, None)) is type(None)

    pinned = ResolvedRevision(resolved = SHA, initial = "v1", repo_id = "org/model")

    def load():
        assert loader_utils._resolved_revision(str(tmp_path), "v1", None) == "v1"
        assert loader_utils._resolved_revision(str(tmp_path), None, None) is None
        assert loader_utils._resolved_revision("org/model", pinned, None) is pinned
        assert loader_utils._resolved_revision(None, None, None) is None

    _in_load(load)
    assert resolver == []


@needs_resolved
def test_failed_resolve_keeps_plain_revision_and_is_not_retried(resolver, monkeypatch):
    def load():
        assert loader_utils._resolved_revision("org/missing", "v1", None) == "v1"
        assert type(loader_utils._resolved_revision("org/missing", "v1", None)) is str

    _in_load(load)
    assert len(resolver) == 1

    def boom(*args, **kwargs):
        raise RuntimeError("hub down")

    monkeypatch.setattr(loader_utils, "_hub_resolve_revision", boom)
    assert _in_load(lambda: loader_utils._resolved_revision("org/model", None, None)) is None


OLD_SHA = "f" * 40


class _OldTransformers:
    def __init__(self, monkeypatch, cache):
        self.cache, self.asked = cache, []
        self.sha, self.files, self.error = SHA, ["config.json", "model.safetensors"], None
        monkeypatch.setattr(loader_utils, "_hub_resolve_revision", None)
        monkeypatch.setattr(loader_utils, "_env_says_offline", lambda: False)
        monkeypatch.setattr(hub.HfApi, "model_info", self._model_info)
        monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(cache))
        from transformers.utils import hub as transformers_hub

        monkeypatch.setattr(transformers_hub, "TRANSFORMERS_CACHE", str(cache), raising = False)

    def _model_info(
        self,
        repo_id = "org/model",
        revision = None,
        token = None,
        timeout = None,
    ):
        self.asked.append((repo_id, revision, token))
        if self.error is not None:
            raise self.error
        siblings = [types.SimpleNamespace(rfilename = name) for name in self.files]
        return types.SimpleNamespace(sha = self.sha, siblings = siblings)

    def record(
        self,
        sha,
        ref = "main",
        cache = None,
    ):
        path = Path(cache or self.cache) / "models--org--model" / "refs" / ref
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(sha)


@pytest.fixture
def old_transformers(monkeypatch, tmp_path):
    return _OldTransformers(monkeypatch, tmp_path / "hub")


def _resolve(
    revision = None,
    scope = {},
    **kwargs,
):
    call = lambda **scope: loader_utils._resolved_revision("org/model", revision, **kwargs)
    return loader_utils._load_probe_memo_scope(call)(**scope)


def test_older_transformers_reads_the_commit_the_cache_has_for_the_ref(old_transformers, tmp_path):
    old_transformers.record(SHA)
    old_transformers.record(SHA, "refs/pr/4")

    def load():
        first = [loader_utils._resolved_revision("org/model", None, None) for _ in range(3)]
        assert first == [SHA] * 3 and type(first[0]) is str
        assert loader_utils._resolved_revision("org/model", "refs/pr/4", None) == SHA
        assert (
            loader_utils._resolved_revision("org/model", None, None, False, str(tmp_path)) is None
        )
        assert loader_utils._resolved_revision("org/model", None, None, True) is None
        assert loader_utils._resolved_revision(str(tmp_path), "v1", None) == "v1"

    _in_load(load)
    assert [asked[1] for asked in old_transformers.asked] == [None, "refs/pr/4"]
    assert _resolve(token = "hf_x") == SHA
    assert old_transformers.asked[-1][2] == "hf_x"


def test_older_transformers_keeps_the_branch_until_the_cache_has_the_new_commit(old_transformers):
    assert _resolve() is None and _resolve("v1") == "v1"
    assert old_transformers.asked == [], "no commit on disk to confirm"

    old_transformers.record(OLD_SHA)

    def load():
        before = loader_utils._resolved_revision("org/model", None, None)
        old_transformers.record(SHA)
        return before, loader_utils._resolved_revision("org/model", None, None)

    assert _in_load(load) == (None, SHA)
    assert len(old_transformers.asked) == 1


@pytest.mark.parametrize("status, asked", [(None, 2), (503, 2), (401, 1), (404, 1)])
def test_older_transformers_keeps_the_branch_when_the_hub_does_not_answer(
    old_transformers, status, asked
):
    old_transformers.record(SHA)
    old_transformers.error = OSError("no answer")
    old_transformers.error.response = types.SimpleNamespace(status_code = status)

    def load():
        for _ in range(3):
            assert loader_utils._resolved_revision("org/model", None, None) is None
        with pytest.raises(OSError, match = "no answer"):
            loader_utils._load_model_info("org/model")

    _in_load(load)
    assert len(old_transformers.asked) == asked
    old_transformers.error = None
    assert _resolve() == SHA, "nothing is kept for the next load"


@pytest.mark.parametrize(
    "revision, files, trusted, pinned",
    [
        (None, ["model.safetensors", "modeling_x.py"], True, False),
        (None, ["model.safetensors", "modeling_x.py"], False, True),
        (None, ["model.safetensors"], True, True),
        (None, [f"{i}.txt" for i in range(1000)], True, False),
        ("v1", ["model.safetensors", "modeling_x.py"], True, True),
        (None, ["pytorch_model.bin"], False, True),
        ("main", ["pytorch_model.bin"], False, False),
        ("main", ["model.safetensors"], False, True),
    ],
)
def test_older_transformers_keeps_what_it_does_only_for_a_branch(
    old_transformers, revision, files, trusted, pinned
):
    old_transformers.record(SHA, revision or "main")
    old_transformers.files = files
    found = _resolve(revision, {"trust_remote_code": trusted})
    assert found == (SHA if pinned else revision)


def test_older_transformers_sees_trust_remote_code_passed_by_position(old_transformers):
    old_transformers.record(SHA)
    old_transformers.files = ["model.safetensors", "modeling_x.py"]

    @loader_utils._load_probe_memo_scope
    def load(model_name, trust_remote_code = False):
        return loader_utils._resolved_revision(model_name, None)

    assert load("org/model", True) is None
    assert load("org/model", False) == load("org/model") == SHA


@needs_resolved
@pytest.mark.parametrize("answered", [True, False])
def test_config_probes_share_one_pinned_revision(resolver, monkeypatch, answered):
    # Not answered: the commit is the disk cache's, and PEFT would call a newer file missing.
    monkeypatch.setattr(loader_utils, "_env_says_offline", lambda: False)
    seen = {"transformers": [], "peft": []}

    def config_loader(name, **kwargs):
        seen["transformers"].append(kwargs["revision"])
        return {"name": name}

    def peft_loader(name, **kwargs):
        seen["peft"].append(kwargs["revision"])
        return {"name": name}

    config_loader.__module__ = "transformers.models.auto.configuration_auto"
    peft_loader.__module__ = "peft.config"

    def load():
        if answered:
            info = types.SimpleNamespace(sha = SHA, siblings = [])
            loader_utils._load_model_info("org/model", ask = lambda *args, **where: info)
        for _ in range(2):
            loader_utils._memo_config_probe(config_loader, "org/model", token = None, revision = None)
        loader_utils._memo_config_probe(peft_loader, "org/model", token = None, revision = None)
        loader_utils._memo_config_probe(
            config_loader, "org/model", token = None, revision = None, trust_remote_code = True
        )

    _in_load(load)
    assert len(seen["transformers"]) == 2
    assert all(isinstance(r, ResolvedRevision) for r in seen["transformers"])
    assert len(seen["peft"]) == 1
    assert seen["peft"][0] is (seen["transformers"][0] if answered else None)
    assert len(resolver) == 1


@needs_resolved
def test_config_probe_pins_a_wrapped_transformers_classmethod(resolver):
    """import_fixes replaces AutoConfig.from_pretrained with wrappers defined in unsloth.import_fixes."""
    seen = []

    class FakeAutoConfig:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            seen.append(kwargs["revision"])
            return {"name": name}

    FakeAutoConfig.__module__ = "transformers.models.auto.configuration_auto"
    assert FakeAutoConfig.from_pretrained.__module__ == __name__

    def load():
        loader_utils._memo_config_probe(
            FakeAutoConfig.from_pretrained, "org/model", token = None, revision = None
        )
        assert loader_utils._resolved_revision("org/model", None, None) is seen[0]

    _in_load(load)
    assert isinstance(seen[0], ResolvedRevision)
    assert len(resolver) == 1


@needs_resolved
def test_real_resolve_revision_signature(tmp_path, monkeypatch):
    from huggingface_hub.file_download import repo_folder_name

    refs = tmp_path / repo_folder_name(repo_id = "org/model", repo_type = "model") / "refs"
    refs.mkdir(parents = True)
    (refs / "main").write_text(SHA)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    resolved = _in_load(
        lambda: loader_utils._resolved_revision("org/model", None, None, True, str(tmp_path))
    )
    assert isinstance(resolved, ResolvedRevision) and resolved.resolved == SHA
    assert resolved == "main" and resolved.initial is None


def _calls_named(tree, name):
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] == name
    ]


def _parents(tree):
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


@pytest.mark.parametrize(
    "relpath",
    ["unsloth/models/llama.py", "unsloth/models/vision.py", "unsloth/tokenizer_utils.py"],
)
def test_resolved_revision_only_reaches_transformers_loads(relpath):
    """A ResolvedRevision (equal to "main", not None) is only ever `revision =` of a from_pretrained call."""
    tree = ast.parse((REPO / relpath).read_text(encoding = "utf-8"))
    parent = _parents(tree)
    holders = set()
    uses = 0
    for call in _calls_named(tree, "_resolved_revision") + _calls_named(
        tree, "_kwargs_with_resolved_revision"
    ):
        uses += 1
        up = parent[call]
        if isinstance(up, ast.Assign):
            assert len(up.targets) == 1 and isinstance(up.targets[0], ast.Name), ast.unparse(up)
            holders.add(up.targets[0].id)
            continue
        assert isinstance(up, ast.keyword), ast.unparse(up)
        assert up.arg in ("revision", None), ast.unparse(up)
        assert ast.unparse(parent[up].func).endswith("from_pretrained"), ast.unparse(parent[up])
    assert uses, f"{relpath}: no resolved revision use left"
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in holders and isinstance(node.ctx, ast.Load):
            kw = parent[node]
            assert isinstance(kw, ast.keyword) and kw.arg == "revision", ast.unparse(kw)
            assert ast.unparse(parent[kw].func).split(".")[-1] in (
                "from_pretrained",
                "_from_pretrained_left_padded",
                "_keep_whisper_added_ids",  # hands it to transformers' cached_file only
            ), ast.unparse(parent[kw])
