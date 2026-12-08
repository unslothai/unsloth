# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load whose files are all cached survives a Hub that does not answer (CPU, fakes).

Seen on a Windows ARM64 box with no token: the Hub's API rate limit (429) hit transformers' Mistral regex probe
during a FLUX.3 processor load, which surfaced as ``OSError: Unable to load vocabulary from file`` with every file on
disk. The snapshot check had already given up on the same 429 and sent the load to the per-file revalidating path."""

from __future__ import annotations

import json
import types

import pytest

from core.inference import diffusion_hub_snapshot as hs
from core.inference import hub_reachability as reach
from core.inference import tokenizer_hub_probe as probe

REPO = "org/model"
C1 = "a" * 40
COMP = {"loader": "flux3", "text_encoder": False}


def _http_error(status):
    """HfHubHTTPError with a response, portable across huggingface_hub 0.x (requests) and 1.x (httpx)."""
    import requests
    from huggingface_hub.errors import HfHubHTTPError

    response = requests.Response()
    response.status_code = status
    return HfHubHTTPError(f"{status} Client Error", response = response)


class _Api:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def model_info(self, repo_id, **kw):
        self.calls += 1
        if isinstance(self.answer, BaseException):
            raise self.answer
        return types.SimpleNamespace(sha = self.answer, siblings = [])


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv(hs.SNAPSHOT_ENV, raising = False)
    import utils.paths.storage_roots as roots

    monkeypatch.setattr(roots, "cache_root", lambda: tmp_path / "studio_cache")
    monkeypatch.setattr(reach, "offline_mode", lambda: False)
    reach._UNREACHABLE.clear()
    root = tmp_path / "hub" / "models--org--model"
    (root / "refs").mkdir(parents = True)
    (root / "refs" / "main").write_text(C1)
    for f in ("model_index.json", "text_encoder/tokenizer.json"):
        (root / "snapshots" / C1 / f).parent.mkdir(parents = True, exist_ok = True)
        (root / "snapshots" / C1 / f).write_text("{}")
    assert hs.note_validated(REPO, COMP, cache_dir = str(tmp_path / "hub"), api = _Api(C1))
    return str(tmp_path / "hub")


@pytest.mark.parametrize(
    "answer",
    [_http_error(429), _http_error(503), ConnectionError("down"), TimeoutError("slow")],
    ids = ["429", "503", "no-connection", "timeout"],
)
def test_an_unanswered_hub_reads_the_validated_cached_commit(cache, answer):
    api = _Api(answer)
    assert hs.current_snapshot(REPO, COMP, cache_dir = cache, api = api) == C1
    assert api.calls == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_real_hub_answer_still_revalidates(cache, status):
    assert hs.current_snapshot(REPO, COMP, cache_dir = cache, api = _Api(_http_error(status))) is None


def test_a_moved_main_still_revalidates(cache):
    assert hs.current_snapshot(REPO, COMP, cache_dir = cache, api = _Api("b" * 40)) is None


def test_hub_unanswered_classification():
    assert reach.hub_unanswered(_http_error(429))
    assert reach.hub_unanswered(_http_error(502))
    assert reach.hub_unanswered(reach.HubUnreachableError("x"))
    assert not reach.hub_unanswered(_http_error(401))
    assert not reach.hub_unanswered(_http_error(404))
    assert not reach.hub_unanswered(ValueError("bad json"))
    httpx = pytest.importorskip("httpx")
    assert reach.hub_unanswered(httpx.ReadError("reset"))
    assert reach.hub_unanswered(httpx.RemoteProtocolError("closed early"))
    assert not reach.hub_unanswered(httpx.ProxyError("proxy"))
    import requests

    assert reach.hub_unanswered(requests.exceptions.ChunkedEncodingError("dropped"))


# --- transformers' Mistral regex probe -----------------------------------------------------------------------------


def _old_tokenizer(error):
    """transformers 4.57.6 / 5.5.4 shape: the probe's Hub error escapes ``_patch_mistral_regex``."""

    class Tok:
        @classmethod
        def _patch_mistral_regex(cls, tokenizer, name_or_path, **kwargs):
            raise cls.error

    Tok.error = error
    return Tok


def test_a_rate_limited_probe_keeps_the_tokenizer():
    Tok = _old_tokenizer(_http_error(429))
    with pytest.raises(OSError):
        Tok._patch_mistral_regex("tok", "org/model")
    assert probe.install([Tok]) == 1
    assert probe.install([Tok]) == 0  # idempotent
    assert Tok._patch_mistral_regex("tok", "org/model", local_files_only = True) == "tok"

    class Sub(Tok):  # a concrete tokenizer class inherits the guard
        pass

    assert Sub._patch_mistral_regex("tok", "org/model") == "tok"
    for error in (
        ConnectionError("down"),
        TimeoutError("slow"),
        _http_error(503),
        _http_error(401),
    ):
        Tok.error = error
        assert Tok._patch_mistral_regex("tok", "org/model") == "tok"


@pytest.mark.parametrize(
    "error",
    [
        ValueError("bad config"),
        FileNotFoundError("gone"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "x"),
    ],
)
def test_a_non_hub_error_still_fails_the_load(error):
    Tok = _old_tokenizer(error)
    probe.install([Tok])
    with pytest.raises(type(error)):
        Tok._patch_mistral_regex("tok", "org/model")


def test_a_cached_large_vocab_tokenizer_loads_by_repo_id_while_the_hub_rate_limits(
    tmp_path, monkeypatch
):
    """The installed transformers end to end: a >100k vocabulary reaches the probe; model_info answers 429."""
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    import huggingface_hub
    from tokenizers import Tokenizer, models, pre_tokenizers

    commit = "c" * 40
    root = tmp_path / "hub" / "models--org--tok"
    snap = root / "snapshots" / commit
    snap.mkdir(parents = True)
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(commit)
    vocab = {f"t{i}": i for i in range(100_002)}
    vocab["[UNK]"] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab = vocab, unk_token = "[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(snap / "tokenizer.json"))
    (snap / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"})
    )
    (snap / "config.json").write_text(json.dumps({"model_type": "qwen3"}))

    calls = []

    def _rate_limited(*a, **k):
        calls.append(a)
        raise _http_error(429)

    monkeypatch.setattr(huggingface_hub, "model_info", _rate_limited)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", _rate_limited)
    # Offline mode skips the probe entirely, which would let this pass without the guard.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    import transformers.utils.hub as tf_hub

    if hasattr(tf_hub, "_is_offline_mode"):  # 4.57.x snapshots the flag at import
        monkeypatch.setattr(tf_hub, "_is_offline_mode", False)
    # Restore the unguarded classmethods afterwards so later tests see stock transformers.
    for module, name in probe._TARGETS:
        try:
            cls = getattr(__import__(module, fromlist = [name]), name, None)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(cls, type) and "_patch_mistral_regex" in cls.__dict__:
            raw = cls.__dict__["_patch_mistral_regex"]
            monkeypatch.setattr(cls, "_patch_mistral_regex", raw)
            # An earlier test in this session may have installed the guard: run the control on the stock method.
            if isinstance(raw, classmethod) and getattr(raw.__func__, probe._MARK, False):
                monkeypatch.setattr(
                    cls, "_patch_mistral_regex", classmethod(raw.__func__.__wrapped__)
                )

    def _load():
        return transformers.AutoTokenizer.from_pretrained(
            "org/tok", cache_dir = str(tmp_path / "hub"), local_files_only = True
        )

    # Control without the guard: transformers that probe under local_files_only (4.57.x .. 5.5.x) fail here; later
    # ones either skip the probe (5.18: no Hub call) or catch its error themselves (5.22).
    try:
        _load()
        unguarded_failed = False
    except Exception:  # noqa: BLE001
        unguarded_failed = True
    probed = bool(calls)
    assert (
        not unguarded_failed or probed
    ), "the unguarded load failed without the probe asking the Hub"

    probe.install()
    calls.clear()
    loaded = _load()
    assert loaded("t1 t2")["input_ids"] == [1, 2]
    if probed:
        assert calls, "the probe asked the Hub without the guard but not with it"
