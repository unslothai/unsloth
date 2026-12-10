# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The token preview of a GGUF selection reads the GGUF's own tokenizer, as training does."""

import asyncio
import queue

import pytest
from fastapi import HTTPException

from core.training import token_preview, token_preview_worker
from models.training import TokenPreviewRequest


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def _tiny_gguf(folder, name = "tiny-Q8_0.gguf"):
    """A GGUF folder with no tokenizer files: its byte-level BPE tokenizer lives in the GGUF metadata."""
    gguf = pytest.importorskip("gguf")
    import numpy as np

    hidden, heads = 16, 2
    tokens = _bytes_to_unicode() + ["Ġt", "he", "<|endoftext|>"]
    vocab = len(tokens)
    folder.mkdir(parents = True, exist_ok = True)
    path = folder / name
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_context_length(64)
    w.add_embedding_length(hidden)
    w.add_block_count(1)
    w.add_feed_forward_length(32)
    w.add_head_count(heads)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(hidden // heads)
    w.add_vocab_size(vocab)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)
    w.add_token_types([1] * (vocab - 1) + [3])
    w.add_token_merges(["Ġ t", "h e"])
    w.add_eos_token_id(vocab - 1)
    w.add_bos_token_id(vocab - 1)
    w.add_tensor("token_embd.weight", np.zeros((vocab, hidden), dtype = np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, tokens


def _call_route(request: TokenPreviewRequest):
    from routes import training as training_routes
    return asyncio.run(
        training_routes.token_preview(request, hf_token = None, current_subject = "owner")
    )


@pytest.fixture
def captured(monkeypatch):
    from routes import training as training_routes

    calls = []
    monkeypatch.setattr(
        training_routes,
        "_ensure_token_preview_gguf_sidecar",
        lambda gguf_file: calls.append(("sidecar", gguf_file, None)),
    )
    monkeypatch.setattr(
        token_preview,
        "run_token_preview",
        lambda key, config, payload, record_load = None: calls.append((key, config, record_load))
        or {"samples": []},
    )
    return calls


def test_a_gguf_folder_previews_the_gguf_it_would_train(tmp_path, captured):
    path, _ = _tiny_gguf(tmp_path / "model")
    _call_route(
        TokenPreviewRequest(model_name = str(tmp_path / "model"), model_format = "gguf", text = "hi")
    )
    key, config, record_load = captured[-1]
    # The sidecar is installed by the server before the worker starts, not inside the worker.
    assert captured[0] == ("sidecar", str(path), None)
    assert config["gguf_file"] == str(path)
    assert key[3][0] == str(path)
    # A file on this device: nothing is fetched from the Hub.
    assert record_load is None


def test_a_gguf_not_on_this_device_is_refused_by_name(tmp_path, captured):
    (tmp_path / "empty").mkdir()
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(model_name = str(tmp_path / "empty"), model_format = "gguf", text = "hi")
        )
    assert excinfo.value.status_code == 422 and "GGUF" in excinfo.value.detail
    assert captured == []


def test_a_safetensors_model_has_no_gguf_file(captured):
    _call_route(TokenPreviewRequest(model_name = "unsloth/Qwen3-0.6B", text = "hi"))
    assert captured[-1][1].get("gguf_file") is None


def _needs_unsloth():
    # The worker reads a GGUF tokenizer through unsloth._gguf_load, whose package import needs unsloth_zoo
    # (absent from the main backend suite; the workflow's unsloth_zoo step runs this file).
    pytest.importorskip("unsloth._gguf_load", exc_type = ImportError)


def test_the_worker_reads_the_tokenizer_from_the_gguf(tmp_path):
    pytest.importorskip("transformers")
    _needs_unsloth()
    path, tokens = _tiny_gguf(tmp_path / "model")
    vocab = len(tokens)
    tokenizer = token_preview_worker._load_tokenizer(
        {
            "model_name": str(tmp_path / "model"),
            "tokenizer_source": str(tmp_path / "model"),
            "gguf_file": str(path),
        }
    )
    # Some transformers versions add their own special tokens on top (CodeLlama's FIM ones on 5.5).
    assert {token: tokenizer.convert_tokens_to_ids(token) for token in tokens} == {
        token: i for i, token in enumerate(tokens)
    }
    ids = tokenizer("the", add_special_tokens = False)["input_ids"]
    assert ids and all(0 <= i < vocab for i in ids)


def test_the_worker_switches_to_the_gguf_training_transformers(monkeypatch, tmp_path):
    from utils import transformers_backports, transformers_version
    from utils.security import dataset_media, hub_data_files

    calls = []
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("PYTHONWARNINGS", "ignore")
    monkeypatch.setattr(hub_data_files, "install", lambda: None)
    monkeypatch.setattr(dataset_media, "install", lambda: None)
    monkeypatch.setattr(transformers_backports, "install", lambda: None)
    monkeypatch.setattr(
        transformers_version,
        "activate_transformers_for_subprocess",
        lambda *args: calls.append(("default", args[0])),
    )
    monkeypatch.setattr(
        transformers_version,
        "activate_transformers_for_gguf_training",
        lambda gguf_file = None: calls.append(("gguf", gguf_file)),
    )

    def load(config):
        raise OSError("stop here")

    monkeypatch.setattr(token_preview_worker, "_load_tokenizer", load)
    commands, replies = queue.Queue(), queue.Queue()
    commands.put({"id": 1, "text": "hi"})
    gguf_file = str(tmp_path / "model" / "tiny-Q8_0.gguf")
    token_preview_worker.run_token_preview_process(
        cmd_queue = commands,
        resp_queue = replies,
        config = {"model_name": "org/model-GGUF", "gguf_file": gguf_file},
    )
    assert calls == [("gguf", gguf_file)]
    assert replies.get_nowait()["fatal"] is True


def test_a_gguf_in_a_subfolder_previews_as_start_trains_it(tmp_path, captured):
    path, _ = _tiny_gguf(tmp_path / "model" / "Q8_0", name = "model.gguf")
    _call_route(
        TokenPreviewRequest(model_name = str(tmp_path / "model"), model_format = "gguf", text = "hi")
    )
    assert captured[-1][1]["gguf_file"] == str(path)


def test_a_missing_gguf_beside_tokenizer_files_is_refused(tmp_path, captured):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "tokenizer.json").write_text("{}")
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(
                model_name = str(tmp_path / "model" / "gone.gguf"), model_format = "gguf", text = "hi"
            )
        )
    assert excinfo.value.status_code == 422
    assert captured == []


def test_the_cache_path_is_validated_as_start_validates_it():
    with pytest.raises(ValueError):
        TokenPreviewRequest(model_name = "org/m-GGUF", model_local_path = "/a/../b", text = "hi")


def test_a_cached_hub_gguf_keeps_the_cache_read_authorization(tmp_path, captured, monkeypatch):
    from routes import training as training_routes

    path, _ = _tiny_gguf(tmp_path / "snap")
    monkeypatch.setattr(training_routes, "_plan_gguf_file", lambda values: str(path))
    monkeypatch.setattr(training_routes, "cached_read_refused", lambda *a, **k: True)
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(model_name = "org/private-GGUF", model_format = "gguf", text = "hi")
        )
    assert excinfo.value.status_code == 422 and "denied" in excinfo.value.detail
    assert captured == []


def test_a_gguf_only_folder_previews_its_gguf_without_a_format(tmp_path, captured):
    path, _ = _tiny_gguf(tmp_path / "model")
    _call_route(TokenPreviewRequest(model_name = str(tmp_path / "model"), text = "hi"))
    assert captured[-1][1]["gguf_file"] == str(path)


def test_a_hub_cache_path_keeps_the_cache_read_authorization(tmp_path, captured, monkeypatch):
    from hub.utils import hf_cache_state
    from routes import training as training_routes

    _tiny_gguf(tmp_path / "model")
    seen = []
    monkeypatch.setattr(
        hf_cache_state, "cached_repo_ref_for_path", lambda path: ("org/private-GGUF", "model")
    )
    monkeypatch.setattr(
        training_routes,
        "cached_read_refused",
        lambda token, **kwargs: seen.append(kwargs["repo_id"]) or True,
    )
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(model_name = str(tmp_path / "model"), model_format = "gguf", text = "hi")
        )
    assert excinfo.value.status_code == 422 and seen == ["org/private-GGUF"]
    assert captured == []


def test_a_failed_sidecar_install_is_reported_without_a_worker(tmp_path, monkeypatch):
    from routes import training as training_routes
    from utils import transformers_version

    path, _ = _tiny_gguf(tmp_path / "model")
    calls = []
    monkeypatch.setattr(
        token_preview,
        "run_token_preview",
        lambda *args, **kwargs: calls.append(args) or {"samples": []},
    )
    monkeypatch.setattr(
        transformers_version, "gguf_training_transformers_ready", lambda f = None: (True, "5.18.0")
    )
    monkeypatch.setattr(transformers_version, "_ensure_venv_t5_gguf_exists", lambda f = None: False)
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(model_name = str(tmp_path / "model"), model_format = "gguf", text = "hi")
        )
    assert excinfo.value.status_code == 422 and "5.18.0" in excinfo.value.detail
    assert calls == []


def test_an_unknown_format_gguf_folder_previews_its_gguf(tmp_path, captured):
    path, _ = _tiny_gguf(tmp_path / "model")
    _call_route(
        TokenPreviewRequest(model_name = str(tmp_path / "model"), model_format = "unknown", text = "hi")
    )
    assert captured[-1][1]["gguf_file"] == str(path)


def test_a_cached_repo_previews_the_snapshot_start_trains(tmp_path, captured, monkeypatch):
    """Two cached revisions: /start trains the one with model metadata, not refs/main."""
    from hub.utils import hf_cache_state

    cache = tmp_path / "hub"
    repo = cache / "models--org--m-GGUF"
    older, _ = _tiny_gguf(repo / "snapshots" / ("a" * 40), name = "m-Q8_0.gguf")
    (older.parent / "config.json").write_text("{}")
    _tiny_gguf(repo / "snapshots" / ("b" * 40), name = "m-Q4_K_M.gguf")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *args, **kwargs: [cache])
    _call_route(
        TokenPreviewRequest(
            model_name = "org/m-GGUF", model_format = "gguf", model_local_path = str(repo), text = "hi"
        )
    )
    assert captured[-1][1]["gguf_file"] == str(older)


def test_the_worker_reads_the_gguf_tokenizer_in_the_packed_scope(monkeypatch, tmp_path):
    import contextlib

    _needs_unsloth()

    from unsloth import _gguf_load

    state = {"inside": False, "seen": None}

    @contextlib.contextmanager
    def scope():
        state["inside"] = True
        try:
            yield
        finally:
            state["inside"] = False

    def load(folder, name, **kwargs):
        state["seen"] = state["inside"]
        return object()

    monkeypatch.setattr(_gguf_load, "_packed_config_scope", scope)
    monkeypatch.setattr(_gguf_load, "load_gguf_tokenizer_if_missing", load)
    token_preview_worker._load_gguf_tokenizer(str(tmp_path / "m.gguf"))
    assert state["seen"] is True


def test_a_saved_adapter_with_an_exported_gguf_stays_an_adapter(tmp_path, captured):
    _tiny_gguf(tmp_path / "adapter", name = "adapter-lora-F16.gguf")
    (tmp_path / "adapter" / "adapter_config.json").write_text("{}")
    _call_route(TokenPreviewRequest(model_name = str(tmp_path / "adapter"), text = "hi"))
    assert captured[-1][1].get("gguf_file") is None


def test_a_known_cached_repo_previews_the_snapshot_start_trains(tmp_path, captured, monkeypatch):
    from hub.utils import hf_cache_state

    cache = tmp_path / "hub"
    repo = cache / "models--org--k-GGUF"
    older, _ = _tiny_gguf(repo / "snapshots" / ("a" * 40), name = "k-Q8_0.gguf")
    (older.parent / "config.json").write_text("{}")
    _tiny_gguf(repo / "snapshots" / ("b" * 40), name = "k-Q4_K_M.gguf")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *args, **kwargs: [cache])
    _call_route(
        TokenPreviewRequest(
            model_name = "org/k-GGUF", model_format = "gguf", model_known_cached = True, text = "hi"
        )
    )
    assert captured[-1][1]["gguf_file"] == str(older)


def test_a_selected_revision_without_a_gguf_is_refused(tmp_path, captured, monkeypatch):
    from hub.utils import hf_cache_state

    cache = tmp_path / "hub"
    repo = cache / "models--org--s-GGUF"
    picked = repo / "snapshots" / ("a" * 40)
    picked.mkdir(parents = True)
    (picked / "config.json").write_text("{}")
    _tiny_gguf(repo / "snapshots" / ("b" * 40), name = "s-Q4_K_M.gguf")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    from utils.models import model_config

    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *args, **kwargs: [cache])
    # The Hub-cache fallback that would otherwise find the other revision's GGUF.
    other = repo / "snapshots" / ("b" * 40)
    monkeypatch.setattr(
        model_config, "_iter_hf_cache_snapshots", lambda *args, **kwargs: iter([other])
    )
    monkeypatch.setattr(model_config, "_detect_gguf_from_hf_cache", lambda repo_id: "s-Q4_K_M.gguf")
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(
                model_name = "org/s-GGUF",
                model_format = "gguf",
                model_local_path = str(picked),
                text = "hi",
            )
        )
    assert excinfo.value.status_code == 422
    assert captured == []


def test_a_replaced_gguf_gets_a_fresh_worker(tmp_path, captured):
    path, _ = _tiny_gguf(tmp_path / "model")
    request = TokenPreviewRequest(
        model_name = str(tmp_path / "model"), model_format = "gguf", text = "hi"
    )
    _call_route(request)
    first = captured[-1][0]
    path.unlink()
    _tiny_gguf(tmp_path / "model", name = path.name)
    _call_route(request)
    assert captured[-1][0] != first


def test_the_cache_hint_is_checked_off_the_event_loop(tmp_path, captured, monkeypatch):
    import threading

    from core.training import account_jobs

    threads = []
    monkeypatch.setattr(
        account_jobs,
        "visible_cached_path",
        lambda value, repo_type = "model": threads.append(threading.current_thread()) or value,
    )
    _tiny_gguf(tmp_path / "model")
    _call_route(
        TokenPreviewRequest(model_name = str(tmp_path / "model"), model_format = "gguf", text = "hi")
    )
    assert threads and threading.main_thread() not in threads


def test_a_selected_revision_without_the_variant_is_refused(tmp_path, captured, monkeypatch):
    from hub.utils import hf_cache_state

    cache = tmp_path / "hub"
    repo = cache / "models--org--v-GGUF"
    picked, _ = _tiny_gguf(repo / "snapshots" / ("a" * 40), name = "v-Q8_0.gguf")
    (picked.parent / "config.json").write_text("{}")
    _tiny_gguf(repo / "snapshots" / ("b" * 40), name = "v-Q4_K_M.gguf")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *args, **kwargs: [cache])
    from utils.models import model_config

    # The Hub-cache fallback that would otherwise find the other revision's variant.
    other = repo / "snapshots" / ("b" * 40)
    monkeypatch.setattr(
        model_config, "_iter_hf_cache_snapshots", lambda *args, **kwargs: iter([other])
    )
    with pytest.raises(HTTPException) as excinfo:
        _call_route(
            TokenPreviewRequest(
                model_name = "org/v-GGUF",
                model_format = "gguf",
                model_local_path = str(picked.parent),
                gguf_variant = "Q4_K_M",
                text = "hi",
            )
        )
    assert excinfo.value.status_code == 422
    assert captured == []
