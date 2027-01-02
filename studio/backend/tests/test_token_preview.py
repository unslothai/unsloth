# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import importlib.util
import os
import sys
import threading
import types

import pytest
from datasets import Dataset
from fastapi import HTTPException

from core.training import token_preview, token_preview_worker
from models.training import TokenPreviewRequest


def _call_route(request: TokenPreviewRequest):
    from routes import training as training_routes
    return asyncio.run(
        training_routes.token_preview(request, hf_token = None, current_subject = "owner")
    )


@pytest.fixture
def captured(monkeypatch):
    from hub.services.datasets import formatting

    calls = []
    rows = Dataset.from_list([{"text": f"row {i}"} for i in range(100)])
    monkeypatch.setattr(formatting, "load_preview_slice", lambda *args, **kwargs: (rows, 64))
    monkeypatch.setattr(
        token_preview,
        "run_token_preview",
        lambda key, config, payload, record_load = None: calls.append((key, config, payload))
        or {"samples": []},
    )
    return calls


def test_a_request_without_a_dataset_or_text_is_refused(captured):
    with pytest.raises(HTTPException) as excinfo:
        _call_route(TokenPreviewRequest(model_name = "unsloth/Qwen3-0.6B"))
    assert excinfo.value.status_code == 400
    assert captured == []


def test_the_pool_and_the_run_settings_reach_the_worker(captured):
    _call_route(
        TokenPreviewRequest(
            model_name = "unsloth/Qwen3-0.6B",
            dataset_name = "org/data",
            num_samples = 3,
            seed = 1,
            train_on_completions = True,
            max_seq_length = 512,
        )
    )
    payload = captured[-1][2]
    assert len(payload["rows"]) == 100
    assert (payload["num_samples"], payload["seed"]) == (3, 1)
    assert payload["train_on_completions"] is True
    assert payload["raw_text"] is False
    assert payload["max_seq_length"] == 512
    assert captured[-1][1]["model_name"] == "unsloth/Qwen3-0.6B"


def test_samples_are_drawn_by_seed():
    texts = [f"row {i}" for i in range(64)]
    first = token_preview_worker._sample(texts, 3, 1)
    assert len(first) == 3
    assert token_preview_worker._sample(texts, 3, 1) == first
    assert token_preview_worker._sample(texts, 3, 2) != first
    assert token_preview_worker._sample(texts[:2], 3, 1) == texts[:2]


def test_recommend_max_seq_length_picks_smallest_covering_bucket():
    recommend = token_preview_worker._recommend_max_seq_length
    assert recommend([]) is None
    assert recommend([120, 340]) == 512
    assert recommend([512]) == 512
    assert recommend([513, 900]) == 1024
    assert recommend([3100]) == 4096
    assert recommend([300000]) == 262144
    assert recommend([3100], types.SimpleNamespace(model_max_length = 2048)) == 2048
    assert recommend([3100], types.SimpleNamespace(model_max_length = int(1e30))) == 4096


def test_continued_pretraining_trains_every_token(captured):
    _call_route(
        TokenPreviewRequest(
            model_name = "unsloth/Qwen3-0.6B",
            dataset_name = "org/data",
            is_cpt = True,
            train_on_completions = True,
        )
    )
    payload = captured[-1][2]
    assert payload["raw_text"] is True
    assert payload["train_on_completions"] is False


def test_typed_text_reads_no_dataset(captured, monkeypatch):
    from hub.services.datasets import formatting

    monkeypatch.setattr(
        formatting,
        "load_preview_slice",
        lambda *args, **kwargs: pytest.fail("typed text must not read the dataset"),
    )
    _call_route(
        TokenPreviewRequest(model_name = "unsloth/Qwen3-0.6B", dataset_name = "org/data", text = "hi")
    )
    assert captured[-1][2]["rows"] is None
    assert captured[-1][2]["text"] == "hi"


class _ByteTokenizer:
    def decode(self, ids):
        return "�"


def test_a_partial_byte_level_piece_shows_its_bytes():
    # Llama 3 splits " ű" into "ĠÅ" (space + 0xC5) and "±" (0xB1).
    assert token_preview_worker._token_text(_ByteTokenizer(), 1, "ĠÅ") == " <0xC5>"
    assert token_preview_worker._token_text(_ByteTokenizer(), 2, "±") == "<0xB1>"
    # SentencePiece byte fallback already names the byte.
    assert token_preview_worker._token_text(_ByteTokenizer(), 3, "<0xC5>") == "<0xC5>"


def test_masking_goes_through_apply_completion_masking(monkeypatch):
    def fake_train_on_responses_only(
        trainer,
        instruction_part = None,
        response_part = None,
        tokenizer = None,
        return_function = False,
    ):
        assert trainer is None and return_function
        return lambda batch: {"labels": [[-100, -100] + ids[2:] for ids in batch["input_ids"]]}

    monkeypatch.setitem(
        sys.modules,
        "unsloth.chat_templates",
        types.SimpleNamespace(train_on_responses_only = fake_train_on_responses_only),
    )
    tokenizer = types.SimpleNamespace(
        _unsloth_input_part = "<user>", _unsloth_output_part = "<assistant>"
    )
    labels, masking = token_preview_worker._mask(
        tokenizer, "org/model", {"input_ids": [[1, 2, 3, 4]]}
    )
    assert labels == [[-100, -100, 3, 4]]
    assert masking["applied"] is True
    assert masking["response_part"] == "<assistant>"


def test_stop_does_not_wait_behind_a_preview_in_flight():
    service = token_preview._TokenPreviewService()
    terminated = threading.Event()
    service._proc = types.SimpleNamespace(is_alive = lambda: True, terminate = terminated.set)
    with service._lock:
        service.stop()
    assert terminated.is_set()


_TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


@pytest.fixture
def real_worker():
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        pytest.skip("needs the Hub for the tiny tokenizer")
    config = {"model_name": _TINY, "tokenizer_source": _TINY, "hf_token": None}

    def run(**payload):
        return token_preview.run_token_preview(("owner", _TINY, _TINY, None), config, payload)

    yield run
    token_preview.stop_token_preview_worker()


def test_the_subprocess_tokenizes_and_masks_typed_text(real_worker):
    text = "Árvíztűrő ű ő"
    plain = real_worker(text = text, train_on_completions = False, max_seq_length = 128)
    sample = plain["samples"][0]
    assert sample["num_tokens"] == sample["num_trained"] > 0
    assert all(isinstance(token[0], int) for token in sample["tokens"])

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("unsloth_zoo") is None:
        pytest.skip(
            "completion masking imports unsloth, so it needs torch and unsloth_zoo as training does"
        )
    chat = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n"
    masked = real_worker(text = chat, train_on_completions = True, max_seq_length = 128)
    assert masked["masking"]["applied"] is True
    trained = "".join(
        piece for _, piece, is_trained in masked["samples"][0]["tokens"] if is_trained
    )
    assert trained.startswith("hello") and "user" not in trained


def test_typed_text_carries_the_dataset_format(captured):
    _call_route(
        TokenPreviewRequest(model_name = "unsloth/Qwen3-0.6B", text = "hi", final_format = "alpaca")
    )
    assert captured[-1][2]["final_format"] == "alpaca"


def test_a_tokenizer_load_failure_ends_the_worker(monkeypatch):
    service = token_preview._TokenPreviewService()
    stopped = []
    replies = [{"id": 1, "ok": False, "error": "offline", "fatal": True}]

    def fake_start(key, config):
        service._proc = types.SimpleNamespace(is_alive = lambda: True)
        service._cmd_queue = types.SimpleNamespace(put = lambda item: None)
        service._resp_queue = types.SimpleNamespace(get = lambda timeout: replies.pop(0))
        service._key, service._served = key, False

    monkeypatch.setattr(service, "_start_locked", fake_start)
    monkeypatch.setattr(service, "_stop_locked", lambda: stopped.append(True))
    with pytest.raises(token_preview.TokenPreviewError, match = "offline"):
        service.preview(("k",), {}, {"text": "hi"})
    assert stopped[-1] is True


def _run_worker_until_the_tokenizer_load(monkeypatch, calls, guard):
    """The worker entrypoint in this process, sidecar switch and tokenizer load recorded -> its reply."""
    import queue
    from utils import transformers_backports, transformers_version
    from utils.security import dataset_media, hub_data_files

    # The entrypoint writes both into os.environ; set here, they are restored afterwards.
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("PYTHONWARNINGS", "ignore")
    monkeypatch.setattr(hub_data_files, "install", lambda: None)
    monkeypatch.setattr(dataset_media, "install", lambda: None)
    monkeypatch.setattr(
        transformers_version,
        "activate_transformers_for_subprocess",
        lambda *args: calls.append("activate"),
    )
    monkeypatch.setattr(transformers_backports, "install", guard)

    def load(config):
        calls.append("load")
        raise OSError("no tokenizer files")

    monkeypatch.setattr(token_preview_worker, "_load_tokenizer", load)
    commands, replies = queue.Queue(), queue.Queue()
    commands.put({"id": 1, "text": "hi"})
    token_preview_worker.run_token_preview_process(
        cmd_queue = commands, resp_queue = replies, config = {"model_name": "org/model"}
    )
    return replies.get_nowait()


def test_the_worker_installs_the_transformers_backports_before_the_tokenizer_load(monkeypatch):
    """The load parses the repo's config.json on the sidecar; unsloth's own import comes after it."""
    calls = []
    reply = _run_worker_until_the_tokenizer_load(monkeypatch, calls, lambda: calls.append("guard"))
    assert calls == ["activate", "guard", "load"]
    assert reply["fatal"] is True and "no tokenizer files" in reply["error"]


def test_the_worker_loads_no_tokenizer_without_the_transformers_backports(monkeypatch):
    calls = []

    def guard():
        raise ImportError("unsloth/import_fixes.py was not found")

    reply = _run_worker_until_the_tokenizer_load(monkeypatch, calls, guard)
    assert calls == ["activate"]
    assert reply["fatal"] is True and "import_fixes.py was not found" in reply["error"]


def test_a_quit_that_races_the_spawn_reaps_the_new_worker(monkeypatch):
    """A quit can land between the latch check and adopt_pid."""
    import multiprocessing as mp_module

    from core.training import account_jobs
    from utils import process_lifetime

    service = token_preview._TokenPreviewService()
    latch = {"set": False}
    started, stopped = [], []

    class _Proc:
        pid = 4242

        def __init__(self, **kwargs):
            pass

        def start(self):
            started.append(True)
            latch["set"] = True  # the quit arrives while the worker is starting

    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: latch["set"])
    monkeypatch.setattr(process_lifetime, "adopt_pid", lambda pid: None)
    monkeypatch.setattr(account_jobs, "account_process_spec", lambda *args: ((), {}))
    monkeypatch.setattr(token_preview._CTX, "Process", _Proc)
    monkeypatch.setattr(token_preview._CTX, "Queue", lambda: mp_module.Queue())
    monkeypatch.setattr(service, "_stop_locked", lambda: stopped.append(service._proc))

    with pytest.raises(token_preview.TokenPreviewError, match = "shutting down"):
        service._spawn_locked(("k",), {})
    assert started == [True]
    assert stopped and isinstance(stopped[-1], _Proc), "the adopted worker was left running"


def test_the_worker_env_hides_every_accelerator_only_in_the_child(monkeypatch):
    """CUDA, HIP and SYCL are hidden only in the worker env, never in the parent's os.environ."""
    import multiprocessing as mp_module

    from core.training import account_jobs
    from utils import process_lifetime

    service = token_preview._TokenPreviewService()
    envs = []

    class _Proc:
        pid = 4243

        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def is_alive(self):
            return True

    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising = False)
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(process_lifetime, "adopt_pid", lambda pid: None)
    monkeypatch.setattr(
        account_jobs,
        "account_process_spec",
        lambda module, fn, env, kw: envs.append(env) or ((), {}),
    )
    monkeypatch.setattr(token_preview._CTX, "Process", _Proc)
    monkeypatch.setattr(token_preview._CTX, "Queue", lambda: mp_module.Queue())
    service._spawn_locked(("k",), {})
    assert envs, "the worker was not spawned"
    env = envs[0]
    from utils.hidden_cuda import hidden_cuda

    assert env["CUDA_VISIBLE_DEVICES"] == hidden_cuda() and env["HIP_VISIBLE_DEVICES"] == ""
    assert env["ONEAPI_DEVICE_SELECTOR"] == "opencl:cpu"
    assert env.get("ZE_AFFINITY_MASK") != ""
    assert "ONEAPI_DEVICE_SELECTOR" not in os.environ


def test_a_supplied_cache_folder_is_never_the_tokenizer_source(captured):
    _call_route(
        TokenPreviewRequest.model_validate(
            {
                "model_name": "unsloth/Qwen3-0.6B",
                "text": "hi",
                "model_known_cached": True,
                "model_local_path": "/somewhere/else",
            }
        )
    )
    assert "/somewhere" not in captured[-1][1]["tokenizer_source"]


class _LegacySentencePiece:
    def decode(self, ids):
        return "quick"


def test_a_sentencepiece_word_keeps_its_leading_space():
    assert token_preview_worker._token_text(_LegacySentencePiece(), 1, "▁quick") == " quick"


def test_audio_models_train_every_token_as_training_does(captured):
    _call_route(
        TokenPreviewRequest(
            model_name = "unsloth/orpheus-3b-0.1-ft",
            model_type = "audio",
            text = "hi",
            train_on_completions = True,
        )
    )
    assert captured[-1][2]["train_on_completions"] is False


def test_retiring_an_account_stops_its_preview_worker():
    from core.training import account_jobs
    from utils.account_context import AccountContext

    service = token_preview._TokenPreviewService()
    stopped = threading.Event()
    service._proc = types.SimpleNamespace(is_alive = lambda: True, terminate = stopped.set)
    account = AccountContext(account_id = "alice", username = "alice")
    service._result_account = account
    service.stop = lambda: stopped.set()
    service._account_cancel = service.stop
    assert service in set(account_jobs._services)
    try:
        account_jobs.retire_account_jobs(account)
    except RuntimeError:
        pass  # the stand-in process never reports itself stopped
    finally:
        account_jobs._retired.discard("alice")
    assert stopped.is_set()


def test_an_adapter_base_is_never_fetched(monkeypatch):
    import transformers
    from utils.models import model_config

    tried = []

    def from_pretrained(source, **kwargs):
        tried.append(source)
        raise OSError("no tokenizer files")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", from_pretrained)
    monkeypatch.setattr(
        model_config, "get_base_model_from_lora_identifier", lambda *args: "org/private-base"
    )
    with pytest.raises(OSError):
        token_preview_worker._load_tokenizer({"model_name": "org/adapter", "hf_token": None})
    assert set(tried) == {"org/adapter"}


def test_inventory_handles_are_resolved(monkeypatch):
    import models.inference as inference

    monkeypatch.setattr(
        inference, "resolve_inventory_handle", lambda v: v.replace("ref:", "/real/")
    )
    request = TokenPreviewRequest(model_name = "ref:abc", dataset_name = "ref:def", text = "hi")
    assert (request.model_name, request.dataset_name) == ("/real/abc", "/real/def")


def test_a_stop_during_a_preview_ends_the_worker_it_started(monkeypatch):
    service = token_preview._TokenPreviewService()
    stopped = []

    def fake_start(key, config):
        service._proc = types.SimpleNamespace(
            is_alive = lambda: False,
            terminate = lambda: None,
            join = lambda timeout: None,
            exitcode = 0,
            pid = None,
        )
        service._cmd_queue = types.SimpleNamespace(put = lambda item: service.stop())
        service._resp_queue = types.SimpleNamespace(
            get = lambda timeout: {"id": 1, "ok": True, "result": {}}
        )
        service._key, service._served = key, False

    real_stop_locked = service._stop_locked
    monkeypatch.setattr(service, "_start_locked", fake_start)
    monkeypatch.setattr(service, "_stop_locked", lambda: (stopped.append(True), real_stop_locked()))
    service.preview(("k",), {}, {"text": "hi"})
    assert len(stopped) == 2 and service._proc is None


def _viewer(
    monkeypatch,
    body,
    status = 200,
):
    import httpx

    from hub.services.datasets import formatting
    from hub.schemas.datasets import CheckFormatRequest

    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return types.SimpleNamespace(status_code = status, json = lambda: body)

    monkeypatch.setattr(httpx, "get", fake_get)
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_SERVER", "HF_ENDPOINT"):
        monkeypatch.delenv(var, raising = False)
    request = CheckFormatRequest(dataset_name = "org/data", train_split = "train")
    return lambda: formatting._viewer_rows(request, "hf_x", 100), calls


def _rows(n, **extra):
    return [
        {"row_idx": i, "row": {"text": f"row {i}"}, "truncated_cells": [], **extra}
        for i in range(n)
    ]


def test_viewer_rows_stand_in_only_when_complete(monkeypatch):
    features = [{"name": "text", "type": {"dtype": "string", "_type": "Value"}}]
    rows, calls = _viewer(
        monkeypatch, {"rows": _rows(100), "features": features, "num_rows_total": 5000}
    )
    assert rows() == [{"text": f"row {i}"} for i in range(100)]
    assert calls[0][0].endswith("/rows") and calls[0][1]["params"]["length"] == 100
    assert calls[0][1]["headers"] == {"Authorization": "Bearer hf_x"}
    # A dataset smaller than the pool is complete at its own size.
    rows, _ = _viewer(monkeypatch, {"rows": _rows(7), "features": features, "num_rows_total": 7})
    assert len(rows()) == 7
    # Short, cut or media answers fall back to streaming.
    for body in (
        {"rows": _rows(28), "features": features, "num_rows_total": 5000},
        {"rows": _rows(100, truncated_cells = ["text"]), "features": features},
        {"rows": _rows(100), "features": [{"name": "image", "type": {"_type": "Image"}}]},
        {"error": "not ready"},
    ):
        rows, _ = _viewer(monkeypatch, body)
        assert rows() is None
    rows, _ = _viewer(monkeypatch, {"rows": _rows(100), "features": features}, status = 404)
    assert rows() is None


def test_viewer_is_not_asked_offline_or_behind_a_mirror(monkeypatch):
    from utils import hf_endpoint

    rows, calls = _viewer(monkeypatch, {"rows": _rows(100)})
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert rows() is None
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(hf_endpoint, "browser_hf_endpoint", lambda: "https://hf-mirror.com")
    assert rows() is None
    assert calls == []


def test_only_the_token_preview_takes_viewer_rows_unchecked(monkeypatch):
    import inspect

    from hub.services.datasets import formatting
    from routes import training as training_routes

    assert "viewer_rows = True" in inspect.getsource(training_routes._token_preview_rows)
    check = inspect.getsource(formatting.check_format_response)
    assert "viewer_rows" not in check and "viewer_if_same = True" in check


def _scripted_service(monkeypatch, alive_key = None):
    service = token_preview._TokenPreviewService()
    starts = []

    def fake_start(key, config):
        starts.append(key)
        service._proc = types.SimpleNamespace(is_alive = lambda: True)
        service._cmd_queue = types.SimpleNamespace(
            put = lambda item: service._replies.append({"id": item["id"], "ok": True, "result": {}})
        )
        service._resp_queue = types.SimpleNamespace(get = lambda timeout: service._replies.pop(0))
        service._key, service._served = key, False

    service._replies = []
    monkeypatch.setattr(service, "_start_locked", fake_start)
    monkeypatch.setattr(service, "_stop_locked", lambda: None)
    if alive_key is not None:
        fake_start(alive_key, {})
        service._served = True
    return service, starts


def test_a_load_is_recorded_whenever_the_request_starts_a_worker(monkeypatch):
    recorded = []

    def record():
        recorded.append(True)
        return contextlib.nullcontext()

    # Warm for the same key: nothing loads, nothing is recorded.
    service, starts = _scripted_service(monkeypatch, alive_key = ("a",))
    service.preview(("a",), {}, {"text": "hi"}, record)
    assert recorded == [] and starts == [("a",)]
    # Another request swapped the worker in between: this one starts a worker, so it records.
    service._key = ("b",)
    service.preview(("a",), {}, {"text": "hi"}, record)
    assert recorded == [True] and starts[-1] == ("a",)


def test_a_retired_account_never_spawns_a_preview_worker(monkeypatch):
    from core.training import account_jobs

    service = token_preview._TokenPreviewService()
    spawned = []
    monkeypatch.setattr(
        service, "_spawn_locked", lambda key, config: spawned.append(service._account_inflight)
    )
    monkeypatch.setattr(account_jobs, "account_is_retired", lambda: True)
    with pytest.raises(token_preview.TokenPreviewError):
        service._start_locked(("k",), {})
    assert spawned == []
    monkeypatch.setattr(account_jobs, "account_is_retired", lambda: False)
    service._start_locked(("k",), {})
    # Retirement sees the start in flight (and refuses) for the whole spawn.
    assert spawned == [1] and service._account_inflight == 0


def test_the_pretokenized_constant_matches_the_training_one():
    from utils.datasets.pretokenized import PRETOKENIZED_FORMAT
    assert token_preview_worker.PRETOKENIZED_FORMAT == PRETOKENIZED_FORMAT


class _IdTokenizer:
    chat_template = "x"
    bos_token = eos_token = None

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)

    def __len__(self):
        return 100


def test_pretokenized_rows_show_their_own_ids_and_labels(monkeypatch):
    import utils.datasets as datasets_pkg
    from utils.datasets import chat_templates

    rows = [{"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]}]
    monkeypatch.setattr(
        datasets_pkg,
        "format_and_template_dataset",
        lambda dataset, **kwargs: {"dataset": dataset, "final_format": "pretokenized"},
    )
    monkeypatch.setattr(chat_templates, "get_training_chat_template", lambda tok, *args: tok)
    tokenizer = _IdTokenizer()
    out = token_preview_worker._preview(
        tokenizer,
        {"model_name": "m"},
        {"rows": rows, "train_on_completions": True, "max_seq_length": 4},
    )
    sample = out["samples"][0]
    assert out["final_format"] == "pretokenized"
    assert [token[0] for token in sample["tokens"]] == [1, 2, 3, 4]
    assert [token[2] for token in sample["tokens"]] == [False, False, True, True]
    assert sample["truncated_from"] == 5 and out["masking"]["applied"] is False


def test_the_recommendation_covers_the_whole_pool_not_just_the_samples(monkeypatch):
    import utils.datasets as datasets_pkg
    from utils.datasets import chat_templates

    rows = [{"input_ids": list(range(1, 11))} for _ in range(20)]
    rows[7] = {"input_ids": list(range(1, 701))}
    monkeypatch.setattr(
        datasets_pkg,
        "format_and_template_dataset",
        lambda dataset, **kwargs: {"dataset": dataset, "final_format": "pretokenized"},
    )
    monkeypatch.setattr(chat_templates, "get_training_chat_template", lambda tok, *args: tok)
    request = {"rows": rows, "num_samples": 1, "seed": 0}
    plain = token_preview_worker._preview(_IdTokenizer(), {"model_name": "m"}, dict(request))
    assert "recommended_max_seq_length" not in plain
    out = token_preview_worker._preview(
        _IdTokenizer(), {"model_name": "m"}, {**request, "measure_pool": True}
    )
    assert all(sample["num_tokens"] == 10 for sample in out["samples"])
    assert out["max_row_tokens"] == 700
    assert out["recommended_max_seq_length"] == 1024


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("dataset_template", [None, "alpaca"])
def test_alpaca_preview_uses_the_training_marker(typed, dataset_template, monkeypatch):
    import utils.datasets as datasets_pkg
    from utils.datasets import chat_templates

    class Tokenizer(_IdTokenizer):
        chat_template = chat_templates.STUDIO_ALPACA_CHAT_TEMPLATE if dataset_template else "native"

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1, 2, 3] for _ in texts]}

    monkeypatch.setattr(
        datasets_pkg,
        "format_and_template_dataset",
        lambda dataset, **kwargs: {
            "dataset": Dataset.from_dict({"text": ["example"]}),
            "final_format": "alpaca",
            "dataset_template": dataset_template,
        },
    )

    def mask(tokenizer, model_name, encoded, template):
        assert template == dataset_template
        return [[-100, -100, 3]], {"applied": True}

    monkeypatch.setattr(token_preview_worker, "_mask", mask)
    args = (
        {
            "text": "example",
            "final_format": "alpaca",
            "alpaca_serialization": "native" if dataset_template is None else None,
        }
        if typed
        else {"rows": [{"instruction": "prompt"}]}
    )
    args["train_on_completions"] = True
    result = token_preview_worker._preview(Tokenizer(), {"model_name": "test/model"}, args)
    assert result["samples"][0]["num_trained"] == 1


class _WordTokenizer(_IdTokenizer):
    chat_template = "roles"

    def __call__(self, texts, **kwargs):
        ids = [[sum(map(ord, word)) for word in text.split()] for text in texts]
        cut = kwargs.get("max_length") if kwargs.get("truncation") else None
        return {"input_ids": [row[:cut] for row in ids]}

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
        add_generation_prompt = False,
        tools = None,
        chat_template = None,
        **kwargs,
    ):
        head = [f"<tools> {len(tools)}"] if tools else []
        opening = "[{}]" if (chat_template or self.chat_template) == "swapped" else "<{}>"
        body = [f"{opening.format(m['role'])} {m['content']}" for m in messages]
        return " ".join(head + body + [opening.format("assistant")] * add_generation_prompt)


def _turns(*words):
    return [
        {"role": "assistant" if i % 2 else "user", "content": word} for i, word in enumerate(words)
    ]


@pytest.mark.parametrize("template", ["roles", "swapped"])
@pytest.mark.parametrize("masks_found", [True, False])
@pytest.mark.parametrize("train_on_completions", [True, False])
def test_answers_inside_the_prompt_are_shown_as_the_run_trains_them(
    monkeypatch, train_on_completions, masks_found, template
):
    import utils.datasets as datasets_pkg
    from utils.datasets import chat_templates

    tokenizer = _WordTokenizer()
    chat = _turns("Italy?", "Rome.", "France?", "Paris.", "Spain?", "Madrid.")
    plain = {"prompt": "<user> Italy? <assistant> Rome. <user> France? <assistant>"}
    plain["completion"] = "Paris."

    def formatted(dataset, **kwargs):
        kwargs["tokenizer"].chat_template = template

        def text(row):
            whole = row["prompt"] + row["completion"]
            if isinstance(whole, str):
                return {"text": f"{row['prompt']} {row['completion']}"}
            tools = row.get("tools") if isinstance(row.get("tools"), list) else None
            return {"text": kwargs["tokenizer"].apply_chat_template(whole, tools = tools)}

        return {"dataset": dataset.map(text), "final_format": "chatml_conversations"}

    def every_answer(tokenizer, model_name, encoded, template):
        if not masks_found:
            return [None] * len(encoded["input_ids"]), {"applied": False, "notes": []}
        answers = {
            tokenizer([word])["input_ids"][0][0]: word for word in ("Rome.", "Paris.", "Madrid.")
        }
        labels = [[i if i in answers else -100 for i in row] for row in encoded["input_ids"]]
        return labels, {"applied": True, "notes": []}

    monkeypatch.setattr(datasets_pkg, "format_and_template_dataset", formatted)
    monkeypatch.setattr(chat_templates, "get_training_chat_template", lambda tok, *args: tok)
    monkeypatch.setattr(token_preview_worker, "_mask", every_answer)
    boundary = types.ModuleType("unsloth_zoo.dataset_utils")
    boundary._prompt_completion_boundary = lambda prompt, whole: (
        len(prompt) if whole[: len(prompt)] == prompt else 0
    )
    monkeypatch.setitem(sys.modules, "unsloth_zoo", types.ModuleType("unsloth_zoo"))
    monkeypatch.setitem(sys.modules, "unsloth_zoo.dataset_utils", boundary)

    def trained(row, **settings):
        request = {"rows": [row], "train_on_completions": train_on_completions, **settings}
        [sample] = token_preview_worker._preview(tokenizer, {"model_name": "m"}, request)["samples"]
        words = sample["text"].split()[: len(sample["tokens"])]
        shown = [word for word, token in zip(words, sample["tokens"]) if token[2]]
        assert len(shown) == sample["num_trained"]
        return " ".join(word for word in shown if word[0] not in "<[" and word[-1] == ".")

    everything = not (train_on_completions)
    pair = {"prompt": chat[:3], "completion": chat[3:]}
    assert trained(pair) == ("Rome. Paris. Madrid." if everything else "Paris. Madrid.")
    for tools in ([{"name": "x"}], "not JSON"):
        shown = trained({**pair, "tools": tools})
        assert shown == ("Rome. Paris. Madrid." if everything else "Paris. Madrid.")
    assert trained(pair, max_seq_length = 5) == ("Rome." if everything else "")
    # Plain text trains from its joined text, so every answer in it counts.
    assert trained(plain) == "Rome. Paris."


@pytest.mark.parametrize(
    "folders, succeeds",
    [([None, "LLM"], True), ([None, "LLM", "tokenizer-compat"], True), ([None, "LLM"], False)],
)
def test_preview_uses_only_authorized_tokenizer_fallbacks(monkeypatch, folders, succeeds):
    from unittest.mock import Mock, call

    from transformers import AutoTokenizer

    tokenizer = object()
    root_error = ValueError("`trust_remote_code=True`" if succeeds else "bad tokenizer JSON")
    llm = tokenizer if succeeds and len(folders) == 2 else OSError("missing LLM tokenizer")
    load = Mock(side_effect = [root_error, llm, tokenizer])
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    config = {"model_name": "org/qwen4", "hf_token": "test-token"}
    if succeeds:
        assert token_preview_worker._load_tokenizer(config) is tokenizer
    else:
        with pytest.raises(ValueError) as exc:
            token_preview_worker._load_tokenizer(config)
        assert exc.value is root_error
    kwargs = {"token": "test-token", "trust_remote_code": False}
    expected = [call("org/qwen4", **kwargs)]
    expected += [call("org/qwen4", subfolder = folder, **kwargs) for folder in folders[1:]]
    assert load.call_args_list == expected
