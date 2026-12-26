# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import http.server
import json
import threading
import urllib.error
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

import unsloth_cli.commands.chat as chatmod
from unsloth_cli import _inference as inference
from unsloth_cli import _model_catalog as cat

LOADED = "unsloth/Qwen3-0.6B-GGUF"
GEMMA = "/models/gemma-3-270m-it-Q4_K_M.gguf"
QWEN = "/models/Qwen3-0.6B-Q4_K_M.gguf"
IDLE = {"active_model": None, "loaded": [], "loading": [], "load_in_flight": False}
BUSY = {
    "active_model": LOADED,
    "model_identifier": LOADED,
    "is_gguf": True,
    "gguf_variant": "Q4_K_M",
    "loaded": [LOADED],
    "loading": [],
    "load_in_flight": False,
    "multi_model_mode": "off",
}


@pytest.fixture
def studio(monkeypatch):
    state = {"status": dict(BUSY), "loads": [], "refuse": None, "deferred": False}

    class Studio(http.server.BaseHTTPRequestHandler):
        def _send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/api/inference/status"):
                from urllib.parse import parse_qs, urlsplit

                model = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
                state.setdefault("queries", []).append(model)
                self._send(200, state.get("kept", {}).get(model, state["status"]))
            else:
                self._send(404, {"detail": "Not Found"})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/chat/completions":
                state["chat"] = payload
                state.setdefault("turns", []).append(payload.get("model"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'
                )
                return
            if self.path != "/api/inference/load":
                self._send(404, {"detail": "Not Found"})
                return
            state["loads"].append(payload)
            if state["refuse"] and state["deferred"]:
                self._send(
                    200, {"_deferred_error": {"status_code": 409, "detail": state["refuse"]}}
                )
                return
            if state["refuse"]:
                self._send(409, {"detail": state["refuse"]})
                return
            self._send(
                200,
                {
                    "status": "loaded",
                    "model": state.get("echo", payload["model_path"]),
                    "is_gguf": True,
                },
            )

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Studio)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(inference, "find_studio_server", lambda *a, **k: base)
    monkeypatch.setattr(inference, "verify_studio_identity", lambda *a, **k: True)
    monkeypatch.setattr(inference, "_studio_token", lambda: "token")
    monkeypatch.setattr(chatmod, "ensure_studio_backend_path", lambda: None)
    monkeypatch.setattr(chatmod, "_compare_needs_second_model", lambda: False)
    monkeypatch.setattr(
        cat,
        "list_chat_models",
        lambda: [
            cat.ModelEntry("Downloaded", "gemma-3-270m-it-GGUF", "Q4_K_M", GEMMA),
            cat.ModelEntry("Downloaded", "Qwen3-0.6B-GGUF", "Q4_K_M", QWEN),
        ],
    )
    monkeypatch.setattr(
        chatmod,
        "resolve_model_config",
        lambda model, **k: SimpleNamespace(
            display_name = model, is_gguf = True, is_lora = False, base_model = None, gguf_variant = None
        ),
    )
    monkeypatch.delenv("HF_TOKEN", raising = False)
    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising = False)
    yield state
    server.shutdown()
    server.server_close()


def _chat(answers, *args):
    cli = typer.Typer()
    cli.command()(chatmod.chat)
    return CliRunner().invoke(cli, list(args), input = answers, catch_exceptions = False)


def test_enter_keeps_the_model_studio_has_loaded(studio):
    result = _chat("\n/exit\n")

    assert result.exit_code == 0, result.output
    assert [load["model_path"] for load in studio["loads"]] == [LOADED]
    assert studio["loads"][0]["expected_resident"] == [LOADED, "Q4_K_M"]
    assert "Switching" not in result.output


def test_picker_hides_the_resident_file_but_keeps_other_quants(studio, monkeypatch, tmp_path):
    inference.ensure_studio_backend_path(seed_cache_env = False)
    from hub.utils import gguf, gguf_sources

    snapshot = tmp_path / "cache" / "snapshots" / "revision"
    copy = tmp_path / "other" / "snapshots" / "revision"
    snapshots = [snapshot, copy]
    monkeypatch.setattr(
        gguf_sources, "gguf_cache_snapshots", lambda repo: snapshots if repo == LOADED else []
    )
    variants = [
        SimpleNamespace(quant = quant, filename = f"model-{quant}.gguf") for quant in ("Q4_K_M", "Q8_0")
    ]
    monkeypatch.setattr(gguf, "list_local_gguf_variants", lambda path: (variants, False))
    cached = str(snapshot / variants[0].filename)
    other = str(snapshot / variants[1].filename)
    rows = [
        cat.ModelEntry("Downloaded", "cached copy", "Q4_K_M", cached),
        cat.ModelEntry("Downloaded", "higher precision", "Q8_0", other),
        cat.ModelEntry("Downloaded", "independent file", "Q4_K_M", QWEN),
    ]
    monkeypatch.setattr(cat, "list_chat_models", lambda: rows)
    result = _chat("2\ny\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "cached copy" not in result.output
    assert "independent file" in result.output
    assert [load["model_path"] for load in studio["loads"]] == [other]

    snapshots.append(tmp_path / "cache" / "snapshots" / "older")
    assert cached not in chatmod._resident_targets(LOADED, "Q4_K_M")


def test_picker_lists_a_loaded_local_path_once(studio, monkeypatch):
    studio["status"] = {**BUSY, "model_identifier": QWEN}
    result = _chat("\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Enter = 1" in result.output
    assert "Qwen3-0.6B-GGUF" not in result.output
    assert [load["model_path"] for load in studio["loads"]] == [QWEN]


def test_picking_another_model_asks_before_unloading_the_loaded_one(studio):
    result = _chat("2\nn\n")

    assert result.exit_code == 1
    assert "Switching the Unsloth server from Qwen3-0.6B-GGUF to gemma-3-270m-it-GGUF." in (
        result.output
    )
    assert studio["loads"] == []


def test_confirmed_switch_loads_the_picked_model(studio):
    result = _chat("2\ny\n/exit\n")

    assert result.exit_code == 0, result.output
    assert [load["model_path"] for load in studio["loads"]] == [GEMMA]


def test_pick_on_an_idle_studio_loads_only_while_it_stays_idle(studio):
    studio["status"] = dict(IDLE)

    result = _chat("\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "Switching" not in result.output
    assert [(load["model_path"], load.get("require_idle")) for load in studio["loads"]] == [
        (GEMMA, True)
    ]


ACTIVE_GENERATIONS = {
    "error": "active_generations",
    "message": "Loading a model would stop 1 chat that is still generating. Stop them first, "
    "or retry with force_cancel_active.",
    "running": 1,
}


@pytest.mark.parametrize("deferred", [False, True])
def test_load_refused_during_a_generation_says_why(studio, deferred):
    studio["refuse"] = ACTIVE_GENERATIONS
    studio["deferred"] = deferred

    result = _chat("\n/exit\n")

    assert result.exit_code == 1
    assert (
        "Model load failed: HTTP Error 409: Loading a model would stop 1 chat that is still "
        "generating." in result.output
    )


def test_unsloth_start_load_refusal_says_why():
    import io

    from unsloth_cli.commands import start

    body = io.BytesIO(json.dumps({"detail": ACTIVE_GENERATIONS}).encode())
    exc = urllib.error.HTTPError("http://127.0.0.1/api/inference/load", 409, "Conflict", {}, body)

    assert start._http_error_detail(exc) == ACTIVE_GENERATIONS["message"]


@pytest.mark.parametrize(
    "change", [{"model_identifier": "other/repo"}, {"gguf_variant": "Q8_0"}, {"loading": ["other"]}]
)
def test_picker_rejects_a_stale_default(studio, monkeypatch, change):
    monkeypatch.setattr(chatmod, "studio_chat_status", lambda: BUSY)
    studio["status"].update(change)
    result = _chat("\n/exit\n")
    assert result.exit_code == 1
    assert "Studio changed" in result.output
    assert not studio["loads"]


def test_picker_does_not_replace_a_pending_load(studio):
    studio["status"] = {**IDLE, "load_in_flight": True}
    result = _chat("\n/exit\n")
    assert result.exit_code == 1
    assert not studio["loads"]


def test_native_gguf_attaches_without_loading_its_display_label(studio, monkeypatch):
    studio["status"].update(
        model_identifier = None, active_model = "native.gguf", native_load_id = "load-A"
    )
    monkeypatch.setattr(
        chatmod, "resolve_model_config", lambda *a, **k: pytest.fail("label is not a path")
    )
    result = _chat("\nHi\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "hello" in result.output
    assert "model" not in studio["chat"]
    assert studio["chat"]["expected_native_load_id"] == "load-A"
    assert "native.gguf" in result.output
    assert not studio["loads"]


def test_switch_from_native_gguf_rechecks_the_label(studio):
    studio["status"].update(
        model_identifier = None, active_model = "native.gguf", native_load_id = "load-A"
    )
    result = _chat("2\ny\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Switching" in result.output
    assert studio["loads"][0]["model_path"] == GEMMA
    assert studio["loads"][0]["expected_resident"] == ["load-A", "Q4_K_M"]
    assert "require_idle" not in studio["loads"][0]


def test_native_picker_rejects_another_file_with_the_same_label_and_quant(studio, monkeypatch):
    studio["status"].update(
        model_identifier = None, active_model = "native.gguf", native_load_id = "load-B"
    )
    monkeypatch.setattr(
        chatmod, "studio_chat_status", lambda: {**studio["status"], "native_load_id": "load-A"}
    )
    result = _chat("\n/exit\n")
    assert result.exit_code == 1
    assert "Studio changed" in result.output
    assert not studio["loads"]


def test_a_warm_hub_gguf_does_not_require_local_hub_access(studio, monkeypatch):
    monkeypatch.setattr(
        chatmod, "resolve_model_config", lambda *a, **k: pytest.fail("unexpected Hub lookup")
    )
    result = _chat("\n/exit\n")
    assert result.exit_code == 0, result.output
    assert studio["loads"][0]["model_path"] == LOADED
    assert studio["loads"][0]["gguf_variant"] == "Q4_K_M"


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_managed_engine_gguf_skips_the_local_runtime_check(studio, monkeypatch, engine):
    studio["status"].update(is_gguf = False, engine = engine)
    monkeypatch.setattr(
        chatmod, "resolve_model_config", lambda *a, **k: pytest.fail("unexpected local preflight")
    )
    result = _chat("\n/exit\n")
    assert result.exit_code == 0, result.output
    assert studio["loads"][0]["model_path"] == LOADED
    assert studio["loads"][0]["gguf_variant"] == "Q4_K_M"


def test_an_embedding_gguf_is_not_the_chat_default_but_switching_still_asks(studio):
    studio["status"].update(is_embedding = True)
    result = _chat("\ny\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Loaded in Unsloth" not in result.output
    assert "Switching" in result.output
    assert studio["loads"][0]["expected_resident"] == [LOADED, "Q4_K_M"]
    assert studio["loads"][0]["model_path"] == GEMMA


def test_native_session_rechecks_the_file_before_each_turn(studio, monkeypatch):
    studio["status"].update(
        model_identifier = None, active_model = "native.gguf", native_load_id = "load-A"
    )
    original = inference.HttpChatBackend.stream

    def replaced(backend, *args, **kwargs):
        studio["status"]["native_load_id"] = "load-B"
        return original(backend, *args, **kwargs)

    monkeypatch.setattr(inference.HttpChatBackend, "stream", replaced)
    result = _chat("\nHi\n/exit\n")
    assert "loaded model changed" in result.output
    assert "chat" not in studio
    assert not studio["loads"]


@pytest.mark.parametrize("option", [("--context-length", "8192"), ("--speculative-type", "off")])
def test_native_attach_refuses_load_overrides(studio, option):
    studio["status"].update(
        model_identifier = None, active_model = "native.gguf", native_load_id = "load-A"
    )
    result = _chat("\n/exit\n", *option)
    assert result.exit_code != 0
    assert "load options" in result.output
    assert not studio["loads"]


def test_speech_recognition_is_not_the_chat_default_but_switching_still_asks(studio):
    whisper = "openai/whisper-large-v3"
    studio["status"].update(
        model_identifier = whisper,
        active_model = whisper,
        is_gguf = False,
        is_audio = True,
        audio_type = "whisper",
        gguf_variant = None,
    )
    result = _chat("\ny\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Loaded in Unsloth" not in result.output
    assert "Switching" in result.output
    assert studio["loads"][0]["expected_resident"] == [whisper, None]
    assert studio["loads"][0]["model_path"] == GEMMA


def test_diffusion_gemma_is_a_chat_option_with_an_empty_catalog(studio, monkeypatch):
    gemma = "unsloth/DiffusionGemma-GGUF"
    studio["status"].update(
        model_identifier = gemma, active_model = gemma, loaded = [gemma], is_diffusion = True
    )
    monkeypatch.setattr(cat, "list_chat_models", lambda: [])
    result = _chat("\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Switching" not in result.output
    assert studio["loads"][0]["expected_resident"] == [gemma, "Q4_K_M"]


@pytest.mark.parametrize(
    "capability", [{"task": "text-to-image"}, {"capabilities": {"can_chat": False}}]
)
def test_non_chat_diffusion_is_excluded_by_task_or_capability(studio, capability):
    studio["status"].update(is_diffusion = True, **capability)
    result = _chat("\ny\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Loaded in Unsloth" not in result.output
    assert "Switching" in result.output
    assert studio["loads"][0]["model_path"] == GEMMA


def test_reusing_mlx_keeps_the_loaded_precision_folder(studio):
    repo = "org/model-mlx"
    studio["status"].update(
        model_identifier = repo,
        active_model = repo,
        is_gguf = False,
        is_mlx = True,
        gguf_variant = "8-bit",
        loaded = [repo],
    )
    result = _chat("\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "8-bit" in result.output
    assert studio["loads"][0]["expected_resident"] == [repo, "8-bit"]
    assert studio["loads"][0]["gguf_variant"] == "8-bit"


@pytest.mark.parametrize("adapter", [True, False])
def test_resident_uses_cached_config_only_for_adapters(studio, monkeypatch, tmp_path, adapter):
    inference.ensure_studio_backend_path(seed_cache_env = False)
    from utils import hf_cache_settings

    repo = "Org/Chat"
    studio["status"].update(
        model_identifier = repo, active_model = repo, loaded = [repo], is_gguf = False, gguf_variant = None
    )
    cache = tmp_path / "models--Org--Chat"
    snapshot = cache / "snapshots" / "active"
    snapshot.mkdir(parents = True)
    (cache / "snapshots" / "newer").mkdir()
    (cache / "refs").mkdir()
    (cache / "refs" / "main").write_text("active")
    (snapshot / ("adapter_config.json" if adapter else "config.json")).write_text("{}")
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = tmp_path)
    )
    resolved = []

    def config(model, **kwargs):
        resolved.append(model)
        return SimpleNamespace(display_name = repo, is_lora = adapter, is_gguf = False, base_model = "base")

    monkeypatch.setattr(chatmod, "resolve_model_config", config)
    result = _chat("\n/exit\n", *(["--compare"] if adapter else []))
    assert result.exit_code == 0, result.output
    assert resolved == [str(snapshot) if adapter else repo]
    assert studio["loads"][0]["model_path"] == repo
    assert studio["loads"][0]["expected_resident"] == [repo, None]


@pytest.mark.parametrize("pick", ["", "2"])
def test_empty_primary_shows_and_guards_the_kept_model(studio, pick):
    studio["status"] = dict(
        IDLE, serving_checkpoints = [LOADED], serving_quants = ["Q4_K_M"], multi_model_mode = "fit"
    )
    studio["kept"] = {LOADED: dict(BUSY, multi_model_mode = "fit")}
    result = _chat(f"{pick}\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Loaded in Unsloth" in result.output
    assert studio["loads"][0]["model_path"] == (GEMMA if pick else LOADED)
    assert studio["loads"][0]["expected_resident"] == [LOADED, "Q4_K_M"]
    assert "require_idle" not in studio["loads"][0]


@pytest.mark.parametrize("quant", ["Q4_K_M", "distilled/model-Q4_K_M"])
def test_local_directory_quant_uses_a_bare_load_path_and_scoped_chat_key(studio, tmp_path, quant):
    folder = str(tmp_path / "weights")
    selected = f"{folder}:{quant}"
    studio["status"].update(
        model_identifier = selected,
        active_model = "weights",
        multi_model_mode = "always",
        serving_checkpoints = [selected, f"{folder}:Q8_0"],
        gguf_variant = quant,
        serving_quants = [quant, "Q8_0"],
    )
    result = _chat("\nHi\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "1. weights" in result.output
    assert studio["loads"][0]["expected_resident"] == [selected, quant]
    assert studio["loads"][0]["model_path"] == folder
    assert studio["loads"][0]["gguf_variant"] == quant
    assert studio["chat"]["model"] == selected


@pytest.mark.parametrize("remaining", ["Q4_K_M", "Q8_0"])
def test_scoped_local_guard_tracks_the_quant_when_its_sibling_unloads(
    studio, monkeypatch, tmp_path, remaining
):
    folder = str(tmp_path / "weights")
    selected = f"{folder}:Q4_K_M"
    studio["status"].update(
        model_identifier = selected,
        active_model = "weights",
        multi_model_mode = "always",
        serving_checkpoints = [selected, f"{folder}:Q8_0"],
        serving_quants = ["Q4_K_M", "Q8_0"],
    )
    original = inference.HttpChatBackend.stream

    def unload_sibling(backend, *args, **kwargs):
        studio["status"].update(
            model_identifier = folder,
            gguf_variant = remaining,
            serving_checkpoints = [folder],
            serving_quants = [remaining],
        )
        return original(backend, *args, **kwargs)

    monkeypatch.setattr(inference.HttpChatBackend, "stream", unload_sibling)
    result = _chat("\nHi\n/exit\n")
    if remaining == "Q4_K_M":
        assert "hello" in result.output
        assert studio["chat"]["model"] == selected
    else:
        assert "no longer loaded" in result.output
        assert "chat" not in studio


def test_kept_hub_quant_stays_pinned_across_turns_with_an_empty_primary(studio):
    selected, sibling = f"{LOADED}:Q4_K_M", f"{LOADED}:Q8_0"
    studio["status"] = dict(
        IDLE,
        serving_checkpoints = [selected, sibling],
        serving_quants = ["Q4_K_M", "Q8_0"],
        multi_model_mode = "always",
    )
    studio["kept"] = {
        selected: dict(BUSY, model_identifier = selected, multi_model_mode = "always"),
        sibling: dict(
            BUSY, model_identifier = sibling, gguf_variant = "Q8_0", multi_model_mode = "always"
        ),
    }
    studio["echo"] = LOADED
    result = _chat("\nHi\nAgain\n/exit\n")
    assert result.exit_code == 0, result.output
    assert studio["turns"] == [selected, selected]
    assert f"{selected}:Q4_K_M" not in studio["queries"]
    assert studio["loads"][0]["expected_resident"] == [selected, "Q4_K_M"]
    assert studio["loads"][0]["model_path"] == LOADED
    assert studio["loads"][0]["gguf_variant"] == "Q4_K_M"


def test_native_attach_refuses_an_image_generator_before_chat(studio, monkeypatch):
    studio["status"].update(
        model_identifier = None, active_model = "native.gguf", native_load_id = "load-A"
    )
    monkeypatch.setattr(inference.HttpChatBackend, "_require_image_swap_support", lambda self: None)
    result = _chat("\n/exit\n", "--image-generator", "org/image")
    assert result.exit_code != 0
    assert "--image-generator" in result.output
    assert "path" in result.output
    assert not studio["loads"]
    assert "chat" not in studio


def _resolved(monkeypatch):
    asked = []
    real = chatmod.resolve_model_config
    monkeypatch.setattr(
        chatmod, "resolve_model_config", lambda model, **k: asked.append(model) or real(model, **k)
    )
    return asked


@pytest.mark.parametrize("typed", [LOADED, f"{LOADED}:Q4_K_M", LOADED.lower()])
def test_a_typed_model_the_server_has_loaded_is_not_looked_up_first(studio, monkeypatch, typed):
    asked = _resolved(monkeypatch)
    result = _chat("hi\n/exit\n", typed)

    assert result.exit_code == 0, result.output
    assert asked == []
    assert f"Chatting with {LOADED.rsplit('/', 1)[-1]} (Q4_K_M)" in result.output
    assert "hello" in result.output
    assert [load["model_path"] for load in studio["loads"]] == [typed]
    assert "expected_resident" not in studio["loads"][0]


@pytest.mark.parametrize(
    "typed, status",
    [
        (f"{LOADED}:Q8_0", {}),
        ("org/Other-GGUF", {}),
        (LOADED, {"is_gguf": False, "gguf_variant": None}),
        (LOADED, {"yours": False}),
        (LOADED, {"loading": [LOADED]}),
        (LOADED, {"model_identifier": None}),
        (LOADED, IDLE | {"model_identifier": None}),
    ],
    ids = "quant model not-gguf not-yours loading native idle".split(),
)
def test_any_other_typed_model_is_looked_up_as_before(studio, monkeypatch, typed, status):
    studio["status"].update(status)
    asked = _resolved(monkeypatch)
    result = _chat("/exit\n", typed)

    assert result.exit_code == 0, result.output
    assert asked == [typed]


def test_compare_is_still_refused_for_a_loaded_gguf(studio):
    result = _chat("/exit\n", LOADED, "--compare")

    assert result.exit_code == 1
    assert "GGUF models can't toggle adapters" in result.output
    assert studio["loads"] == []


def test_a_server_that_left_after_the_check_means_a_local_load(studio, monkeypatch):
    asked, loaded = _resolved(monkeypatch), []
    monkeypatch.setattr(chatmod, "connect_studio_server", lambda *a, **k: None)
    monkeypatch.setattr(
        chatmod,
        "load_chat_backend",
        lambda model, **k: loaded.append(model) or SimpleNamespace(close = lambda: None),
    )
    result = _chat("/exit\n", LOADED)

    assert result.exit_code == 0, result.output
    assert asked == loaded == [LOADED]


def test_a_typed_model_looks_for_the_server_once(studio, monkeypatch):
    looked = []
    monkeypatch.setattr(inference, "find_studio_server", lambda *a, **k: looked.append(1))
    monkeypatch.setattr(
        chatmod, "load_chat_backend", lambda *a, **k: SimpleNamespace(close = lambda: None)
    )
    result = _chat("/exit\n", LOADED)

    assert result.exit_code == 0, result.output
    assert looked == [1]
