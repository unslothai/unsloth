# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

gguf = pytest.importorskip("gguf")

from test_llama_cpp_placement import _backend, _launch  # noqa: E402

import routes.models as models_routes  # noqa: E402
import utils.models.model_config as model_config  # noqa: E402
from core.inference.llama_cpp import (  # noqa: E402
    GgufLoadIntent,
    LlamaCppBackend,
    _with_studio_lora,
    _without_studio_lora,
)
from utils.models.gguf_lora import (  # noqa: E402
    GGUF_LORA_MANIFEST,
    read_gguf_lora_keys,
    resolve_gguf_lora,
)
from utils.models.model_config import ModelConfig  # noqa: E402

GENERIC_REFUSAL = "This GGUF is a LoRA adapter and needs a matching base model."


def _write(
    path: Path,
    kind: str,
    stamp: dict | None = None,
    *,
    elements: int = 64,
) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    writer = gguf.GGUFWriter(str(path), arch = "qwen3")
    writer.add_type(kind)
    writer.add_name(path.stem)
    if kind == "adapter":
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", 16.0)
    for key, value in (stamp or {}).items():
        if isinstance(value, int):
            writer.add_uint64(key, value)
        else:
            writer.add_string(key, value)
    name = "blk.0.attn_q.weight.lora_a" if kind == "adapter" else "token_embd.weight"
    writer.add_tensor(name, np.zeros(elements, dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _stamp(
    base: Path,
    *,
    size: int | None = None,
    repo: str | None = None,
) -> dict:
    stamp = {
        "adapter.unsloth.base_gguf": base.name,
        "adapter.unsloth.base_gguf.size": base.stat().st_size if size is None else size,
    }
    if repo:
        stamp["adapter.unsloth.base_gguf.repo"] = repo
    return stamp


@pytest.fixture
def base(tmp_path) -> Path:
    return _write(tmp_path / "bases" / "Qwen3-0.6B-Q4_K_M.gguf", "model", elements = 4096)


def _no_hub(monkeypatch):
    monkeypatch.setattr(model_config, "is_vision_model", lambda *a, **k: False)


class TestTheBaseIsFound:
    def test_from_the_training_manifest(self, tmp_path, base, monkeypatch):
        _no_hub(monkeypatch)
        run = tmp_path / "outputs" / "run1"
        lora = _write(run / "run1-lora-f16.gguf", "adapter")
        (run / "adapter_config.json").write_text("{}")
        (run / GGUF_LORA_MANIFEST).write_text(
            json.dumps(
                {
                    "base_gguf": str(base),
                    "lora_gguf": lora.name,
                    "outtype": "f16",
                    "architecture": "qwen3",
                }
            )
        )
        config = ModelConfig.from_identifier(str(run))
        assert config is not None and config.is_gguf and not config.is_lora
        assert config.gguf_file == str(base)
        assert config.gguf_lora_file == str(lora)
        assert config.identifier == str(run)
        assert "run1-lora-f16" in config.display_name and "Qwen3-0.6B" in config.display_name

    def test_a_manifest_naming_a_path_outside_its_folder_is_ignored(self, tmp_path, base):
        run = tmp_path / "run"
        _write(tmp_path / "elsewhere.gguf", "adapter")
        run.mkdir()
        (run / GGUF_LORA_MANIFEST).write_text(
            json.dumps({"base_gguf": str(base), "lora_gguf": "../elsewhere.gguf"})
        )
        assert resolve_gguf_lora(run) is None

    def test_from_the_stamp_next_to_the_adapter(self, tmp_path, base, monkeypatch):
        _no_hub(monkeypatch)
        folder = tmp_path / "exports" / "my-finetune"
        local_base = folder / base.name
        local_base.parent.mkdir(parents = True)
        local_base.write_bytes(base.read_bytes())
        lora = _write(folder / "my-finetune-lora-q8_0.gguf", "adapter", _stamp(base))
        keys = read_gguf_lora_keys(lora)
        assert keys["general.type"] == "adapter"
        assert keys["adapter.unsloth.base_gguf.size"] == base.stat().st_size

        config = ModelConfig.from_identifier(str(lora))
        assert config.gguf_file == str(local_base)
        assert config.gguf_lora_file == str(lora)

    def test_from_the_stamp_through_export_metadata(self, tmp_path, base, monkeypatch):
        _no_hub(monkeypatch)
        folder = tmp_path / "exports" / "ft"
        lora = _write(folder / "ft-lora-f16.gguf", "adapter", _stamp(base))
        (folder / "export_metadata.json").write_text(json.dumps({"base_model": str(base.parent)}))
        config = ModelConfig.from_identifier(str(folder))
        assert config.gguf_file == str(base)
        assert config.gguf_lora_file == str(lora)

    def test_from_the_local_hf_cache_of_the_recorded_repo(self, tmp_path, base, monkeypatch):
        snapshot = tmp_path / "hub" / "models--unsloth--Qwen3-0.6B-GGUF" / "snapshots" / "abc"
        cached = snapshot / base.name
        cached.parent.mkdir(parents = True)
        cached.write_bytes(base.read_bytes())
        lora = _write(
            tmp_path / "exp" / "a-lora-f16.gguf",
            "adapter",
            _stamp(base, repo = "unsloth/Qwen3-0.6B-GGUF"),
        )
        seen = []

        def snapshots(repo_id, cache_dir = None):
            seen.append(repo_id)
            yield snapshot

        monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", snapshots)
        target = resolve_gguf_lora(lora)
        assert seen == ["unsloth/Qwen3-0.6B-GGUF"]
        assert target.base_gguf == str(cached)

    def test_the_stamped_digest_picks_the_trained_on_cached_revision(
        self, tmp_path, base, monkeypatch
    ):
        repo_dir = tmp_path / "hub" / "models--unsloth--Qwen3-0.6B-GGUF"
        blobs = repo_dir / "blobs"
        blobs.mkdir(parents = True)
        snapshots = []
        for rev, digest in (("aaa", "1" * 64), ("bbb", "2" * 64)):
            (blobs / digest).write_bytes(base.read_bytes())
            snap = repo_dir / "snapshots" / rev
            snap.mkdir(parents = True)
            (snap / base.name).symlink_to(blobs / digest)
            snapshots.append(snap)
        stamp = _stamp(base, repo = "unsloth/Qwen3-0.6B-GGUF")
        stamp["adapter.unsloth.base_gguf.sha256"] = "2" * 64
        lora = _write(tmp_path / "exp" / "a-lora-f16.gguf", "adapter", stamp)
        monkeypatch.setattr(
            model_config,
            "_iter_hf_cache_snapshots",
            lambda repo_id, cache_dir = None: iter(snapshots),
        )
        assert resolve_gguf_lora(lora).base_gguf == str(snapshots[1] / base.name)

    def test_a_file_with_the_name_but_another_size_is_not_the_base(self, tmp_path, base):
        folder = tmp_path / "exp"
        lora = _write(folder / "a-lora-f16.gguf", "adapter", _stamp(base, size = 123))
        (folder / base.name).write_bytes(base.read_bytes())
        target = resolve_gguf_lora(lora)
        assert target is not None and target.base_gguf is None
        assert target.base_name == base.name

    def test_a_folder_with_the_adapter_beside_its_base_loads_the_pair(
        self, tmp_path, base, monkeypatch
    ):
        _no_hub(monkeypatch)
        folder = tmp_path / "pair"
        local_base = folder / base.name
        local_base.parent.mkdir(parents = True)
        local_base.write_bytes(base.read_bytes())
        lora = _write(folder / "ft-lora-f16.gguf", "adapter", _stamp(base))
        config = ModelConfig.from_identifier(str(folder))
        assert config.gguf_file == str(local_base)
        assert config.gguf_lora_file == str(lora)

    def test_an_adapter_stamped_for_another_file_leaves_the_folder_model_alone(
        self, tmp_path, base, monkeypatch
    ):
        _no_hub(monkeypatch)
        folder = tmp_path / "mixed"
        local_base = folder / base.name
        local_base.parent.mkdir(parents = True)
        local_base.write_bytes(base.read_bytes())
        _write(folder / "ft-lora-f16.gguf", "adapter", _stamp(base, size = 123))
        config = ModelConfig.from_identifier(str(folder))
        assert config.gguf_file == str(local_base)
        assert config.gguf_lora_file is None

    def test_a_split_base_matches_the_stamped_total_of_its_shards(self, tmp_path, base):
        folder = tmp_path / "split"
        first = _write(folder / "Big-Q4_K_M-00001-of-00002.gguf", "model", elements = 4096)
        second = _write(folder / "Big-Q4_K_M-00002-of-00002.gguf", "model", elements = 2048)
        total = first.stat().st_size + second.stat().st_size
        lora = _write(folder / "big-lora-f16.gguf", "adapter", _stamp(first, size = total))
        assert resolve_gguf_lora(lora).base_gguf == str(first)

    def test_a_full_model_folder_still_loads_the_model(self, base, monkeypatch):
        _no_hub(monkeypatch)
        config = ModelConfig.from_identifier(str(base.parent))
        assert config.gguf_file == str(base)
        assert config.gguf_lora_file is None


class TestAnUnresolvedAdapterIsRefused:
    def test_the_refusal_names_the_stamped_base(self, tmp_path, base, monkeypatch):
        _no_hub(monkeypatch)
        lora = _write(tmp_path / "exp" / "a-lora-f16.gguf", "adapter", _stamp(base))
        config = ModelConfig.from_identifier(str(lora))
        assert config.gguf_file == str(lora) and config.gguf_lora_file is None
        message = LlamaCppBackend._non_chat_gguf_refusal_for_path(str(lora), str(lora))
        assert message is not None and "LoRA adapter" in message and base.name in message

    def test_the_refusal_names_the_manifest_base(self, tmp_path):
        run = tmp_path / "run"
        lora = _write(run / "r-lora-f16.gguf", "adapter")
        (run / GGUF_LORA_MANIFEST).write_text(
            json.dumps(
                {"base_gguf": str(tmp_path / "gone" / "Base-Q4_K_M.gguf"), "lora_gguf": lora.name}
            )
        )
        assert resolve_gguf_lora(run).base_gguf is None
        message = LlamaCppBackend._non_chat_gguf_refusal_for_path(str(lora), str(run))
        assert "Base-Q4_K_M.gguf" in message

    def test_an_unstamped_adapter_keeps_the_existing_text(self, tmp_path):
        lora = _write(tmp_path / "plain-lora.gguf", "adapter")
        assert resolve_gguf_lora(lora).base_name is None
        message = LlamaCppBackend._non_chat_gguf_refusal_for_path(str(lora), "plain")
        assert message.startswith(GENERIC_REFUSAL)


class TestTheLaunch:
    def test_lora_is_in_the_argv_exactly_once_and_not_inherited(self, tmp_path):
        backend, model = _backend(tmp_path, vulkan = False, memory = [(0, 80_000, 80_000)])
        lora = _write(tmp_path / "adapter-lora-f16.gguf", "adapter")
        captured = _launch(backend, model, gguf_lora_path = str(lora), extra_args = ["--top-k", "5"])
        cmd = captured["cmd"]
        assert cmd.count("--lora") == 1
        assert cmd[cmd.index("--lora") + 1] == str(lora)
        assert cmd[cmd.index("-m") + 1] == str(model)
        assert backend.extra_args == ["--top-k", "5"]
        assert backend.gguf_lora == lora.name
        assert str(lora) in backend._sidecar_weight_files()
        assert not backend.matches_load_source(
            GgufLoadIntent(model_identifier = "test", gguf_path = str(model))
        )

    def test_no_adapter_no_lora(self, tmp_path):
        backend, model = _backend(tmp_path, vulkan = False, memory = [(0, 80_000, 80_000)])
        cmd = _launch(backend, model)["cmd"]
        assert "--lora" not in cmd
        assert backend.gguf_lora is None

    def test_a_re_export_to_the_same_path_is_a_new_load(self, tmp_path):
        backend, model = _backend(tmp_path, vulkan = False, memory = [(0, 80_000, 80_000)])
        lora = _write(tmp_path / "adapter-lora-f16.gguf", "adapter")
        _launch(backend, model, gguf_lora_path = str(lora))
        intent = GgufLoadIntent(
            model_identifier = "test", gguf_path = str(model), gguf_lora_path = str(lora)
        )
        assert backend.matches_load_source(intent)
        lora.unlink()
        _write(lora, "adapter", elements = 128)
        assert not backend.matches_load_source(intent)

    def test_the_virtualised_metal_replay_intent_keeps_only_the_caller_extras(
        self, tmp_path, monkeypatch
    ):
        import core.inference.llama_cpp as llama_cpp

        monkeypatch.setattr(llama_cpp, "_metal_device_is_paravirtual", lambda: True)
        backend, model = _backend(tmp_path, vulkan = False, memory = [(0, 80_000, 80_000)])
        lora = _write(tmp_path / "adapter-lora-f16.gguf", "adapter")
        cmd = _launch(backend, model, gguf_lora_path = str(lora))["cmd"]
        assert cmd.count("--lora") == 1
        assert "--lora" not in (backend._last_load_intent.extra_args or ())
        assert backend._last_load_intent.gguf_lora_path == str(lora)

    def test_a_missing_adapter_fails_before_launch(self, tmp_path):
        backend, model = _backend(tmp_path, vulkan = False, memory = [(0, 80_000, 80_000)])
        with pytest.raises(FileNotFoundError, match = "LoRA adapter GGUF not found"):
            _launch(backend, model, gguf_lora_path = str(tmp_path / "missing.gguf"))

    def test_the_helpers_round_trip(self):
        args = ["--lora", "/user.gguf", "-c", "0"]
        added = _with_studio_lora(args, "/studio.gguf")
        assert added == ["--lora", "/user.gguf", "-c", "0", "--lora", "/studio.gguf"]
        assert _without_studio_lora(added, "/studio.gguf") == args
        assert _with_studio_lora(None, None) == []


def test_the_memory_estimate_charges_the_adapter(tmp_path):
    import routes.inference as ri
    from test_estimator_flash_attn_parity import _QWEN3_FIELDS, _make_gguf_bytes

    fields = {"general.architecture": "qwen3"}
    fields.update({f"qwen3.{k}": v for k, v in _QWEN3_FIELDS.items()})
    model = tmp_path / "qwen3-shaped.gguf"
    model.write_bytes(_make_gguf_bytes("qwen3", fields))
    lora = _write(tmp_path / "adapter-lora-f16.gguf", "adapter", elements = 256 * 1024)
    size = lora.stat().st_size

    def config(lora_file):
        return SimpleNamespace(
            identifier = "local",
            gguf_file = str(model),
            is_gguf = True,
            gguf_variant = None,
            gguf_mmproj_file = None,
            gguf_mtp_file = None,
            gguf_dspark_file = None,
            gguf_dflash_file = None,
            gguf_lora_file = lora_file,
        )

    ri._estimate_files_cache.clear()
    bare = ri._gguf_memory_breakdown(config(None), str(model), n_ctx = 4096)
    paired = ri._gguf_memory_breakdown(config(str(lora)), str(model), n_ctx = 4096)
    ri._estimate_files_cache.clear()
    assert bare is not None and paired is not None
    assert paired.weights_bytes - bare.weights_bytes == size
    assert paired.total_bytes - bare.total_bytes == size
    assert not paired.adapters_unsized


@pytest.mark.parametrize("listing", ["base_first", "lora_first"])
def test_the_lora_scan_marks_a_chattable_gguf_lora(tmp_path, base, monkeypatch, listing):
    outputs = tmp_path / "outputs"
    exports = tmp_path / "exports"
    run = outputs / "run1"
    lora = _write(run / "run1-lora-f16.gguf", "adapter")
    (run / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    (run / GGUF_LORA_MANIFEST).write_text(
        json.dumps({"base_gguf": str(base), "lora_gguf": lora.name})
    )
    exported = _write(exports / "ft" / "ft-lora-q8_0.gguf", "adapter", _stamp(base))
    (exports / "ft" / base.name).write_bytes(base.read_bytes())
    orphan = _write(exports / "orphan" / "orphan-lora-q8_0.gguf", "adapter")
    monkeypatch.setattr(model_config, "resolve_output_dir", lambda p: Path(p))
    monkeypatch.setattr(model_config, "resolve_export_dir", lambda p: Path(p))
    monkeypatch.setattr(model_config, "within_account", lambda _p: True)
    monkeypatch.setattr(models_routes, "_audio_type_of_checkpoint", lambda *a, **k: None)
    # The pick must not follow listing order (ext4 hash order put the base first on CI).
    listed = model_config._iter_gguf_files
    adapter_last = listing == "base_first"
    monkeypatch.setattr(
        model_config,
        "_iter_gguf_files",
        lambda d, recursive = False: sorted(
            listed(d, recursive), key = lambda f: ("-lora-" in f.name) == adapter_last
        ),
    )

    rows = {
        row.adapter_path: row
        for row in models_routes._scan_loras_sync(str(outputs), str(exports), None)
    }
    assert rows[str(run)].gguf_base == str(base)
    # Training rows keep export_type "lora" so their delete path is unchanged.
    assert rows[str(run)].export_type == "lora"
    assert rows[str(exported)].gguf_base == str(exports / "ft" / base.name)
    assert rows[str(exported)].export_type == "gguf"
    assert rows[str(orphan)].gguf_base is None


def test_a_managed_account_needs_access_to_the_base(monkeypatch):
    import routes.inference as ri

    checked = []
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(ri.account_access, "require_listed_adapters_access", lambda _i: None)
    monkeypatch.setattr(
        ri.account_access, "require_model_access", lambda ref, **_k: checked.append(ref)
    )
    config = SimpleNamespace(
        identifier = "/home/me/ft", gguf_file = "/cache/base.gguf", gguf_lora_file = "/home/me/ft/a.gguf"
    )
    ri._require_resolved_base_access(config)
    assert checked == ["/cache/base.gguf"]
    checked.clear()
    ri._require_resolved_base_access(SimpleNamespace(identifier = "x", gguf_file = "/m.gguf"))
    assert checked == []


def test_the_lora_scan_names_each_adapter_gguf_for_the_chat_picker(tmp_path, base, monkeypatch):
    outputs = tmp_path / "outputs"
    exports = tmp_path / "exports"
    run = outputs / "run1"
    lora = _write(run / "run1-lora-f16.gguf", "adapter")
    (run / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    (run / GGUF_LORA_MANIFEST).write_text(
        json.dumps({"base_gguf": str(base), "lora_gguf": lora.name})
    )
    orphan = _write(exports / "orphan" / "orphan-lora-q8_0.gguf", "adapter")
    merged = _write(exports / "merged" / "merged-Q4_K_M.gguf", "model")
    monkeypatch.setattr(model_config, "resolve_output_dir", lambda p: Path(p))
    monkeypatch.setattr(model_config, "resolve_export_dir", lambda p: Path(p))
    monkeypatch.setattr(model_config, "within_account", lambda _p: True)
    monkeypatch.setattr(models_routes, "_audio_type_of_checkpoint", lambda *a, **k: None)

    rows = {
        row.adapter_path: row
        for row in models_routes._scan_loras_sync(str(outputs), str(exports), None)
    }
    assert rows[str(run)].gguf_adapter == str(lora.absolute())
    assert rows[str(orphan)].gguf_adapter == str(orphan.absolute())
    assert rows[str(orphan)].gguf_base is None
    assert rows[str(merged)].gguf_adapter is None
    assert "gguf_adapter" in models_routes.LoRAInfo.model_fields


_OFF = [{"id": 0, "scale": 0.0}]


def _sides_sent(monkeypatch, real, turns, **request):
    """The adapter scales and cache switch of every request that reaches llama-server."""
    from .test_gguf_chat_literal_think_tags import _post, _ThinkingGguf

    backend = _ThinkingGguf(real)
    backend.gguf_lora = real.gguf_lora
    backend.count_chat_tokens = lambda *args, **kwargs: 12
    sent = []
    stream = real._stream_with_retry

    def record(client, url, body, *args, **kwargs):
        sent.append((body.get("lora"), body.get("cache_prompt")))
        return stream(client, url, body, *args, **kwargs)

    monkeypatch.setattr(real, "_stream_with_retry", record)
    for use_adapter in turns:
        _post(monkeypatch, backend, use_adapter = use_adapter, **request)
    return sent


@pytest.mark.parametrize("build", [None, 12497, 12498])
@pytest.mark.parametrize("tools", [False, True])
def test_a_base_reply_runs_without_the_adapter(monkeypatch, tools, build):
    from .test_gguf_chat_literal_think_tags import _llama_server, _sse

    real = _llama_server(monkeypatch, [_sse({"content": "answer"}), "data: [DONE]\n"])
    real._gguf_lora_path, real._server_build = "/runs/trained.gguf", build
    plain = (None, None)
    # An older build would answer one side from cached tokens of the other.
    cache = None if build == 12498 else False
    sent = _sides_sent(monkeypatch, real, [None, True, False, True, None], tools = tools)
    assert sent == [plain, plain, (_OFF, cache), (None, cache), (None, cache)]
    # A server started later holds no base reply.
    real._process = object()
    assert _sides_sent(monkeypatch, real, [True], tools = tools) == [plain]
    real._gguf_lora_path = None
    assert _sides_sent(monkeypatch, real, [False], tools = tools) == [plain]


@pytest.mark.parametrize(
    "info, build",
    [("b13729-7108cc4", 13729), ("b1-7108cc4", None), ("b0-unknown", None), (None, None)],
)
def test_the_build_is_read_from_the_running_server(monkeypatch, info, build):
    real = LlamaCppBackend()
    real._server_build = 99
    monkeypatch.setattr(real, "_query_server_props", lambda: {"build_info": info})
    real._query_server_n_ctx()
    assert real._server_build == build
    real._server_build = 99
    monkeypatch.setattr(real, "_query_server_props", lambda: None)
    real._query_server_n_ctx()
    assert real._server_build is None


def test_a_build_that_would_ignore_the_scale_is_refused():
    import routes.inference as inference_routes

    backend = SimpleNamespace(gguf_lora = "trained.gguf", _server_build = 4405)
    assert inference_routes._gguf_base_model_fields(True, backend) == {}
    with pytest.raises(inference_routes.HTTPException, match = "unsloth studio update") as refused:
        inference_routes._gguf_base_model_fields(False, backend)
    assert refused.value.status_code == 400


@pytest.mark.parametrize("lora", [None, _OFF])
def test_a_spoken_base_reply_runs_without_the_adapter(monkeypatch, lora):
    import core.inference.llama_cpp as llama_cpp

    real, sent = LlamaCppBackend(), []

    def post(client, url, json):
        sent.append(json)
        return SimpleNamespace(status_code = 500, text = "stop here")

    monkeypatch.setattr(llama_cpp.httpx.Client, "post", post)
    with pytest.raises(RuntimeError, match = "stop here"):
        real.generate_audio_response("hi", "snac", lora = lora)
    assert sent[0].get("lora") == lora


def test_a_base_reply_keeps_the_adapter_off_through_its_tool_calls(monkeypatch):
    from .test_no_progress_tool_results import _call, _done, _make_backend, _run, _sse

    sent = []
    # The last call has used up the turns, so the reply comes from the request without tools.
    streams = [[_call("a"), _done()], [_call("b"), _done()], [_sse({"content": "Done"}), _done()]]
    backend = _make_backend(monkeypatch, streams, sent)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *args, **kwargs: "found")
    _run(backend, max_tool_iterations = 2, lora = _OFF)
    assert [body.get("lora") for body in sent] == [_OFF] * 3
    assert "tools" in sent[1] and sent[2].get("tool_choice", "none") == "none"


def test_a_base_reply_is_sent_again_without_the_adapter_after_a_server_restart(monkeypatch):
    import httpx

    from .test_gguf_chat_literal_think_tags import _llama_server, _sse

    real, sent = _llama_server(monkeypatch, [_sse({"content": "hi"}), "data: [DONE]\n"]), []
    stream = real._stream_with_retry

    def crash_once(client, url, body, *args, **kwargs):
        sent.append(body.get("lora"))
        if len(sent) == 1:
            raise httpx.ConnectError("gone")
        return stream(client, url, body, *args, **kwargs)

    monkeypatch.setattr(real, "_stream_with_retry", crash_once)
    monkeypatch.setattr(real, "_respawn_if_dead", lambda: True)
    list(real.generate_chat_completion([{"role": "user", "content": "hi"}], lora = _OFF))
    assert sent == [_OFF, _OFF]


def test_a_chat_with_base_replies_is_not_kept_for_the_next_load(monkeypatch, tmp_path):
    from . import test_llama_cpp_slot_resume as slots

    slots._fake_disk(monkeypatch)
    backend = slots._resume_backend(tmp_path)
    reply = slots._Resp(200, {"n_saved": 40, "n_written": 100})
    monkeypatch.setattr(slots.llama_cpp.httpx, "post", lambda *args, **kwargs: reply)
    assert backend.save_slots_for_resume() is not None
    backend._base_reply_process = backend._process
    assert backend.save_slots_for_resume() is None


def test_a_base_reply_is_passed_on_to_the_server_without_the_adapter():
    import routes.inference as inference_routes
    from models.inference import ChatCompletionRequest

    backend = SimpleNamespace(gguf_lora = "trained.gguf", _process = object(), _server_build = 12497)
    ask = {"messages": [{"role": "user", "content": "hi"}]}

    def fields(**request):
        asked = ChatCompletionRequest(**ask, **request)
        return inference_routes._gguf_base_model_fields(asked.use_adapter, backend)

    assert fields() == fields(use_adapter = True) == {}
    upstream = object.__new__(inference_routes._LlamaUpstream)
    upstream._backend, upstream._path = backend, "/v1/chat/completions"
    assert upstream._with_current_budget({"n": 1}) == {"n": 1}
    assert fields(use_adapter = False) == {"lora": _OFF}
    assert upstream._with_current_budget({"lora": _OFF}) == {"lora": _OFF, "cache_prompt": False}
    assert upstream._with_current_budget({"n": 1}) == {"n": 1, "cache_prompt": False}
    assert upstream._with_current_budget({"content": "x"}, "/tokenize") == {"content": "x"}


def test_the_adapter_only_refusal_points_at_the_chat_picker():
    from utils.models.gguf_lora import missing_base_refusal

    message = missing_base_refusal(None)
    assert message.startswith(GENERIC_REFUSAL)
    assert "LoRA Adapter" in message


def test_the_lora_scan_names_the_adapter_gguf_of_a_lora_only_export(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    exports = tmp_path / "exports"
    folder = exports / "run1" / "run1-adapter"
    folder.mkdir(parents = True)
    (folder / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "unsloth/Qwen3-0.6B"})
    )
    (folder / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    lora = _write(folder / "Qwen3-0.6B-lora-q8_0.gguf", "adapter")
    plain = exports / "run2" / "run2-adapter"
    plain.mkdir(parents = True)
    (plain / "adapter_config.json").write_text("{}")
    (plain / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    _write(plain / "Qwen3-0.6B-Q8_0.gguf", "model")
    monkeypatch.setattr(model_config, "resolve_output_dir", lambda p: Path(p))
    monkeypatch.setattr(model_config, "resolve_export_dir", lambda p: Path(p))
    monkeypatch.setattr(model_config, "within_account", lambda _p: True)
    monkeypatch.setattr(models_routes, "_audio_type_of_checkpoint", lambda *a, **k: None)

    rows = {
        row.adapter_path: row
        for row in models_routes._scan_loras_sync(str(outputs), str(exports), None)
    }
    row = rows[str(folder)]
    assert row.export_type == "lora"
    assert row.gguf_adapter == str(lora.absolute())
    # The row still loads as a safetensors adapter in the model picker.
    assert row.gguf_base is None
    # A full-model GGUF beside an adapter is not an adapter.
    assert rows[str(plain)].gguf_adapter is None
