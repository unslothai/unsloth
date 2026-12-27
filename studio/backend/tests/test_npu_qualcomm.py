# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import socket
import sys
import textwrap
import threading
import types
from http.server import ThreadingHTTPServer

from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import install_lemonade_prebuilt as installer  # noqa: E402
from core.inference import geniex_exports as gx  # noqa: E402
from core.inference import geniex_host as gh  # noqa: E402
from utils import qualcomm_npu  # noqa: E402
from utils.hardware import npu  # noqa: E402

FAKE_GENIEX = textwrap.dedent(
    """
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    args = [a for a in sys.argv[1:] if a != "--skip-update"]
    with open(os.environ["FAKE_GENIEX_LOG"], "a") as log:
        log.write(json.dumps(args) + "\\n")
    if args[0] == "--version":
        print("GenieX CLI Version: v0.12.0"); sys.exit(0)
    if args[0] == "list":
        print(json.dumps([{"name": "unsloth/Qwen3-0.6B-GGUF", "precisions": ["Q4_0"], "size": 400000000}]))
        sys.exit(0)
    if args[0] == "pull":
        print("downloading 50%"); print("downloading 100%"); sys.exit(0)
    if args[0] == "remove":
        sys.exit(0)
    model = args[args.index("--model") + 1]
    if "Broken" in model:
        print("HTP0 refused the model"); sys.exit(2)
    port = int(args[args.index("--host") + 1].rsplit(":", 1)[1])
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            body = b'{"data": []}'
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not req.get("stream"):
                body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            chunks = [
                {"model": req["model"], "args": args, "choices": [{"delta": {"content": "a"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
            body = "".join("data: " + json.dumps(c) + "\\n\\n" for c in chunks) + "data: [DONE]\\n\\n"
            body = body.encode()
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


class _Key:
    def __init__(
        self,
        values,
        subkeys = (),
    ):
        self.values, self.subkeys = values, list(subkeys)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def Close(self):
        pass


def _fake_winreg(keys: dict[str, _Key]) -> types.ModuleType:
    module = types.ModuleType("winreg")
    module.HKEY_LOCAL_MACHINE = "HKLM"

    def open_key(parent, path):
        base = parent if isinstance(parent, str) else parent.path
        full = path if base == "HKLM" else f"{base}\\{path}"
        if full not in keys:
            raise OSError(full)
        key = keys[full]
        key.path = full
        return key

    def enum_key(key, index):
        try:
            return key.subkeys[index]
        except IndexError:
            raise OSError("no more") from None

    def query_value_ex(key, name):
        if name not in key.values:
            raise OSError(name)
        return key.values[name], 1

    module.OpenKey, module.EnumKey, module.QueryValueEx = open_key, enum_key, query_value_ex
    return module


_KEY = r"SYSTEM\CurrentControlSet\Enum\ACPI\QCOM0D0A"


@pytest.fixture(autouse = True)
def mock_device_list(monkeypatch):
    from backend.utils import qualcomm_npu as installer_probe
    for mod in (qualcomm_npu, installer_probe):
        monkeypatch.setattr(mod, "_present_accelerators", lambda: None)


_SNAPDRAGON = {
    _KEY: _Key({}, ["3&1"]),
    _KEY + "\\3&1": _Key(
        {"DeviceDesc": "@qcnspmcdm.inf,%npu%;Snapdragon(R) X 45 TOPS NPU", "Driver": "{cls}\\0001"}
    ),
    "SYSTEM\\CurrentControlSet\\Control\\Class\\{cls}\\0001": _Key({"DriverVersion": "30.0.222.0"}),
}


def test_snapdragon_npu_is_detected_when_no_amd_npu_is_present(monkeypatch):
    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg(_SNAPDRAGON))
    monkeypatch.setattr(npu.sys, "platform", "win32")
    monkeypatch.setattr(npu, "_windows_probe", lambda: {"present": False})
    monkeypatch.setenv(npu.ENABLE_ENV, "1")
    info = npu.detect_amd_npu()
    assert info["present"] and info["supported"] and info["enabled"]
    assert (info["vendor"], info["family"]) == ("qualcomm", "Hexagon")
    assert info["name"] == "Snapdragon(R) X 45 TOPS NPU"
    assert info["driver_version"] == "30.0.222.0"


def test_an_amd_npu_wins_and_the_qualcomm_probe_never_runs(monkeypatch):
    monkeypatch.setattr(npu.sys, "platform", "win32")
    monkeypatch.setattr(npu, "_windows_probe", lambda: {"present": True, "family": "XDNA2"})
    monkeypatch.setattr(npu, "_windows_qualcomm_probe", lambda: pytest.fail("probed Qualcomm"))
    monkeypatch.setenv(npu.ENABLE_ENV, "1")
    assert npu.detect_amd_npu()["vendor"] == "amd"


def test_an_unreadable_driver_key_still_reports_the_npu(monkeypatch):
    monkeypatch.setattr(npu.sys, "platform", "win32")
    keys = {k: v for k, v in _SNAPDRAGON.items() if "Control\\Class" not in k}
    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg(keys))
    info = npu._windows_qualcomm_probe()
    assert info["present"] and info["driver_version"] is None


def test_a_respawn_never_raises_a_small_pinned_context():
    assert gh.step_down_ctx_size(2048, 2048) == 2048
    assert gh.step_down_ctx_size(16384, 16384) == 8192
    assert gh.step_down_ctx_size(16384, 8192) == 4096


def test_no_npu_key_means_no_qualcomm_npu(monkeypatch):
    monkeypatch.setattr(npu.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg({}))
    assert npu._windows_qualcomm_probe() == {"present": False}


@pytest.fixture
def qualcomm_installer(monkeypatch, tmp_path):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    monkeypatch.setattr(installer, "_qualcomm_npu", lambda: True)
    monkeypatch.setattr(
        installer, "load_pins", lambda *a, **k: pytest.fail("read the Lemonade pins")
    )
    return tmp_path


def _geniex_at(monkeypatch, path):
    monkeypatch.setitem(
        sys.modules,
        "backend.core.inference.geniex_host",
        types.SimpleNamespace(find_geniex_binary = lambda: path),
    )


def test_without_geniex_the_install_names_the_winget_package(qualcomm_installer, monkeypatch):
    _geniex_at(monkeypatch, None)
    assert installer.installed_lemond(qualcomm_installer) is None
    with pytest.raises(RuntimeError, match = "Qualcomm.GenieX.CLI"):
        installer.install(qualcomm_installer)


def test_with_geniex_the_host_stands_in_for_lemond(qualcomm_installer, monkeypatch, tmp_path):
    _geniex_at(monkeypatch, tmp_path / "geniex.exe")
    assert installer.installed_lemond(qualcomm_installer) == installer.GENIEX_HOST
    assert installer.install(qualcomm_installer) == installer.GENIEX_HOST
    assert installer.installed_version(installer.GENIEX_HOST) == "geniex-bridge"
    assert installer.GENIEX_HOST.is_file()


def test_off_windows_the_installer_never_probes_for_qualcomm(monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "winreg", None)
    assert installer._qualcomm_npu() is False


def test_the_installer_finds_the_snapdragon_npu_without_studio_imports(monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg(_SNAPDRAGON))
    assert installer._qualcomm_npu() is True
    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg({}))
    assert installer._qualcomm_npu() is False


@pytest.mark.parametrize(
    "output",
    [
        '[{"name": "a"}]',
        '[INFO] cache ok\n[{"name": "a"}]\n',
        '[{"name": "a"}]\nwarning: driver 30.0 is old\n',
    ],
)
def test_the_model_list_ignores_text_geniex_prints_around_it(output):
    assert gh._json_rows(output) == [{"name": "a"}]


@pytest.mark.parametrize(
    "size, ram, avail, tier, ngls",
    [
        (0.4, 16, 10, "in_ram_npu", [-1, -1]),
        (17.0, 16, 8, "hybrid_npu_ssd", [2, 0]),
        (9.0, 16, 8, "hybrid_npu_ssd", [2, 0]),
        (17.0, 16, 3, "hybrid_npu_ssd", [0]),
        (25.0, 32, 20, "hybrid_npu_ssd", [23, 11, 0]),
    ],
)
def test_every_planned_attempt_stays_on_the_npu(size, ram, avail, tier, ngls):
    plan = gh.plan_model_execution(
        {"size": size, "n_layers": 40},
        {"total_ram_gb": ram, "avail_ram_gb": avail},
        requested_ctx = 8192,
    )
    assert plan["tier"] == tier
    assert [a["ngl"] for a in plan["attempts"]] == ngls
    assert plan["ctx"] <= 8192


def test_replacement_waits_for_previous_child_cleanup(monkeypatch):
    serving = gh.Serving()
    serving.process = object()
    cleaning, release, replaced = threading.Event(), threading.Event(), threading.Event()

    def kill(_):
        cleaning.set()
        release.wait(5)

    monkeypatch.setattr(gh, "_kill_process_tree", kill)
    first = threading.Thread(target = serving.stop)
    first.start()
    try:
        assert cleaning.wait(5)
        with serving.lock:
            generation = serving.supersede()

        def replace():
            if serving.stop(generation) and serving.reclaim_until > 0:
                replaced.set()

        second = threading.Thread(target = replace)
        second.start()
        assert not replaced.wait(0.05)
    finally:
        release.set()
        first.join(5)
    second.join(5)
    assert replaced.is_set()


def test_recent_unload_rechecks_memory_before_partial_placement(tmp_path, monkeypatch):
    serving = gh.Serving()
    row = {"size": 2.58}
    available = iter([1.0, 1.0, 5.0])
    monkeypatch.setattr(
        gh,
        "detect_system_profile",
        lambda _: {"total_ram_gb": 16.0, "avail_ram_gb": next(available)},
    )
    waits = []
    monkeypatch.setattr(
        gh, "time", types.SimpleNamespace(monotonic = lambda: 10.0, sleep = waits.append)
    )
    assert serving.plan_load(tmp_path, row, 4096, 0)["ssd_offload"]
    assert not waits
    serving.reclaim_until = 15.0
    assert not serving.plan_load(tmp_path, row, 4096, 0)["ssd_offload"]
    assert waits == [0.25]


def test_memory_recheck_is_bounded_and_cancellable(tmp_path, monkeypatch):
    serving = gh.Serving()
    row = {"size": 2.58}
    monkeypatch.setattr(
        gh,
        "detect_system_profile",
        lambda _: {"total_ram_gb": 16.0, "avail_ram_gb": 1.0},
    )
    clock = [0.0]

    def wait(seconds):
        clock[0] += seconds

    monkeypatch.setattr(gh, "time", types.SimpleNamespace(monotonic = lambda: clock[0], sleep = wait))
    serving.reclaim_until = 5.0
    assert serving.plan_load(tmp_path, row, 4096, 0)["ssd_offload"]
    assert clock[0] == 5.0
    serving.reclaim_until = 10.0
    monkeypatch.setattr(gh.time, "sleep", lambda _: serving.supersede())
    assert serving.plan_load(tmp_path, row, 4096, 0) is None


def test_studio_exports_in_a_native_quant_are_hardlinked_once(tmp_path, monkeypatch):
    exports = tmp_path / "studio" / "exports" / "my-model"
    exports.mkdir(parents = True)
    (exports / "my-model-Q4_0.gguf").write_bytes(b"gguf" * 8)
    (exports / "my-model-F16.gguf").write_bytes(b"gguf")
    (exports / "mmproj-Q4_0.gguf").write_bytes(b"gguf")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    cache = tmp_path / "geniex"
    assert gx.scan_studio_exports(cache) == 1
    [manifest] = cache.glob("models/studio-export/*/geniex.json")
    from core.inference import npu_local_models

    model_id = gh.safe_model_id(f"{json.loads(manifest.read_text())['Name']}:Q4_0")
    assert not npu_local_models.is_local_id(model_id)
    linked = manifest.parent / "my-model-Q4_0.gguf"
    assert os.path.samefile(linked, exports / "my-model-Q4_0.gguf")
    data = json.loads(manifest.read_text())
    assert data["ModelFile"]["Q4_0"] == {"Name": linked.name, "Downloaded": True, "Size": 32}
    stamp = manifest.stat().st_mtime_ns
    assert gx.scan_studio_exports(cache) == 1
    assert manifest.stat().st_mtime_ns == stamp


@pytest.mark.parametrize(
    "name, quant",
    [
        ("my-model-Q4_0.gguf", "Q4_0"),
        ("gemma-4-E2B-it-qat-q4_0-F16.gguf", "F16"),
        ("Qwen3-4B.Q8_0.gguf", "Q8_0"),
        ("model.gguf", None),
    ],
)
def test_the_quant_is_the_last_tag_in_the_name(tmp_path, name, quant):
    assert gx.detect_quant_from_filename(tmp_path / name) == quant


def test_drafter_companions_never_replace_their_model(tmp_path, monkeypatch):
    exports = tmp_path / "studio" / "exports" / "deepseek-r1"
    exports.mkdir(parents = True)
    (exports / "deepseek-r1-Q4_0.gguf").write_bytes(b"model")
    (exports / "eagle3-deepseek-r1-Q4_0.gguf").write_bytes(b"draft")
    (exports / "mtp-deepseek-r1-Q4_0.gguf").write_bytes(b"draft")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    assert gx.scan_studio_exports(tmp_path / "geniex") == 1
    [manifest] = (tmp_path / "geniex").glob("models/studio-export/*/geniex.json")
    assert json.loads(manifest.read_text())["ModelFile"]["Q4_0"]["Name"] == "deepseek-r1-Q4_0.gguf"


def test_a_deleted_export_stays_gone_until_it_is_exported_again(tmp_path, monkeypatch):
    exports = tmp_path / "studio" / "exports" / "my-model"
    exports.mkdir(parents = True)
    source = exports / "my-model-Q4_0.gguf"
    source.write_bytes(b"gguf" * 8)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    cache = tmp_path / "geniex"
    gx.scan_studio_exports(cache)
    [manifest] = cache.glob("models/studio-export/*/geniex.json")
    checkpoint = f"{json.loads(manifest.read_text())['Name']}:Q4_0"
    gx.forget_export(cache, checkpoint)
    for child in manifest.parent.iterdir():
        child.unlink()
    assert gx.scan_studio_exports(cache) == 0
    source.write_bytes(b"gguf" * 9)
    assert gx.scan_studio_exports(cache) == 1


@pytest.fixture
def host(tmp_path, monkeypatch):
    fake = tmp_path / "geniex.py"
    fake.write_text(FAKE_GENIEX)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_GENIEX_LOG", str(calls))
    monkeypatch.setenv("UNSLOTH_GENIEX_BIN", str(fake))
    monkeypatch.setenv("GENIEX_DATADIR", str(tmp_path / "geniex"))
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(
        gh, "detect_system_profile", lambda *a: {"total_ram_gb": 16.0, "avail_ram_gb": 10.0}
    )
    real = gh.subprocess
    patched = types.SimpleNamespace(**vars(real))
    patched.run = lambda cmd, **k: real.run([sys.executable, *cmd], **k)
    patched.Popen = lambda cmd, **k: real.Popen([sys.executable, *cmd], **k)
    monkeypatch.setattr(gh, "subprocess", patched)
    geniex, serving = gh.GenieX(tmp_path), gh.Serving()
    server = ThreadingHTTPServer(("127.0.0.1", 0), gh.make_handler(geniex, serving, "key"))
    threading.Thread(target = server.serve_forever, daemon = True).start()
    client = httpx.Client(
        base_url = f"http://127.0.0.1:{server.server_port}",
        headers = {"Authorization": "Bearer key"},
        timeout = 60,
    )

    def logged():
        return [json.loads(line) for line in calls.read_text().splitlines()]

    yield client, serving, logged
    serving.stop()
    server.shutdown()


def test_the_key_is_required_except_for_live(host):
    client, _, _ = host
    assert httpx.get(client.base_url.join("/live")).status_code == 200
    assert httpx.get(client.base_url.join("/v1/models")).status_code == 401


def test_an_error_closes_the_connection_so_its_unread_body_is_not_a_request(host):
    client, _, _ = host
    r = client.post("/v1/chat/completions", json = {"messages": []})
    assert r.status_code == 503 and r.headers["connection"] == "close"
    assert client.get("/v1/health").status_code == 200


def test_models_list_presets_by_npu_name(host):
    client, _, _ = host
    rows = {r["id"]: r for r in client.get("/v1/models?show_all=true").json()["data"]}
    row = rows["unsloth--Qwen3-0.6B-GGUF-Q4_0-NPU"]
    assert row["downloaded"] and row["hf_repo"] == "unsloth/Qwen3-0.6B-GGUF"
    assert not rows["unsloth--Qwen3-4B-GGUF-Q4_0-NPU"]["downloaded"]
    small = rows["unsloth--Qwen3.5-2B-GGUF-Q4_0-NPU"]
    assert not small["downloaded"] and small["n_layers"] == 24
    assert rows["unsloth--Qwen3.5-4B-GGUF-Q4_0-NPU"]["n_layers"] == 32
    assert rows["google--gemma-4-E2B-it-qat-q4_0-gguf-Q4_0-NPU"]["size"] == 3.35
    assert all(r["hf_repo"] == r["checkpoint"].split(":")[0] for r in rows.values())
    downloaded = client.get("/v1/models").json()["data"]
    assert [r["id"] for r in downloaded] == ["unsloth--Qwen3-0.6B-GGUF-Q4_0-NPU"]
    assert client.post("/v1/install", json = {}).json() == {"status": "success"}


def test_load_serves_on_the_npu_and_proxies_chat_with_timings(host):
    client, serving, logged = host
    model = "unsloth--Qwen3-0.6B-GGUF-Q4_0-NPU"
    r = client.post(
        "/v1/load", json = {"model_name": model, "ctx_size": 4096, "flm_args": "--pmode turbo"}
    )
    assert r.status_code == 200, r.text
    serve = next(args for args in logged() if args[0] == "serve")
    assert serve[serve.index("-c") + 1] == "npu"
    assert serve[serve.index("--nctx") + 1] == "4096"
    assert serve[serve.index("--power-mode") + 1] == "burst"
    resident = client.get("/v1/health").json()["all_models_loaded"][0]
    assert resident["model_name"] == model
    assert resident["requested_ngl"] == -1
    chat = client.post(
        "/v1/chat/completions",
        json = {"model": model, "stream": True, "think": False, "messages": []},
    )
    events = [json.loads(line[6:]) for line in chat.text.splitlines() if line.startswith("data: {")]
    assert events[0]["model"] == "unsloth/Qwen3-0.6B-GGUF:Q4_0"
    assert events[-1]["timings"]["predicted_n"] == 1
    assert client.post("/v1/unload", json = {}).status_code == 200
    assert not serving.alive()
    assert client.post("/v1/chat/completions", json = {"messages": []}).status_code == 503


def test_zero_layer_request_is_visible_in_health(host, monkeypatch):
    client, serving, logged = host
    monkeypatch.setattr(
        gh, "detect_system_profile", lambda *_: {"total_ram_gb": 16.0, "avail_ram_gb": 0.1}
    )
    model = "unsloth--Qwen3-0.6B-GGUF-Q4_0-NPU"
    assert client.post("/v1/load", json = {"model_name": model}).status_code == 200
    serve = next(args for args in logged() if args[0] == "serve")
    assert serve[serve.index("--ngl") + 1] == "0"
    assert client.get("/v1/health").json()["all_models_loaded"][0]["requested_ngl"] == 0
    assert client.post("/v1/unload", json = {}).status_code == 200
    assert serving.requested_ngl is None
    assert serving.reclaim_until > 0


def test_a_model_geniex_refuses_fails_with_its_reason(host, monkeypatch):
    client, serving, logged = host
    monkeypatch.setattr(
        gh.GenieX,
        "curated_presets",
        lambda self: [{"checkpoint": "unsloth/Broken-GGUF:Q4_0", "size_gb": 0.4}],
    )
    r = client.post("/v1/load", json = {"model_name": "unsloth--Broken-GGUF-Q4_0-NPU"})
    assert r.status_code == 500
    assert "HTP0 refused the model" in r.json()["error"]["message"]
    assert all(args[args.index("-c") + 1] == "npu" for args in logged() if args[0] == "serve")
    assert not serving.alive()


def test_moon_beam_catalog_selects_single_pass_and_plans_large_models(host, monkeypatch):
    client, _, logged = host
    rows = {
        r["checkpoint"]: r
        for r in client.get("/v1/models?show_all=true").json()["data"]
        if "Moon-Beam-" in r["checkpoint"]
    }
    assert len(rows) == len({r["id"] for r in rows.values()}) == 6
    assert rows["tablinum/Moon-Beam-8B-A1B-NPU:Q4_0"]["n_layers"] == 24
    assert rows["tablinum/Moon-Beam-16B-A3B-GGUF:IQ4_XS"]["n_layers"] == 27
    assert rows["tablinum/Moon-Beam-2-8B-A1B-NPU-Research-Preview:Q4_0"]["n_layers"] == 24
    second = rows["tablinum/Moon-Beam-2-8B-A1B-GGUF:IQ4_XS"]
    third = rows["tablinum/Moon-Beam-3-35B-A3B-GGUF:IQ1_S"]
    assert third["n_layers"] == 40 and third["size"] == 21.27
    plan = gh.plan_model_execution(third, {"total_ram_gb": 16, "avail_ram_gb": 8})
    assert (plan["tier"], plan["ctx"]) == ("hybrid_npu_ssd", 4096)
    for row in rows.values():
        assert gx.is_text_gguf(Path(row["text_gguf"]))
        assert (
            gx.detect_quant_from_filename(Path(row["text_gguf"])) == row["checkpoint"].split(":")[1]
        )
        assert round(row["weight_bytes"] / 1e9, 2) == row["size"]
    monkeypatch.setattr(
        gh.shutil, "disk_usage", lambda _: types.SimpleNamespace(free = 20_000_000_000)
    )
    response = client.post("/v1/pull", json = {"model_name": third["id"]})
    assert response.status_code == 507 and "21.27 GB" in response.text
    assert not any(args[0] == "pull" for args in logged())
    monkeypatch.setattr(
        gh.shutil, "disk_usage", lambda _: types.SimpleNamespace(free = 30_000_000_000)
    )
    monkeypatch.setattr(
        gh.GenieX, "version_info", lambda _: (0, "LlamaCPP Runtime Hash:  93cf736", "0.12.0")
    )
    for route in ("/v1/pull", "/v1/load"):
        response = client.post(route, json = {"model_name": third["id"]})
        assert response.status_code == 409 and "Qwen4" in response.text
    monkeypatch.setattr(gh.GenieX, "version_info", lambda _: (0, "new runtime", None))
    pulls = []

    def download(cache, row, progress):
        pulls.append((row["text_gguf"], row["revision"]))
        progress(50)

    monkeypatch.setattr(gh._exports(), "pull_text_gguf", download)
    failed = client.post("/v1/pull", json = {"model_name": second["id"]})
    assert "event: error" in failed.text and "event: complete" not in failed.text
    cached = []
    monkeypatch.setattr(gh.GenieX, "cached_models", lambda self: cached)

    def register(cache, row, progress):
        download(cache, row, progress)
        repo, _, precision = row["checkpoint"].partition(":")
        cached.append({"name": repo, "precisions": [precision]})

    monkeypatch.setattr(gh._exports(), "pull_text_gguf", register)
    for row in (second, third):
        response = client.post("/v1/pull", json = {"model_name": row["id"]})
        assert "event: complete" in response.text and '"percent": 50' in response.text
        assert pulls[-1] == (row["text_gguf"], row["revision"])
    assert not any(args[0] in ("pull", "serve") for args in logged())


def test_a_pinned_weight_is_registered_only_after_a_complete_download(tmp_path, monkeypatch):
    import huggingface_hub

    repo = "tablinum/Moon-Beam-2-8B-A1B-GGUF"
    filename = "Moon-Beam-2-8B-A1B-IQ4_XS.gguf"
    row = {
        "checkpoint": repo + ":IQ4_XS",
        "revision": "a" * 40,
        "text_gguf": filename,
        "weight_bytes": 8,
    }
    directory = tmp_path / "models" / repo
    directory.mkdir(parents = True)
    path = directory / filename

    def download(**kwargs):
        assert kwargs["filename"] == filename and kwargs["repo_id"] == repo
        assert kwargs["revision"] == row["revision"] and kwargs["local_dir"] == directory
        return path

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    path.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match = "Incomplete"):
        gx.pull_text_gguf(tmp_path, row, lambda _: None)
    manifest = directory / "geniex.json"
    assert not manifest.exists()
    path.write_bytes(b"GGUF" * 2)
    gx.pull_text_gguf(tmp_path, row, lambda _: None)
    assert json.loads(manifest.read_text())["ModelFile"]["IQ4_XS"]["Name"] == filename


def test_moon_beam_export_inspects_the_tensor_index_before_linking(tmp_path, monkeypatch):
    path = tmp_path / "Moon-Beam-2-8B-A1B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF" * 4)
    tensor = types.SimpleNamespace(name = "loop.pass_emb.weight", data_offset = 8, n_bytes = 8)
    reader = types.SimpleNamespace(tensors = [tensor])
    monkeypatch.setitem(sys.modules, "gguf", types.SimpleNamespace(GGUFReader = lambda _: reader))
    assert not gx.valid_text_export(path)
    tensor.name = "output.weight"
    path.write_bytes(b"GGUF" * 3)
    assert not gx.valid_text_export(path)
    path.write_bytes(b"GGUF" * 5)
    assert gx.valid_text_export(path)


def test_moon_beam_mixed_exports_exclude_drafters_loops_and_shards(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    exports = tmp_path / "exports"
    exports.mkdir()
    for name in (
        "Moon-Beam-3-35B-A3B-LB-IQ1_S",
        "Moon-Beam-3-35B-A3B-LB-IQ2_M",
        "Moon-Beam-3-35B-A3B-LB-Q4_K_XL",
        "Moon-Beam-2-8B-A1B-IQ4_XS",
        "Moon-Beam-8B-A1B-MTP-Q4_K_M",
        "Moon-Beam-2-8B-A1B-Q4_K_M-LOOP",
        "Moon-Beam-3-35B-A3B-Q8_0-00001-of-00002",
        "other-IQ1_S",
    ):
        (exports / f"{name}.gguf").write_bytes(b"gguf")
    cache = tmp_path / "cache"
    monkeypatch.setattr(gx, "_single_pass_index", lambda *args: True)
    assert gx.scan_studio_exports(cache) == 4
    quants = {q for m in cache.rglob("geniex.json") for q in json.loads(m.read_text())["ModelFile"]}
    assert quants == {"IQ1_S", "IQ2_M", "Q4_K_XL", "IQ4_XS"}


def test_pull_streams_progress_then_complete(host):
    client, _, logged = host
    r = client.post("/v1/pull", json = {"model_name": "unsloth--Qwen3-4B-GGUF-Q4_0-NPU"})
    assert "event: progress" in r.text and "event: complete" in r.text
    assert ["pull", "unsloth/Qwen3-4B-GGUF:Q4_0"] in logged()


def test_the_studio_backend_reads_the_geniex_version(host, monkeypatch):
    from core.inference import npu_backend

    monkeypatch.setattr(npu_backend, "subprocess", gh.subprocess)
    monkeypatch.setattr(npu_backend, "_QUALCOMM_GENIEX_VERSION_CACHE", None)
    monkeypatch.setenv("UNSLOTH_STUDIO_NATIVE_PATH_LEASE_SECRET", "secret")
    assert npu_backend._qualcomm_geniex_version() == "v0.12.0 (GenieX)"


def test_a_respawn_an_unload_superseded_never_serves(host, tmp_path):
    _, serving, logged = host
    with serving.lock:
        stale = serving.generation
        serving.supersede()
    geniex = gh.GenieX(tmp_path)
    handler = gh.make_handler(geniex, serving, "key")
    [row] = [r for r in geniex.catalog() if r["checkpoint"] == "unsloth/Qwen3-0.6B-GGUF:Q4_0"]
    result, error = handler._start_serving(handler, row, 4096, None, generation = stale)
    assert result is None and "replaced" in error
    assert not serving.alive()
    assert not any(args[0] == "serve" for args in logged())


def test_stop_kills_a_child_that_is_still_warming_up(host, monkeypatch):
    _, serving, _ = host
    cmd = ["-c", "import time; time.sleep(60)"]
    child = serving.start_child(cmd, dict(os.environ), serving.generation)
    assert child is not None and serving.starting is child
    with serving.lock:
        serving.supersede()
    serving.stop()
    assert child.wait(timeout = 10) is not None

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("a superseded load must not launch a process")

    monkeypatch.setattr(gh.subprocess, "Popen", unexpected_spawn)
    assert serving.start_child(cmd, dict(os.environ), serving.generation - 1) is None


def test_only_present_qualcomm_compute_devices_are_selected(monkeypatch):
    from backend.utils import qualcomm_npu as installer_probe

    monkeypatch.setattr(npu.sys, "platform", "win32")
    ids = [r"PCI\VEN_1234\GPU", r"ACPI\QCOMFFFF\missing", r"ACPI\QCOMFFFF\second"]
    keys = dict(_SNAPDRAGON)
    keys[qualcomm_npu._ENUM + "\\" + ids[0]] = _Key({"FriendlyName": "Other NPU"})
    keys[qualcomm_npu._ENUM + "\\" + ids[2]] = _Key({"DeviceDesc": "Qualcomm Hexagon NPU"})
    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg(keys))
    for mod in (qualcomm_npu, installer_probe):
        monkeypatch.setattr(mod, "_present_accelerators", lambda: ids)
    assert npu._windows_qualcomm_probe()["device_node"] == ids[2]
    assert installer._qualcomm_npu()
    ids.clear()
    assert not npu._windows_qualcomm_probe()["present"]
    assert not installer._qualcomm_npu()


def test_two_exports_of_the_same_precision_are_selectable(tmp_path, monkeypatch):
    exports = tmp_path / "studio" / "exports" / "shared"
    exports.mkdir(parents = True)
    for model in ("a", "b"):
        (exports / f"{model}-Q4_0.gguf").write_bytes(b"model")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    cache = tmp_path / "geniex"
    assert gx.scan_studio_exports(cache) == 2
    assert len(list(cache.glob("models/studio-export/*/geniex.json"))) == 2


def test_failed_export_link_is_reported(tmp_path, monkeypatch, caplog):
    exports = tmp_path / "studio" / "exports"
    exports.mkdir(parents = True)
    (exports / "a-Q4_0.gguf").write_bytes(b"model")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))

    def fail(*args):
        raise OSError("cross-device link")

    monkeypatch.setattr(gx.os, "link", fail)
    assert gx.scan_studio_exports(tmp_path / "cache") == 0
    assert "cross-device link" in caplog.text


def test_delete_supersedes_a_model_still_warming(host):
    client, serving, _ = host
    model = "unsloth--Qwen3-0.6B-GGUF-Q4_0-NPU"
    with serving.lock:
        generation = serving.supersede()
        serving.loading_id = model
    child = serving.start_child(["-c", "import time; time.sleep(60)"], dict(os.environ), generation)
    assert child is not None and serving.starting is child
    assert client.post("/v1/delete", json = {"model_name": model}).status_code == 200
    assert child.wait(timeout = 10) is not None
    assert serving.generation != generation


def test_export_ids_survive_sibling_removal_and_preserve_the_original_slot(tmp_path):
    cache = tmp_path / "cache"
    first = tmp_path / "alpha-Q4_0.gguf"
    first.write_bytes(b"GGUF")
    original = gx.derive_repo_name(first)
    manifest = gx.register_in_geniex(first, original, "Q4_0", cache)
    assert gx._export_repo(cache, first, "Q4_0") == original
    second = tmp_path / "beta-Q4_0.gguf"
    third = tmp_path / "gamma-Q8_0.gguf"
    sibling = gx._export_repo(cache, second, "Q4_0")
    assert len({sibling, original, gx._export_repo(cache, third, "Q8_0")}) == 3
    manifest.unlink()
    assert gx._export_repo(cache, second, "Q4_0") == sibling


def test_the_plan_env_overrides_win_over_the_ambient_environment(monkeypatch):
    monkeypatch.setenv("GGML_HEXAGON_DMA64", "0")
    monkeypatch.setenv("GGML_HEXAGON_OPFUSION", "0")
    monkeypatch.setenv("GGML_HEXAGON_RT_REPACK", "1")
    plan = {"env_overrides": {"GGML_HEXAGON_DMA64": "1", "GGML_HEXAGON_OPFUSION": "1"}}
    env = gh.child_env_for(plan)
    assert env["GGML_HEXAGON_DMA64"] == "1"
    assert env["GGML_HEXAGON_OPFUSION"] == "1"
    # A name the plan does not set keeps the ambient value.
    assert env["GGML_HEXAGON_RT_REPACK"] == "1"
    assert env["PATH"] == os.environ["PATH"]


def test_the_plan_env_overrides_win_for_every_recipe(monkeypatch):
    monkeypatch.setenv("GENIEX_DECODE_POLL", "0")
    monkeypatch.setenv("GGML_HEXAGON_RT_REPACK", "1")
    monkeypatch.setenv("LLAMA_ARG_REPACK", "1")
    qairt = gh.child_env_for({"env_overrides": {"GENIEX_DECODE_POLL": "1"}})
    assert qairt["GENIEX_DECODE_POLL"] == "1"
    repack = gh.child_env_for(
        {"env_overrides": {"GGML_HEXAGON_RT_REPACK": "0", "LLAMA_ARG_REPACK": "0"}}
    )
    assert repack["GGML_HEXAGON_RT_REPACK"] == "0"
    assert repack["LLAMA_ARG_REPACK"] == "0"


def test_a_body_over_the_limit_is_refused_instead_of_allocated(host, monkeypatch):
    client, _, _ = host
    monkeypatch.setattr(gh, "MAX_REQUEST_BODY_BYTES", 1024)
    r = client.post("/v1/load", content = b"x" * 4096, headers = {"Content-Type": "application/json"})
    assert r.status_code == 413
    assert "too large" in r.text


def test_a_negative_content_length_is_refused(host):
    client, _, _ = host
    # httpx refuses to send a negative Content-Length, so speak HTTP directly.
    port = client.base_url.port
    with socket.create_connection(("127.0.0.1", port), timeout = 30) as sock:
        sock.sendall(
            b"POST /v1/load HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer key\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: -1\r\n"
            b"\r\n"
        )
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
    assert b" 400 " in response.split(b"\r\n", 1)[0]
    assert b"Content-Length" in response


def test_a_body_within_the_limit_is_still_accepted(host, monkeypatch):
    client, _, _ = host
    monkeypatch.setattr(gh, "MAX_REQUEST_BODY_BYTES", 1024)
    r = client.post("/v1/install", json = {})
    assert r.status_code == 200
