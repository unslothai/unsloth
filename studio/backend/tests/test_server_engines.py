# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from core.inference import engine_install, engine_specs
from core.inference.engine_specs import Command, Launch, ServerEngine

FIXTURE = Path(__file__).parent / "fixtures" / "fake_engine_server.py"


@pytest.fixture(autouse = True)
def _no_search_beyond_the_test_cache(monkeypatch):
    from core.inference import model_cache_search
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, find: None)


class FakeEngine(ServerEngine):
    id = "fakeengine"
    name = "Fake Engine"
    version = "1.0"
    formats = ("exl3",)
    exact_token_count = True
    fingerprint = ("/health", lambda body: body.get("service") == "fake-engine")

    def support_reason(self, gpu_platform):
        return None

    def install(self, env_path, run, progress):
        progress("installing", "Copying the server")
        run([sys.executable, "-c", "print('Installed fake-engine')"], cwd = env_path)
        shutil.copy(FIXTURE, env_path / "server.py")

    def command(self, launch: Launch) -> Command:
        return Command(
            [
                sys.executable,
                str(launch.env_path / "server.py"),
                "--port",
                str(launch.port),
                "--model",
                launch.served_name,
                "--requests",
                str(launch.workdir / "requests.jsonl"),
            ],
            env = {"FAKE_ENGINE_KEY": launch.key},
        )

    def ready(self, health, get):
        return bool(health and health.get("loaded"))

    def count_tokens(self, post, model, body):
        return post("/tokenize", body)["tokens"]


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    engine = FakeEngine()
    monkeypatch.setitem(engine_specs.SERVER_ENGINES, engine.id, engine)
    monkeypatch.setitem(engine_install.ENGINE_NAMES, engine.id, engine.name)
    monkeypatch.setattr(engine_install, "_record_manifest", lambda name: None)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(
        engine_install, "_driver_rows", lambda gpu_id = None, wait = True: [("580.95", "8.6")]
    )
    return engine


def _install(name):
    engine_install.start_install(name)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if engine_install.status(name)["job"].get("state") != "running":
            time.sleep(0.2)
            return engine_install.status(name)["job"]
        time.sleep(0.05)
    raise AssertionError("install did not finish")


def test_an_engine_installs_reports_and_removes_through_the_shared_installer(fake):
    before = engine_install.status(fake.id)
    assert before["installed"] is False and before["name"] == "Fake Engine"
    assert before["formats"] == ["exl3"] and before["precisions"] == ["auto"]

    job = _install(fake.id)

    assert job["state"] == "success", job
    after = engine_install.status(fake.id)
    assert after["installed"] and after["current"] and after["installed_version"] == "1.0"
    original = engine_install.installed(fake.id)
    assert Path(original["path"], "server.py").is_file()
    assert engine_install.start_install(fake.id, repair = False)["job"] == job
    assert engine_install.installed(fake.id) == original
    engine_install.remove(fake.id)
    assert engine_install.status(fake.id)["installed"] is False


def test_a_failed_install_leaves_nothing_behind(fake, monkeypatch):
    def broken(env_path, run, progress):
        run([sys.executable, "-c", "raise SystemExit(3)"])

    monkeypatch.setattr(fake, "install", broken)

    job = _install(fake.id)

    assert job["state"] == "error"
    assert engine_install.installed(fake.id) is None
    assert not list((engine_install.engine_root() / fake.id).glob("env-*"))


def test_native_engine_removal_does_not_depend_on_wsl(fake, monkeypatch):
    from core.inference import wsl_host

    assert _install(fake.id)["state"] == "success"
    monkeypatch.setattr(wsl_host, "active", lambda: True)
    monkeypatch.setattr(wsl_host, "distro_ready", lambda: False)
    monkeypatch.setattr(wsl_host, "wsl_exe", lambda: "wsl.exe")
    monkeypatch.setattr(wsl_host, "registered_distros", lambda: [wsl_host.distro_name()])
    assert not engine_install.remove(fake.id)["installed"]


def test_a_version_bump_offers_an_update_and_keeps_the_old_install_for_rollback(fake, monkeypatch):
    _install(fake.id)
    monkeypatch.setattr(fake, "version", "2.0")
    assert engine_install.status(fake.id)["current"] is False

    _install(fake.id)

    status = engine_install.status(fake.id)
    assert status["current"] and status["installed_version"] == "2.0" and status["can_rollback"]
    engine_install.rollback(fake.id)
    assert engine_install.status(fake.id)["installed_version"] == "1.0"


@pytest.fixture()
def launch_env():
    return {name: os.environ[name] for name in ("PATH", "SYSTEMROOT") if name in os.environ}


@pytest.fixture()
def running(fake, monkeypatch, tmp_path, launch_env):
    from core.inference import managed_engine

    _install(fake.id)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "exl3"}})
    )
    monkeypatch.setattr(managed_engine, "resolve_requested_gpu_ids", lambda ids: ids or [0])
    monkeypatch.setattr(managed_engine, "_child_cuda_mask", lambda ids: "0")
    engine = managed_engine.ManagedEngine(fake.id)
    engine.start("org/model", 4096, [0], launch_env, model_path = str(model))
    try:
        yield engine, model
    finally:
        engine.stop()


def test_an_engine_serves_authenticated_chat_and_releases_its_resources(running):
    import psutil

    engine, _ = running
    process, workdir = engine.process, engine._workdir

    assert engine.phase == "ready" and engine.alive()
    assert workdir.is_dir()
    assert engine.key not in " ".join(psutil.Process(process.pid).cmdline())
    reply = httpx.post(
        engine.base_url + "/v1/chat/completions",
        headers = engine.headers,
        json = {"model": engine.model, "messages": [{"role": "user", "content": "hi"}]},
    ).json()
    assert reply["choices"][0]["message"]["content"] == "Hello from the fake engine."
    count, _ = engine.count_tokens([{"role": "user", "content": "one two three"}])
    assert count > 0
    assert httpx.get(engine.base_url + "/v1/models").status_code == 401

    engine.stop()

    assert process.poll() is not None and not workdir.exists() and not engine.alive()


def test_a_start_waits_for_the_engine_to_report_ready(fake, monkeypatch, tmp_path, launch_env):
    from core.inference import managed_engine

    _install(fake.id)
    seen = []
    monkeypatch.setattr(fake, "ready", lambda health, get: seen.append(health) or len(seen) >= 3)
    monkeypatch.setattr(managed_engine, "_child_cuda_mask", lambda ids: "0")
    engine = managed_engine.ManagedEngine(fake.id)
    try:
        engine.start("m", 4096, [0], launch_env, model_path = str(tmp_path))
        assert len(seen) == 3
    finally:
        engine.stop()


@pytest.mark.parametrize(
    ("picks", "requested", "launched", "served"),
    [(True, 0, 0, 65536), (True, 32768, 32768, 32768), (False, 0, 4096, 4096)],
)
def test_only_an_engine_that_picks_its_own_window_launches_auto_without_one(
    fake, monkeypatch, tmp_path, launch_env, picks, requested, launched, served
):
    from core.inference import managed_engine

    _install(fake.id)
    contexts, polls = [], []
    command = fake.command

    def served_context(health, get):
        polls.append(health)
        return 65536 if len(polls) >= 3 else 0

    monkeypatch.setattr(fake, "picks_context", picks)
    monkeypatch.setattr(
        fake, "command", lambda launch: contexts.append(launch.context) or command(launch)
    )
    monkeypatch.setattr(fake, "served_context", served_context)
    monkeypatch.setattr(managed_engine, "_child_cuda_mask", lambda ids: "0")
    engine = managed_engine.ManagedEngine(fake.id)
    try:
        engine.start("m", requested, [0], launch_env, model_path = str(tmp_path))
        assert contexts == [launched] and engine.context == served
        assert len(polls) == (3 if launched == 0 else 0)
    finally:
        engine.stop()


def test_an_auto_launch_that_never_names_its_window_fails_soon_after_loading(
    fake, monkeypatch, tmp_path, launch_env
):
    from core.inference import managed_engine

    _install(fake.id)
    monkeypatch.setattr(fake, "picks_context", True)
    monkeypatch.setattr(managed_engine, "UNSIZED_READY_S", 0.5)
    monkeypatch.setattr(managed_engine, "_child_cuda_mask", lambda ids: "0")
    engine = managed_engine.ManagedEngine(fake.id)

    with pytest.raises(RuntimeError, match = "did not report its context window"):
        engine.start("m", 0, [0], launch_env, model_path = str(tmp_path))
    assert not engine.alive()


def test_a_start_can_be_cancelled(fake, monkeypatch, tmp_path, launch_env):
    from core.inference import managed_engine

    _install(fake.id)
    monkeypatch.setattr(fake, "ready", lambda health, get: False)
    monkeypatch.setattr(managed_engine, "_child_cuda_mask", lambda ids: "0")
    engine = managed_engine.ManagedEngine(fake.id)
    cancel = threading.Event()
    threading.Timer(1.0, cancel.set).start()

    with pytest.raises(RuntimeError, match = "cancelled"):
        engine.start("m", 4096, [0], launch_env, cancel, model_path = str(tmp_path))
    assert not engine.alive()


def test_a_model_in_another_format_is_refused_before_anything_unloads(fake, tmp_path):
    from core.inference.managed_engine import validate_model

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text("{}")
    config = SimpleNamespace(is_local = True, path = str(plain), identifier = "org/plain")

    with pytest.raises(ValueError, match = "Fake Engine loads EXL3 models"):
        validate_model(config, engine = fake.id)

    (plain / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "exl3"}})
    )
    (plain / "chat_template.jinja").write_text("{{ tools }}<tool_call>{{ arguments }}")
    options = validate_model(config, engine = fake.id)
    assert options["model_format"] == "exl3" and options["tool_parser"] == "hermes"


@pytest.mark.parametrize("method", ["gptq", "awq", "bitsandbytes", "fp8", "compressed-tensors"])
def test_tabbyapi_refuses_incompatible_quantized_safetensors(tmp_path, method):
    from core.inference.managed_engine import validate_model

    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": method, "bits": 4, "group_size": 128}}),
        encoding = "utf-8",
    )
    config = SimpleNamespace(is_local = True, path = str(tmp_path), identifier = "org/model")

    with pytest.raises(ValueError, match = rf"ExLlamaV3.*{method.upper()}"):
        validate_model(config, engine = "tabbyapi")


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("nested", [False, True])
def test_vllm_and_sglang_refuse_an_exl3_checkpoint_before_unloading(tmp_path, engine, nested):
    from core.inference.managed_engine import validate_model

    metadata = {"quantization_config": {"quant_method": " ExL3 " if nested else "exl3"}}
    if nested:
        metadata = {"text_config": metadata}
    (tmp_path / "config.json").write_text(json.dumps(metadata), encoding = "utf-8")
    config = SimpleNamespace(is_local = True, path = str(tmp_path), identifier = "org/model")

    with pytest.raises(ValueError, match = "cannot load EXL3"):
        validate_model(config, engine = engine)


def _tabbyapi_env_with_exllamav3(tmp_path, version, architectures):
    site = tmp_path / "env" / "venv" / "lib" / "python3.12" / "site-packages"
    dist = site / f"exllamav3-{version}.dist-info"
    dist.mkdir(parents = True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: exllamav3\nVersion: {version}\n", encoding = "utf-8"
    )
    package = site / "exllamav3" / "architecture"
    package.mkdir(parents = True)
    for arch in architectures:
        (package / f"{arch.lower()}.py").write_text(
            f'class {arch}Config(Config):\n    arch_string = "{arch}"\n', encoding = "utf-8"
        )
    return {"directory": "env-x", "version": "old", "path": str(tmp_path / "env")}


@pytest.mark.parametrize(
    "installed, architectures, arch, refused",
    [
        ("1.6.7+cu128.torch2.9.0", ["Qwen3ForCausalLM"], "Qwen4MoeForConditionalGeneration", True),
        # exllamav3 ignores the quant's version, so a known architecture still loads.
        ("1.6.7+cu128.torch2.9.0", ["Qwen3ForCausalLM"], "Qwen3ForCausalLM", False),
        ("1.6.7", [], "Qwen4MoeForConditionalGeneration", False),
        ("1.7.2+cu128.torch2.9.0", ["Qwen3ForCausalLM"], "Qwen4MoeForConditionalGeneration", False),
        (None, [], "Qwen4MoeForConditionalGeneration", False),
    ],
)
def test_tabbyapi_refuses_an_architecture_its_old_exllamav3_lacks(
    monkeypatch, tmp_path, installed, architectures, arch, refused
):
    from core.inference.managed_engine import validate_model

    info = _tabbyapi_env_with_exllamav3(tmp_path, installed, architectures) if installed else None
    monkeypatch.setattr(engine_install, "installed", lambda engine: info)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": [arch],
                "quantization_config": {"quant_method": "exl3", "version": "1.7.1", "bits": 4.0},
            }
        ),
        encoding = "utf-8",
    )
    config = SimpleNamespace(is_local = True, path = str(model), identifier = "org/model")

    if refused:
        with pytest.raises(ValueError) as caught:
            validate_model(config, engine = "tabbyapi")
        message = str(caught.value)
        assert "exllamav3 1.6.7," in message and arch in message
        assert "Update ExLlamaV3 in Settings" in message and "+cu128" not in message
    else:
        assert validate_model(config, engine = "tabbyapi")["model_format"] == "exl3"


def test_tabbyapi_pin_installs_an_exllamav3_that_knows_qwen4_moe():
    from packaging.version import Version

    tabby = engine_specs.SERVER_ENGINES["tabbyapi"]
    assert tabby.commit.startswith(tabby.version)
    assert Version(tabby.exllamav3) >= Version("1.7.1")


def test_an_engine_only_model_is_offered_its_engine(fake):
    from routes.inference import _managed_engine_offer
    offer = _managed_engine_offer(
        {"quantization_config": {"quant_method": "exl3"}},
        engine = "auto",
        is_gguf = False,
        is_lora = False,
        is_audio = False,
        supported = lambda name, method: True,
    )

    assert offer["quantization"] == "exl3" and "fakeengine" in offer["engines"]


def test_load_requests_accept_any_registered_engine(fake):
    from models.inference import LoadRequest
    from pydantic import ValidationError

    assert LoadRequest(model_path = "x", engine = "fakeengine").engine == "fakeengine"
    assert LoadRequest(model_path = "x", engine = "vllm").engine == "vllm"
    with pytest.raises(ValidationError):
        LoadRequest(model_path = "x", engine = "nope")


def test_a_users_own_server_is_identified_by_its_fingerprint(fake):
    assert engine_specs.identify({"/health": {"service": "fake-engine"}}.get) is fake
    assert engine_specs.identify({"/health": {"service": "other"}}.get) is None
    assert engine_specs.identify(lambda path: None) is None


def _probing_client(
    monkeypatch,
    routes,
    reasoning_config = None,
):
    import asyncio

    from core.inference import external_provider

    seen = []

    def handle(request):
        seen.append(request.url.path)
        body = routes.get(request.url.path)
        if callable(body):
            body = body(request)
        return httpx.Response(200, json = body) if body is not None else httpx.Response(404)

    http = httpx.AsyncClient(transport = httpx.MockTransport(handle))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    monkeypatch.setattr(external_provider, "_loopback_http_client", http)
    external_provider._served_engines.clear()
    client = external_provider.ExternalProviderClient(
        "custom",
        "http://127.0.0.1:5000/v1",
        "key",
        managed_loopback = True,
        reasoning_config = reasoning_config,
    )
    return client, seen, lambda coro: asyncio.run(coro)


def test_a_custom_connection_recognises_the_engine_and_reads_its_template(fake, monkeypatch):
    client, seen, run = _probing_client(
        monkeypatch,
        {
            "/health": {"service": "fake-engine"},
            "/props": {"chat_template": "{{ tools }}<arg_key>"},
        },
    )

    engine, template = run(client.served_engine("m"))

    assert engine is fake and template == "{{ tools }}<arg_key>"
    assert client._info()["supports_chat_template_kwargs"] is True
    assert client._info()["body_omit"] == ()
    run(client.served_engine("m"))
    assert seen.count("/health") == 1


def test_an_unknown_custom_server_keeps_the_cautious_defaults(fake, monkeypatch):
    client, _, run = _probing_client(monkeypatch, {})

    assert run(client.served_engine("m")) == (None, None)
    assert "top_k" in client._info()["body_omit"]
    assert not client._info().get("supports_chat_template_kwargs")


@pytest.mark.parametrize(
    ("recognized", "reasoning_config"),
    [(True, None), (False, None), (True, False), (True, True)],
)
def test_custom_chat_without_tools_discovers_support_for_requested_controls(
    monkeypatch, recognized, reasoning_config
):
    requests = []

    def complete(request):
        requests.append(json.loads(request.content))
        return {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}

    client, seen, run = _probing_client(
        monkeypatch,
        {
            "/health": {"status": "healthy", "issues": []} if recognized else {},
            "/v1/chat/completions": complete,
        },
        {"enabled": reasoning_config, "style": "thinking"}
        if reasoning_config is not None
        else None,
    )

    async def chat():
        return [
            line
            async for line in client.stream_chat_completion(
                [{"role": "user", "content": "Hello"}],
                "m",
                stream = False,
                top_k = 20,
                enable_thinking = False,
                preserve_thinking = True,
            )
        ]

    assert any("Hello" in line for line in run(chat()))
    assert len(requests) == 1
    if recognized:
        assert requests[0]["top_k"] == 20
    else:
        assert "top_k" not in requests[0]
    if recognized and reasoning_config is None:
        assert requests[0]["chat_template_kwargs"] == {
            "enable_thinking": False,
            "preserve_thinking": True,
        }
    else:
        assert "chat_template_kwargs" not in requests[0]
    if reasoning_config is True:
        assert requests[0]["thinking"] == {"type": "disabled"}
    else:
        assert "thinking" not in requests[0]
    assert seen.count("/health") == 1


def _live_child_cmdlines(pid: int) -> list:
    import psutil

    live = []
    for proc in psutil.Process(pid).children(recursive = True):
        try:
            cmdline = " ".join(proc.cmdline())
        except psutil.NoSuchProcess:
            # ZombieProcess subclasses NoSuchProcess: a detaching launcher can exit before the supervisor reaps it.
            continue
        live.append((proc, cmdline))
    return live


@pytest.mark.skipif(
    sys.platform != "linux", reason = "unreaped zombie children are Linux/POSIX-specific"
)
def test_live_child_cmdlines_skips_zombie_children():
    import psutil

    zombie = subprocess.Popen([sys.executable, "-c", "pass"])
    alive = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; print('ready', flush = True); time.sleep(60)",
            "--live-child-marker",
        ],
        stdout = subprocess.PIPE,
        text = True,
    )
    try:
        assert alive.stdout.readline() == "ready\n"
        zproc = psutil.Process(zombie.pid)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and zproc.status() != psutil.STATUS_ZOMBIE:
            time.sleep(0.01)
        assert zproc.status() == psutil.STATUS_ZOMBIE

        by_pid = {proc.pid: cmd for proc, cmd in _live_child_cmdlines(os.getpid())}
        assert zombie.pid not in by_pid
        assert "--live-child-marker" in by_pid[alive.pid]
    finally:
        if alive.stdout is not None:
            alive.stdout.close()
        alive.terminate()
        try:
            alive.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            alive.kill()
            alive.wait(timeout = 5)
        finally:
            zombie.wait(timeout = 5)


@pytest.mark.skipif(
    sys.platform != "linux", reason = "the supervisor adopts through a Linux subreaper"
)
@pytest.mark.parametrize("stop_stall", [0, 8])
def test_a_launcher_that_detaches_its_server_is_still_owned_and_stopped(
    monkeypatch, tmp_path, stop_stall
):
    import psutil

    from core.inference import engine_strata, managed_engine

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(engine_install, "_record_manifest", lambda name: None)
    monkeypatch.setattr(engine_install, "support_reason", lambda *a, **k: None)
    strata = engine_specs.SERVER_ENGINES["strata"]

    def install(env_path, run, progress):
        (env_path / "bin").mkdir()
        launcher = env_path / "bin" / "strata"
        launcher.write_text(
            f"#!/bin/sh\nexec {sys.executable} {FIXTURE.with_name('fake_strata_launcher.py')} \"$@\"\n"
        )
        launcher.chmod(0o755)

    monkeypatch.setattr(strata, "install", install)
    job = _install("strata")
    assert job["state"] == "success", job
    monkeypatch.setattr(managed_engine, "_card_numbers", lambda name, platform, ids: list(ids))
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    engine = managed_engine.ManagedEngine("strata")
    env = {"PATH": os.environ["PATH"], "FAKE_STRATA_STOP_STALL": str(stop_stall)}
    engine.start("org/model", 4096, [0], env, model_path = str(gguf))
    try:
        assert engine.phase == "ready"
        live = _live_child_cmdlines(engine.process.pid)
        server = [p for p, cmd in live if "fake_engine_server.py" in cmd]
        assert len(server) == 1
        assert engine.key not in " ".join(cmd for _, cmd in live)
        assert httpx.get(engine.base_url + "/v1/models", headers = engine.headers).status_code == 200
    finally:
        engine.stop()
    try:
        assert server[0].status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass


@pytest.mark.parametrize("during_spawn", [False, True])
def test_strata_stop_at_startup_never_leaves_an_unchecked_launch(monkeypatch, during_spawn):
    import signal
    from core.inference import strata_server

    commands = []
    handlers = {}

    def register(sig, handler):
        handlers[sig] = handler
        if not during_spawn and sig == signal.SIGINT:
            handlers[signal.SIGTERM]()

    def process(argv, **kwargs):
        if during_spawn and "--stop" not in argv:
            handlers[signal.SIGTERM]()
        commands.append(argv)
        return SimpleNamespace(returncode = 0, poll = lambda: 0)

    monkeypatch.setattr(
        strata_server, "sys", SimpleNamespace(argv = ["wrapper", "strata"], stdout = sys.stdout)
    )
    monkeypatch.setattr(
        strata_server,
        "ctypes",
        SimpleNamespace(CDLL = lambda *a, **k: SimpleNamespace(prctl = lambda *a: 0)),
    )
    monkeypatch.setattr(
        strata_server,
        "signal",
        SimpleNamespace(signal = register, SIGTERM = signal.SIGTERM, SIGINT = signal.SIGINT),
    )
    monkeypatch.setattr(
        strata_server,
        "subprocess",
        SimpleNamespace(run = process, Popen = process, TimeoutExpired = RuntimeError),
    )
    monkeypatch.setattr(strata_server, "_children", lambda: [])
    monkeypatch.setattr(strata_server, "_reap", lambda: None)

    assert strata_server.main() == 0
    assert commands == (
        [["strata", "launch"], ["strata", "launch", "--stop"]] if during_spawn else []
    )


@pytest.mark.skipif(sys.platform != "linux", reason = "the supervisor is Linux-only")
def test_strata_failed_launch_reaps_the_detached_server(tmp_path):
    import psutil

    from core.inference import strata_server

    pidfile = tmp_path / "server.pid"
    launcher = tmp_path / "strata"
    launcher.write_text(
        "#!/bin/sh\n"
        'if [ "$2" = "--stop" ]; then exit 0; fi\n'
        f"setsid {shlex.quote(sys.executable)} -c 'import time; time.sleep(60)' "
        f"{shlex.quote(str(pidfile))} </dev/null >/dev/null 2>&1 &\n"
        f'echo "$!" > "{pidfile}"\n'
        "exit 7\n",
        encoding = "utf-8",
    )
    launcher.chmod(0o755)

    result = subprocess.run(
        [sys.executable, strata_server.__file__, str(launcher)],
        env = {**os.environ, "XDG_STATE_HOME": str(tmp_path)},
        timeout = 15,
    )
    pid = int(pidfile.read_text(encoding = "utf-8"))
    try:
        assert result.returncode == 7
        assert not psutil.pid_exists(pid)
    finally:
        try:
            child = psutil.Process(pid)
            if child.cmdline()[-1:] == [str(pidfile)]:
                child.terminate()
        except psutil.NoSuchProcess:
            pass


def test_strata_reads_its_own_download_figures():
    strata = engine_specs.SERVER_ENGINES["strata"]
    line = "    Downloading the model files: 12.3 of 58.5 GB"
    assert strata.download(line) == (12_300_000_000, 58_500_000_000)
    assert strata.progress(line) == "downloading"
    assert strata.download("    Downloading 58.5 of 58.5 GB") == (58_500_000_000, 58_500_000_000)
    assert strata.download("    Downloading the draft layer 0.25 of 4.80 GB")[1] == 4_800_000_000
    assert strata.download("    Downloading the engine… 40%") is None
    assert strata.progress("    Downloading the engine… 40%") is None
    assert (
        strata.progress("    The model files are already on this computer (58.5 GB); checking them")
        is None
    )
    assert strata.progress("    Loading the model… 15 s") == "loading_weights"
    assert strata.download("model size = 20.10 GiB of 24.0 GiB") is None
    checking = (
        "    Checking that the model files are complete (a few minutes for a big model; "
        "nothing is downloaded): 3.1 of 29.6 GB"
    )
    assert strata.download(checking) is None
    assert strata.progress(checking) is None


def test_a_managed_engine_reports_the_download_the_engine_runs_itself():
    from core.inference import managed_engine

    engine = managed_engine.ManagedEngine("strata")
    lines = [
        "    No engine is installed yet. Getting the one for your graphics card…\n",
        "    Downloading the engine… 40%\n",
        "    Downloading the model files: 5.9 of 58.5 GB\n",
        "    Downloading the model files: 11.7 of 58.5 GB\n",
    ]
    engine._drain(SimpleNamespace(stdout = lines), None, ())
    assert engine.phase == "downloading"
    assert engine.download_bytes == (11_700_000_000, 58_500_000_000)

    engine._drain(
        SimpleNamespace(
            stdout = [
                "    Checking the files downloaded so far (11.7 of 58.5 GB); the download goes on after it\n",
                "    Qwen4 35B A3B is ready.\n",
                "    Loading the model… 15 s\n",
                "VRAM in use: 20.1 of 24.0 GB\n",
            ]
        ),
        None,
        (),
    )
    assert engine.phase == "loading_weights"
    assert engine.download_bytes is None


def test_load_progress_returns_the_bytes_of_a_managed_engine_download(monkeypatch):
    import asyncio

    from core.inference import managed_engine
    from routes import inference as routes_inference

    engine = managed_engine.ManagedEngine("strata")
    engine.phase = "downloading"
    engine.download_bytes = (11_700_000_000, 58_500_000_000)
    backend = SimpleNamespace(_managed_engine = engine, loading_models = {"unsloth/Qwen4-35B-A3B-GGUF"})
    monkeypatch.setattr(routes_inference.model_slots, "visible_loading", lambda: None)
    monkeypatch.setattr(routes_inference.account_access, "resident_hidden", lambda kind: False)
    monkeypatch.setattr(routes_inference, "_peek_inference_backend", lambda: backend)

    progress = asyncio.run(routes_inference.get_load_progress(current_subject = "unsloth"))
    assert progress.phase == "downloading"
    assert (progress.bytes_loaded, progress.bytes_total) == (11_700_000_000, 58_500_000_000)
    assert progress.fraction == pytest.approx(0.2)

    engine.phase, engine.download_bytes = "loading_weights", None
    progress = asyncio.run(routes_inference.get_load_progress(current_subject = "unsloth"))
    assert progress.phase == "loading_weights" and progress.bytes_total == 0


def test_strata_counts_tokens_through_its_anthropic_endpoint():
    strata = engine_specs.SERVER_ENGINES["strata"]
    sent = {}

    def post(path, body):
        sent.update(path = path, body = body)
        return {"input_tokens": 17}

    count = strata.count_tokens(
        post,
        "m",
        {
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ]
        },
    )

    assert count == 17 and sent["path"] == "/v1/messages/count_tokens"
    assert sent["body"] == {
        "model": "m",
        "system": "be brief",
        "messages": [{"role": "user", "content": "hi"}],
    }


@pytest.mark.parametrize(
    "health,expected",
    [
        ({"status": "ok", "loaded": True, "service": "strata"}, "strata"),
        ({"status": "healthy", "issues": []}, "tabbyapi"),
        ({"status": "ok", "version": "1.1.89", "mcp_tools": False, "unloaded": False}, "maya"),
        ({"status": "ok"}, None),
    ],
)
def test_each_engine_is_recognised_from_its_own_health_reply(health, expected):
    found = engine_specs.identify({"/health": health}.get)

    assert (found.id if found else None) == expected


def test_every_registered_engine_meets_the_contract():
    for name, engine in engine_specs.SERVER_ENGINES.items():
        assert engine.id == name and engine.name and engine.version
        assert set(engine.formats) <= {"gguf", "exl3", "safetensors"} and engine.formats
        assert engine.digest() == type(engine)().digest()
        assert name in engine_install.ENGINE_NAMES
        status = engine_install.status(name)
        assert status["name"] == engine.name and status["precisions"] == ["auto"]


def test_an_engine_is_not_offered_without_a_gpu(monkeypatch):
    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda gpu_id = None, wait = True: [])

    assert engine_install.support_reason("tabbyapi") == "ExLlamaV3 requires an NVIDIA GPU."
    assert "built from source" in engine_install.support_reason("maya")


@pytest.mark.parametrize(("driver", "extra"), [("576.52", "cu12"), ("580.95", "cu13")])
def test_windows_tabbyapi_uses_the_native_wheels(monkeypatch, tmp_path, driver, extra):
    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Windows")
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *args, **kwargs: [(driver, "8.9")])
    monkeypatch.setattr(engine_install, "_uv_executable", lambda: "uv.exe")
    calls = []
    tabby = engine_specs.SERVER_ENGINES["tabbyapi"]
    launch = _launch(tmp_path)

    assert engine_install.support_reason("tabbyapi") is None
    tabby.install(launch.env_path, calls.append, lambda *_: None)
    python = launch.env_path / "venv" / "Scripts" / "python.exe"
    assert calls[-2][-3:] == ["--python", python, f"{launch.env_path / 'src'}[{extra}]"]
    assert calls[-1][0] == tabby.command(launch).argv[0] == python
    assert (launch.workdir / "templates").is_dir()


def _launch(tmp_path, **overrides):
    work = tmp_path / "work"
    work.mkdir()
    env = tmp_path / "env"
    (env / "src" / "templates").mkdir(parents = True)
    model = tmp_path / "models" / "Qwen-exl3"
    model.mkdir(parents = True)
    fields = dict(
        env_path = env,
        model_path = str(model),
        served_name = "org/Qwen-exl3",
        port = 40123,
        key = "studio-secret",
        context = 5000,
        gpu_ids = [0, 1],
        workdir = work,
    )
    return Launch(**{**fields, **overrides})


def test_tabbyapi_gets_its_key_in_a_private_file_not_argv(tmp_path):
    launch = _launch(tmp_path)

    command = engine_specs.SERVER_ENGINES["tabbyapi"].command(launch)

    argv = [str(part) for part in command.argv]
    assert "studio-secret" not in " ".join(argv) and command.cwd == str(launch.workdir)
    tokens = launch.workdir / "api_tokens.yml"
    assert "api_key: studio-secret" in tokens.read_text(encoding = "utf-8")
    if os.name == "posix":
        assert tokens.stat().st_mode & 0o777 == 0o600
    assert (launch.workdir / "templates").is_dir()
    assert argv[argv.index("--model-dir") + 1] == str(Path(launch.model_path).parent)
    assert argv[argv.index("--model-name") + 1] == "Qwen-exl3"
    assert argv[argv.index("--api-servers") + 1] == "OAI"


@pytest.mark.parametrize(("context", "cache", "chunk"), [(512, 512, 512), (5000, 5120, 2048)])
def test_tabbyapi_prefill_chunk_fits_the_cache(tmp_path, context, cache, chunk):
    launch = _launch(tmp_path, context = context)
    argv = engine_specs.SERVER_ENGINES["tabbyapi"].command(launch).argv
    assert argv[argv.index("--max-seq-len") + 1] == context
    assert argv[argv.index("--cache-size") + 1] == cache
    assert argv[argv.index("--chunk-size") + 1] == chunk


@pytest.mark.parametrize("vision", [False, True])
def test_tabbyapi_enables_vision_only_for_vision_checkpoints(tmp_path, vision):
    from core.inference.managed_engine import validate_model

    launch = _launch(tmp_path)
    model = Path(launch.model_path)
    metadata = {"vision_config": {"depth": 1}} if vision else {}
    (model / "config.json").write_text(json.dumps(metadata), encoding = "utf-8")
    config = SimpleNamespace(is_local = True, path = str(model), identifier = str(model))
    launch.options.update(validate_model(config, engine = "tabbyapi"))
    argv = engine_specs.SERVER_ENGINES["tabbyapi"].command(launch).argv

    assert ("--vision" in argv) is vision
    if vision:
        assert argv[argv.index("--vision") + 1] == "true"


def test_tabbyapi_is_ready_only_once_a_model_answers():
    tabby = engine_specs.SERVER_ENGINES["tabbyapi"]

    assert tabby.ready({"status": "healthy", "issues": []}, lambda path: None) is False
    assert tabby.ready({"status": "healthy", "issues": []}, {"/v1/model": {"id": "m"}}.get) is True
    assert (
        tabby.count_tokens(
            lambda path, body: {"tokens": [1, 2], "length": 2}, "m", {"prompt": "a b"}
        )
        == 2
    )


def test_tabbyapi_counts_the_tool_schemas_and_template_flags():
    tabby = engine_specs.SERVER_ENGINES["tabbyapi"]
    sent = {}
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]

    def post(path, body):
        sent.update(body)
        return {"tokens": [1], "length": 1}

    tabby.count_tokens(
        post,
        "m",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert sent["template_vars"] == {"enable_thinking": False, "tools": tools}


@pytest.mark.parametrize(
    "gguf_file, pattern",
    [
        ("Q4_K_M/m-Q4_K_M-00001-of-00003.gguf", "Q4_K_M/m-Q4_K_M-?????-of-00003.gguf"),
        ("m-Q8_0.gguf", None),
    ],
)
def test_a_server_gguf_download_fetches_every_shard_of_a_split_variant(
    monkeypatch, tmp_path, gguf_file, pattern
):
    import huggingface_hub

    from core.inference.managed_engine import ManagedEngine

    calls = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, **kw: calls.append(kw["allow_patterns"]) or str(tmp_path),
    )
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo, name, **kw: calls.append(name) or str(tmp_path / name),
    )
    engine = ManagedEngine.__new__(ManagedEngine)

    path = engine._local_snapshot("org/m", {}, {"gguf_file": gguf_file})

    assert path == str(tmp_path / gguf_file)
    assert calls == [[pattern] if pattern else gguf_file]


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}, False),
        ({"HF_TOKEN": "hf_user", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0"}, "hf_user"),
        ({}, None),
    ],
)
def test_a_server_download_stays_anonymous_when_the_load_is_anonymous(
    monkeypatch, tmp_path, env, expected
):
    import huggingface_hub

    from core.inference.managed_engine import ManagedEngine

    tokens = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, **kw: tokens.append(kw["token"]) or str(tmp_path),
    )
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo, name, **kw: tokens.append(kw["token"]) or str(tmp_path / name),
    )
    engine = ManagedEngine.__new__(ManagedEngine)

    engine._local_snapshot("org/m", env, {})
    engine._local_snapshot("org/m", env, {"gguf_file": "m-Q4_K_M.gguf"})

    assert tokens == [expected, expected]
    assert all(type(t) is type(expected) for t in tokens)


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_strata_keeps_its_state_inside_the_install_and_reads_the_key_from_env(
    tmp_path, monkeypatch, system
):
    from core.inference import engine_strata

    monkeypatch.setattr(engine_strata.platform, "system", lambda: system)
    launch = _launch(tmp_path, model_path = str(tmp_path / "m.gguf"))

    command = engine_specs.SERVER_ENGINES["strata"].command(launch)

    argv = [str(part) for part in command.argv]
    assert (
        "studio-secret" not in " ".join(argv) and command.env["STRATA_API_KEY"] == "studio-secret"
    )
    assert argv[argv.index("--api-key-env") + 1] == "STRATA_API_KEY"
    assert argv[argv.index("--gpu") + 1] == "0,1"
    assert argv[argv.index("--access") + 1] == "local"
    assert argv[argv.index("--feed") + 1].endswith("/v0.2.28/strata-feed.json")
    if system == "Windows":
        assert any(str(x).endswith("python.exe") for x in argv)
        assert command.env["LOCALAPPDATA"] == str(launch.workdir)
        assert argv[argv.index("--data-dir") + 1] == str(launch.env_path / "models")
        assert command.env["APPDATA"] == str(launch.env_path / "config")
    else:
        assert "APPDATA" not in command.env
    assert all(
        str(launch.env_path) in command.env[name]
        for name in command.env
        if name not in {"STRATA_API_KEY", "PYTHONIOENCODING"}
        and not command.env[name].startswith(str(launch.workdir))
    )


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_strata_picks_its_own_window_only_when_studio_names_none(tmp_path, monkeypatch, system):
    from core.inference import engine_strata

    monkeypatch.setattr(engine_strata.platform, "system", lambda: system)
    strata = engine_specs.SERVER_ENGINES["strata"]
    launch = _launch(tmp_path, model_path = str(tmp_path / "m.gguf"), context = 0)

    assert strata.picks_context and "--context" not in strata.command(launch).argv
    launch.context = 65536
    argv = strata.command(launch).argv
    assert argv[argv.index("--context") + 1] == 65536

    health = {"status": "ok", "service": "strata", "loaded": True}
    assert strata.served_context({**health, "max_context": 262144}, None) == 262144
    assert strata.served_context({**health, "max_context": 0}, None) == 0
    assert strata.served_context(health, None) == 0
    assert strata.served_context(None, None) == 0


def test_tool_call_arguments_reach_an_engine_as_a_json_string():
    from core.inference.engine_transport import engine_messages

    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
    }
    kept = {
        "id": "c2",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'},
    }
    history = [{"role": "assistant", "content": None, "tool_calls": [call, kept]}]

    sent = engine_messages(history)[0]["tool_calls"]

    assert sent[0]["function"]["arguments"] == '{"city": "Paris"}'
    assert sent[1] is kept and call["function"]["arguments"] == {"city": "Paris"}


def test_a_running_engines_own_template_sets_tools_reasoning_and_heal_format():
    from core.inference.managed_engine import served_template_options
    from core.inference.passthrough_healing import native_tool_format_for_parser

    template = "{% if tools %}<｜tool▁calls▁begin｜>{% endif %}<think>{{ enable_thinking }}</think>"

    options = served_template_options({"tool_parser": "native"}, template, "org/deepseek-gguf")

    assert options["tool_parser"] == "deepseek_v3"
    assert native_tool_format_for_parser(options["tool_parser"]) is not None
    assert options["reasoning_flags"] is not None
    assert served_template_options({"tool_parser": "native"}, None, "m") == {
        "tool_parser": "native"
    }
    assert (
        served_template_options({"tool_parser": "native"}, "{{ messages }}", "m")["tool_parser"]
        is None
    )


def test_an_attach_only_engine_is_recognised_but_never_listed_or_loaded():
    from models.inference import LoadRequest
    from pydantic import ValidationError

    assert "maya" in engine_specs.SERVER_ENGINES and "maya" not in engine_specs.managed_engine_ids()
    assert not engine_specs.is_managed_engine("maya")
    with pytest.raises(ValidationError):
        LoadRequest(model_path = "x", engine = "maya")


def test_an_offer_names_its_engines(fake):
    from routes.inference import _managed_engine_offer
    offer = _managed_engine_offer(
        {"quantization_config": {"quant_method": "exl3"}},
        engine = "auto",
        is_gguf = False,
        is_lora = False,
        is_audio = False,
        supported = lambda name, method: name == "tabbyapi",
    )

    assert offer == {
        "quantization": "exl3",
        "engines": ["tabbyapi"],
        "names": {"tabbyapi": "ExLlamaV3"},
    }


def test_the_hub_lists_exl3_models_only_where_an_engine_can_load_them(monkeypatch):
    import main

    monkeypatch.setattr(
        engine_install, "support_reason", lambda name = "vllm", gpu_id = None, *, wait = True: None
    )
    assert main._engine_checkpoint_formats() == ["exl3"]

    monkeypatch.setattr(
        engine_install, "support_reason", lambda name = "vllm", gpu_id = None, *, wait = True: "no GPU"
    )
    assert main._engine_checkpoint_formats() == []


@pytest.mark.parametrize("engine", ["strata", "auto"])
def test_a_strata_gguf_skips_llama_cpp_gpu_placement(monkeypatch, engine):
    import asyncio

    import utils.hardware as hardware
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from routes import inference as api

    backend = SimpleNamespace(is_vulkan_build = lambda: False, _backend_lacks_gpu_lib = lambda: True)
    monkeypatch.setattr(api, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(api, "_classify_diffusion_gguf", lambda config: False)
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CUDA)
    config = SimpleNamespace(is_gguf = True, is_lora = False, gguf_file = "/m/x.gguf")
    request = LoadRequest(model_path = "/m/x.gguf", engine = engine, gpu_ids = [1])

    placement = api._prepare_load_placement(config, request, None)
    if engine == "auto":
        with pytest.raises(HTTPException, match = "CPU-only build"):
            asyncio.run(placement)
        return
    placement = asyncio.run(placement)
    assert placement.requested_gpu_ids == [1] and placement.resolved_gpu_ids is None


@pytest.mark.parametrize("engine", ["strata", "auto"])
@pytest.mark.parametrize("diffusion_kind", [False, None])
def test_a_strata_gguf_skips_the_llama_server_reasoning_budget_check(
    monkeypatch, engine, diffusion_kind
):
    import asyncio

    from fastapi import HTTPException
    from models.inference import LoadRequest
    from routes import inference as api

    def no_llama_server(*_args, **_kwargs):
        raise ValueError("llama-server not found")

    backend = SimpleNamespace(
        _find_llama_server_binary = lambda: None,
        validate_reasoning_budget_capabilities = no_llama_server,
    )
    monkeypatch.setattr(api, "get_llama_cpp_backend", lambda: backend)
    config = SimpleNamespace(is_gguf = True, is_lora = False, gguf_file = "/m/x.gguf")
    request = LoadRequest(model_path = "/m/x.gguf", engine = engine, reasoning_budget = 512)

    check = api._validate_reasoning_budget_preflight(config, diffusion_kind, None, request)
    if engine == "auto":
        with pytest.raises(HTTPException) as refused:
            asyncio.run(check)
        assert refused.value.status_code == 400
        return
    asyncio.run(check)


@pytest.mark.parametrize("engine", ["strata", "auto"])
def test_saved_llama_server_args_never_refuse_a_strata_gguf(monkeypatch, engine):
    import asyncio

    from fastapi import HTTPException
    from models.inference import ValidateModelRequest
    from routes import inference as api
    from test_chat_load_during_training import _model_cfg

    repo = "unsloth/model-GGUF"
    config = _model_cfg(identifier = repo, display_name = repo, is_gguf = True, is_audio = False)
    guarded = {}

    async def options(*_args):
        return {}

    async def placement(*_args):
        return api._LoadPlacement(None, None, False, False)

    async def supported(request):
        return request

    monkeypatch.setattr(
        api, "_resolve_model_identifier_for_request", lambda *_a, **_k: (repo, repo, False)
    )
    monkeypatch.setattr(api.ModelConfig, "from_identifier", lambda **_k: config)
    monkeypatch.setattr(api, "load_inference_config", lambda *_a, **_k: {})
    monkeypatch.setattr(api, "_managed_engine_options", options)
    monkeypatch.setattr(api, "_managed_engine_request", supported)
    monkeypatch.setattr(api, "_prepare_load_placement", placement)
    monkeypatch.setattr(api, "_effective_parallel_slots", lambda slots, **_k: slots)
    monkeypatch.setattr(
        api, "_guard_chat_load_against_training", lambda *_a, **kw: guarded.update(kw)
    )
    request = ValidateModelRequest(
        model_path = repo,
        gguf_variant = "Q4_K_M",
        engine = engine,
        n_parallel = 4,
        llama_extra_args = ["--batch-size", "2"],
    )
    check = api.validate_model(request, current_subject = "test-user")
    if engine == "auto":
        with pytest.raises(HTTPException, match = "--batch-size 2"):
            asyncio.run(check)
        return
    assert asyncio.run(check).valid
    assert guarded["llama_extra_args"] == []


@pytest.mark.parametrize("engine", ["strata", "auto"])
def test_a_resident_llama_cpp_gguf_does_not_answer_a_strata_load(engine):
    import asyncio
    from unittest.mock import patch

    from models.inference import LoadRequest
    from routes import inference as api

    repo = "unsloth/gemma-3-4b-it-GGUF"
    backend = SimpleNamespace(
        is_loaded = True,
        model_identifier = repo,
        adopt_load_intent_if_matched = lambda _intent: True,
        _audio_probed = True,
        holds_no_vram = False,
    )
    response = object()

    class MetadataReached(BaseException):
        pass

    def metadata(**_kwargs):
        raise MetadataReached()

    async def _same(r):
        return r

    request = LoadRequest(model_path = repo, gguf_variant = "Q4_K_M", engine = engine)
    fastapi_request = SimpleNamespace(
        app = SimpleNamespace(state = SimpleNamespace(llama_parallel_slots = 1))
    )
    with (
        patch.object(
            api, "_resolve_model_identifier_for_request", return_value = (repo, repo, False)
        ),
        patch.object(api, "resolve_effective_chat_template_override", return_value = None),
        patch.object(api, "_gguf_load_response", return_value = response),
        patch.object(api, "get_llama_cpp_backend", return_value = backend),
        patch.object(
            api, "get_inference_backend", return_value = SimpleNamespace(active_model_name = None)
        ),
        patch.object(api, "_active_gguf_intent", return_value = object()),
        patch.object(api, "_reassert_chat_claim", lambda *_a: None),
        patch.object(api, "ModelConfig", SimpleNamespace(from_identifier = metadata)),
        patch.object(api, "_managed_engine_request", _same),
    ):
        run = lambda: asyncio.run(
            api._load_model_impl(request, fastapi_request, current_subject = "test-user")
        )
        if engine == "auto":
            assert run() is response
            return
        with pytest.raises(MetadataReached):
            run()


@pytest.mark.parametrize("build", ["UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS"])
def test_strata_official_qwen4_build_uses_setup_only_for_hub_selections(tmp_path, build):
    launch = _launch(tmp_path, model_path = "")
    launch.served_name = "unsloth/Qwen4-35B-A3B-GGUF"
    launch.options["gguf_file"] = f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    engine = engine_specs.SERVER_ENGINES["strata"]
    argv = engine.command(launch).argv
    assert argv[argv.index("--model") + 1] == build
    assert "--model-path" not in argv
    launch.model_path = str(tmp_path / "user-model.gguf")
    argv = engine.command(launch).argv
    assert argv[argv.index("--model-path") + 1] == launch.model_path
    launch.served_name = "another-org/Qwen4-35B-A3B-GGUF"
    assert "--family" not in engine.command(launch).argv


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_strata_runs_only_the_pinned_installer(tmp_path, monkeypatch, system):
    from core.inference import engine_strata

    monkeypatch.setattr(engine_strata.platform, "system", lambda: system)
    name = "install.ps1" if system == "Windows" else "install.sh"
    payload = b"echo installer"
    calls = []

    def run(argv, env = None):
        calls.append(argv)
        if "-c" in argv:
            Path(argv[-1]).write_bytes(payload)

    engine = engine_specs.SERVER_ENGINES["strata"]
    with pytest.raises(RuntimeError, match = "pinned checksum"):
        engine.install(tmp_path, run, lambda *_: None)
    assert len(calls) == 1 and not (tmp_path / name).exists()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(engine_strata._INSTALLER_SHA256, name, digest)
    engine.install(tmp_path, run, lambda *_: None)
    assert len(calls) == 3 and Path(calls[-1][-1]) == tmp_path / name


def _qwen4_snapshot(
    hub,
    build,
    revision = "a",
    second = True,
    reader = "mmproj-BF16.gguf",
):
    snapshot = hub / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots" / (revision * 40)
    first = snapshot / build / f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    first.parent.mkdir(parents = True)
    first.write_bytes(b"part1")
    if second:
        first.with_name(first.name.replace("-00001-", "-00002-")).write_bytes(b"part2")
    if reader:
        (snapshot / reader).write_bytes(b"img")
    return snapshot, first


@pytest.mark.parametrize("build", ["UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS"])
@pytest.mark.parametrize(
    "source",
    [
        "complete",
        "default-cache",
        "f16-reader",
        "no-reader",
        "stale-folder",
        "no-links",
        "other-location",
        "evicted",
        "partial",
        "split-revisions",
        "legacy",
        "legacy-part",
        "legacy-profile",
        "legacy-other-build",
        "file",
        "folder",
    ],
)
def test_strata_load_uses_selected_model_storage(tmp_path, monkeypatch, source, build):
    from core.inference import engine_strata, managed_engine, model_cache_search
    from core.inference.managed_engine import ManagedEngine
    from utils import hf_cache_settings

    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    filename = f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    cache = tmp_path / "custom models" / "hub"
    other = tmp_path / "scan folder"
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, find: find(other))
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    reader = {"f16-reader": "mmproj-F16.gguf", "no-reader": None}.get(source, "mmproj-BF16.gguf")
    snapshot, first = _qwen4_snapshot(
        other if source == "other-location" else cache,
        build,
        second = source != "split-revisions",
        reader = reader,
    )
    second = first.with_name(first.name.replace("-00001-", "-00002-"))
    if source == "split-revisions":
        _qwen4_snapshot(cache, build, revision = "b")
        (cache / "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots" / ("b" * 40) / filename).unlink()
    if source == "partial":
        monkeypatch.setattr(
            "hub.utils.gguf_sources.cached_gguf_source_partial", lambda repo, quant, snap: True
        )
    if source == "no-links":

        def unsupported(*args, **kwargs):
            raise OSError("links unavailable")

        monkeypatch.setattr(engine_strata.os, "link", unsupported)
        monkeypatch.setattr(engine_strata.Path, "symlink_to", unsupported)
    folder = cache / ".unsloth-strata" / "files" / build
    if source == "stale-folder":
        folder.mkdir(parents = True)
        (folder / "mmproj-F32.gguf").write_bytes(b"old")
        (folder / ".unsloth-sources.json").write_text(
            json.dumps({"mmproj-F32.gguf": str(tmp_path / "older.gguf")}), encoding = "utf-8"
        )
        (tmp_path / "older.gguf").write_bytes(b"older")
        (folder / first.name).symlink_to(tmp_path / "older.gguf")
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(
            hub_cache = cache, source = "default" if source == "default-cache" else "studio"
        ),
    )
    install = tmp_path / "portable install" / "engines"
    monkeypatch.setattr(engine_install, "engine_root", lambda: install)
    model_path = None
    if source in ("file", "folder"):
        own = tmp_path / "custom model folder"
        own.mkdir()
        (own / "renamed.gguf").write_bytes(b"custom")
        model_path = str(own / "renamed.gguf" if source == "file" else own)
    legacy = install / "strata" / ("models" if os.name == "nt" else "share/strata")
    old = legacy / "models" / "qwen4-35b-a3b"
    if source in ("legacy", "legacy-part", "legacy-other-build"):
        old.mkdir(parents = True)
        name = {"legacy-other-build": engine_strata._TABLE, "legacy-part": first.name + ".part"}
        (old / name.get(source, first.name)).write_bytes(b"prior")
    if source == "legacy-profile":
        trunk = old / "prepared" / build / "trunk.gguf"
        trunk.parent.mkdir(parents = True)
        trunk.write_bytes(b"prior")
        profile = (
            install / "strata/share/strata/install" / f"strata-qwen4-35b-a3b-{build.lower()}.json"
        )
        profile.parent.mkdir(parents = True)
        profile.write_text(json.dumps({"args": ["--native", str(trunk)]}), encoding = "utf-8")
    manager = ManagedEngine("strata")
    monkeypatch.setattr(
        manager, "_local_snapshot", lambda *a: pytest.fail("unexpected HF download")
    )
    monkeypatch.setattr(managed_engine, "_card_numbers", lambda name, platform, ids: list(ids))
    if source == "evicted":
        shutil.rmtree(cache / "models--unsloth--Qwen4-35B-A3B-GGUF")
    argv, _, _ = manager._server_command(
        {"path": str(install / "strata"), "platform": "cuda"},
        {"HF_HUB_CACHE": str(cache)},
        [0],
        {"gguf_file": filename},
        repo,
        model_path,
        8000,
        None,
    )
    given = argv[argv.index("--model-path") + 1] if "--model-path" in argv else None
    data = argv[argv.index("--data-dir") + 1] if "--data-dir" in argv else str(legacy)
    if source in ("file", "folder"):
        assert given == model_path and "--family" not in argv
        return
    assert argv[argv.index("--model") + 1] == build
    if source in ("evicted", "partial", "split-revisions", "legacy", "legacy-part"):
        assert given is None
        assert data == (
            str(legacy) if source.startswith("legacy") else str(cache / ".unsloth-strata")
        )
        if source.startswith("legacy"):
            assert (
                old / (first.name + ".part" if source == "legacy-part" else first.name)
            ).read_bytes() == b"prior"
        return
    if source == "no-links":
        assert given is None and data == str(cache / ".unsloth-strata")
        return
    assert given == str(folder / first.name)
    assert data == (str(legacy) if source.startswith("legacy") else str(cache / ".unsloth-strata"))
    assert (folder / first.name).samefile(first) and (folder / second.name).samefile(second)
    want = [first.name, second.name, ".unsloth-sources.json"] + ([reader] if reader else [])
    assert sorted(p.name for p in folder.iterdir()) == sorted(want)
    assert first.read_bytes() == b"part1"


def test_strata_prefers_the_active_cache_and_its_newest_complete_copy(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-Q4_K_XL"
    cache = tmp_path / "active"
    _, first = _qwen4_snapshot(cache, build)
    monkeypatch.setattr(
        model_cache_search,
        "find_in_hub_caches",
        lambda repo, check: pytest.fail("searched although the active cache had the build"),
    )
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    folder = engine_strata._cached_build(launch, f"{build}/{first.name}", build)
    assert (folder / first.name).samefile(first)


def test_strata_skips_a_cached_copy_the_hub_sizes_reject(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-Q4_K_XL"
    cache = tmp_path / "active"
    older, _ = _qwen4_snapshot(cache, build, revision = "a")
    newer, first = _qwen4_snapshot(cache, build, revision = "b")
    os.utime(older.parent, (1, 1))
    os.utime(older, (1, 1))
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(
        engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: snapshot == older
    )
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    folder = engine_strata._cached_build(launch, f"{build}/{first.name}", build)
    assert (folder / first.name).samefile(older / build / first.name)


def test_strata_checks_hub_sizes_in_other_caches_too(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-Q4_K_XL"
    cache, other = tmp_path / "active", tmp_path / "remembered"
    cache.mkdir()
    snapshot, first = _qwen4_snapshot(other, build)
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, find: find(other))
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: False)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    assert engine_strata._cached_build(launch, f"{build}/{first.name}", build) is None


def test_strata_asks_the_hub_outside_the_bounded_cache_search(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-Q4_K_XL"
    cache, other = tmp_path / "active", tmp_path / "remembered"
    cache.mkdir()
    snapshot, first = _qwen4_snapshot(other, build)
    searching = []

    def find(repo, lookup):
        searching.append(True)
        try:
            return lookup(other)
        finally:
            searching.pop()

    def whole(found, gguf_file):
        assert not searching
        return True

    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", find)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", whole)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    assert engine_strata._other_cached_copy(launch, f"{build}/{first.name}", build) == snapshot


def test_strata_keeps_searching_caches_after_the_hub_rejects_a_copy(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-Q4_K_XL"
    cache, stale, good = tmp_path / "active", tmp_path / "stale", tmp_path / "good"
    cache.mkdir()
    rejected, first = _qwen4_snapshot(stale, build)
    accepted, _ = _qwen4_snapshot(good, build, revision = "b")

    def find(repo, lookup):
        return lookup(stale) or lookup(good)

    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", find)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda s, g: s == accepted)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    assert engine_strata._other_cached_copy(launch, f"{build}/{first.name}", build) == accepted


def test_strata_stops_searching_caches_once_the_hub_accepts_a_copy(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-Q4_K_XL"
    cache, good, slow = tmp_path / "active", tmp_path / "good", tmp_path / "slow"
    cache.mkdir()
    accepted, first = _qwen4_snapshot(good, build)
    visited = []

    def find(repo, lookup):
        for root in (good, slow):
            visited.append(root)
            found = lookup(root)
            if found is not None:
                return found
        return None

    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", find)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda s, g: True)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    assert engine_strata._other_cached_copy(launch, f"{build}/{first.name}", build) == accepted
    assert visited == [good]


def test_strata_load_never_waits_for_link_pruning(tmp_path, monkeypatch):
    import threading

    from core.inference import engine_strata as strata, model_cache_search

    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    monkeypatch.setattr(strata, "_auto_drafts", lambda gpu_ids: True)
    cache = tmp_path / "hub"
    _, first = _qwen4_snapshot(cache, "UD-IQ3_XXS")
    gguf_file = f"UD-IQ3_XXS/{first.name}"
    folder = cache / ".unsloth-strata" / "files" / "UD-IQ3_XXS"
    launch = _launch(tmp_path, model_path = "", served_name = strata.QWEN4_REPO, hub_cache = cache)
    launch.options = {"gguf_file": gguf_file}
    release, pruned = threading.Event(), []

    def prune(hub_cache, keep = None):
        release.wait(5)
        pruned.append(keep)

    monkeypatch.setattr(strata, "prune_cached_build_links", prune)
    argv = [str(a) for a in strata.Strata().command(launch).argv]
    assert argv[argv.index("--model-path") + 1] == str(folder / Path(gguf_file).name)
    assert pruned == []
    release.set()
    for _ in range(100):
        if pruned:
            break
        threading.Event().wait(0.05)
    assert pruned == ["UD-IQ3_XXS"]


def test_strata_pruning_spares_links_a_later_load_refreshed(tmp_path, monkeypatch):
    strata, launch, gguf_file, _, folder = _cached_build_launch(tmp_path, monkeypatch)
    assert strata._cached_build(launch, gguf_file, "UD-IQ3_XXS") == folder
    fresh = tmp_path / "fresh"
    fresh.mkdir()

    def probe(source):
        # A later load relinks the folder while this stale probe is still out.
        refreshed = {}
        for name in strata._recorded_sources(folder):
            (fresh / name).write_bytes(b"new")
            strata._place(fresh / name, folder / name)
            refreshed[name] = str(fresh / name)
        strata._write_sources(folder, refreshed)
        return False

    monkeypatch.setattr(strata, "_source_exists", probe)
    strata.prune_cached_build_links(launch.hub_cache)
    record = strata._recorded_sources(folder)
    assert record and all(Path(s).parent == fresh for s in record.values())
    assert all((folder / name).read_bytes() == b"new" for name in record)


def test_strata_takes_the_picture_reader_from_an_older_snapshot(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-IQ3_XXS"
    cache = tmp_path / "hub"
    older, _ = _qwen4_snapshot(cache, build, revision = "a", reader = "mmproj-BF16.gguf")
    newer, first = _qwen4_snapshot(cache, build, revision = "b", reader = None)
    os.utime(older, (1, 1))
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    folder = engine_strata._cached_build(launch, f"{build}/{first.name}", build)
    assert (folder / first.name).samefile(first)
    assert (folder / "mmproj-BF16.gguf").samefile(older / "mmproj-BF16.gguf")


def test_strata_link_folder_never_writes_through_a_planted_link(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    build = "UD-IQ3_XXS"
    cache = tmp_path / "hub"
    snapshot, first = _qwen4_snapshot(cache, build, reader = "mmproj-BF16.gguf")
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    elsewhere = tmp_path / "user files"
    elsewhere.mkdir()
    (elsewhere / "notes.txt").write_text("keep", encoding = "utf-8")
    (elsewhere / "mmproj-BF16.gguf").write_bytes(b"keep")
    folder = cache / ".unsloth-strata" / "files" / build
    folder.parent.mkdir(parents = True)
    folder.symlink_to(elsewhere, target_is_directory = True)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    assert engine_strata._cached_build(launch, f"{build}/{first.name}", build) == folder
    assert not folder.is_symlink()
    assert sorted(p.name for p in elsewhere.iterdir()) == ["mmproj-BF16.gguf", "notes.txt"]
    (folder / "notes.txt").write_text("keep", encoding = "utf-8")
    (snapshot / "mmproj-BF16.gguf").unlink()
    (snapshot / "mmproj-F16.gguf").write_bytes(b"img")
    engine_strata._cached_build(launch, f"{build}/{first.name}", build)
    second = first.name.replace("-00001-", "-00002-")
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [first.name, second, "mmproj-F16.gguf", "notes.txt", ".unsloth-sources.json"]
    )


def test_strata_prunes_only_recorded_links_whose_cached_file_is_gone(tmp_path, monkeypatch):
    from core.inference import engine_strata, model_cache_search

    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)

    def no_symlinks(*args, **kwargs):
        raise OSError("no symbolic link privilege")

    monkeypatch.setattr(engine_strata.Path, "symlink_to", no_symlinks)
    cache = tmp_path / "hub"
    snapshot = cache / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots" / ("a" * 40)
    folders = {}
    for build in ("UD-IQ3_XXS", "UD-Q4_K_XL"):
        first = snapshot / build / f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
        first.parent.mkdir(parents = True)
        first.write_bytes(b"part1")
        first.with_name(first.name.replace("-00001-", "-00002-")).write_bytes(b"part2")
        (snapshot / "mmproj-BF16.gguf").write_bytes(b"img")
        (tmp_path / build).mkdir()
        launch = _launch(tmp_path / build, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
        folders[build] = engine_strata._cached_build(launch, f"{build}/{first.name}", build)
        (folders[build] / "notes.txt").write_text("keep", encoding = "utf-8")
    shutil.rmtree(snapshot / "UD-Q4_K_XL")
    engine_strata.prune_cached_build_links(cache)
    assert sorted(p.name for p in folders["UD-Q4_K_XL"].iterdir()) == ["notes.txt"]
    assert len(list(folders["UD-IQ3_XXS"].iterdir())) == 5
    shutil.rmtree(cache / "models--unsloth--Qwen4-35B-A3B-GGUF")
    engine_strata.prune_cached_build_links(cache)
    for folder in folders.values():
        assert sorted(p.name for p in folder.iterdir()) == ["notes.txt"]


def _cached_build_launch(
    tmp_path,
    monkeypatch,
    reader = "mmproj-BF16.gguf",
):
    from core.inference import engine_strata, model_cache_search

    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    cache = tmp_path / "hub"
    snapshot, first = _qwen4_snapshot(cache, "UD-IQ3_XXS", reader = reader)
    launch = _launch(tmp_path, served_name = engine_strata.QWEN4_REPO, hub_cache = cache)
    folder = cache / ".unsloth-strata" / "files" / "UD-IQ3_XXS"
    return engine_strata, launch, f"UD-IQ3_XXS/{first.name}", snapshot, folder


def test_strata_record_never_writes_through_a_planted_link(tmp_path, monkeypatch):
    strata, launch, gguf_file, _, folder = _cached_build_launch(tmp_path, monkeypatch)
    folder.mkdir(parents = True)
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep", encoding = "utf-8")
    (folder / ".unsloth-sources.json").symlink_to(unrelated)
    assert strata._cached_build(launch, gguf_file, "UD-IQ3_XXS") == folder
    assert unrelated.read_text(encoding = "utf-8") == "keep"
    assert not (folder / ".unsloth-sources.json").is_symlink()


def test_strata_records_only_the_files_it_placed(tmp_path, monkeypatch):
    strata, launch, gguf_file, _, folder = _cached_build_launch(tmp_path, monkeypatch)
    folder.mkdir(parents = True)
    (folder / "mmproj-BF16.gguf").write_bytes(b"someone else's")
    real_place = strata._place

    def place(source, dest):
        if dest.name.startswith("mmproj"):
            raise OSError("link failed")
        real_place(source, dest)

    monkeypatch.setattr(strata, "_place", place)
    assert strata._cached_build(launch, gguf_file, "UD-IQ3_XXS") is None
    assert "mmproj-BF16.gguf" not in strata._recorded_sources(folder)
    assert not list(folder.glob("*.unsloth-link"))
    shutil.rmtree(tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF")
    strata.prune_cached_build_links(tmp_path / "hub")
    assert (folder / "mmproj-BF16.gguf").read_bytes() == b"someone else's"


def test_strata_keeps_the_record_of_a_link_it_could_not_remove(tmp_path, monkeypatch):
    from core.inference import audio_cpp_files

    strata, launch, gguf_file, _, folder = _cached_build_launch(tmp_path, monkeypatch)
    strata._cached_build(launch, gguf_file, "UD-IQ3_XXS")
    shutil.rmtree(tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF")
    real_unlink = audio_cpp_files._unlink_link
    monkeypatch.setattr(
        audio_cpp_files,
        "_unlink_link",
        lambda path: None if path.name.startswith("mmproj") else real_unlink(path),
    )
    strata.prune_cached_build_links(tmp_path / "hub")
    assert list(strata._recorded_sources(folder)) == ["mmproj-BF16.gguf"]
    monkeypatch.setattr(audio_cpp_files, "_unlink_link", real_unlink)
    strata.prune_cached_build_links(tmp_path / "hub")
    assert not folder.exists()


def test_strata_falls_back_when_a_planted_link_cannot_be_removed(tmp_path, monkeypatch):
    from core.inference import audio_cpp_files

    strata, launch, gguf_file, _, folder = _cached_build_launch(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    folder.parent.mkdir(parents = True)
    folder.symlink_to(elsewhere, target_is_directory = True)
    monkeypatch.setattr(audio_cpp_files, "_unlink_link", lambda path: None)
    assert strata._cached_build(launch, gguf_file, "UD-IQ3_XXS") is None
    assert list(elsewhere.iterdir()) == []


def test_strata_removes_its_new_links_when_the_record_cannot_be_saved(tmp_path, monkeypatch):
    strata, launch, gguf_file, _, folder = _cached_build_launch(tmp_path, monkeypatch)

    def full_disk(folder, sources):
        raise OSError("no space left")

    monkeypatch.setattr(strata, "_write_sources", full_disk)
    assert strata._cached_build(launch, gguf_file, "UD-IQ3_XXS") is None
    assert list(folder.iterdir()) == []


def test_strata_link_leaves_no_temporary_file_when_it_cannot_replace(tmp_path, monkeypatch):
    from core.inference import engine_strata

    source, dest = tmp_path / "source.gguf", tmp_path / "dest.gguf"
    source.write_bytes(b"x")

    def refuse(*args):
        raise OSError("in use")

    monkeypatch.setattr(engine_strata.os, "replace", refuse)
    with pytest.raises(OSError):
        engine_strata._place(source, dest)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source.gguf"]


def test_strata_pruning_never_follows_a_link(tmp_path):
    from core.inference import engine_strata

    cache = tmp_path / "hub"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "only-copy.gguf").write_bytes(b"x")
    (outside / ".unsloth-sources.json").write_text(
        json.dumps({"only-copy.gguf": str(tmp_path / "gone")}), encoding = "utf-8"
    )
    root = cache / ".unsloth-strata" / "files"
    root.mkdir(parents = True)
    (root / "UD-IQ4_XS").symlink_to(outside, target_is_directory = True)
    engine_strata.prune_cached_build_links(cache)
    assert (outside / "only-copy.gguf").read_bytes() == b"x"


@pytest.mark.parametrize(
    "chosen, memory, platform, built, sent",
    [
        ("auto", "24576, 24100", "cuda", False, "on"),
        ("auto", "24576, 24100", "cuda", True, "auto"),
        ("auto", "8192, 6144", "cuda", False, "on"),
        ("auto", "8192, 6143", "cuda", False, "auto"),
        ("auto", "8192, [N/A]", "cuda", False, "on"),
        ("auto", "4096, [N/A]", "cuda", False, "auto"),
        ("auto", "[N/A], [N/A]", "cuda", False, "on"),
        ("auto", "4096, 3900", "rocm", False, "on"),
        ("off", "24576, 24100", "cuda", False, "off"),
        ("on", "4096, 3900", "cuda", False, "on"),
    ],
)
def test_strata_asks_for_the_draft_layer_of_a_cached_build(
    tmp_path, monkeypatch, chosen, memory, platform, built, sent
):
    from core.inference import engine_strata, model_cache_search
    from utils.hardware import nvidia

    cards = [value.split(", ") for value in (memory, "4096, 3900")]
    out = "".join(
        f"{i}, 0, 40, 100, {total}, 20, 300, {free}, 16, 4\n"
        for i, (total, free) in enumerate(cards)
    )
    monkeypatch.setattr(
        nvidia.gpu_query,
        "run_nvidia_smi",
        lambda *a, **k: SimpleNamespace(returncode = 0, stdout = out),
    )
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: platform)
    monkeypatch.setattr(model_cache_search, "find_in_hub_caches", lambda repo, check: None)
    monkeypatch.setattr(engine_strata, "_whole_on_the_hub", lambda snapshot, gguf_file: True)
    build = "UD-IQ3_XXS"
    cache = tmp_path / "hub"
    _, first = _qwen4_snapshot(cache, build)
    launch = _launch(
        tmp_path, model_path = "", served_name = engine_strata.QWEN4_REPO, gpu_ids = [0], hub_cache = cache
    )
    launch.options = {"gguf_file": f"{build}/{first.name}", "mtp": chosen}
    if built:
        layer = cache / ".unsloth-strata/models/qwen4-35b-a3b/prepared" / build / "mtp-rt/dense.bin"
        layer.parent.mkdir(parents = True)
        layer.write_bytes(b"layer")
    argv = engine_specs.SERVER_ENGINES["strata"].command(launch).argv
    assert argv[argv.index("--mtp") + 1] == sent


def test_strata_selects_the_catalog_for_the_repo_id_in_any_case(tmp_path):
    from core.inference import engine_strata

    build = "UD-Q4_K_XL"
    filename = f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    assert engine_strata.qwen4_catalog_build("unsloth/qwen4-35b-a3b-gguf", filename) == build
    assert engine_strata.qwen4_catalog_build("someone/Qwen4-35B-A3B-GGUF", filename) is None
    assert engine_strata.is_qwen4_catalog_selection("UNSLOTH/QWEN4-35B-A3B-GGUF", "ud-q4_k_xl")
    assert not engine_strata.is_qwen4_catalog_selection(engine_strata.QWEN4_REPO, "UD-IQ1_S")
    assert not engine_strata.is_qwen4_catalog_selection(engine_strata.QWEN4_REPO, None)


def test_strata_switching_back_finds_the_build_in_the_original_root(tmp_path, monkeypatch):
    from core.inference import engine_strata

    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Linux")
    env = tmp_path / "strata"
    cache = tmp_path / "hub"
    linked = cache / ".unsloth-strata"
    family = "models/qwen4-35b-a3b"
    (linked / family).mkdir(parents = True)
    (linked / family / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf").write_bytes(b"iq3")
    original = env / "share" / "strata"
    (original / family).mkdir(parents = True)
    (original / family / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").write_bytes(b"q4")
    settings = env / "config" / "strata" / "settings.json"
    settings.parent.mkdir(parents = True)
    settings.write_text(json.dumps({"data_dir": str(linked)}), encoding = "utf-8")
    launch = _launch(
        tmp_path,
        env_path = env,
        served_name = "unsloth/Qwen4-35B-A3B-GGUF",
        model_path = None,
        hub_cache = cache,
        options = {"gguf_file": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
    )
    argv = [str(x) for x in engine_specs.SERVER_ENGINES["strata"].command(launch).argv]
    assert argv[argv.index("--data-dir") + 1] == str(original)


WHOLE_GPU = {"physical_index": "0", "uuid": "GPU-dddddddd-0000-0000-0000-000000000000"}
MIG_INSTANCE = {
    "physical_index": "1",
    "uuid": "MIG-aaaaaaaa-0000-0000-0000-000000000000",
    "mig": "1",
}


@pytest.mark.parametrize(
    "engine, platform, picked, env_extra, mig_cards, rows, gpu_arg",
    [
        ("strata", "cuda", [1], {}, set(), None, "1"),
        ("strata", "cuda", [2, 0], {}, set(), None, "2,0"),
        ("strata", "rocm", [1], {}, set(), None, "1"),
        # HIP counts cards after an inherited ROCr mask: physical GPU 1 is HIP ordinal 0.
        ("strata", "rocm", [1], {"ROCR_VISIBLE_DEVICES": "1"}, set(), None, "0"),
        # A MIG host numbers CUDA devices: device 1 here is whole card 0.
        ("strata", "cuda", [1], {}, {1}, [WHOLE_GPU], "0"),
        ("strata", "cuda", [1], {}, {1}, [MIG_INSTANCE], None),
        ("strata", "cuda", [1], {}, {1}, None, None),
        ("strata", "cuda", [1], {}, None, None, None),
        ("tabbyapi", "cuda", [1], {}, set(), None, [0]),
    ],
)
def test_only_engines_that_mask_themselves_get_card_numbers(
    tmp_path, monkeypatch, engine, platform, picked, env_extra, mig_cards, rows, gpu_arg
):
    from core.inference import engine_strata, managed_engine
    from core.inference.managed_engine import ManagedEngine
    from utils import hf_cache_settings
    from utils.hardware import hardware

    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Linux")
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising = False)
    for name, value in env_extra.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(hardware, "_rocm_visibility_masks_are_stacked", lambda: False)
    monkeypatch.setattr(managed_engine, "_mig_cards", lambda: mig_cards)
    monkeypatch.setattr(hardware, "_mask_names_cuda_ordinals", lambda spec: False)
    monkeypatch.setattr(hardware, "resolve_requested_gpu_ids", lambda ids: list(ids))
    monkeypatch.setattr(managed_engine, "_mig_rows", lambda ids: rows)
    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path / "engines")
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path / "hub", source = "default"),
    )
    manager = ManagedEngine(engine)
    launches = []
    if engine != "strata":
        monkeypatch.setattr(
            manager.server, "command", lambda launch: launches.append(launch) or Command(["x"])
        )
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    inherited = {"CUDA_VISIBLE_DEVICES": "0,1,2", "HIP_VISIBLE_DEVICES": "0,1,2"}
    launch = lambda: manager._server_command(
        {"path": str(tmp_path / "engines" / engine), "platform": platform},
        {"HF_HUB_CACHE": str(tmp_path / "hub"), **inherited},
        picked,
        {},
        "org/m-GGUF",
        str(model),
        8000,
        None,
    )
    if gpu_arg is None:
        with pytest.raises(ValueError, match = "MIG"):
            launch()
        with pytest.raises(ValueError, match = "MIG"):
            managed_engine._card_numbers("Strata", platform, picked)
        return
    argv, env, _ = launch()
    if engine == "strata":
        assert argv[argv.index("--gpu") + 1] == gpu_arg
        assert {name: env[name] for name in inherited} == inherited
    else:
        assert launches[0].gpu_ids == gpu_arg
        assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_strata_refuses_a_pick_it_cannot_name_before_unloading(monkeypatch):
    from core.inference import managed_engine
    from utils.hardware import hardware

    monkeypatch.setattr(managed_engine, "profile", lambda engine: {"platform": "cuda"})
    monkeypatch.setattr(managed_engine, "support_reason", lambda *a: None)
    monkeypatch.setattr(managed_engine, "resolve_requested_gpu_ids", lambda ids: [1])
    monkeypatch.setattr(managed_engine, "_mig_rows", lambda ids: [MIG_INSTANCE])
    monkeypatch.setattr(managed_engine, "_mig_cards", lambda: {1})
    monkeypatch.setattr(managed_engine, "installed", lambda engine: pytest.fail("checked first"))
    request = SimpleNamespace(gpu_ids = [1])
    with pytest.raises(ValueError, match = "not MIG instances"):
        managed_engine.validate_load("strata", request)
    monkeypatch.setattr(managed_engine, "_mig_rows", lambda ids: None)
    with pytest.raises(ValueError, match = "could not confirm which whole GPU"):
        managed_engine.validate_load("strata", request)

    monkeypatch.setattr(managed_engine, "_mig_cards", lambda: set())
    monkeypatch.setattr(hardware, "_get_parent_visible_gpu_spec", lambda: {})
    # A numeric mask under FASTEST_FIRST holds CUDA ordinals, which Strata reads in PCI order.
    monkeypatch.setattr(hardware, "_mask_names_cuda_ordinals", lambda spec: True)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    with pytest.raises(ValueError, match = "Set CUDA_DEVICE_ORDER=PCI_BUS_ID"):
        managed_engine.validate_load("strata", request)

    monkeypatch.setattr(hardware, "_mask_names_cuda_ordinals", lambda spec: False)

    def outside(ids):
        raise ValueError(f"Invalid gpu_ids {ids}: outside the parent-visible GPUs")

    monkeypatch.setattr(hardware, "resolve_requested_gpu_ids", outside)
    with pytest.raises(ValueError, match = "outside the parent-visible"):
        managed_engine._card_numbers("Strata", "cuda", [1])
    monkeypatch.setattr(hardware, "resolve_requested_gpu_ids", lambda ids: list(ids))
    assert managed_engine._card_numbers("Strata", "cuda", [1]) == [1]


def test_strata_on_windows_skips_gpu_ids_windows_lists_as_another_card(monkeypatch):
    from core.inference import managed_engine, wsl_host
    from utils.hardware import hardware

    r9700, igpu = "AMD Radeon AI PRO R9700", "AMD Radeon(TM) Graphics"
    devices = [
        {"index": 0, "name": r9700},
        {"index": 1, "name": r9700},
        {"index": 2, "name": igpu, "unified_memory": True},
    ]
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: {"devices": devices})
    monkeypatch.setattr(managed_engine, "_windows_amd_adapter_names", lambda: [igpu, r9700, r9700])
    assert managed_engine._windows_amd_selection() == ({1: True}, None)

    class Reached(Exception):
        pass

    seen = []

    def card_numbers(name, platform, ids):
        seen.append(list(ids))
        raise Reached

    monkeypatch.setattr(managed_engine, "profile", lambda engine: {"platform": "rocm"})
    checked = []
    monkeypatch.setattr(
        managed_engine, "support_reason", lambda engine, *ids: checked.extend(ids) or None
    )
    monkeypatch.setattr(wsl_host, "active", lambda: True)
    monkeypatch.setattr(
        managed_engine, "resolve_requested_gpu_ids", lambda ids: list(ids) if ids else [0, 1, 2]
    )
    monkeypatch.setattr(managed_engine, "_mig_rows", lambda ids: None)
    monkeypatch.setattr(managed_engine, "_card_numbers", card_numbers)
    with pytest.raises(Reached):
        managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = None))
    with pytest.raises(Reached):
        managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = [1]))
    assert seen == [[1], [1]]
    assert checked == [1, 1]
    for refused in (0, 2):
        with pytest.raises(
            ValueError, match = f"cannot run on GPU {refused} on this PC.*Select GPU 1"
        ):
            managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = [refused]))

    devices[2] = {**devices[2], "name": "AMD Radeon Graphics"}
    for names in ([r9700, r9700, igpu], [r9700], None):
        monkeypatch.setattr(managed_engine, "_windows_amd_adapter_names", lambda names = names: names)
        assert managed_engine._windows_amd_selection() == (None, None)
    trio = [
        {"index": 0, "name": "AMD Radeon RX 7900 XTX"},
        {"index": 1, "name": "AMD Radeon RX6500 XT"},
        {"index": 2, "name": "AMD Radeon RX 9070 XT"},
    ]
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: {"devices": trio})
    monkeypatch.setattr(
        managed_engine,
        "_windows_amd_adapter_names",
        lambda: ["AMD Radeon RX 6500 XT", "AMD Radeon RX 7900 XTX", "AMD Radeon RX 9070 XT"],
    )
    assert managed_engine._windows_amd_selection() == ({2: True}, None)
    swapped = [
        {"index": 0, "name": "AMD Radeon RX 5700 XT"},
        {"index": 1, "name": "AMD Radeon RX6500 XT"},
    ]
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: {"devices": swapped})
    monkeypatch.setattr(
        managed_engine,
        "_windows_amd_adapter_names",
        lambda: ["AMD Radeon RX 6500 XT", "AMD Radeon RX 5700 XT"],
    )
    assert managed_engine._windows_amd_selection() == (None, None)
    swapped_with_igpu = [
        {"index": 0, "name": r9700},
        {"index": 1, "name": "AMD Radeon RX 9070 XT"},
        {"index": 2, "name": igpu, "unified_memory": True},
    ]
    monkeypatch.setattr(
        hardware, "get_backend_visible_gpu_info", lambda: {"devices": swapped_with_igpu}
    )
    monkeypatch.setattr(
        managed_engine, "_windows_amd_adapter_names", lambda: ["AMD Radeon RX 9070 XT", r9700, igpu]
    )
    assert managed_engine._windows_amd_selection() == (None, None)
    four = [*swapped_with_igpu, {"index": 3, "name": r9700}]
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: {"devices": four})
    monkeypatch.setattr(
        managed_engine,
        "_windows_amd_adapter_names",
        lambda: ["AMD Radeon RX 9070 XT", r9700, igpu, r9700],
    )
    assert managed_engine._windows_amd_selection() == ({2: False, 3: True}, None)
    monkeypatch.setattr(
        managed_engine, "resolve_requested_gpu_ids", lambda ids: list(ids) if ids else [0, 2, 3, 1]
    )
    seen.clear()
    with pytest.raises(Reached):
        managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = None))
    assert seen == [[3]]
    pair = [{"index": 0, "name": r9700}, {"index": 1, "name": igpu, "unified_memory": True}]
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: {"devices": pair})
    monkeypatch.setattr(managed_engine, "_windows_amd_adapter_names", lambda: [igpu, r9700])
    monkeypatch.setattr(hardware, "_rocm_visibility_mask_active", lambda: False)
    assert managed_engine._windows_amd_selection() == (None, 0)


R9700, IGPU = "AMD Radeon AI PRO R9700", "AMD Radeon(TM) Graphics"
CARD, INTEGRATED = {"name": R9700}, {"name": "AMD Radeon Graphics", "unified_memory": True}


@pytest.mark.parametrize(
    "mask, devices, windows, picked, card_args",
    [
        (None, [CARD, INTEGRATED], [IGPU, R9700], [0], ["--set", "HIP_VISIBLE_DEVICES=0"]),
        (None, [INTEGRATED, CARD], [R9700, IGPU], [1], ["--set", "HIP_VISIBLE_DEVICES=1"]),
        (None, [INTEGRATED, CARD], [R9700, IGPU], None, ["--set", "HIP_VISIBLE_DEVICES=1"]),
        (None, [CARD], [IGPU, R9700], [0], ["--set", "HIP_VISIBLE_DEVICES=0"]),
        (None, [INTEGRATED, CARD], [IGPU, R9700], [1], ["--gpu", "1"]),
        (None, [CARD], [R9700], [0], ["--gpu", "0"]),
        (None, [CARD, INTEGRATED], None, [0], ["--gpu", "0"]),
        (None, [CARD, CARD, INTEGRATED], [IGPU, R9700, R9700], [1], ["--gpu", "1"]),
        (None, [CARD], [IGPU, R9700, R9700], [0], ["--gpu", "0"]),
        ("HIP_VISIBLE_DEVICES", [CARD], [IGPU, R9700, R9700], [0], ["--gpu", "0"]),
        ("HIP_VISIBLE_DEVICES", [CARD], [IGPU, R9700], [0], ["--gpu", "0"]),
        ("CUDA_VISIBLE_DEVICES", [CARD], [IGPU, R9700], [0], ["--gpu", "0"]),
        (None, [CARD, INTEGRATED], [IGPU, R9700], [1], ["--gpu", "1"]),
    ],
)
def test_strata_on_windows_names_the_only_discrete_card_by_hip_index(
    tmp_path, monkeypatch, mask, devices, windows, picked, card_args
):
    from core.inference import engine_strata, managed_engine
    from core.inference.managed_engine import ManagedEngine
    from utils import hf_cache_settings
    from utils.hardware import hardware

    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Windows")
    for name in (
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.delenv(name, raising = False)
    if mask:
        monkeypatch.setenv(mask, "0")
    devices = [{"index": index, **device} for index, device in enumerate(devices)]
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: {"devices": devices})
    monkeypatch.setattr(managed_engine, "_windows_amd_adapter_names", lambda: windows)
    if picked is None:
        monkeypatch.setattr(managed_engine, "profile", lambda engine: {"platform": "rocm"})
        monkeypatch.setattr(managed_engine, "support_reason", lambda *args: None)
        monkeypatch.setattr(managed_engine, "resolve_requested_gpu_ids", lambda ids: [0, 1])
        monkeypatch.setattr(managed_engine, "_mig_rows", lambda ids: None)
        monkeypatch.setattr(managed_engine, "installed", lambda engine: {"profile_digest": "ok"})
        monkeypatch.setattr(managed_engine, "profile_digest", lambda engine: "ok")
        monkeypatch.setattr(managed_engine, "stale", lambda info: False)
        request = SimpleNamespace(gpu_ids = None, gguf_variant = "Q4_K_M")
        picked = managed_engine.validate_load("strata", request)
        assert picked == [1]
    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path / "engines")
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path / "hub", source = "default"),
    )
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    argv, _, _ = ManagedEngine("strata")._server_command(
        {"path": str(tmp_path / "engines" / "strata"), "platform": "rocm"},
        {"HF_HUB_CACHE": str(tmp_path / "hub")},
        picked,
        {},
        "org/m-GGUF",
        str(model),
        8000,
        None,
    )
    option, value = card_args
    assert "--" in argv
    assert argv[argv.index(option) + 1] == value
    assert ("--gpu" in argv) != ("--set" in argv)


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_strata_keeps_the_saved_root_after_the_models_location_moves(tmp_path, monkeypatch, system):
    from core.inference import engine_strata

    monkeypatch.setattr(engine_strata.platform, "system", lambda: system)
    env = tmp_path / "strata"
    old = tmp_path / "location A" / "hub" / ".unsloth-strata"
    (old / "models/qwen4-35b-a3b").mkdir(parents = True)
    (old / "models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").write_bytes(b"q4")
    settings = env / "config" / "strata" / "settings.json"
    settings.parent.mkdir(parents = True)
    settings.write_text(json.dumps({"data_dir": str(old)}), encoding = "utf-8")
    launch = _launch(
        tmp_path,
        env_path = env,
        served_name = "unsloth/Qwen4-35B-A3B-GGUF",
        model_path = None,
        hub_cache = tmp_path / "location B" / "hub",
        model_data_dir = tmp_path / "location B" / "hub" / ".unsloth-strata",
        options = {"gguf_file": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
    )
    argv = [str(x) for x in engine_specs.SERVER_ENGINES["strata"].command(launch).argv]
    if system == "Linux":
        assert "--data-dir" not in argv
    else:
        assert argv[argv.index("--data-dir") + 1] == str(old)


def test_removing_strata_removes_its_cache_side_data(tmp_path, monkeypatch):
    from utils import hf_cache_settings

    cache = tmp_path / "hub"
    linked = cache / ".unsloth-strata" / "models" / "qwen4-35b-a3b"
    linked.mkdir(parents = True)
    (linked / "shard.gguf").write_bytes(b"x")
    (cache / "models--other").mkdir()
    monkeypatch.delenv("HF_HUB_CACHE", raising = False)
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = cache)
    )
    saved = tmp_path / "location A" / "hub" / ".unsloth-strata"
    (saved / "models").mkdir(parents = True)
    settings = tmp_path / "engines/strata/env-1234/config/strata/settings.json"
    settings.parent.mkdir(parents = True)
    settings.write_text(json.dumps({"data_dir": str(saved)}), encoding = "utf-8")
    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path / "engines")
    monkeypatch.setattr(engine_install, "status", lambda engine: {})
    engine_install.remove("strata")
    assert not (cache / ".unsloth-strata").exists() and (cache / "models--other").is_dir()
    assert not saved.exists() and saved.parent.is_dir()


def test_strata_chat_only_explains_the_upgrade_before_resolving_gpu_ids(monkeypatch):
    from types import SimpleNamespace
    from core.inference import managed_engine
    from core.inference.engine_specs import SERVER_ENGINES
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "_installed_without_torch", lambda: True)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *a, **k: [("550.0", "8.9")])
    assert SERVER_ENGINES["strata"].support_reason("cuda") is None
    assert "Upgrade to full install" in engine_install.support_reason("strata")
    for ids in ([], [0]):
        with pytest.raises(ValueError, match = "Upgrade to full install"):
            managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = ids))


def test_strata_status_only_offers_full_install_for_the_install_blocker(monkeypatch, tmp_path):
    from utils.hardware import hardware

    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hardware, "_installed_without_torch", lambda: True)
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *a, **k: [("550.0", "8.9")])
    assert engine_install.status("strata")["requires_full_install"] is True

    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Darwin")
    status = engine_install.status("strata")
    assert status["unsupported_reason"] and status["requires_full_install"] is False


def test_strata_chat_only_without_a_gpu_does_not_offer_full_install(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from core.inference import managed_engine
    from utils.hardware import hardware

    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hardware, "_installed_without_torch", lambda: True)
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *a, **k: [])
    status = engine_install.status("strata")
    assert status["unsupported_reason"] == "Strata requires an NVIDIA GPU."
    assert status["requires_full_install"] is False
    with pytest.raises(ValueError, match = "requires an NVIDIA GPU"):
        managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = []))


def test_strata_checks_selected_local_shard_before_unload(tmp_path, monkeypatch):
    from core.inference import engine_strata
    from core.inference.managed_engine import validate_model

    selected = tmp_path / "variant" / "first.gguf"
    selected.parent.mkdir()
    selected.touch()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(engine_install, "installed", lambda _: {"path": str(tmp_path / "env")})
    checks = []

    def preview(argv, **kwargs):
        checks.append(argv)
        assert argv[-5:] == ["models", "import", "--plan", "--", selected]
        assert kwargs["stdin"] == subprocess.DEVNULL
        return SimpleNamespace(returncode = 5 if len(checks) == 1 else 0, stderr = "unsupported model")

    monkeypatch.setattr(engine_strata.subprocess, "run", preview)
    config = SimpleNamespace(
        path = str(tmp_path),
        identifier = "local",
        is_local = True,
        is_gguf = True,
        gguf_file = str(selected),
    )
    with pytest.raises(ValueError, match = "unsupported model"):
        validate_model(config, engine = "strata")
    assert validate_model(config, engine = "strata")["model_format"] == "gguf"
    config.is_local = False
    config.path = config.identifier = "unsloth/Qwen4-35B-A3B-GGUF"
    assert validate_model(config, engine = "strata")["model_format"] == "gguf"
    assert len(checks) == 2


@pytest.mark.parametrize("windows", [True, False])
def test_repair_preserves_legacy_strata_weights_and_prunes_empty_envs(
    tmp_path, monkeypatch, windows
):
    from core.inference import engine_strata
    from core.inference.engine_specs import INSTALLED_MARKER

    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Windows" if windows else "Linux")
    root = tmp_path / "strata"
    prior, empty, current = (root / name for name in ("env-old", "env-empty", "env-current"))
    for env in (prior, empty, current):
        env.mkdir(parents = True)
        (env / INSTALLED_MARKER).touch()
    data = prior / ("models" if windows else "share/strata")
    build = "UD-IQ3_XXS"
    name = f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    partial = data / "models/qwen4-35b-a3b" / (name + ".part")
    partial.parent.mkdir(parents = True)
    partial.write_bytes(b"progress")
    engine_install._prune_native_installs(root, (current.name,))
    launch = _launch(
        tmp_path,
        env_path = current,
        model_path = None,
        model_data_dir = tmp_path / "new",
        served_name = "unsloth/Qwen4-35B-A3B-GGUF",
        options = {"gguf_file": f"{build}/{name}"},
    )
    argv = engine_specs.SERVER_ENGINES["strata"].command(launch).argv
    assert argv[argv.index("--data-dir") + 1] == data
    assert partial.read_bytes() == b"progress"
    assert not empty.exists()


def test_repair_keeps_the_default_linux_strata_library_and_prefers_a_finished_download(
    tmp_path, monkeypatch
):
    from core.inference import engine_strata
    from core.inference.engine_specs import INSTALLED_MARKER

    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Linux")
    root = tmp_path / "strata"
    prior, current = root / "env-old", root / "env-current"
    build = "UD-IQ3_XXS"
    name = f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    for env in (prior, current):
        data = env / "share/strata/Strata-data"
        folder = data / "models/qwen4-35b-a3b"
        folder.mkdir(parents = True)
        (env / INSTALLED_MARKER).touch()
        settings = env / "config/strata/settings.json"
        settings.parent.mkdir(parents = True)
        settings.write_text(json.dumps({"data_dir": str(data)}), encoding = "utf-8")
    finished = prior / "share/strata/Strata-data/models/qwen4-35b-a3b" / name
    finished.write_bytes(b"weights")
    (current / "share/strata/Strata-data/models/qwen4-35b-a3b" / (name + ".part")).touch()
    engine_install._prune_native_installs(root, (current.name,))
    assert finished.read_bytes() == b"weights"
    launch = _launch(
        tmp_path,
        env_path = current,
        model_path = None,
        model_data_dir = tmp_path / "new",
        served_name = "unsloth/Qwen4-35B-A3B-GGUF",
        options = {"gguf_file": f"{build}/{name}"},
    )
    argv = engine_specs.SERVER_ENGINES["strata"].command(launch).argv
    assert argv[argv.index("--data-dir") + 1] == prior / "share/strata/Strata-data"


@pytest.mark.parametrize("windows", [True, False])
def test_a_local_model_prefers_the_persistent_library_over_retired_installs(
    tmp_path, monkeypatch, windows
):
    from core.inference import engine_strata
    from core.inference.engine_specs import INSTALLED_MARKER

    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Windows" if windows else "Linux")
    root = tmp_path / "strata"
    prior, current = root / "env-old", root / "env-current"
    for env in (prior, current):
        env.mkdir(parents = True)
        (env / INSTALLED_MARKER).touch()
    (prior / ("models" if windows else "share/strata") / "models/other").mkdir(parents = True)
    ((prior / ("models" if windows else "share/strata")) / "models/other/x.gguf").touch()
    library = tmp_path / "library"
    (library / "packs").mkdir(parents = True)
    (library / "packs/prepared").touch()
    launch = _launch(
        tmp_path,
        env_path = current,
        model_path = tmp_path / "local.gguf",
        model_data_dir = library,
        served_name = "local",
        options = {},
    )
    argv = engine_specs.SERVER_ENGINES["strata"].command(launch).argv
    assert argv[argv.index("--data-dir") + 1] == library


@pytest.fixture
def strata_library(tmp_path, monkeypatch):
    from core.inference import engine_strata
    from utils import hf_cache_settings

    root = tmp_path / "engines"
    env = root / "strata/env-current"
    env.mkdir(parents = True)
    (env / engine_specs.INSTALLED_MARKER).touch()
    (env.parent / "active.json").write_text(json.dumps({"directory": env.name}))
    hub = tmp_path / "hub"
    monkeypatch.setattr(engine_install, "engine_root", lambda: root)
    monkeypatch.setattr(engine_strata.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = hub)
    )
    monkeypatch.setitem(engine_strata._QWEN4_BUILDS, "UD-IQ4_XS", 4)
    monkeypatch.setitem(engine_strata._QWEN4_BUILDS, "UD-IQ3_XXS", 3)
    monkeypatch.setattr(engine_strata, "_TABLE_BYTES", 2)
    return engine_strata.cached_catalog_models, env, hub / ".unsloth-strata"


_STRATA_TABLE = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
_STRATA_ROW = {"repo_id": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-IQ4_XS"}


def _strata_shards(data, *, table = True):
    folder = data / "models/qwen4-35b-a3b"
    folder.mkdir(parents = True)
    first = folder / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    first.write_bytes(b"GGUF")
    if table:
        (folder / _STRATA_TABLE).write_bytes(b"gg")
    return first


def test_strata_reports_complete_builds(strata_library):
    scan, _, library = strata_library
    first = _strata_shards(library)
    first.with_name(first.name.replace("IQ4_XS", "IQ3_XXS")).write_bytes(b"ggg")
    assert scan() == [_STRATA_ROW, {**_STRATA_ROW, "quant": "UD-IQ3_XXS"}]


def test_strata_omits_a_partial_build(strata_library):
    scan, _, library = strata_library
    first = _strata_shards(library)
    first.rename(first.with_suffix(".gguf.part"))
    assert scan() == []
    first.write_bytes(b"GGUF")
    assert scan() == []


@pytest.mark.parametrize("missing_table", [True, False])
def test_strata_omits_incomplete_shards(strata_library, missing_table):
    scan, _, library = strata_library
    first = _strata_shards(library, table = not missing_table)
    if not missing_table:
        first.write_bytes(b"GGU")
    assert scan() == []


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_strata_reports_a_prepared_profile(strata_library, tmp_path, monkeypatch, system):
    scan, env, _ = strata_library
    monkeypatch.setattr("core.inference.engine_strata.platform.system", lambda: system)
    library = env / ("models" if system == "Windows" else "share/strata")
    native = _strata_shards(library)
    table = native.with_name(_STRATA_TABLE)
    folder = native.parent / "prepared/UD-IQ4_XS" if system == "Windows" else native.parent
    folder.mkdir(parents = True, exist_ok = True)
    native = native.rename(folder / "trunk40.gguf")
    pack = library / "packs/qwen4-35b-a3b-ud-iq4_xs"
    tokenizer = pack / "tokenizer"
    tokenizer.mkdir(parents = True)
    (tokenizer / "vocab.json").touch()
    experts = native.with_name("expert-profile-40x256.bin")
    experts.touch()
    profile_dir = env / ("install" if system == "Windows" else "share/strata/install")
    profile = profile_dir / "strata-qwen4-35b-a3b-ud-iq4_xs.json"
    profile.parent.mkdir(parents = True)

    args = [
        "--native",
        str(native),
        "--ple-gguf",
        str(table),
        "--pack",
        str(pack),
        "--expert-profile",
        str(experts),
    ]
    draft = folder / "mtp-rt"
    draft.mkdir()
    profile.write_text(
        json.dumps({"args": args, "tokenizer": str(tokenizer), "qwen4_mtp": str(draft)})
    )
    assert scan() == []
    (pack / "native_experts.txt").touch()
    assert scan() == []
    (draft / "dense.bin").touch()
    assert scan() == [_STRATA_ROW]
    build = _STRATA_ROW["quant"]
    gguf = f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    engine = engine_specs.SERVER_ENGINES["strata"]
    launch = _launch(
        tmp_path,
        env_path = env,
        model_path = None,
        served_name = _STRATA_ROW["repo_id"],
        options = {"gguf_file": gguf, "strata_local_only": True},
    )
    argv = engine.command(launch).argv
    assert argv[argv.index("--data-dir") + 1] == library
    assert argv[argv.index("--model-path") + 1] == table.parent
    table.unlink()
    assert scan() == []
    with pytest.raises(ValueError, match = "no longer available"):
        engine.command(launch)


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_strata_reports_a_build_in_an_older_install(strata_library, monkeypatch, system):
    from core.inference import engine_strata

    scan, env, library = strata_library
    monkeypatch.setattr(engine_strata.platform, "system", lambda: system)
    first = _strata_shards(library, table = False)
    first.rename(first.with_suffix(".gguf.part"))
    old = env.with_name("env-old")
    _strata_shards(old / ("models" if system == "Windows" else "share/strata"))
    (old / engine_specs.INSTALLED_MARKER).touch()
    assert scan() == [_STRATA_ROW]


def test_strata_reload_skips_a_library_missing_the_shared_table(strata_library, tmp_path):
    scan, env, library = strata_library
    first = _strata_shards(library)
    _strata_shards(env / "share/strata", table = False)
    assert scan() == [_STRATA_ROW]
    launch = _launch(
        tmp_path,
        env_path = env,
        model_path = None,
        hub_cache = library.parent,
        served_name = _STRATA_ROW["repo_id"],
        options = {"gguf_file": f"UD-IQ4_XS/{first.name}", "strata_local_only": True},
    )
    argv = engine_specs.SERVER_ENGINES["strata"].command(launch).argv
    assert argv[argv.index("--data-dir") + 1] == library
    assert argv[argv.index("--model-path") + 1] == first.parent


def test_strata_cached_models_route_returns_only_repo_and_quant(strata_library):
    from auth.authentication import get_current_subject
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes.engines import router

    _, _, library = strata_library
    _strata_shards(library)
    app = FastAPI()
    app.include_router(router, prefix = "/api/engines")
    app.dependency_overrides[get_current_subject] = lambda: "member"
    with TestClient(app) as client:
        response = client.get("/api/engines/strata/cached-models")
    assert response.status_code == 200
    assert response.json() == [_STRATA_ROW]


def test_strata_counts_tool_call_history_without_changing_the_chat_request():
    import copy

    history = [
        {
            "role": "assistant",
            "content": "Checking.",
            "reasoning_content": "Use both tools.",
            "tool_calls": [
                {"id": "a", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}},
                {"id": "b", "function": {"name": "time", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "noon"},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
    ]
    original = copy.deepcopy(history)
    received = {}

    def post(path, body):
        received.update(body)
        return {"input_tokens": 37}

    result = engine_specs.SERVER_ENGINES["strata"].count_tokens(
        post, "m", {"messages": history, "chat_template_kwargs": {"enable_thinking": False}}
    )
    assert result == 37 and history == original
    assert received["thinking"] == {"type": "disabled"}
    assert received["messages"][0]["content"] == [
        {"type": "thinking", "thinking": "Use both tools."},
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "a", "name": "weather", "input": '{"city":"Paris"}'},
        {"type": "tool_use", "id": "b", "name": "time", "input": {}},
    ]
    assert [m["content"][0]["tool_use_id"] for m in received["messages"][1:]] == ["b", "a"]


@pytest.fixture()
def strata_on_rocm(monkeypatch):
    from utils.hardware import amd, hardware

    strata = engine_specs.SERVER_ENGINES["strata"]
    for name in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(engine_specs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine_specs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "rocm")
    monkeypatch.setattr(engine_install, "_known_rocm_gpu_arches", lambda *, wait: {})
    monkeypatch.setattr(type(strata), "install_reason", lambda self: None)
    monkeypatch.setattr(hardware, "DETECTION_COMPLETE", threading.Event())
    monkeypatch.setattr(hardware, "_physical_gpu_inventory_cache", (0.0, {}))

    def kfd(*targets):
        monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda: list(targets) or None)

    kfd()
    return kfd


def _inventory(monkeypatch, *devices):
    from utils.hardware import hardware
    found = {"devices": [{"vendor": "amd", **device} for device in devices]}
    monkeypatch.setattr(hardware, "get_physical_gpu_inventory", lambda *, block = True: found)


def test_strata_is_not_offered_on_an_amd_gpu_it_has_no_build_for(strata_on_rocm):
    strata_on_rocm("gfx90c")
    reason = engine_install.support_reason("strata")
    assert reason and "no build for this AMD GPU (found gfx90c)" in reason
    strata_on_rocm("gfx1201")
    assert engine_install.support_reason("strata") is None


def test_strata_checks_the_picked_amd_gpu_on_an_apu_with_a_card(strata_on_rocm):
    strata_on_rocm("gfx90c", "gfx1100")
    assert engine_install.support_reason("strata") is None
    assert "found gfx90c" in engine_install.support_reason("strata", 0)
    assert engine_install.support_reason("strata", 1) is None


def test_strata_status_ignores_a_hidden_supported_card(strata_on_rocm, monkeypatch, tmp_path):
    from utils.hardware import hardware

    strata_on_rocm("gfx90c", "gfx1100")
    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path)
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CPU)
    monkeypatch.setattr(hardware, "IS_ROCM", True)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert "found gfx90c" in engine_install.status("strata")["unsupported_reason"]
    hardware.DETECTION_COMPLETE.set()
    assert "found gfx90c" in engine_install.status("strata")["unsupported_reason"]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert engine_install.status("strata")["unsupported_reason"] is None


def test_strata_auto_load_skips_an_apu_it_has_no_build_for(strata_on_rocm, monkeypatch):
    from core.inference import managed_engine

    class Reached(Exception):
        pass

    def card_numbers(name, platform, ids):
        raise Reached(ids)

    strata_on_rocm("gfx1036", "gfx1100")
    monkeypatch.setattr(managed_engine, "profile", lambda engine: {"platform": "rocm"})
    monkeypatch.setattr(managed_engine, "_windows_amd_adapter_names", lambda: None)
    monkeypatch.setattr(
        managed_engine, "resolve_requested_gpu_ids", lambda ids: list(ids) if ids else [0, 1]
    )
    monkeypatch.setattr(managed_engine, "_mig_rows", lambda ids: None)
    monkeypatch.setattr(managed_engine, "_card_numbers", card_numbers)
    with pytest.raises(Reached) as reached:
        managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = None))
    assert reached.value.args == ([1],)
    with pytest.raises(ValueError, match = "GPU 0: Strata has no build.*found gfx1036"):
        managed_engine.validate_load("strata", SimpleNamespace(gpu_ids = [0]))


def test_strata_judges_the_kernel_target_under_an_hsa_override(strata_on_rocm, monkeypatch):
    strata_on_rocm("gfx1034")
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    monkeypatch.setattr(engine_install, "_known_rocm_gpu_arches", lambda *, wait: {0: "gfx1030"})
    assert "found gfx1034" in engine_install.support_reason("strata")
    assert "found gfx1034" in engine_install.support_reason("strata", 0)


def test_strata_is_not_offered_when_unsloth_can_use_no_amd_gpu(strata_on_rocm, monkeypatch):
    from utils.hardware import hardware

    strata_on_rocm("gfx1100")
    monkeypatch.setattr(hardware, "get_parent_visible_gpu_ids", lambda: [])
    assert engine_install.support_reason("strata") is None
    hardware.DETECTION_COMPLETE.set()
    assert "no AMD GPU it can assign" in engine_install.support_reason("strata")


def test_strata_is_offered_where_a_mask_names_the_gpu_cpu_torch_cannot_see(
    strata_on_rocm, monkeypatch
):
    from utils.hardware import hardware

    strata_on_rocm("gfx1100")
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CPU)
    monkeypatch.setattr(hardware, "get_physical_gpu_count", lambda: 0)
    hardware.DETECTION_COMPLETE.set()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert engine_install.support_reason("strata") is None
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
    assert "no AMD GPU it can assign" in engine_install.support_reason("strata")


def test_strata_reads_the_amd_inventory_where_there_is_no_kfd(strata_on_rocm, monkeypatch):
    _inventory(monkeypatch, {"gfx": "gfx90c"})
    assert "found gfx90c" in engine_install.support_reason("strata")
    assert "found gfx90c" in engine_install.support_reason("strata", 0)
    assert engine_install.support_reason("strata", 1) is None


def test_strata_passes_when_an_amd_gpu_in_the_inventory_has_no_target(strata_on_rocm, monkeypatch):
    _inventory(monkeypatch, {"gfx": "gfx1034"})
    assert "found gfx1034" in engine_install.support_reason("strata")
    _inventory(monkeypatch, {"gfx": "gfx1034"}, {"gfx": None})
    assert engine_install.support_reason("strata") is None


def test_strata_names_a_blank_inventory_gfx_from_the_card_name(strata_on_rocm, monkeypatch):
    rx6500 = {"name": "AMD Radeon RX6500 XT", "gfx": "gfx1034"}
    _inventory(monkeypatch, {"name": "AMD Radeon RX 5700 XT"}, rx6500)
    assert "found gfx1010, gfx1034" in engine_install.support_reason("strata")
    _inventory(monkeypatch, {"name": "AMD Radeon RX 6800"}, rx6500)
    assert engine_install.support_reason("strata") is None


def test_strata_cannot_map_a_pick_through_a_multi_gpu_inventory(strata_on_rocm, monkeypatch):
    _inventory(monkeypatch, {"gfx": "gfx1034"})
    assert "found gfx1034" in engine_install.support_reason("strata", 0)
    _inventory(monkeypatch, {"gfx": "gfx1034"}, {"gfx": "gfx1100"})
    assert engine_install.support_reason("strata", 0) is None


def test_strata_passes_when_torch_names_only_some_amd_gpus(strata_on_rocm, monkeypatch):
    torch = SimpleNamespace(cuda = SimpleNamespace(device_count = lambda: 2))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(engine_install, "_known_rocm_gpu_arches", lambda *, wait: {0: "gfx1034"})
    _inventory(monkeypatch, {"gfx": "gfx1034"})
    assert engine_install.support_reason("strata") is None
    assert "found gfx1034" in engine_install.support_reason("strata", 0)
    assert engine_install.support_reason("strata", 1) is None
    torch.cuda.device_count = lambda: 1
    assert "found gfx1034" in engine_install.support_reason("strata")


def test_strata_waits_for_the_first_windows_inventory_read(strata_on_rocm, monkeypatch):
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "_physical_gpu_inventory_cache", None)
    monkeypatch.setattr(hardware, "_schedule_physical_gpu_inventory_refresh", lambda: None)
    # Before the first read lands, a non-blocking status must not call an off-list card allowed.
    assert (
        engine_install.support_reason("strata", wait = False) == "Checking for a supported AMD GPU."
    )
    devices = {
        "available": True,
        "devices": [{"vendor": "amd", "gfx": "gfx1034"}],
        "unknown": False,
    }
    monkeypatch.setattr(hardware, "_physical_gpu_inventory_cache", (time.monotonic(), devices))
    assert "found gfx1034" in engine_install.support_reason("strata", wait = False)
