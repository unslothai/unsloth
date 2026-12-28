# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import errno
import importlib.metadata
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "_no_network", os.path.join(ROOT, "unsloth", "_no_network.py")
)
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)


def installed(name):
    # Not find_spec: on Apple Silicon unsloth_zoo puts a stub in the place of a missing package.
    try:
        return bool(importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        return False


loads_models = pytest.mark.skipif(
    not all(map(installed, ("trl", "peft", "unsloth_zoo"))),
    reason = "needs trl, peft and unsloth_zoo",
)

V4 = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 443))
V6 = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2001:db8::1", 443, 0, 0))
FAILS = socket.gaierror(-3, "Temporary failure in name resolution")


@pytest.mark.parametrize(
    "answers, connects, expected",
    [
        ([FAILS, FAILS, FAILS], {}, True),
        (
            [FAILS, FAILS, [V4]],
            {V4[4]: errno.EINPROGRESS},
            False,
        ),
        ([[V4]], {V4[4]: errno.EINPROGRESS}, False),
        ([[V4]], {V4[4]: 0}, False),
        ([[V4]], {V4[4]: errno.ECONNREFUSED}, False),
        ([[V4]], {V4[4]: errno.ENETUNREACH}, True),
        ([[V6, V4]], {V6[4]: errno.ENETUNREACH, V4[4]: errno.EINPROGRESS}, False),
        (
            [[V6, V4]],
            {V6[4]: OSError(errno.EAFNOSUPPORT, "no IPv6"), V4[4]: errno.EHOSTUNREACH},
            True,
        ),
        ([[V4]], {V4[4]: errno.EADDRNOTAVAIL}, False),
        ([[V4]], {V4[4]: OSError(errno.EMFILE, "Too many open files")}, False),
    ],
)
def test_only_no_network_is_none(monkeypatch, answers, connects, expected):
    answers, waited = iter(answers), []

    def getaddrinfo(host, port, **_):
        assert (host, port) == ("huggingface.co", 443)
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    class Socket:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def setblocking(self, flag):
            assert flag is False

        def connect_ex(self, address):
            if isinstance(connects[address], Exception):
                raise connects[address]
            return connects[address]

    from huggingface_hub import constants

    monkeypatch.setattr(constants, "ENDPOINT", "https://huggingface.co")
    monkeypatch.setattr("urllib.request.getproxies", dict)
    monkeypatch.setattr(N.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(N.socket, "socket", Socket)
    monkeypatch.setattr(N.time, "sleep", waited.append)
    assert N.no_network() is expected
    assert sum(waited) <= 2


def test_a_name_server_that_does_not_answer_holds_no_load_up(monkeypatch):
    answered = threading.Event()

    def getaddrinfo(*_, **__):
        answered.wait(30)
        raise FAILS

    monkeypatch.setattr("urllib.request.getproxies", dict)
    monkeypatch.setattr(N.socket, "getaddrinfo", getaddrinfo)
    start = time.monotonic()
    assert N.no_network() is False
    assert time.monotonic() - start < 15
    answered.set()


def test_lookups_that_fail_late_mean_a_slow_network(monkeypatch):
    clock, asked = [0.0], []

    def getaddrinfo(*_, **__):
        clock[0] += 1.5
        asked.append(1)
        raise FAILS

    monkeypatch.setattr("urllib.request.getproxies", dict)
    monkeypatch.setattr(
        N, "time", types.SimpleNamespace(monotonic = lambda: clock[0], sleep = lambda s: None)
    )
    monkeypatch.setattr(N.socket, "getaddrinfo", getaddrinfo)
    assert N.no_network() is False
    assert len(asked) == 2


@pytest.mark.parametrize("proxy", ["http://proxy:3128", "proxy:3128"])
@pytest.mark.parametrize("found", [True, False])
def test_behind_a_proxy_only_the_proxy_is_looked_up(monkeypatch, proxy, found):
    asked = []

    def getaddrinfo(host, port, **_):
        asked.append((host, port))
        if not found:
            raise FAILS
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 9))]

    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": proxy})
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: False)
    monkeypatch.setattr(N.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(N.time, "sleep", lambda s: None)
    assert N.no_network() is not found
    assert set(asked) == {("proxy", 3128)}


@pytest.fixture
def nowhere(monkeypatch, tmp_path):
    from huggingface_hub import constants

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    monkeypatch.delenv("UNSLOTH_NO_NETWORK_CHECK", raising = False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(N, "no_network", lambda: True)
    (tmp_path / "models--org--there" / "snapshots" / "1").mkdir(parents = True)
    yield str(tmp_path)
    assert offline() == (False, None)
    assert not N._FOUND and not N._ONLINE and N._before is None and N._force_offline_depth == 0


def offline():
    from huggingface_hub import constants
    return constants.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE")


def test_only_a_model_on_disk_skips_the_requests(monkeypatch, nowhere):
    from huggingface_hub import constants

    def skips(
        *args,
        also = None,
        **kwargs,
    ):
        return N.loads_without_network(lambda *a, **k: bool(N._FOUND), also = also)(*args, **kwargs)

    assert skips("org/there", cache_dir = nowhere)
    assert skips(model_name = "org/there", cache_dir = nowhere)
    assert skips("org/there", cache_folder = nowhere)
    assert not skips(nowhere)
    adapter = os.path.join(nowhere, "adapter")
    os.makedirs(adapter)
    for base, expected in (("org/there", True), ("org/not-there", False), (nowhere, False)):
        with open(os.path.join(adapter, "adapter_config.json"), "w", encoding = "utf-8") as file:
            json.dump({"base_model_name_or_path": base}, file)
        assert skips(adapter, cache_dir = nowhere) is expected
    assert skips("org/there-unsloth-bnb-4bit", cache_dir = nowhere)
    assert skips("org/x", also = lambda name: [None, "org/there"], cache_dir = nowhere)
    assert not skips("org/there", cache_dir = nowhere, proxies = {"https": "p:1"})
    assert not skips("org/not-there", cache_dir = nowhere)
    assert not skips()
    monkeypatch.setattr(N, "no_network", lambda: pytest.fail("asked although it was switched off"))
    assert not skips("org/there", cache_dir = nowhere, local_files_only = True)
    for name, value in (("UNSLOTH_NO_NETWORK_CHECK", "0"), ("TRANSFORMERS_OFFLINE", "1")):
        with monkeypatch.context() as switched:
            switched.setenv(name, value)
            assert not skips("org/there", cache_dir = nowhere)
    with monkeypatch.context() as switched:
        switched.setattr(constants, "HF_HUB_OFFLINE", True)
        assert not skips("org/there", cache_dir = nowhere)


def together(*loads):
    with ThreadPoolExecutor(len(loads)) as pool:
        return [done.result(60) for done in [pool.submit(load) for load in loads]]


@pytest.mark.parametrize("first", [0, 1])
def test_two_threads_leave_the_network_on(nowhere, first):
    inside, done = threading.Barrier(2, timeout = 30), [threading.Event(), threading.Event()]

    @N.loads_without_network
    def load(name, cache_dir, me):
        inside.wait()
        if me != first:
            assert done[first].wait(30)
        return offline()

    def run(me):
        seen = load("org/there", cache_dir = nowhere, me = me)
        done[me].set()
        return seen

    assert together(lambda: run(0), lambda: run(1)) == [(True, "1")] * 2


@pytest.mark.parametrize("name", ["org/not-there", "org/there"])
def test_a_load_that_needs_the_hub_reaches_it_while_another_runs_without(nowhere, name):
    """The first load holds the switch until the second, which lacks a file or everything, is done."""
    loading, done = threading.Event(), threading.Event()

    @N.loads_without_network
    def first(name, cache_dir):
        before = offline()
        loading.set()
        assert done.wait(30)
        return before, offline()

    @N.loads_without_network
    def second(name, cache_dir):
        if threading.get_ident() in N._FOUND:
            raise FileNotFoundError("not in the cached files")
        return offline()

    def run_second():
        assert loading.wait(30)
        try:
            return second(name, cache_dir = nowhere)
        finally:
            done.set()

    held, reached = together(lambda: first("org/there", cache_dir = nowhere), run_second)
    assert held == ((True, "1"), (True, "1")) and reached == (False, None)


def test_offline_that_was_asked_for_stays_while_another_load_needs_the_hub(nowhere):
    with N.force_hf_offline():
        with N._this_thread(N._ONLINE):
            assert offline() == (True, "1")


def test_a_load_that_lacks_a_file_asks_the_hub_after_all(nowhere):
    calls = []

    def inner(name, cache_dir, error):
        calls.append(offline())
        if calls[-1][0]:
            raise error
        return "from the Hub"

    nested = N.loads_without_network(N.loads_without_network(inner))
    missing = FileNotFoundError("not in the cached files")
    for error in (missing, AttributeError("'NoneType' object has no attribute 'endswith'")):
        calls.clear()
        assert nested("org/there", cache_dir = nowhere, error = error) == "from the Hub"
        assert calls == [(True, "1"), (False, None)]
    calls.clear()
    with pytest.raises(RuntimeError, match = "out of memory"):
        nested("org/there", cache_dir = nowhere, error = RuntimeError("out of memory"))
    assert calls == [(True, "1")]


LOAD = """
import json, os, socket, sys, time
cache = sys.argv[1]
import torch, transformers
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
there = os.path.join(cache, "models--org--tiny"); snapshot = os.path.join(there, "snapshots", "1" * 40)
os.makedirs(os.path.join(there, "refs")); open(os.path.join(there, "refs", "main"), "w").write("1" * 40)
words = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "a": 2, "b": 3}, unk_token = "<unk>")); words.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = words, unk_token = "<unk>", eos_token = "<s>", pad_token = "<s>").save_pretrained(snapshot)
Qwen2ForCausalLM(Qwen2Config(vocab_size = 32, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 2)).to(torch.float32).save_pretrained(snapshot)
from unsloth import FastLanguageModel
from huggingface_hub import constants
from huggingface_hub.utils import _http
reset = getattr(_http, "reset_sessions", None) or _http.close_session
real, looked = socket.getaddrinfo, []
def none(host, *a, **k):
    if host in (None, "localhost", "127.0.0.1"): return real(host, *a, **k)
    looked.append(host); raise socket.gaierror(-3, "Temporary failure in name resolution")
socket.getaddrinfo = none; reset()  # importing may have left a connection open
t = time.time(); model, tokenizer = FastLanguageModel.from_pretrained("org/tiny", max_seq_length = 32, load_in_4bit = False)
print("OUT " + json.dumps([looked, time.time() - t, constants.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE"),
                           bool(getattr(tokenizer, "_unsloth_local_files_only", False)), type(tokenizer).__name__]))
"""


def load(
    tmp_path,
    code = LOAD,
    **more,
):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_ENDPOINT", "TRANSFORMERS_CACHE")
        and not k.startswith("UNSLOTH_")
        and not k.lower().endswith("_proxy")
    }
    env.update(
        PYTHONPATH = os.pathsep.join([ROOT, env.get("PYTHONPATH", "")]),
        PYTHONUTF8 = "1",
        HF_HUB_CACHE = str(
            tmp_path
        ),  # not cache_dir: on a graphics card the config probe leaves it out
        UNSLOTH_FORCE_GPU_PATH = "1",
        **more,
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output = True, text = True, encoding = "utf-8",
        errors = "replace", env = env, timeout = 600, cwd = tmp_path,
    )  # fmt: skip
    lines = [line for line in out.stdout.splitlines() if line.startswith("OUT ")]
    assert lines, (out.stdout + out.stderr)[-3000:]
    return json.loads(lines[0][4:]), out.stdout


@loads_models
@pytest.mark.parametrize("endpoint", ["https://huggingface.co", "https://mirror.example.org"])
def test_the_load_asks_three_times_and_goes_on(tmp_path, endpoint):
    (looked, seconds, constant, variable, stamped, _), said = load(tmp_path, HF_ENDPOINT = endpoint)
    assert looked == [endpoint[8:]] * 3 and seconds < 60
    assert (constant, variable, stamped) == (False, None, False)
    assert "No network" in said


@loads_models
def test_a_proxy_that_answers_gets_the_requests(tmp_path):
    i = LOAD.index("socket.getaddrinfo = none")
    code = (
        LOAD[:i]
        + """import threading
time.sleep = lambda s: None
server = socket.create_server(("127.0.0.1", 0)); reached = []
def serve():
    while True:
        there, _ = server.accept(); reached.append(there.recv(4096).split(b"\\r")[0].decode())
        there.sendall(b"HTTP/1.1 502 Bad Gateway\\r\\nContent-Length: 0\\r\\nConnection: close\\r\\n\\r\\n"); there.close()
threading.Thread(target = serve, daemon = True).start()
os.environ["HTTPS_PROXY"] = f"http://127.0.0.1:{server.getsockname()[1]}"
"""
        + LOAD[i:].split("\n")[0]
        + """
try: FastLanguageModel.from_pretrained("org/tiny", max_seq_length = 32, load_in_4bit = False)
except Exception as error: pass  # as without this check
print("OUT " + json.dumps([looked, [line for line in reached if line][:1]]))
"""
    )
    (looked, reached), said = load(tmp_path, code)
    assert "No network" not in said and looked == []
    assert reached == ["CONNECT huggingface.co:443 HTTP/1.1"]


@loads_models
@pytest.mark.parametrize("there", ["nothing", "no weights", "an adapter"])
def test_a_model_that_is_not_on_disk_keeps_the_error_of_the_hub(tmp_path, there):
    code = LOAD.replace("t = time.time();", "time.sleep = lambda s: None; t = time.time();")
    if there == "nothing":
        code = code.replace('from_pretrained("org/tiny"', 'from_pretrained("org/elsewhere"')
    elif there == "no weights":
        code = code.replace(
            "t = time.time();", "os.remove(snapshot + '/model.safetensors'); t = time.time();"
        )
    else:
        code = code.replace('from_pretrained("org/tiny"', "from_pretrained(adapter")
        code = code.replace(
            "t = time.time();",
            "adapter = cache + '/adapter'; from peft import LoraConfig; "
            "LoraConfig(target_modules = ['q_proj'], base_model_name_or_path = 'org/elsewhere').save_pretrained(adapter); "
            "t = time.time();",
        )
    i = code.index("t = time.time();")
    code = (
        code[:i]
        + "\ntry:\n    "
        + code[i:].split("\n")[0]
        + """
    print("OUT " + json.dumps(["loaded"]))
except Exception as error:
    print("OUT " + json.dumps([repr(error), constants.HF_HUB_OFFLINE, len(looked)]))
"""
    )
    (error, offline, lookups), said = load(tmp_path, code)
    assert offline is False and lookups > 3
    assert ("No network" in said) is (there == "no weights")
    expected = ["connect to 'https://huggingface.co'"]
    if there == "no weights":
        expected = ["org/tiny does not appear", "incomplete snapshot"]  # without and with a card
    assert any(text in error for text in expected) and "HF_HUB_OFFLINE" not in error, error


@loads_models
def test_the_gpu_loaders_go_offline_for_one_load(monkeypatch, tmp_path):
    if sys.platform == "darwin":
        pytest.skip("on a Mac models load through MLX, and these loaders do not import")
    from unsloth import _no_network
    from unsloth.models import loader_utils as L

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    monkeypatch.setattr(_no_network, "no_network", lambda: True)
    monkeypatch.setattr(_no_network, "_on_disk", lambda name, cache_dir: name == "on disk")
    calls = []

    class Loaded:
        pass

    def load(name, local_files_only = False):
        calls.append((name, local_files_only, os.environ.get("HF_HUB_OFFLINE")))
        return Loaded()

    load = _no_network.loads_without_network(L._offline_aware_load(load))
    first, second = load("on disk"), load("elsewhere")
    assert calls == [("on disk", True, "1"), ("elsewhere", False, None)]
    assert not L._tokenizer_wants_local_only(first) and not L._tokenizer_wants_local_only(second)
    third = _no_network.loads_without_network(lambda name: load(name))("on disk")
    assert calls[-1] == ("on disk", True, "1") and not L._tokenizer_wants_local_only(third)
    assert L._tokenizer_wants_local_only(load("on disk", local_files_only = True))
    assert offline() == (False, None)


@loads_models
def test_the_repo_a_mapper_picks_counts_as_on_disk(monkeypatch):
    if sys.platform == "darwin":
        pytest.skip("on a Mac models load through MLX, and these loaders do not import")
    from unsloth.models import loader_utils as L

    def probe():
        pytest.fail("the FP8 probe runs a kernel on the graphics card")

    fp8 = types.SimpleNamespace(resolve_fp8_block_quant_linear = probe)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.fp8", fp8)

    def repos(name):
        return [repo.lower() for repo in L.repos_loaded_instead(name)]

    assert "unsloth/qwen3-0.6b-unsloth-bnb-4bit" in repos("unsloth/Qwen3-0.6B")
    assert "unsloth/qwen3-0.6b" in repos("unsloth/Qwen3-0.6B-unsloth-bnb-4bit")
    base = next(iter(L.FLOAT_TO_FP8_BLOCK_MAPPER))
    assert L.FLOAT_TO_FP8_BLOCK_MAPPER[base].lower() in repos(base)
    assert repos(None) == repos("org/unknown") == []
