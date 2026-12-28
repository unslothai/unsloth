# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Without a network a model on disk loads at once; a slow network is not taken for none."""

import errno
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "_no_network", os.path.join(ROOT, "unsloth", "_no_network.py")
)
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)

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
        ),  # a name server that wakes up slowly
        ([[V4]], {V4[4]: errno.EINPROGRESS}, False),  # on its way: nobody waits for the answer
        ([[V4]], {V4[4]: 0}, False),
        ([[V4]], {V4[4]: errno.ECONNREFUSED}, False),  # somebody answered
        ([[V4]], {V4[4]: errno.ENETUNREACH}, True),  # the name was still cached
        ([[V6, V4]], {V6[4]: errno.ENETUNREACH, V4[4]: errno.EINPROGRESS}, False),  # IPv4 only
        (
            [[V6, V4]],
            {V6[4]: OSError(errno.EAFNOSUPPORT, "no IPv6"), V4[4]: errno.EHOSTUNREACH},
            True,
        ),
        ([[V4]], {V4[4]: errno.EADDRNOTAVAIL}, False),  # busy: no port is free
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


@pytest.mark.parametrize("seconds, lookups", [(10, 1), (1.5, 2)])
def test_a_lookup_that_waits_for_its_servers_means_a_slow_network(monkeypatch, seconds, lookups):
    clock, asked = [0.0], []

    def getaddrinfo(*_, **__):
        clock[0] += seconds
        asked.append(1)
        raise FAILS

    monkeypatch.setattr("urllib.request.getproxies", dict)
    monkeypatch.setattr(N.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(N.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(N.socket, "getaddrinfo", getaddrinfo)
    assert N.no_network() is False
    assert len(asked) == lookups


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


def test_only_a_model_on_disk_skips_the_requests(monkeypatch, tmp_path):
    from huggingface_hub import constants

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)

    asked = []
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(N, "no_network", lambda: asked.append(1) or True)
    here = tmp_path / "models--org--there" / "snapshots" / "1"
    here.mkdir(parents = True)
    where = {"cache_dir": str(tmp_path)}
    assert N.no_network_but_on_disk(("org/there",), where)
    assert N.no_network_but_on_disk((), {"model_name": "org/there", **where})
    assert N.no_network_but_on_disk((str(tmp_path),), {})
    assert N.no_network_but_on_disk(("org/there-unsloth-bnb-4bit",), where)
    assert N.no_network_but_on_disk(("org/there",), {"cache_folder": str(tmp_path)})
    assert N.no_network_but_on_disk(("org/x",), where, lambda name: [None, "org/there"])
    assert len(asked) == 6
    assert not N.no_network_but_on_disk(("org/there",), {**where, "local_files_only": True})
    assert not N.no_network_but_on_disk(("org/there",), {**where, "proxies": {"https": "p:1"}})
    assert not N.no_network_but_on_disk(("org/not-there",), where)
    assert not N.no_network_but_on_disk((), {})
    monkeypatch.setenv("UNSLOTH_NO_NETWORK_CHECK", "0")
    assert not N.no_network_but_on_disk(("org/there",), where)
    monkeypatch.delenv("UNSLOTH_NO_NETWORK_CHECK")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert not N.no_network_but_on_disk(("org/there",), where)
    assert len(asked) == 6


@pytest.fixture
def nowhere(monkeypatch, tmp_path):
    """No network, and org/there on disk."""
    from huggingface_hub import constants

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(N, "no_network", lambda: True)
    (tmp_path / "models--org--there" / "snapshots" / "1").mkdir(parents = True)
    return str(tmp_path)


def offline():
    from huggingface_hub import constants
    return constants.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE")


@pytest.mark.parametrize("first", [0, 1])
def test_two_threads_leave_the_network_on(monkeypatch, nowhere, first):
    checked, done = threading.Barrier(2, timeout = 30), [threading.Event(), threading.Event()]
    inside, seen = threading.Barrier(2, timeout = 30), []
    monkeypatch.setattr(N, "no_network", lambda: checked.wait() is not None)

    @N.loads_without_network
    def load(name, cache_dir, me):
        inside.wait()
        if me != first:
            assert done[first].wait(30)
        seen.append(offline())

    def run(me):
        load("org/there", cache_dir = nowhere, me = me)
        done[me].set()

    threads = [threading.Thread(target = run, args = (me,)) for me in (0, 1)]
    [thread.start() for thread in threads]
    [thread.join(60) for thread in threads]
    assert seen == [(True, "1")] * 2  # the second one stays offline after the first is done
    assert offline() == (False, None)
    assert not N._FOUND and not N._ONLINE and N._force_offline_depth == 0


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
    assert calls == [(True, "1")] and offline() == (False, None)
    assert not N._FOUND and not N._ONLINE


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
t = time.time(); model, tokenizer = FastLanguageModel.from_pretrained("org/tiny", max_seq_length = 32, load_in_4bit = False, cache_dir = cache)
print("OUT " + json.dumps([looked, time.time() - t, constants.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE"),
                           bool(getattr(tokenizer, "_unsloth_local_files_only", False)), type(tokenizer).__name__]))
"""


def load(
    tmp_path,
    code = LOAD,
    **more,
):
    # No conftest switches: one turns off running without a graphics card.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_ENDPOINT")
        and not k.startswith("UNSLOTH_")
        and not k.lower().endswith("_proxy")
    }
    env.update(
        PYTHONPATH = os.pathsep.join([ROOT, env.get("PYTHONPATH", "")]),
        PYTHONUTF8 = "1",
        UNSLOTH_FORCE_GPU_PATH = "1",  # a Mac with MLX has a way of its own
        **more,
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output = True, text = True, encoding = "utf-8",
        errors = "replace", env = env, timeout = 600, cwd = tmp_path,
    )  # fmt: skip
    lines = [line for line in out.stdout.splitlines() if line.startswith("OUT ")]
    assert lines, (out.stdout + out.stderr)[-3000:]
    return json.loads(lines[0][4:]), out.stdout


@pytest.mark.parametrize("endpoint", ["https://huggingface.co", "https://mirror.example.org"])
def test_the_load_asks_three_times_and_goes_on(tmp_path, endpoint):
    (looked, seconds, constant, variable, stamped, _), said = load(tmp_path, HF_ENDPOINT = endpoint)
    assert looked == [endpoint[8:]] * 3 and seconds < 60
    assert (constant, variable, stamped) == (False, None, False)
    assert "No network" in said


def test_a_proxy_that_answers_gets_the_requests(tmp_path):
    """The Hub's name does not resolve here, which says nothing: the proxy looks it up."""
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
try: FastLanguageModel.from_pretrained("org/tiny", max_seq_length = 32, load_in_4bit = False, cache_dir = cache)
except Exception as error: pass  # as without this check
print("OUT " + json.dumps([looked, [line for line in reached if line][:1]]))
"""
    )
    (looked, reached), said = load(tmp_path, code)
    assert "No network" not in said and looked == []
    assert reached == ["CONNECT huggingface.co:443 HTTP/1.1"]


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
    assert offline is False and lookups > 3  # it asked the Hub, as without the check
    assert ("No network" in said) is (there != "nothing")
    expected = (
        "org/tiny does not appear"
        if there == "no weights"
        else "connect to 'https://huggingface.co'"
    )
    assert expected in error and "HF_HUB_OFFLINE" not in error, error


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
    # FastSentenceTransformer is offline already when it calls FastModel.
    third = _no_network.loads_without_network(lambda name: load(name))("on disk")
    assert calls[-1] == ("on disk", True, "1") and not L._tokenizer_wants_local_only(third)
    assert L._tokenizer_wants_local_only(load("on disk", local_files_only = True))
    assert offline() == (False, None)


def test_the_repo_a_mapper_picks_counts_as_on_disk():
    if sys.platform == "darwin":
        pytest.skip("on a Mac models load through MLX, and these loaders do not import")
    from unsloth.models.loader_utils import repos_loaded_instead

    repos = [str(name).lower() for name in repos_loaded_instead("unsloth/Qwen3-0.6B")]
    assert "unsloth/qwen3-0.6b-unsloth-bnb-4bit" in repos
    assert "unsloth/qwen3-0.6b" in [
        str(name).lower() for name in repos_loaded_instead("unsloth/Qwen3-0.6B-unsloth-bnb-4bit")
    ]
    assert list(repos_loaded_instead(None)) == [None] * 3
