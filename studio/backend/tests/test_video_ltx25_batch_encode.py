# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A batched LTX-2.5 render (``video_batch.per_row_encode``) encodes its clips' uncached prompts in one worker request:
one denoiser lease and one encoder onload for the batch, each prompt still a batch-1 forward, so every row equals its
solo encode. The render counts once (the first render never asks the worker to pin early). One-clip renders and the
kill switch keep one request per clip."""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import pytest
import torch

from core.inference import diffusion_prompt_cache as prompt_cache
from core.inference import video_batch
from core.inference import video_ltx25 as v25
from core.inference import video_ltx25_te_worker as worker

MAX_LEN = 12
BATCH_ONE_LEASE_ENV = "UNSLOTH_LTX25_BATCH_ONE_LEASE"
PROMPTS = ["a cat on a sofa", "a dog in the snow", "rain on a window", "a red kite"]


class _Tokenizer:
    """Characters as ids, left-padded to ``max_length`` (the worker sets ``padding_side``)."""

    padding_side = "right"
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __call__(self, prompts, *, max_length, **kwargs):
        ids = torch.zeros(len(prompts), max_length, dtype = torch.long)
        mask = torch.zeros(len(prompts), max_length, dtype = torch.long)
        for row, text in enumerate(prompts):
            codes = [1 + (ord(c) % 31) for c in text][:max_length]
            if codes:
                ids[row, max_length - len(codes) :] = torch.tensor(codes)
                mask[row, max_length - len(codes) :] = 1
        return SimpleNamespace(input_ids = ids, attention_mask = mask)


def _model(width = 8):
    """Gemma 4 layout in miniature, with attention across tokens so batch shape could matter."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(32, width)
            language.layers = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(3))
            language.norm = torch.nn.LayerNorm(width)
            inner = torch.nn.Module()
            inner.language_model = language
            self.model = inner
            self.dtype = torch.float32
            self.config = SimpleNamespace(
                model_type = "gemma4_unified", text_config = SimpleNamespace(hidden_size = width)
            )

        def forward(
            self,
            input_ids,
            attention_mask,
            output_hidden_states,
            use_cache = None,
        ):
            language = self.model.language_model
            h = language.embed_tokens(input_ids)
            states = [h]
            for layer in language.layers:
                mixed = (h * attention_mask[..., None]).mean(dim = 1, keepdim = True)
                h = torch.tanh(layer(h + mixed)) * attention_mask[..., None]
                states.append(h)
            states[-1] = language.norm(h)
            return SimpleNamespace(hidden_states = tuple(states))

    return Model().eval()


def _host_only_to(real_to):
    def to(self, *args, **kwargs):
        args = tuple(
            "cpu"
            if (isinstance(a, str) and a.startswith("cuda"))
            or (isinstance(a, torch.device) and a.type == "cuda")
            else a
            for a in args
        )
        if "device" in kwargs and str(kwargs["device"]).startswith("cuda"):
            kwargs["device"] = "cpu"
        return real_to(self, *args, **kwargs)

    return to


class _Rig:
    """The real client and the real worker loop (in a thread) on a simulated discrete card: every encode request
    onloads the encoder whole (``_Onload.add``) and restores it, as a non-resident Low VRAM worker does."""

    def __init__(
        self,
        monkeypatch,
        *,
        with_prompt_cache = True,
    ):
        self.requests: list = []
        self.onloads = 0
        self.leases = 0
        self.restores = 0
        self.pins: list = []
        model = _model()
        monkeypatch.setattr(worker, "_activate_sidecar", lambda venv: None)
        monkeypatch.setattr(worker, "_load", lambda config: (_Tokenizer(), model))
        monkeypatch.setattr(worker, "_stream_need_mib_or_none", lambda config, m: None)
        monkeypatch.setattr(worker, "_memory_stats", lambda device: {})
        monkeypatch.setattr(
            worker, "_encode_plan", lambda config, m, reserved = None: ("cuda:0", None)
        )
        monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
        monkeypatch.setattr(worker, "_onloads_whole", lambda m: True)
        monkeypatch.setattr(worker, "_to_device", lambda t, device: t.clone())
        monkeypatch.setattr(worker, "_empty_accelerator_cache", lambda device: None)
        monkeypatch.setattr(worker, "_own_host_copy", lambda m: True)

        def pin(m, config):
            self.pins.append(True)
            return 1 << 20

        monkeypatch.setattr(worker, "_pin_host_copy", pin)
        real_add = worker._Onload.add

        def add(
            onload,
            modules,
            recurse = True,
        ):
            self.onloads += 1
            return real_add(onload, modules, recurse)

        monkeypatch.setattr(worker._Onload, "add", add)
        monkeypatch.setattr(torch.Tensor, "to", _host_only_to(torch.Tensor.to))
        monkeypatch.setattr(v25, "_release_cached_device_memory", lambda device: None)
        monkeypatch.setattr(v25, "_server_reserved_mib", lambda device: 0)

        def lend(pipe, client):
            self.leases += 1

            def restore():
                self.restores += 1

            return restore

        monkeypatch.setattr(v25, "lend_resident_dit_for_encode", lend)

        self.client = v25.Ltx25TextEncoderClient(
            repo = "r",
            hf_token = None,
            cache_dir = None,
            local_files_only = True,
            device = "cuda:0",
            dtype = "bfloat16",
            resident = False,
            venv_dir = "/x",
        )
        cmd, resp = queue.Queue(), queue.Queue()
        real_put = cmd.put

        def put(msg, *args, **kwargs):
            if isinstance(msg, dict) and msg.get("type") == "encode":
                self.requests.append(dict(msg))
            return real_put(msg, *args, **kwargs)

        self.client._cmd, self.client._resp = SimpleNamespace(put = put), resp
        # Embeddings land in the worker's config "_embed_host_bytes" probe; pre-answered (no file mapping here).
        config = dict(self.client.config, _embed_host_bytes = 0)
        self.thread = threading.Thread(
            target = worker.run_text_encoder_worker,
            kwargs = {"cmd_queue": cmd, "resp_queue": resp, "config": config},
            daemon = True,
        )
        self.thread.start()
        self.client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
        self._cmd = cmd
        self.pipe = SimpleNamespace(
            _execution_device = torch.device("cpu"), transformer = SimpleNamespace(dtype = torch.float32)
        )
        v25.install_remote_encode_prompt(self.pipe, self.client)
        if with_prompt_cache:
            monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE", "1")
            assert prompt_cache.install(self.pipe, identity = {"family": "ltx-2.5"})
        self.client.wait_ready()

    def close(self):
        self._cmd.put({"type": "shutdown"})
        self.thread.join(10)

    def encode(
        self,
        prompt,
        *,
        cfg = False,
        negative = None,
    ):
        return self.pipe.encode_prompt(
            prompt = prompt,
            negative_prompt = negative,
            do_classifier_free_guidance = cfg,
            num_videos_per_prompt = 1,
            prompt_embeds = None,
            negative_prompt_embeds = None,
            prompt_attention_mask = None,
            negative_prompt_attention_mask = None,
            max_sequence_length = MAX_LEN,
            device = torch.device("cpu"),
        )

    def batched(self, prompts, **kw):
        with video_batch.per_row_encode(self.pipe):
            return self.encode(list(prompts), **kw)

    def counts(self):
        return {"leases": self.leases, "onloads": self.onloads, "requests": len(self.requests)}


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.delenv(BATCH_ONE_LEASE_ENV, raising = False)
    monkeypatch.delenv(v25.ONE_LEASE_ENV, raising = False)
    made = []

    def make(**kw):
        made.append(_Rig(monkeypatch, **kw))
        return made[-1]

    yield make
    for r in made:
        r.close()


def _solo(make, prompts, **kw):
    """Each prompt's own one-clip render, each on a fresh load."""
    rows = []
    for prompt in prompts:
        r = make()
        rows.append(r.encode(prompt, **kw))
    return rows


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("with_prompt_cache", [True, False])
def test_a_batch_encodes_under_one_lease_one_onload_one_request(rig, size, with_prompt_cache):
    r = rig(with_prompt_cache = with_prompt_cache)
    out = r.batched(PROMPTS[:size])
    assert r.counts() == {"leases": 1, "onloads": 1, "requests": 1}
    assert r.restores == 1
    assert r.requests[0]["rows"] is True and r.requests[0]["prompts"] == PROMPTS[:size]
    assert out[0].shape[0] == size and out[2] is None
    # The client's cache is back to its size once the batch has read its rows.
    assert len(r.client._cache) == v25.Ltx25TextEncoderClient._CACHE_ENTRIES and r.client._hold == 0


def test_rows_are_bit_identical_to_solo_encodes(rig):
    out = rig().batched(PROMPTS)
    solo = _solo(rig, PROMPTS)
    for i, row in enumerate(solo):
        assert torch.equal(out[0][i : i + 1], row[0]), i
        assert torch.equal(out[1][i : i + 1], row[1]), i


def test_cfg_rows_and_a_shared_negative_go_in_the_same_request(rig):
    r = rig()
    out = r.batched(PROMPTS, cfg = True, negative = "blurry")
    assert r.counts() == {"leases": 1, "onloads": 1, "requests": 1}
    # Clip order, each distinct prompt once.
    assert r.requests[0]["prompts"] == PROMPTS[:1] + ["blurry"] + PROMPTS[1:]
    solo = _solo(rig, PROMPTS, cfg = True, negative = "blurry")
    for i, row in enumerate(solo):
        for k in range(4):
            assert torch.equal(out[k][i : i + 1], row[k]), (i, k)


def test_the_first_batched_render_counts_once_and_never_pins_early(rig):
    r = rig()
    r.batched(PROMPTS)
    assert r.client.renders == 1
    assert [m["pin_host"] for m in r.requests] == [False] and r.pins == []
    # The next render (new prompts) is the second: its request may pin.
    r.batched(["a boat", "a bird"])
    assert r.client.renders == 2 and r.requests[-1]["pin_host"] is True


def test_prompts_the_caches_hold_skip_the_worker(rig):
    r = rig()
    r.encode(PROMPTS[1])
    before = r.counts()
    out = r.batched(PROMPTS)
    # The prompt cache answers clip 1; the other three share one request.
    assert r.requests[-1]["prompts"] == [PROMPTS[0]] + PROMPTS[2:]
    assert {k: r.counts()[k] - before[k] for k in before} == {
        "leases": 1,
        "onloads": 1,
        "requests": 1,
    }
    again = r.counts()
    out2 = r.batched(PROMPTS)
    assert r.counts() == again
    assert torch.equal(out[0], out2[0]) and torch.equal(out[1], out2[1])


def test_repeat_four_short_prompts_fit_as_compact_rows(rig, monkeypatch):
    r = rig()
    store = prompt_cache.cache_for(r.pipe)
    store.budget = 1024
    prompts = ["a", "bb", "ccc", "dddd"]
    first = r.batched(prompts)
    before = r.counts()
    assert len(r.client._cache) == 2 and r.client._hold == 0
    again = r.batched(prompts)
    assert r.counts() == before
    assert 0 < store.bytes <= store.budget
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    assert not r.client.cached(["a"], MAX_LEN - 1)
    assert not r.client.cached(["a"], MAX_LEN, compact = False)
    with monkeypatch.context() as m:
        m.setattr(prompt_cache, "_idle_race_render", lambda: True)
        assert not r.client.cached(["a"], MAX_LEN)
    with prompt_cache.fresh_encodes():
        assert not r.client.cached(["a"], MAX_LEN)
    again[0].zero_()
    assert torch.equal(r.encode("a")[0], first[0][:1])
    assert r.client.cached(["ccc"], MAX_LEN)
    store.clear()
    assert not r.client.cached(["ccc"], MAX_LEN)


def test_compact_overflow_respects_budget_and_lru(rig, monkeypatch):
    r = rig()
    store = prompt_cache.cache_for(r.pipe)
    store.budget = 400
    r.batched(["a", "bb", "ccc", "dddd"])
    assert not r.client.cached(["a"], MAX_LEN)
    assert r.client.cached(["bb"], MAX_LEN)
    assert store.bytes <= 400
    assert r.client.cached(["ccc"], MAX_LEN) and r.client.cached(["dddd"], MAX_LEN)
    before = len(r.requests)
    r.batched(["a", "bb", "ccc", "dddd"])
    assert [msg["prompts"] for msg in r.requests[before:]] == [["a"]]
    assert r.client._hold == 0 and len(r.client._cache) == 2 and store.bytes <= 400


def test_promoting_a_cfg_positive_keeps_the_probed_negative(rig):
    r = rig()
    store = prompt_cache.cache_for(r.pipe)
    # Rows: a 224, bb 352, ccc 480 bytes. a + bb fit; bb + ccc do not.
    store.budget = 700
    first = r.batched(["a", "bb", "ccc", "dddd"])
    assert r.client.cached(["a"], MAX_LEN) and r.client.cached(["bb"], MAX_LEN)
    before = r.counts()
    out = r.encode("a", cfg = True, negative = "bb")
    assert r.counts() == before
    assert torch.equal(out[0], first[0][:1]) and torch.equal(out[2], first[0][1:2])
    assert r.client._hold == 0 and len(r.client._cache) == 2 and store.bytes <= 700


def test_duplicate_prompts_encode_once(rig):
    r = rig(with_prompt_cache = False)
    out = r.batched([PROMPTS[0], PROMPTS[1], PROMPTS[0]])
    assert r.requests[0]["prompts"] == PROMPTS[:2] and r.counts()["requests"] == 1
    assert torch.equal(out[0][0], out[0][2])


def test_one_clip_renders_send_the_request_they_always_sent(rig):
    r = rig()
    r.encode(PROMPTS[0])
    with video_batch.per_row_encode(r.pipe):
        r.encode([PROMPTS[1]])
    assert r.counts() == {"leases": 2, "onloads": 2, "requests": 2}
    assert all("rows" not in m for m in r.requests)
    assert [m["prompts"] for m in r.requests] == [[PROMPTS[0]], [PROMPTS[1]]]
    assert r.client.renders == 2


@pytest.mark.parametrize("env", [BATCH_ONE_LEASE_ENV, v25.ONE_LEASE_ENV])
def test_kill_switch_encodes_one_request_per_clip(rig, monkeypatch, env):
    monkeypatch.setenv(env, "0")
    r = rig()
    out = r.batched(PROMPTS)
    assert r.counts() == {"leases": 4, "onloads": 4, "requests": 4}
    assert all("rows" not in m for m in r.requests)
    monkeypatch.delenv(env)
    head = rig()
    out_head = head.batched(PROMPTS)
    assert torch.equal(out[0], out_head[0]) and torch.equal(out[1], out_head[1])


def test_a_worker_error_fails_the_render_and_returns_the_lease(rig, monkeypatch):
    r = rig(with_prompt_cache = False)

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(worker, "_forward_to_host", broken)
    with pytest.raises(v25.TextEncoderWorkerError, match = "boom"):
        r.batched(PROMPTS[:2])
    assert r.leases == r.restores == 1
    assert r.client._batch_render is None and r.client._hold == 0


def test_the_prompt_cache_answers_whether_it_holds_a_call(rig):
    r = rig()
    probe = r.pipe.encode_prompt.is_cached
    kw = dict(
        do_classifier_free_guidance = False, max_sequence_length = MAX_LEN, device = torch.device("cpu")
    )
    assert not probe(prompt = PROMPTS[0], **kw)
    r.encode(PROMPTS[0])
    assert probe(prompt = PROMPTS[0], negative_prompt = None, num_videos_per_prompt = 1, **kw)
    with prompt_cache.fresh_encodes():
        assert not probe(prompt = PROMPTS[0], negative_prompt = None, num_videos_per_prompt = 1, **kw)


def test_the_kill_switch_name():
    assert v25.BATCH_ONE_LEASE_ENV == BATCH_ONE_LEASE_ENV


def test_an_encoder_without_the_batch_pass_keeps_one_call_per_clip():
    seen = []

    def encode_prompt(
        prompt = None,
        negative_prompt = None,
        **kwargs,
    ):
        seen.append(prompt)
        return (torch.full((1, 2, 3), float(len(prompt))), None)

    wrapper = lambda *a, **k: encode_prompt(*a, **k)  # noqa: E731 -- an opaque wrapper is never looked behind
    wrapper.__wrapped__ = encode_prompt
    encode_prompt._unsloth_encode_rows = lambda rows: pytest.fail("looked behind an opaque wrapper")
    pipe = SimpleNamespace(encode_prompt = wrapper)
    with video_batch.per_row_encode(pipe):
        pipe.encode_prompt(prompt = ["ab", "abc"], negative_prompt = None)
    assert seen == ["ab", "abc"]


@pytest.mark.parametrize("indices", [(2, 0), (2, 0, 1, 2)])
def test_single_miss_does_not_evict_later_batch_hits(rig, indices):
    r = rig(with_prompt_cache = False)
    warm = [r.encode(p) for p in PROMPTS[:2]]
    before = r.counts()
    got = r.batched([PROMPTS[i] for i in indices])
    assert {k: r.counts()[k] - before[k] for k in before} == {
        "leases": 1,
        "onloads": 1,
        "requests": 1,
    }
    assert r.requests[-1]["prompts"] == [PROMPTS[2]] and "rows" not in r.requests[-1]
    assert r.client._hold == 0 and len(r.client._cache) == 2
    assert r.client.renders == 3 and r.leases == r.restores
    warm.append(rig(with_prompt_cache = False).encode(PROMPTS[2]))
    for k in (0, 1):
        assert torch.equal(got[k], torch.cat([warm[i][k] for i in indices]))


@pytest.mark.parametrize("size", [1, 4])
def test_low_shm_replies_preserve_solo_and_batch_rows(rig, monkeypatch, size):
    from multiprocessing.reduction import ForkingPickler

    if worker.sys.platform != "linux":
        pytest.skip(
            "the /dev/shm guard only runs on Linux, where torch shares CPU tensors via shm_open"
        )
    r = rig(with_prompt_cache = False)
    prompts = PROMPTS[:size]

    def render():
        return r.batched(prompts) if size > 1 else r.encode(prompts[0])

    fs = SimpleNamespace(f_frsize = 4096, f_bavail = 4 if size > 1 else 1)
    monkeypatch.setattr(
        worker,
        "os",
        SimpleNamespace(environ = worker.os.environ, statvfs = lambda path: fs),
    )
    messages = []
    put = r.client._resp.put

    def send(msg):
        messages.append(msg["type"])
        if msg["type"] == "conditioning_bytes" or "inline_rows" in msg:
            msg = ForkingPickler.loads(ForkingPickler.dumps(msg))
        put(msg)

    monkeypatch.setattr(r.client._resp, "put", send)
    monkeypatch.setenv("UNSLOTH_LTX25_SHM_GUARD", "0")
    expected = render()
    assert messages == ["embeds"]
    messages.clear()
    r.client._cache.clear()
    monkeypatch.delenv("UNSLOTH_LTX25_SHM_GUARD")
    got = render()
    assert messages == ["conditioning_bytes"] * (2 * size) + ["embeds"]
    for left, right in zip(expected, got):
        assert (left is right is None) or torch.equal(left, right)
    fs.f_bavail = 1024
    messages.clear()
    r.client._cache.clear()
    render()
    assert messages == ["embeds"]


def test_conditioning_chunks_skip_abandoned_reply_and_check_completeness():
    q = queue.Queue()
    client = SimpleNamespace(_resp = q)
    x = torch.arange(257 * 8192, dtype = torch.int32).to(torch.bfloat16).reshape(257, 8192)
    mask = torch.ones(1, 257, dtype = torch.long)

    def send(seq):
        worker._send_inline(q, {"id": seq, "type": "embeds"}, [(x, mask)])

    send(1)
    q.get()
    send(2)
    read = v25.Ltx25TextEncoderClient._get
    msg = read(client, None, "test", request_id = 2)
    assert msg["id"] == 2 and torch.equal(msg["embeds"], x) and torch.equal(msg["mask"], mask)
    send(3)
    q.get()
    with pytest.raises(v25.TextEncoderWorkerError, match = "Out-of-order"):
        read(client, None, "test", request_id = 3)
    send(4)
    q.put({"id": 5, "type": "embeds", "inline_rows": 0})
    with pytest.raises(v25.TextEncoderWorkerError, match = "Incomplete"):
        read(client, None, "test", request_id = 5)
    worker._send_inline(q, {"id": 6, "type": "embeds"}, [(x[:0], mask)])
    assert torch.equal(read(client, None, "test", request_id = 6)["embeds"], x[:0])
