# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 text encode on a host a little short of the whole owned copy: the part that fits above the floor is owned,
the rest stays mapped, later encodes own more once room appears, outputs stay bit-identical."""

import queue
import sys
from types import SimpleNamespace

import pytest
import torch

from core.inference import diffusion_memory as dm
from core.inference import diffusion_te_embed_host as eh
from core.inference import video_ltx25_te_worker as worker

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "file mappings via /proc/self/maps"
)
MIB = 1 << 20
OWN_PARTIAL_ENV = "UNSLOTH_LTX25_TE_OWN_PARTIAL"
WIDTH = 512  # one float32 512 x 512 projection = 1 MiB


class _Encoder(torch.nn.Module):
    def __init__(self, table, projs):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding.from_pretrained(table, freeze = True)
        self.projs = torch.nn.ModuleList(torch.nn.Linear(WIDTH, WIDTH, bias = False) for _ in projs)
        for linear, weight in zip(self.projs, projs):
            linear.weight = torch.nn.Parameter(weight, requires_grad = False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, ids):
        h = self.embed_tokens(ids)
        for linear in self.projs:
            h = torch.tanh(linear(h))
        return h


class _FakeTokenizer:
    padding_side = "right"
    pad_token = "<pad>"

    def __call__(self, prompts, **kwargs):
        n = kwargs["max_length"]
        return SimpleNamespace(
            input_ids = torch.ones(len(prompts), n, dtype = torch.long),
            attention_mask = torch.ones(len(prompts), n, dtype = torch.long),
        )


def _stack_model(width = 8, layers = 4):
    """Miniature Gemma 4 layout (as in test_video_ltx25): a buffer, a vision tower and a tied lm_head."""

    class StackModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(32, width)
            language.layers = torch.nn.ModuleList(
                torch.nn.Linear(width, width) for _ in range(layers)
            )
            language.norm = torch.nn.LayerNorm(width)
            language.register_buffer("scale", torch.tensor(0.5))
            inner = torch.nn.Module()
            inner.language_model = language
            inner.vision_tower = torch.nn.Linear(width, width)
            self.model = inner
            self.lm_head = torch.nn.Linear(width, 32, bias = False)
            self.lm_head.weight = language.embed_tokens.weight
            self.dtype = torch.float32
            self.layer_devices = []

        def forward(
            self,
            input_ids,
            attention_mask,
            output_hidden_states,
            use_cache = None,
        ):
            language = self.model.language_model
            h = language.embed_tokens(input_ids) * language.scale
            states = [h]
            for layer in language.layers:
                h = torch.tanh(layer(h)) * attention_mask[..., None]
                states.append(h)
            states[-1] = language.norm(h)
            self.lm_head(h)
            return SimpleNamespace(hidden_states = tuple(states))

    return StackModel().eval()


def _mapped_encoder(tmp_path, n = 4):
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.manual_seed(0)
    tensors = {"table": torch.randn(64, WIDTH)}
    tensors.update({f"p{i}": torch.randn(WIDTH, WIDTH) / WIDTH**0.5 for i in range(n)})
    path = tmp_path / "enc.safetensors"
    save_file(tensors, str(path))
    handle = safe_open(str(path), framework = "pt", device = "cpu")
    model = _Encoder(handle.get_tensor("table"), [handle.get_tensor(f"p{i}") for i in range(n)])
    assert eh.keep_on_host(model)  # the table stays the checkpoint's view, as in the worker
    assert all(eh.file_mapped(p.weight.data) for p in model.projs)
    return model


def _host(
    monkeypatch,
    available_mib,
    floor_mib = 4,
    total_mib = 1,
):
    # A 1 MiB "host" keeps the 15% share under the floor unless a test sets total_mib.
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: int(available_mib))
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: int(total_mib))
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: int(available_mib))
    monkeypatch.setattr(dm, "_PIN_RESERVE_MIN_BYTES", floor_mib * MIB)
    monkeypatch.setattr(worker, "_OWN_PARTIAL_MIN_BYTES", MIB, raising = False)


def _mapped_count(model):
    return sum(eh.file_mapped(p.weight.data) for p in model.projs)


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(eh.EMBED_HOST_ENV, raising = False)
    monkeypatch.delenv(OWN_PARTIAL_ENV, raising = False)


@linux_only
def test_a_short_host_owns_what_fits_above_the_floor(tmp_path, monkeypatch):
    model = _mapped_encoder(tmp_path)
    ids = torch.tensor([[3, 2, 1, 7]])
    with torch.inference_mode():
        ref = model(ids).clone()
    # 4 MiB of projections to own, 4 MiB floor, 6.5 MiB available: 2.5 MiB of room, two projections.
    _host(monkeypatch, 6.5)
    assert not worker._own_host_copy(model)
    assert _mapped_count(model) == 2
    assert worker._owned_bytes(model) == 2 * MIB
    assert eh.file_mapped(model.embed_tokens.weight.data)
    with torch.inference_mode():
        assert torch.equal(model(ids), ref)

    # Room appears (e.g. the server released a pin): the next encode owns the rest, nothing owned twice.
    owned_ptrs = [p.weight.data_ptr() for p in model.projs if not eh.file_mapped(p.weight.data)]
    _host(monkeypatch, 64)
    assert worker._own_host_copy(model)
    assert _mapped_count(model) == 0
    assert worker._owned_bytes(model) == 4 * MIB
    assert all(ptr in {p.weight.data_ptr() for p in model.projs} for ptr in owned_ptrs)
    assert eh.file_mapped(model.embed_tokens.weight.data)
    with torch.inference_mode():
        assert torch.equal(model(ids), ref)
    assert worker._own_host_copy(model)  # already owned: no further copy


HEAVY_MIB = 20  # server anonymous RSS at half of the 40 MiB host below: a baked LoRA's host weights
LIGHT_MIB = 2


@linux_only
def test_a_partial_copy_next_to_an_anon_heavy_server_keeps_the_full_pin_reserve(
    tmp_path, monkeypatch
):
    """Next to a server whose memory is mostly anonymous (a baked LoRA), a short host's partial copy stops at the 15% pin
    reserve, not the bare floor: that memory cannot be evicted and keeps growing after this budget is read (L4: the
    floor-only copy took MemAvailable from 22.8 to 0.9 GiB and the host OOM killer stopped the render)."""
    model = _mapped_encoder(tmp_path)
    ids = torch.tensor([[3, 2, 1, 7]])
    with torch.inference_mode():
        ref = model(ids).clone()
    # 40 MiB host: 6 MiB reserve (15%) over a 4 MiB floor. 7.5 MiB available: 1.5 MiB of room, one projection.
    _host(monkeypatch, 7.5, total_mib = 40)
    assert not worker._own_host_copy(model, server_anon_mib = HEAVY_MIB)
    assert worker._owned_bytes(model) == 1 * MIB
    assert _mapped_count(model) == 3
    with torch.inference_mode():
        assert torch.equal(model(ids), ref)


@linux_only
@pytest.mark.parametrize("server_anon_mib", [LIGHT_MIB, None])
def test_a_partial_copy_next_to_a_light_or_unknown_server_keeps_the_floor(
    tmp_path, monkeypatch, server_anon_mib
):
    """No LoRA bake: the server's pages are file-backed, so the partial copy keeps its floor-only room (as on main)."""
    model = _mapped_encoder(tmp_path)
    _host(monkeypatch, 7.5, total_mib = 40)  # 3 MiB above the floor: three projections
    assert not worker._own_host_copy(model, server_anon_mib = server_anon_mib)
    assert worker._owned_bytes(model) == 3 * MIB
    assert _mapped_count(model) == 1


@linux_only
def test_room_under_the_pin_reserve_owns_nothing_next_to_an_anon_heavy_server(
    tmp_path, monkeypatch
):
    model = _mapped_encoder(tmp_path)
    _host(monkeypatch, 6.5, total_mib = 40)  # 2.5 MiB above the floor, 0.5 MiB above the reserve
    assert not worker._own_host_copy(model, server_anon_mib = HEAVY_MIB)
    assert _mapped_count(model) == 4


@linux_only
def test_whole_copy_still_needs_only_the_floor(tmp_path, monkeypatch):
    model = _mapped_encoder(tmp_path)
    _host(
        monkeypatch, 8.5, total_mib = 40
    )  # the whole 4 MiB fits above the 4 MiB floor, under the reserve
    assert worker._own_host_copy(model, server_anon_mib = HEAVY_MIB)
    assert _mapped_count(model) == 0


def test_encode_request_carries_the_server_anon_rss_to_the_worker(monkeypatch):
    """The server sends its anonymous RSS with each encode; the worker keeps it for its host copy."""
    from core.inference import video_ltx25 as v25

    if sys.platform.startswith("linux"):
        assert isinstance(v25._server_anon_mib(), int)
    seen = []
    model = SimpleNamespace(
        config = SimpleNamespace(
            model_type = "gemma4_unified", text_config = SimpleNamespace(hidden_size = 4)
        )
    )
    monkeypatch.setattr(worker, "_SERVER_ANON_MIB", [None])
    monkeypatch.setattr(worker, "_activate_sidecar", lambda venv: None)
    monkeypatch.setattr(worker, "_load", lambda config: ("tok", model))

    def encode_on(
        tok,
        m,
        config,
        prompts,
        n,
        server_reserved_mib = None,
    ):
        seen.append(worker._SERVER_ANON_MIB[0])
        return torch.ones(len(prompts), n, 8), torch.ones(len(prompts), n), "cpu"

    monkeypatch.setattr(worker, "_encode_on", encode_on)
    cmd, resp = queue.Queue(), queue.Queue()
    cmd.put(
        {
            "type": "encode",
            "id": 1,
            "prompts": ["a"],
            "max_sequence_length": 5,
            "server_anon_mib": 12345,
        }
    )
    cmd.put({"type": "encode", "id": 2, "prompts": ["b"], "max_sequence_length": 5})
    cmd.put({"type": "shutdown"})
    worker.run_text_encoder_worker(cmd_queue = cmd, resp_queue = resp, config = {"venv_dir": "/x"})
    assert seen == [12345, None]


@linux_only
def test_the_host_copy_reads_the_last_server_anon_rss(tmp_path, monkeypatch):
    model = _mapped_encoder(tmp_path)
    _host(monkeypatch, 7.5, total_mib = 40)
    monkeypatch.setattr(worker, "_SERVER_ANON_MIB", [HEAVY_MIB])
    assert not worker._own_host_copy(model)
    assert worker._owned_bytes(model) == 1 * MIB


@linux_only
def test_kill_switch_keeps_the_whole_mapping(tmp_path, monkeypatch):
    model = _mapped_encoder(tmp_path)
    _host(monkeypatch, 6.5)
    monkeypatch.setenv(OWN_PARTIAL_ENV, "0")
    assert not worker._own_host_copy(model)
    assert _mapped_count(model) == 4
    assert worker._owned_bytes(model) == 0


@linux_only
def test_room_below_the_minimum_owns_nothing(tmp_path, monkeypatch):
    model = _mapped_encoder(tmp_path)
    _host(monkeypatch, 4.5)  # 0.5 MiB above the floor, under the 1 MiB minimum
    assert not worker._own_host_copy(model)
    assert _mapped_count(model) == 4


@linux_only
def test_whole_copy_that_fits_is_unchanged(tmp_path, monkeypatch):
    model = _mapped_encoder(tmp_path)
    _host(monkeypatch, 8.5)
    assert worker._own_host_copy(model)
    assert _mapped_count(model) == 0
    assert worker._owned_bytes(model) == 4 * MIB


def test_host_room_matches_host_fits(monkeypatch):
    _host(monkeypatch, 4096 + 300, floor_mib = 4096)
    room = worker._host_room_bytes(floor_only = True, widened_bytes = 10 * MIB)
    assert room == 280 * MIB
    fits = [torch.empty(room, dtype = torch.uint8, device = "meta")]
    over = [torch.empty(room + 1, dtype = torch.uint8, device = "meta")]
    assert worker._host_fits(fits, copies = 1, floor_only = True, widened_bytes = 10 * MIB)
    assert not worker._host_fits(over, copies = 1, floor_only = True, widened_bytes = 10 * MIB)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: None)
    assert worker._host_room_bytes(floor_only = True) is None


def test_card_encode_owns_part_then_the_rest_and_reports_it(monkeypatch):
    """Through the worker's encode path: the first encode on a short host owns part of the copy (reported in
    owned_host_mib), a later encode with room owns the rest; embeddings identical across all three encodes."""
    model = _stack_model(width = 512, layers = 4)  # 1 MiB float32 per layer
    params = {id(p): p.data_ptr() for p in model.parameters()}
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu:0", None))
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    # 2 MiB of room above a 1 MiB floor: part of the ~5.1 MiB of host weights. Owned copies use up available RAM.
    _host(monkeypatch, 3, floor_mib = 1)
    moved_bytes = lambda: sum(  # noqa: E731
        p.numel() * p.element_size() for p in model.parameters() if p.data_ptr() != params[id(p)]
    )
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: int(3 - moved_bytes() / MIB))
    monkeypatch.setattr(worker, "_OWN_PARTIAL_MIN_BYTES", 1024, raising = False)
    config = {"device": "cuda:0", "resident": False}
    first, _mask, _dev = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    moved = sum(p.data_ptr() != params[id(p)] for p in model.parameters())
    assert 0 < moved < len(params)
    assert config["_owned_host"] is False
    partial = config.get("_owned_host_bytes")
    assert 0 < partial < sum(p.numel() * p.element_size() for p in model.parameters())

    second, _mask, _dev = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert config["_owned_host"] is False and config["_owned_host_bytes"] == partial

    _host(monkeypatch, 64, floor_mib = 1)
    third, _mask, _dev = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert config["_owned_host"] is True
    assert all(p.data_ptr() != params[id(p)] for p in model.parameters())
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight
    assert torch.equal(first, second) and torch.equal(first, third)
