# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""offload_layers on a packed GGUF load whose offloaded layers do not fit host RAM: the layers host RAM cannot hold go
to the disk tier while loading, their packed blocks served in place from the .gguf file (no copy in host RAM, no
spill), and they compute exactly what the all-in-RAM load computes. `UNSLOTH_GGUF_OFFLOAD_DISK=0` keeps the old
refusal: the offloaded layers must fit host RAM."""

import contextlib
import os

import numpy as np
import pytest
import torch

from tests.test_gguf_packed_offload_auto import (
    _blocks,
    _budget_for_some_swaps,
    _write_llama_gguf,
)
from unsloth.models import gguf_packed as gp


@pytest.fixture(autouse = True)
def _roomy_host(monkeypatch):
    # The runner's own free RAM must not decide placement here; see tests/_roomy_host.py.
    from tests._roomy_host import pin_roomy_host
    pin_roomy_host(monkeypatch)


_HIDDEN, _EXPERTS, _EXPERT_FFN, _LAYERS, _VOCAB = 256, 4, 256, 4, 512


def _write_moe_gguf(path):
    """A tiny qwen3moe GGUF, every tensor its own random bytes; gate and up experts share a type, so the load fuses
    them into one packed gate_up stack (per expert: gate's rows, then up's)."""
    gguf = pytest.importorskip("gguf")
    arch = "qwen3moe"
    writer = gguf.GGUFWriter(str(path), arch)
    for key, value in {
        "context_length": 256,
        "embedding_length": _HIDDEN,
        "block_count": _LAYERS,
        "feed_forward_length": 512,
        "expert_feed_forward_length": _EXPERT_FFN,
        "expert_count": _EXPERTS,
        "expert_used_count": 2,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": 128,
        "attention.value_length": 128,
    }.items():
        writer.add_uint32(f"{arch}.{key}", value)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])
    seed = [100]

    def quantized(
        name,
        rows,
        cols,
        type_name,
        n = 1,
    ):
        seed[0] += 1
        t = getattr(gguf.GGMLQuantizationType, type_name)
        block = _blocks(type_name, n * rows, cols, seed[0])
        writer.add_tensor(name, block.reshape(n, rows, -1) if n > 1 else block, raw_dtype = t)

    rng = np.random.default_rng(7)

    def norm(n):
        return (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    quantized("token_embd.weight", _VOCAB, _HIDDEN, "Q8_0")
    quantized("output.weight", _VOCAB, _HIDDEN, "Q8_0")
    writer.add_tensor("output_norm.weight", norm(_HIDDEN))
    for i in range(_LAYERS):
        p = f"blk.{i}."
        quantized(p + "attn_q.weight", 256, _HIDDEN, "Q8_0")
        quantized(p + "attn_k.weight", 128, _HIDDEN, "Q8_0")
        quantized(p + "attn_v.weight", 128, _HIDDEN, "Q8_0")
        quantized(p + "attn_output.weight", _HIDDEN, 256, "Q8_0")
        for leaf in ("attn_norm", "ffn_norm"):
            writer.add_tensor(p + leaf + ".weight", norm(_HIDDEN))
        for leaf in ("attn_q_norm", "attn_k_norm"):
            writer.add_tensor(p + leaf + ".weight", norm(128))
        writer.add_tensor(
            p + "ffn_gate_inp.weight",
            (0.05 * rng.standard_normal((_EXPERTS, _HIDDEN))).astype(np.float32),
        )
        quantized(p + "ffn_gate_exps.weight", _EXPERT_FFN, _HIDDEN, "Q4_0", _EXPERTS)
        quantized(p + "ffn_up_exps.weight", _EXPERT_FFN, _HIDDEN, "Q4_0", _EXPERTS)
        quantized(p + "ffn_down_exps.weight", _HIDDEN, _EXPERT_FFN, "Q8_0", _EXPERTS)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _needs_disk_tier():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(
            reason = f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}"
        )
    disk = pytest.importorskip("unsloth_zoo.block_swap_disk")
    pytest.importorskip("unsloth_zoo.block_swap")
    if disk.disk_tier_reason() is not None:
        pytest.skip(reason = f"no disk tier here: {disk.disk_tier_reason()}")
    return disk


@pytest.fixture(autouse = True)
def _disk_env(tmp_path, monkeypatch):
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    for key in (
        "UNSLOTH_OFFLOAD_DISK",
        "UNSLOTH_OFFLOAD_DISK_INPLACE",
        "UNSLOTH_GGUF_OFFLOAD_DISK",
        "UNSLOTH_OFFLOAD_HOST_LIMIT",
    ):
        monkeypatch.delenv(key, raising = False)
    try:
        from unsloth_zoo import block_swap_disk
    except ImportError:
        yield
        return
    block_swap_disk._SPILL[:] = []
    yield
    block_swap_disk._SPILL[:] = []


def _load(path, offload = None):
    """The packed load FastModel.from_pretrained(offload_layers = N) runs, on the CPU (the swap itself needs a GPU)."""
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.block_swap import load_layers_to_host

    folder, name = os.path.split(str(path))
    state = None
    with contextlib.ExitStack() as stack:
        stack.enter_context(gp.gguf_packed_load())
        if offload:
            stack.enter_context(gp.gguf_packed_offload_disk(True))
            state = stack.enter_context(load_layers_to_host(offload, placement = "spread"))
        model = AutoModelForCausalLM.from_pretrained(
            folder,
            gguf_file = name,
            dtype = torch.bfloat16,
            attn_implementation = "sdpa",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    return model, state


def _disk_params(model):
    return [
        (n, p) for n, p in model.named_parameters() if getattr(p, "_unsloth_disk", None) is not None
    ]


def _fetch_from_disk(model):
    """What a block swap fetch does to a disk layer, on the host: read each weight from where its DiskRef points."""
    from unsloth_zoo import block_swap_disk as disk

    read = 0
    for _, p in _disk_params(model):
        ref = disk.disk_ref(p)
        assert ref is not None and tuple(p.shape) == ref.shape
        buf, owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
        p.data = buf.view(ref.dtype).view(ref.shape).clone()
        del owner
        read += ref.nbytes
    return read


def _source_bytes(store, offset, nbytes):
    """{store kind: bytes} serving region bytes [offset, offset + nbytes)."""
    out = {}
    for v, m, src, _ in store.ext:
        lo, hi = max(v, offset), min(v + m, offset + nbytes)
        if lo < hi:
            kind = "gguf" if type(src).__name__ == "_CkptFile" else "spill"
            out[kind] = out.get(kind, 0) + hi - lo
    return out


def _train_step(model, targets):
    import peft

    torch.manual_seed(3407)
    model = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, target_modules = targets, init_lora_weights = False)
    )
    ids = torch.randint(0, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(0))
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads.values())
    return loss.detach(), grads


_ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]


@pytest.mark.parametrize("kind", ["moe", "llama"])
def test_layers_host_ram_cannot_hold_are_read_in_place_and_train_identically(
    tmp_path, monkeypatch, kind
):
    disk = _needs_disk_tier()
    path = tmp_path / "m.gguf"
    if kind == "moe":
        _write_moe_gguf(path)
        layers, swapped, targets = _LAYERS, 2, _ATTENTION
    else:
        _write_llama_gguf(path)
        layers, swapped, targets = 8, 3, _ATTENTION + ["gate_proj", "up_proj", "down_proj"]
    reference, _ = _load(path)
    assert not _disk_params(reference)

    # Host RAM holds none of the offloaded layers.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "64KB")
    model, state = _load(path, offload = swapped)
    assert sorted(state.disk) == sorted(state.indices) and len(state.indices) == swapped
    message = gp.gguf_offload_placement_message(state)
    assert f"{layers - swapped} of {layers} decoder layers on the GPU" in message
    assert f"{swapped} on disk" in message
    on_disk = _disk_params(model)
    prefixes = tuple(f"model.layers.{i}." for i in state.indices)
    assert on_disk and all(n.startswith(prefixes) for n, _ in on_disk)
    packed = 0
    for name, p in on_disk:
        ref = p._unsloth_disk
        assert isinstance(ref.store, disk.CheckpointRegion)
        assert p.untyped_storage().nbytes() <= p.element_size()  # a placeholder, nothing resident
        if p.dtype != torch.uint8:
            continue
        sources = _source_bytes(ref.store, ref.offset, ref.nbytes)
        # The llama load permutes q / k rows for RoPE, so those two are spilled; every other packed weight,
        # the fused gate_up expert stacks included, is the file's own bytes.
        if kind == "llama" and name.endswith(("q_proj.weight_packed", "k_proj.weight_packed")):
            assert sources == {"spill": ref.nbytes}, (name, sources)
        else:
            assert sources == {"gguf": ref.nbytes}, (name, sources)
            packed += ref.nbytes
    assert packed > 0
    if kind == "moe":
        names = {n for n, _ in on_disk}
        assert any(n.endswith("experts.gate_up_proj") for n in names)
        assert any(type(p).__name__ == "GgufExpertParam" for _, p in on_disk)
    # Norms stay in host RAM beside their disk layer.
    for i in state.indices:
        for n, p in model.model.layers[i].named_parameters():
            if p.dim() == 1:
                assert (
                    getattr(p, "_unsloth_disk", None) is None and p.untyped_storage().nbytes() > 4
                ), n

    assert _fetch_from_disk(model) > packed
    want = dict(reference.named_parameters())
    for n, p in model.named_parameters():
        assert torch.equal(p.data, want[n].data), n

    loss_ram, grads_ram = _train_step(reference, targets)
    loss_disk, grads_disk = _train_step(model, targets)
    assert torch.equal(loss_ram, loss_disk)
    assert grads_ram.keys() == grads_disk.keys()
    for n in grads_ram:
        assert torch.equal(grads_ram[n], grads_disk[n]), n


def _count_disk_objects(monkeypatch, disk):
    """Counts every spill file, striped spill and checkpoint reader (the in-place .gguf / O_DIRECT reader) made."""
    made = {"spill": 0, "striped": 0, "reader": 0, "index": 0}
    for cls, key in (
        (disk.SpillFile, "spill"),
        (disk.StripedSpill, "striped"),
        (disk.CheckpointIndex, "index"),
        (disk._CkptFile, "reader"),
    ):
        original = cls.__init__

        def init(
            self,
            *args,
            _original = original,
            _key = key,
            **kwargs,
        ):
            made[_key] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", init)
    return made


@pytest.mark.parametrize("cap", [None, "1GB"])
def test_everything_in_host_ram_leaves_the_disk_tier_unused(tmp_path, monkeypatch, cap):
    # The SSD tier only takes what host RAM cannot: with room for every offloaded layer, no spill file, no
    # in-place .gguf reader and no disk layer exist, whatever UNSLOTH_OFFLOAD_HOST_LIMIT says above the need.
    disk = _needs_disk_tier()
    path = tmp_path / "m.gguf"
    _write_moe_gguf(path)
    if cap is not None:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", cap)
    made = _count_disk_objects(monkeypatch, disk)
    model, state = _load(path, offload = 2)
    assert (
        not state.disk and sorted(state.done) == sorted(state.indices) and len(state.indices) == 2
    )
    assert gp.gguf_offload_placement_message(state) is None
    assert not _disk_params(model)
    assert made == {"spill": 0, "striped": 0, "reader": 0, "index": 0}
    assert disk.live_spill() is None
    assert not os.listdir(os.environ["UNSLOTH_OFFLOAD_DISK_DIR"])
    for i in state.indices:
        assert all(
            p.device.type == "cpu" and p.untyped_storage().nbytes() >= p.nbytes
            for p in model.model.layers[i].parameters()
        )


def test_only_the_layers_host_ram_cannot_hold_go_to_disk(tmp_path, monkeypatch):
    # GPU first, then host RAM, then disk: under a cap too small for the six offloaded layers, host RAM keeps as many
    # as fit beside the disk tier's staging ring (two slots and one layer), in load order, and only the rest go to disk.
    disk = _needs_disk_tier()
    path = tmp_path / "m.gguf"
    _write_llama_gguf(path)
    _, roomy = _load(path, offload = 6)
    assert not roomy.disk
    size = max(roomy.done_bytes)
    cap = int(5.6 * size)
    assert 6 * size > cap
    headroom = 2 * disk.staging_slot_bytes(size) + size
    fit = max(m for m in range(7) if m * size + headroom <= cap)
    assert 1 <= fit < 6
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", str(cap))
    model, state = _load(path, offload = 6)
    ram = [i for i in state.indices if i not in state.disk]
    assert len(ram) == fit and len(state.disk) == 6 - fit, (fit, ram, state.disk)
    assert max(ram) < min(state.disk)
    for i in ram:
        assert not any(
            getattr(p, "_unsloth_disk", None) is not None
            for p in model.model.layers[i].parameters()
        )
    for i in state.disk:
        assert any(
            getattr(p, "_unsloth_disk", None) is not None
            for p in model.model.layers[i].parameters()
        )
    message = gp.gguf_offload_placement_message(state)
    assert (
        f"2 of 8 decoder layers on the GPU, {fit} in host RAM" in message
        and f"{6 - fit} on disk" in message
    )


@pytest.mark.parametrize("switch", ["UNSLOTH_GGUF_OFFLOAD_DISK", "UNSLOTH_OFFLOAD_DISK"])
def test_the_kill_switches_keep_the_host_ram_refusal(tmp_path, monkeypatch, switch):
    _needs_disk_tier()
    path = tmp_path / "m.gguf"
    _write_moe_gguf(path)
    monkeypatch.setenv(switch, "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "64KB")
    assert gp.gguf_packed_disk_reason() == f"{switch}=0"
    with pytest.raises(ValueError, match = "UNSLOTH_OFFLOAD_HOST_LIMIT"):
        _load(path, offload = 2)
    assert os.environ.get("UNSLOTH_OFFLOAD_DISK") == (
        "0" if switch == "UNSLOTH_OFFLOAD_DISK" else None
    )


def test_a_weight_the_load_makes_dense_keeps_the_load_off_the_disk_tier(tmp_path, monkeypatch):
    # A 2-D weight with a GGUF scale is dequantized after the load: its bytes must be in memory then.
    _needs_disk_tier()
    path = tmp_path / "scaled.gguf"
    _write_llama_gguf(path, scaled = ("attn_q",))
    reason = gp.gguf_packed_disk_reason([str(path)])
    assert reason is not None and "blk.0.attn_q.weight" in reason
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "64KB")
    with pytest.raises(ValueError, match = "UNSLOTH_OFFLOAD_HOST_LIMIT"):
        _load(path, offload = 3)
    assert "UNSLOTH_OFFLOAD_DISK" not in os.environ


def test_auto_plans_layers_host_ram_cannot_hold_onto_the_disk_tier(tmp_path, monkeypatch):
    _needs_disk_tier()
    block_swap = pytest.importorskip("unsloth_zoo.block_swap")
    from transformers import AutoConfig
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap

    _write_llama_gguf(tmp_path / "tiny.gguf")
    config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")
    monkeypatch.setattr(block_swap, "host_offload_budget_bytes", lambda: 12345)

    def plan(kwargs, budget):
        return plan_block_swap(
            str(tmp_path),
            max_memory = {0: budget},
            seq_len = 64,
            reserve_bytes = 0,
            placement = "spread",
            **kwargs,
        )

    kwargs = gp.gguf_packed_block_swap_plan_kwargs(
        str(tmp_path), "tiny.gguf", config, torch.bfloat16
    )
    # 12345 bytes of host RAM hold no layer: the disk tier takes them, so the plan is not capped by host RAM.
    assert "max_host_bytes" not in kwargs
    budget = _budget_for_some_swaps(kwargs)
    assert 2 <= plan(kwargs, budget).layers <= 5

    monkeypatch.setenv("UNSLOTH_GGUF_OFFLOAD_DISK", "0")
    kwargs = gp.gguf_packed_block_swap_plan_kwargs(
        str(tmp_path), "tiny.gguf", config, torch.bfloat16
    )
    assert kwargs["max_host_bytes"] == 12345
    with pytest.raises(DeviceMapInfeasible, match = "host RAM is available"):
        plan(kwargs, budget)
