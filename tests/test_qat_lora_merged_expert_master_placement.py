# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None or importlib.util.find_spec("peft") is None,
    reason = "require torchao and peft",
)

STACKS = ("gate_up_proj", "down_proj")


def _gpt_oss(layers = 1):
    import transformers

    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = layers,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, num_local_experts = 4,
        num_experts_per_tok = 2, layer_types = ["full_attention"] * layers,
    )  # fmt: skip
    return transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.float32)


def _merged_model(
    monkeypatch,
    mode,
    layers = 1,
):
    import peft
    from unsloth.models._utils import _prepare_model_for_qat

    print("unsloth from", importlib.util.find_spec("unsloth").origin)
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", mode)
    cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )  # fmt: skip
    model = peft.get_peft_model(_gpt_oss(layers), cfg)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return _prepare_model_for_qat(model, "int4", lora_merged = True)


def _experts(model):
    return [m for m in model.modules() if type(m).__name__ == "GptOssExperts"]


def _states(model):
    from unsloth.models._qat_lora_merged_experts import _PLAN
    return [st for e in _experts(model) for st in e.__dict__[_PLAN].values()]


def _train(
    model,
    steps = 3,
    micro = 2,
):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr = 0.5)
    g = torch.Generator().manual_seed(5)
    out = []
    for _ in range(steps):
        for _ in range(micro):
            ids = torch.randint(0, 256, (2, 8), generator = g)
            loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            out.append([loss.detach().clone()] + [p.grad.clone() for p in params])
        opt.step()
        opt.zero_grad()
    return out


def _export_stacks(model):
    from unsloth.models._qat_lora_merged_experts import MERGED_WEIGHT_HOOK, release_export_cache

    out = []
    for e in _experts(model):
        hook = e.__dict__[MERGED_WEIGHT_HOOK]
        for name in STACKS:
            st = (e.__dict__["_unsloth_qat_lora_merged_stacks"])[name]
            out.append(hook._stack(st).clone())
            release_export_cache()
    return out


def test_a_host_master_trains_saves_and_exports_like_one_beside_the_stack(monkeypatch):
    device = _merged_model(monkeypatch, "device")
    host = _merged_model(monkeypatch, "host")
    for st in _states(device):
        assert not st.master_on_host()
    for st in _states(host):
        assert st.master_on_host()
    for e in _experts(host):
        assert not any("qat_master" in n for n, _ in e.named_buffers())
    got, want = _train(host), _train(device)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert all(torch.equal(a, b) for a, b in zip(g, w))
    for a, b in zip(_states(host), _states(device)):
        assert torch.equal(a.master, b.master)
        assert torch.equal(a.owner._parameters[a.attr], b.owner._parameters[b.attr])
    sd_host, sd_device = host.state_dict(), device.state_dict()
    assert sd_host.keys() == sd_device.keys()
    assert all(torch.equal(sd_host[k], sd_device[k]) for k in sd_device)
    for a, b in zip(_export_stacks(host), _export_stacks(device)):
        assert torch.equal(a, b)
    new = {k: (v * 1.5 if k.endswith(STACKS) else v) for k, v in sd_host.items()}
    host.load_state_dict(new)
    for st in _states(host):
        assert st.master_on_host()
        key = [k for k in new if k.endswith("." + st.attr)][0]
        assert torch.equal(st.master, new[key])


def test_a_host_master_follows_a_dtype_conversion_like_a_buffer_master(monkeypatch):
    device = _merged_model(monkeypatch, "device").to(torch.bfloat16)
    host = _merged_model(monkeypatch, "host").to(torch.bfloat16)
    got, want = _train(host, steps = 2, micro = 1), _train(device, steps = 2, micro = 1)
    for g, w in zip(got, want):
        assert all(torch.equal(a, b) for a, b in zip(g, w))
    for a, b in zip(_states(host), _states(device)):
        assert a.master_on_host() and a.master.dtype == torch.bfloat16
        assert torch.equal(a.master, b.master)
        assert torch.equal(a.owner._parameters[a.attr], b.owner._parameters[b.attr])


def test_a_dtype_conversion_seen_first_under_inference_mode_still_trains_and_loads(monkeypatch):
    model = _merged_model(monkeypatch, "host").to(torch.bfloat16)
    with torch.inference_mode():
        model(input_ids = torch.randint(0, 256, (1, 8)))
    for st in _states(model):
        assert st.master.dtype == torch.bfloat16 and not st.master.is_inference()
    _train(model, steps = 2, micro = 1)
    model.load_state_dict(model.state_dict())


def test_a_dtype_conversion_reaches_merge_and_save_without_a_forward(monkeypatch):
    device = _merged_model(monkeypatch, "device").to(torch.bfloat16)
    host = _merged_model(monkeypatch, "host").to(torch.bfloat16)
    sd_host, sd_device = host.state_dict(), device.state_dict()
    assert all(
        sd_host[k].dtype == sd_device[k].dtype and torch.equal(sd_host[k], sd_device[k])
        for k in sd_device
    )
    host.merge_adapter()
    device.merge_adapter()
    for a, b in zip(_states(host), _states(device)):
        got, want = a.owner._parameters[a.attr], b.owner._parameters[b.attr]
        assert got.dtype == torch.bfloat16 and torch.equal(got, want)


def test_auto_keeps_the_master_of_a_stack_in_host_memory_there(monkeypatch):
    model = _merged_model(monkeypatch, "auto")
    for st in _states(model):
        assert st.master_on_host()


def test_unknown_modes_are_refused(monkeypatch):
    from unsloth.models._qat_lora_merged_experts import master_mode
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "gpu")
    with pytest.raises(ValueError, match = "UNSLOTH_QAT_LORA_MASTER"):
        master_mode()


class _Fence:
    def wait_stream(self, stream):
        pass

    def wait_event(self, event):
        pass

    def record(self, stream = None):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


@pytest.fixture
def cpu_streams(monkeypatch):
    bs = pytest.importorskip("unsloth_zoo.block_swap")
    print("unsloth_zoo.block_swap from", bs.__file__)
    monkeypatch.setattr(bs, "_TIMING", False, raising = False)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Fence())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Fence())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    return bs


def _swap(
    bs,
    layers,
    slots = 2,
):
    cpu = torch.device("cpu")
    sw = bs.BlockSwap.__new__(bs.BlockSwap)
    sw.blocks, sw.indices = [], list(range(len(layers)))
    sw.pos = {i: i for i in sw.indices}
    sw.depth, sw._grew = 1, False
    sw._input_hooked, sw._forward_task = [False] * len(layers), [-1] * len(layers)
    sw.handles, sw.streams = [], {}
    for i, layer in enumerate(layers):
        block = bs._Block(layer, {cpu: _Fence()}, cpu)
        block.pack({cpu: torch.empty(block.sizes[cpu], dtype = torch.uint8)})
        sw.blocks.append(block)
        sw.handles.append(layer.register_forward_pre_hook(sw._pre(i), with_kwargs = True))
        sw.handles.append(layer.register_forward_hook(sw._post(i)))
    key = sw.blocks[0].sig
    sw.free = {key: [sw._new_slot(key) for _ in range(slots)]}
    for block in sw.blocks:
        sw._release(block)
    sw._arm(forward = True)
    bs._LIVE_SWAPS.add(sw)
    return sw


def _layers(model):
    return model.base_model.model.model.layers


def _adopts(bs):
    return callable(getattr(bs.BlockSwap, "_rekey", None))


def test_swapped_stacks_take_their_master_to_host_memory_and_train_unchanged(
    monkeypatch, cpu_streams
):
    from unsloth.models._qat_lora_merged_experts import place_masters_for_offload

    bs = cpu_streams
    if not _adopts(bs):
        pytest.skip(
            "this unsloth_zoo's BlockSwap does not adopt rebound weights (the refusal test covers it)"
        )
    want = _train(_merged_model(monkeypatch, "device", layers = 2))
    # Prepared with the master beside the stack (as on a GPU); auto lets the swap move it.
    model = _merged_model(monkeypatch, "device", layers = 2)
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "auto")
    sw = _swap(bs, _layers(model))
    try:
        place_masters_for_offload(model)
        for st in _states(model):
            assert st.master_on_host()
        got = _train(model)
        for g, w in zip(got, want):
            assert all(torch.equal(a, b) for a, b in zip(g, w))
        with torch.no_grad():
            model(input_ids = torch.randint(0, 256, (1, 4)))
        for b in sw.blocks:  # releasing a block adopts its rebound stack
            sw._release(b)
        for st in _states(model):
            p = st.owner._parameters[st.attr]
            (b,) = [b for b in sw.blocks if id(p) in b.index]
            k = b.index[id(p)]
            assert b.params[k] is p
            assert torch.equal(b.host[k], st.quantized("default", residual = True))
    finally:
        sw.handles and [h.remove() for h in sw.handles]
        bs._LIVE_SWAPS.discard(sw)


@pytest.mark.parametrize("prepared", ["device", "host"])
def test_a_swap_that_cannot_adopt_the_refreshed_stack_is_refused(
    monkeypatch, cpu_streams, prepared
):
    from unsloth.models._qat_lora_merged_experts import place_masters_for_offload

    from unsloth.models import _qat_lora_merged_experts as E

    bs = cpu_streams
    if _adopts(bs):
        monkeypatch.setattr(E, "_swap_adopts_rebinds", lambda swap: False)
    model = _merged_model(monkeypatch, prepared, layers = 2)
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "auto")
    sw = _swap(bs, _layers(model))
    try:
        with pytest.raises(ValueError, match = "cannot adopt the new stack"):
            place_masters_for_offload(model)
        with pytest.raises(ValueError, match = "cannot adopt the new stack"):
            _train(model, steps = 2, micro = 1)
    finally:
        [h.remove() for h in sw.handles]
        bs._LIVE_SWAPS.discard(sw)


def test_an_unsloth_zoo_without_swapped_blocks_of_is_refused_at_install(monkeypatch, cpu_streams):
    from unsloth.models import _qat_lora_merged_experts as E

    bs = cpu_streams
    monkeypatch.delattr(bs, "_swapped_blocks_of", raising = False)
    monkeypatch.setattr(E, "_swap_adopts_rebinds", lambda swap: False)
    model = _merged_model(monkeypatch, "device", layers = 2)
    sw = _swap(bs, _layers(model))
    try:
        assert all(E._swaps_of(st.owner._parameters[st.attr]) == [sw] for st in _states(model))
        place_masters_for_offload = E.place_masters_for_offload
        with pytest.raises(ValueError, match = "cannot adopt the new stack"):
            place_masters_for_offload(model)
    finally:
        [h.remove() for h in sw.handles]
        bs._LIVE_SWAPS.discard(sw)


def test_device_mode_keeps_swapped_masters_beside_the_stack(monkeypatch, cpu_streams):
    from unsloth.models._qat_lora_merged_experts import place_masters_for_offload

    bs = cpu_streams
    if not _adopts(bs):
        pytest.skip("this unsloth_zoo's BlockSwap does not adopt rebound weights")
    model = _merged_model(monkeypatch, "device", layers = 2)
    sw = _swap(bs, _layers(model))
    try:
        place_masters_for_offload(model)
        for st in _states(model):
            assert not st.master_on_host()
    finally:
        [h.remove() for h in sw.handles]
        bs._LIVE_SWAPS.discard(sw)


def test_a_host_copy_ignores_an_ambient_default_device():
    from unsloth.models._qat_lora_merged_experts import _host_copy
    with torch.device("meta"):
        host = _host_copy(torch.ones(2, 3, device = "cpu"))
    assert host.device.type == "cpu" and torch.equal(host, torch.ones(2, 3))


GiB = 1 << 30


def _gpu_stack(nbytes, device = ("cuda", 0)):
    """Stands in for an expert stack: auto_masters_on_host reads only its device and size."""
    import types
    return types.SimpleNamespace(
        device = torch.device(*device), numel = lambda: nbytes // 2, element_size = lambda: 2
    )


def test_masters_fit_on_the_card_only_with_a_training_margin_left():
    from unsloth.models._qat_lora_merged_experts import masters_fit_on_card

    # OLMoE-1B-7B int4 merged QAT on a 22 GB L4: 12 GB of masters, 9.6 GB free after the model.
    assert not masters_fit_on_card(12 * GiB, GiB // 2, int(9.6 * GiB), 22 * GiB)
    assert masters_fit_on_card(GiB, GiB // 8, int(9.6 * GiB), 22 * GiB)
    # The margin is max(2 GiB, 10% of the card).
    assert masters_fit_on_card(6 * GiB, 0, 8 * GiB, 16 * GiB)
    assert not masters_fit_on_card(6 * GiB, 0, 8 * GiB - 1, 16 * GiB)
    assert not masters_fit_on_card(6 * GiB, 0, 14 * GiB - 1, 80 * GiB)


@pytest.mark.parametrize(
    "mode, card_free, host_free, want",
    [
        ("auto", 4 * GiB, 64 * GiB, True),  # the card is short, host RAM holds them
        ("auto", 40 * GiB, 64 * GiB, False),  # they fit on the card
        ("auto", 4 * GiB, GiB, False),  # neither holds them: stay on the GPU, warned
        ("device", 4 * GiB, 64 * GiB, False),
        ("host", 40 * GiB, 64 * GiB, True),
    ],
)
def test_auto_takes_the_masters_to_host_memory_when_the_card_cannot_hold_them(
    monkeypatch, mode, card_free, host_free, want
):
    from unsloth.models import _qat_lora_merged_experts as E

    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", mode)
    monkeypatch.setattr(E, "_card_room", lambda device: (card_free, 48 * GiB))
    monkeypatch.setattr(E, "_host_room", lambda: host_free)
    stacks = [_gpu_stack(GiB) for _ in range(8)]
    with (
        pytest.warns(UserWarning, match = "cannot hold them")
        if (mode == "auto" and not want and host_free < 8 * GiB)
        else contextlib.nullcontext()
    ):
        assert E.auto_masters_on_host(stacks) is want


def test_auto_counts_cpu_stack_masters_before_taking_gpu_masters_to_host(monkeypatch):
    from unsloth.models import _qat_lora_merged_experts as E

    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "auto")
    monkeypatch.setattr(E, "_card_room", lambda device: (GiB, 48 * GiB))
    monkeypatch.setattr(E, "_host_room", lambda: 6 * GiB)
    stacks = [_gpu_stack(4 * GiB, ("cpu",)), _gpu_stack(4 * GiB)]
    with pytest.warns(UserWarning, match = "cannot hold them"):
        assert E.auto_masters_on_host(stacks) is False


@pytest.mark.parametrize("mode", ["host", "offload"])
def test_masters_bound_for_host_memory_are_refused_when_host_ram_cannot_hold_them(
    monkeypatch, mode
):
    from unsloth.models import _qat_lora_merged_experts as E

    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "host" if mode == "host" else "auto")
    monkeypatch.setattr(E, "_host_room", lambda: 3 * GiB)
    with E.offload_planned(4 if mode == "offload" else 0):
        with pytest.raises(ValueError, match = "host RAM is free"):
            E.auto_masters_on_host([_gpu_stack(GiB) for _ in range(4)])
        assert E.auto_masters_on_host([_gpu_stack(GiB) for _ in range(2)])


def test_prepare_decides_the_placement_once_for_every_merged_stack(monkeypatch):
    from unsloth.models import _qat_lora_merged_experts as E

    seen = []
    real = E.auto_masters_on_host
    monkeypatch.setattr(
        E, "auto_masters_on_host", lambda tensors: seen.append(len(tensors)) or real(tensors)
    )
    model = _merged_model(monkeypatch, "auto", layers = 2)
    assert seen == [4]
    assert all(st.master_on_host() for st in _states(model))


def test_masters_a_swap_takes_to_host_memory_are_counted_before_any_moves(monkeypatch, cpu_streams):
    from unsloth.models import _qat_lora_merged_experts as E

    bs = cpu_streams
    if not _adopts(bs):
        pytest.skip("this unsloth_zoo's BlockSwap does not adopt rebound weights")
    model = _merged_model(monkeypatch, "device", layers = 2)
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "auto")
    sw = _swap(bs, _layers(model))
    try:
        states = _states(model)
        # CPU masters move to pinned host copies at no extra host RAM; GPU ones (meta stands in) are new host bytes.
        assert sum(st.pending_host_bytes() for st in states) == 0
        masters = 0
        for st in states:
            buf = st.owner._buffers[E._MASTER + st.attr]
            masters += buf.numel() * buf.element_size()
            st.owner._buffers[E._MASTER + st.attr] = torch.empty(
                buf.shape, dtype = buf.dtype, device = "meta"
            )
        need = sum(st.pending_host_bytes() for st in states)
        assert need == masters > 0
        monkeypatch.setattr(E, "_host_room", lambda: need - 1)
        with pytest.raises(ValueError, match = "beside the offloaded layers"):
            E.place_masters_for_offload(model)
        assert not any(st.master_on_host() for st in states)
    finally:
        [h.remove() for h in sw.handles]
        bs._LIVE_SWAPS.discard(sw)
