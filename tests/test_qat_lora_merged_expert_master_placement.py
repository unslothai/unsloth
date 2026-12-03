# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Where merged QAT-LoRA keeps an expert stack's 16-bit master (UNSLOTH_QAT_LORA_MASTER), on CPU with a tiny
gpt-oss: a host master trains, saves and exports bit for bit like one beside the stack, is never a buffer (so
module.to() and offload_layers leave it in host memory), and offload_layers' swapped stacks take their master to
host memory when the swap adopts the stack each refresh rebinds, else the swap is refused."""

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
    """Losses and LoRA gradients of `steps` SGD steps of `micro` micro-batches each."""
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
    """What the merged export writes for each stack (unsloth_zoo.saving_utils.MERGED_WEIGHT_HOOK)."""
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
    for e in _experts(
        host
    ):  # a plain attribute: never a buffer module.to() or offload_layers would move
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
    # A load refreshes a host master in place.
    new = {k: (v * 1.5 if k.endswith(STACKS) else v) for k, v in sd_host.items()}
    host.load_state_dict(new)
    for st in _states(host):
        assert st.master_on_host()
        key = [k for k in new if k.endswith("." + st.attr)][0]
        assert torch.equal(st.master, new[key])


def test_auto_keeps_the_master_of_a_stack_in_host_memory_there(monkeypatch):
    model = _merged_model(
        monkeypatch, "auto"
    )  # CPU stacks: their master stays in host memory, not a buffer
    for st in _states(model):
        assert st.master_on_host()


def test_unknown_modes_are_refused(monkeypatch):
    from unsloth.models._qat_lora_merged_experts import master_mode
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "gpu")
    with pytest.raises(ValueError, match = "UNSLOTH_QAT_LORA_MASTER"):
        master_mode()


# offload_layers on CPU: unsloth_zoo's BlockSwap built over the decoder layers with no-op streams.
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
    # Prepared with the master beside the stack (as on a GPU), then offload_layers swaps both layers.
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
        with torch.no_grad():  # one more forward refreshes R for the last optimizer step
            model(input_ids = torch.randint(0, 256, (1, 4)))
        for b in sw.blocks:  # the swap adopts a rebound stack when it releases the block
            sw._release(b)
        # Each refreshed stack was adopted: the swap streams the live Parameter, its host copy holding the current R.
        for st in _states(model):
            p = st.owner._parameters[st.attr]
            (b,) = [b for b in sw.blocks if id(p) in b.index]
            k = b.index[id(p)]
            assert b.params[k] is p
            assert torch.equal(b.host[k], st.quantized("default", residual = True))
    finally:
        sw.handles and [h.remove() for h in sw.handles]
        bs._LIVE_SWAPS.discard(sw)


@pytest.mark.parametrize(
    "prepared", ["device", "host"]
)  # host: get_peft_model's offload_layers made it there
def test_a_swap_that_cannot_adopt_the_refreshed_stack_is_refused(
    monkeypatch, cpu_streams, prepared
):
    from unsloth.models._qat_lora_merged_experts import place_masters_for_offload

    from unsloth.models import _qat_lora_merged_experts as E

    bs = cpu_streams
    if _adopts(bs):  # a newer unsloth_zoo: refuse as an older one would
        monkeypatch.setattr(E, "_swap_adopts_rebinds", lambda swap: False)
    model = _merged_model(monkeypatch, prepared, layers = 2)
    monkeypatch.setenv("UNSLOTH_QAT_LORA_MASTER", "auto")
    sw = _swap(bs, _layers(model))
    try:
        with pytest.raises(ValueError, match = "cannot adopt the new stack"):
            place_masters_for_offload(model)
        # The refresh checks too (a swap installed later, e.g. a trainer re-plan).
        with pytest.raises(ValueError, match = "cannot adopt the new stack"):
            _train(model, steps = 2, micro = 1)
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
