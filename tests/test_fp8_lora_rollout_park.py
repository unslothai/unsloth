# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py


def cuda(test):
    # The recorded pre-spoof probe: a CPU shard that spoofs torch.cuda.is_available() skips, the GPU lane runs it.
    return pytest.mark.gpu(
        pytest.mark.skipif(not has_real_cuda(), reason = "needs a real CUDA device")(test)
    )


def _kernels():
    from unsloth.kernels import fp8_lora, int8_lora

    why = int8_lora.int8_lora_supported(torch.device("cuda"))
    if why is not None:
        pytest.skip(reason = f"the int8 LoRA base kernels do not run on this GPU: {why}")
    return fp8_lora, int8_lora


def _layer(seed = 0):
    torch.manual_seed(seed)
    layer = torch.nn.Linear(4096, 1536, bias = False, device = "cuda", dtype = torch.bfloat16)
    layer.weight.requires_grad_(False)
    return layer


def _fresh_codes(weight):
    _, int8_lora = _kernels()
    return int8_lora.quantize_weight(weight.detach().to("cuda"))


@cuda
@pytest.mark.parametrize("codes_to", ["gpu", "host", "drop"])
def test_rollout_park_reuses_state(codes_to):
    fp8_lora, int8_lora = _kernels()
    layer = _layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert state.offloaded and layer.weight.device.type == "cpu"
    host = layer.weight.data
    wq, ws = state.wq.clone(), state.ws.clone()
    quantizations = state.quantizations
    stats = dict(fp8_lora._PARK_STATS)

    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = codes_to)
    assert layer.weight.is_cuda and "_unsloth_fp8_lora" not in layer.__dict__
    assert torch.equal(layer.weight.cpu(), host)
    parked = layer.__dict__[fp8_lora._PARKED]
    if codes_to == "gpu":
        assert state.wq.is_cuda
    else:
        assert state.wq is None
        cache = state.__dict__.get(fp8_lora._HOST_CODES)
        if codes_to == "host":
            assert cache["wq"].device.type == "cpu" and cache["wq"].is_pinned()
        else:
            assert cache is None

    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert again is state and fp8_lora._PARKED not in layer.__dict__
    assert again.offloaded and layer.weight.data.data_ptr() == host.data_ptr()
    assert again.wq.is_cuda and torch.equal(again.wq, wq) and torch.equal(again.ws, ws)
    assert again.quantizations == quantizations + (1 if codes_to == "drop" else 0)
    assert fp8_lora._PARK_STATS["reused"] == stats["reused"] + 1
    assert parked["requantize"] is (codes_to == "drop")

    x = torch.randn(64, 4096, device = "cuda", dtype = torch.bfloat16)
    ref = _layer()
    int8_lora.attach_int8_lora_base(ref, offload = True)
    assert torch.equal(layer(x), ref(x))


@cuda
def test_changed_master_is_quantized_again():
    fp8_lora, int8_lora = _kernels()
    layer = _layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    fp8_lora.detach_fp8_lora_base(layer, park = True)
    # In place through .data (as a PEFT merge does): no version bump, only the checksum sees it.
    layer.weight.data[3].add_(1.0)
    mismatches = fp8_lora._PARK_STATS["mismatch"]
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert again is not state and fp8_lora._PARK_STATS["mismatch"] == mismatches + 1
    wq, ws = _fresh_codes(layer.weight)
    assert torch.equal(again.wq, wq) and torch.equal(again.ws, ws)
    assert again.offloaded and torch.equal(layer.weight.data[3], (_layer().weight[3] + 1.0).cpu())


@cuda
def test_plain_detach_does_not_park():
    fp8_lora, int8_lora = _kernels()
    layer = _layer()
    int8_lora.attach_int8_lora_base(layer, offload = True)
    fp8_lora.detach_fp8_lora_base(layer)
    assert fp8_lora._PARKED not in layer.__dict__
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert state.quantizations == 1


def test_park_modes(monkeypatch):
    from unsloth.kernels import fp8_lora
    for value, mode in (
        ("0", None),
        ("off", None),
        ("1", "auto"),
        ("auto", "auto"),
        ("gpu", "gpu"),
        ("host", "host"),
    ):
        monkeypatch.setenv("UNSLOTH_FP8_LORA_ROLLOUT_PARK", value)
        assert fp8_lora.rollout_park_mode() == mode


@cuda
def test_batched_verify_flags_changed_layers_only():
    fp8_lora, int8_lora = _kernels()
    layers = [_layer(seed) for seed in range(3)]
    states = [int8_lora.attach_int8_lora_base(layer, offload = True) for layer in layers]
    for layer in layers:
        fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "gpu")
    layers[1].weight.data[0, 0] += 1.0
    fp8_lora.verify_parked_fp8_lora(layers)
    assert [layer.__dict__[fp8_lora._PARKED]["verified"] for layer in layers] == [True, False, True]
    again = [int8_lora.attach_int8_lora_base(layer, offload = True) for layer in layers]
    assert again[0] is states[0] and again[2] is states[2] and again[1] is not states[1]


@cuda
def test_host_codes_copied_once_across_rollouts():
    fp8_lora, int8_lora = _kernels()
    layer = _layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    wq = state.wq.clone()
    copies = fp8_lora._PARK_STATS["host_copies"]
    for _ in range(3):
        assert fp8_lora.parked_code_bytes(layer) == (
            0 if fp8_lora._PARK_STATS["host_copies"] > copies else wq.numel() + state.ws.numel() * 4
        )
        fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
        assert int8_lora.attach_int8_lora_base(layer, offload = True) is state
        assert torch.equal(state.wq, wq)
    assert fp8_lora._PARK_STATS["host_copies"] == copies + 1


@cuda
def test_requantized_state_does_not_reuse_stale_host_codes():
    fp8_lora, int8_lora = _kernels()
    layer = _layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    assert int8_lora.attach_int8_lora_base(layer, offload = True) is state
    new = _layer(seed = 1).weight.detach().cpu()
    layer.load_state_dict({"weight": new})
    assert fp8_lora.parked_code_bytes(layer) > 0
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    wq, ws = _fresh_codes(new)
    assert torch.equal(again.wq, wq) and torch.equal(again.ws, ws)


@cuda
def test_parked_row_swap_is_quantized_again():
    # Same storage, version and word multiset (what a rank-one PEFT merge through .data can produce).
    fp8_lora, int8_lora = _kernels()
    layer = _layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    key = state._weight_key(layer.weight)
    layer.weight.data[[0, 1]] = layer.weight.data[[1, 0]]
    assert state._weight_key(layer.weight) == key
    fp8_lora.verify_parked_fp8_lora([layer])
    assert layer.__dict__[fp8_lora._PARKED]["verified"] is False
    edited = layer.weight.detach().clone()
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert again is not state and torch.equal(layer.weight.cpu(), edited.cpu())
    wq, ws = _fresh_codes(edited)
    assert torch.equal(again.wq, wq) and torch.equal(again.ws, ws)


@cuda
def test_fp8_host_park_keeps_the_scale_alias():
    from unsloth.kernels import fp8_lora

    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip(reason = "fp8 GEMMs need sm89+")
    layer = _layer()
    state = fp8_lora.attach_fp8_lora_base(layer, offload = True)
    if state.scaling != "tensor":
        pytest.skip(reason = f"{state.scaling} scaling keeps two scales")
    assert state.w_inv_fwd is state.w_inv_dgrad
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    again = fp8_lora.attach_fp8_lora_base(layer, offload = True)
    assert again is state and state.w_inv_fwd is state.w_inv_dgrad
    x = torch.randn(64, 4096, device = "cuda", dtype = torch.bfloat16)
    ref = _layer()
    fp8_lora.attach_fp8_lora_base(ref, offload = True)
    assert torch.equal(layer(x), ref(x))


@cuda
@pytest.mark.parametrize("shape", [(1536, 4096), (37, 520), (9, 16)])
def test_master_digest_triton_matches_torch_and_cpu(shape):
    from unsloth.kernels import fp8_lora

    if fp8_lora.triton is None:
        pytest.skip(reason = "no Triton")
    torch.manual_seed(1)
    w = torch.randn(shape, device = "cuda", dtype = torch.bfloat16)
    fast = fp8_lora._master_digest_triton(
        w.view(torch.int32),
        fp8_lora._digest_multipliers(shape[0], 1, w.device),
        fp8_lora._digest_multipliers(w.view(torch.int32).shape[1], 0, w.device),
    )
    assert torch.equal(fast, fp8_lora._master_digest(w, use_triton = False))
    assert torch.equal(fast.cpu(), fp8_lora._master_digest(w.cpu()))
    assert torch.equal(fast, fp8_lora._master_digest(w))


# CPU: the real fp8 / int8 states and quantizers, with the CPU layer standing in for the GPU one and its host copy
# for the offloaded master (codes stay where they are unless a test moves them).


@pytest.fixture
def cpu_park(monkeypatch):
    from unsloth.kernels import fp8_lora, int8_lora

    monkeypatch.delenv("UNSLOTH_FP8_LORA_ROLLOUT_PARK", raising = False)
    monkeypatch.setattr(fp8_lora, "_OFFLOAD_CPU_WEIGHTS", True)
    monkeypatch.setattr(fp8_lora, "_SCALING", "tensor")
    return fp8_lora, int8_lora


def _cpu_layer(
    seed = 0,
    rows = 128,
    cols = 256,
):
    torch.manual_seed(seed)
    layer = torch.nn.Linear(cols, rows, bias = False, dtype = torch.bfloat16)
    layer.weight.requires_grad_(False)
    with torch.no_grad():
        layer.weight.uniform_(-1, 1)
    return layer


def _assert_fresh_int8(int8_lora, state, master):
    wq, ws = int8_lora.quantize_weight(master.detach().clone())
    assert torch.equal(state.wq, wq) and torch.equal(state.ws, ws)


def _attach_park(
    fp8_lora,
    attach,
    layer,
    codes_to = "host",
):
    state = attach(layer, offload = True)
    assert state.offloaded
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = codes_to)
    assert fp8_lora._PARKED in layer.__dict__
    return state


@pytest.mark.parametrize("verify", [True, False])
def test_parked_row_swap_through_data_is_quantized_again(cpu_park, verify):
    # Same storage, same version, same multiset of words: a plain sum of the bits cannot see it.
    fp8_lora, int8_lora = cpu_park
    layer = _cpu_layer()
    state = _attach_park(fp8_lora, int8_lora.attach_int8_lora_base, layer)
    key = state._weight_key(layer.weight)
    layer.weight.data[[0, 1]] = layer.weight.data[[1, 0]]
    assert state._weight_key(layer.weight) == key
    if verify:
        fp8_lora.verify_parked_fp8_lora([layer])
        assert layer.__dict__[fp8_lora._PARKED]["verified"] is False
    edited = layer.weight.detach().clone()
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert again is not state
    assert torch.equal(layer.weight, edited)
    _assert_fresh_int8(int8_lora, again, edited)


def test_parked_peft_merge_is_not_undone(cpu_park):
    peft = pytest.importorskip("peft")
    from unsloth.models.float8_training import _restore_master_before_merge

    fp8_lora, int8_lora = cpu_park
    layer = _cpu_layer()
    with torch.no_grad():
        layer.weight[0].fill_(0.03125)
        layer.weight[1].fill_(0.0625)
    wrapped = peft.get_peft_model(
        torch.nn.Sequential(layer),
        peft.LoraConfig(r = 1, lora_alpha = 1, target_modules = ["0"], init_lora_weights = False),
    )
    lora = wrapped.base_model.model[0]
    with torch.no_grad():
        # A rank-one merge that swaps rows 0 and 1 of the master.
        lora.lora_A["default"].weight.fill_(0.03125)
        lora.lora_B["default"].weight.zero_()
        lora.lora_B["default"].weight[0].fill_(1)
        lora.lora_B["default"].weight[1].fill_(-1)
    _restore_master_before_merge(lora)
    state = _attach_park(fp8_lora, int8_lora.attach_int8_lora_base, layer)
    before = layer.weight.detach().clone()
    lora.merge()
    assert torch.equal(layer.weight[[0, 1]], before[[1, 0]])
    merged = layer.weight.detach().clone()
    fp8_lora.verify_parked_fp8_lora([layer])
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert again is not state and lora.merged
    assert torch.equal(layer.weight, merged)
    _assert_fresh_int8(int8_lora, again, merged)


@pytest.mark.parametrize("through_data", [False, True])
def test_edit_before_detach_is_quantized_again(cpu_park, through_data):
    # Attached, master on the host: an edit the codes never saw must not be parked as if they had.
    fp8_lora, int8_lora = cpu_park
    layer = _cpu_layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    if through_data:
        layer.weight.data[0].add_(0.5)
    else:
        with torch.no_grad():
            layer.weight[0].add_(0.5)
    edited = layer.weight.detach().clone()
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    fp8_lora.verify_parked_fp8_lora([layer])
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert torch.equal(layer.weight, edited)
    _assert_fresh_int8(int8_lora, again, edited)


def test_unchanged_master_is_reused_on_cpu(cpu_park):
    fp8_lora, int8_lora = cpu_park
    layer = _cpu_layer()
    state = _attach_park(fp8_lora, int8_lora.attach_int8_lora_base, layer)
    reused = fp8_lora._PARK_STATS["reused"]
    fp8_lora.verify_parked_fp8_lora([layer])
    assert layer.__dict__[fp8_lora._PARKED]["verified"] is True
    assert int8_lora.attach_int8_lora_base(layer, offload = True) is state
    assert fp8_lora._PARK_STATS["reused"] == reused + 1
    _assert_fresh_int8(int8_lora, state, layer.weight)


def test_master_digest_sees_word_moves():
    from unsloth.kernels import fp8_lora

    torch.manual_seed(0)
    w = torch.randn(64, 96, dtype = torch.bfloat16)
    digest = fp8_lora._master_digest(w)
    assert torch.equal(digest, fp8_lora._master_digest(w.clone()))
    rows = w.clone()
    rows[[3, 40]] = rows[[40, 3]]
    words = w.clone().view(torch.int32)
    words[:, [5, 17]] = words[:, [17, 5]]
    one = w.clone()
    one.view(torch.int16)[7, 9] ^= 1
    for changed in (rows, words.view(torch.bfloat16), one):
        assert not torch.equal(changed, w)
        assert not torch.equal(fp8_lora._master_digest(changed), digest)


def test_recipe_change_while_parked_builds_the_requested_state(cpu_park):
    fp8_lora, int8_lora = cpu_park
    layer = _cpu_layer()
    _attach_park(fp8_lora, int8_lora.attach_int8_lora_base, layer)
    state = fp8_lora.attach_fp8_lora_base(layer, offload = True)
    assert type(state) is fp8_lora.Fp8LoRABaseState and state.w8 is not None


def test_host_parking_keeps_the_tensorwise_scale_alias(cpu_park, monkeypatch):
    fp8_lora, _ = cpu_park
    # On CPU, move every state tensor through the host-code path (unpinned) as a GPU run moves its CUDA codes.
    monkeypatch.setattr(
        fp8_lora,
        "_state_tensors",
        lambda state: [n for n, v in vars(state).items() if isinstance(v, torch.Tensor)],
    )
    empty_like = torch.empty_like

    def unpinned(tensor, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty_like(tensor, **kwargs)

    monkeypatch.setattr(torch, "empty_like", unpinned)
    layer = _cpu_layer()
    state = fp8_lora.attach_fp8_lora_base(layer, offload = True)
    assert state.scaling == "tensor" and state.w_inv_fwd is state.w_inv_dgrad
    w8 = state.w8.clone()
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    assert state.w8 is None and layer.__dict__[fp8_lora._PARKED]["moved"]
    again = fp8_lora.attach_fp8_lora_base(layer, offload = True)
    assert again is state and torch.equal(state.w8, w8)
    assert state.w_inv_fwd is state.w_inv_dgrad


def test_host_parking_budgets_against_the_cgroup(monkeypatch):
    import collections

    import psutil

    from unsloth.models import float8_training

    memory_budget = pytest.importorskip("unsloth_zoo.memory_budget")
    if not hasattr(memory_budget, "_cgroup_memory_bounds"):
        pytest.skip(reason = "unsloth_zoo without the cgroup reader")
    gib = 1 << 30
    vm = collections.namedtuple("vm", "total available")(128 * gib, 64 * gib)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: vm)
    # 16 GiB quota with 1 GiB left: a 3 GiB code cache does not fit.
    monkeypatch.setattr(memory_budget, "_cgroup_memory_bounds", lambda: (16 * gib, 1 * gib))
    assert float8_training._host_ram_fits(3 * gib) is False
    monkeypatch.setattr(memory_budget, "_cgroup_memory_bounds", lambda: (None, None))
    assert float8_training._host_ram_fits(3 * gib) is True


def test_gpu_parking_checks_every_card_of_a_split_model(monkeypatch):
    from unsloth.models import float8_training

    gib = 1 << 30
    free = {0: 15 * gib, 1: 1 * gib}
    asked = []

    def mem_get_info(device):
        asked.append(device.index)
        return free[device.index], 24 * gib

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    monkeypatch.setattr(float8_training, "_ROLLOUT_ROOM_MIN", 0)
    monkeypatch.setattr(float8_training, "_ROLLOUT_ROOM_FRACTION", 0.0)

    class State:
        def __init__(self, index):
            self.device = torch.device("cuda", index)

    bases = []
    for index in (0, 1):
        module = torch.nn.Module()
        module.__dict__["_unsloth_fp8_lora"] = State(index)
        bases.append(module)
    two_gib = lambda module: 2 * gib
    assert float8_training._rollout_room_for_codes(bases, two_gib) is False
    assert 1 in asked
    free[1] = 4 * gib
    assert float8_training._rollout_room_for_codes(bases, two_gib) is True


@cuda
@pytest.mark.parametrize("decode", ["0", "1"])
def test_rollout_park_and_int8_decode_compose(monkeypatch, decode):
    # Decode on keeps the base attached through the rollout (nothing parked); off parks and reuses by digest.
    fp8_lora, int8_lora = _kernels()
    from unsloth.kernels import int8_decode
    from unsloth.models import float8_training

    from unsloth.kernels import utils as kernel_utils

    monkeypatch.setenv("UNSLOTH_INT8_ROLLOUT_DECODE", decode)
    # The dispatch reads the flag at import; retention follows it.
    monkeypatch.setattr(kernel_utils, "_INT8_DECODE", decode == "1")
    monkeypatch.delenv("UNSLOTH_FP8_LORA_ROLLOUT_PARK", raising = False)
    decoding = decode == "1" and int8_decode.device_supported(torch.device("cuda"))
    owner = torch.nn.Module()
    layers = [_layer(seed) for seed in (0, 1)]
    states = [int8_lora.attach_int8_lora_base(layer, offload = True) for layer in layers]
    owner.__dict__["_unsloth_fp8_lora_bases"] = tuple(layers)
    quantizations = [state.quantizations for state in states]

    with float8_training.park_fp8_lora_for_rollout():
        float8_training.restore_fp8_lora_for_inference(owner)
    for layer, state in zip(layers, states):
        if decoding:
            assert (
                layer.__dict__.get("_unsloth_fp8_lora") is state
                and fp8_lora._PARKED not in layer.__dict__
            )
            x = torch.randn(4, 1, 4096, device = "cuda", dtype = torch.bfloat16)
            y = int8_decode.decode_linear_for_state(state, x, None, None, None, None)
            ref = (
                x.float()
                @ int8_lora.dequantize_weight(
                    state.wq, state.ws, torch.float32, torch_only = True
                ).t()
            )
            assert y is not None and torch.allclose(y.float(), ref, rtol = 2e-2, atol = 2e-1)
        else:
            assert "_unsloth_fp8_lora" not in layer.__dict__ and fp8_lora._PARKED in layer.__dict__
    if not decoding:
        assert float8_training.fp8_lora_attached(owner) is False
        # The rollout edits layer 1's master in place (same storage and version): only it re-quantizes.
        with torch.no_grad():
            w = layers[1].weight.data
            w[[0, 1]] = w[[1, 0]].clone()
        fp8_lora.verify_parked_fp8_lora(layers)
        again = [int8_lora.attach_int8_lora_base(layer, offload = True) for layer in layers]
        assert again[0] is states[0] and again[0].quantizations == quantizations[0]
        assert again[1].quantizations > quantizations[1] or again[1] is not states[1]
        wq, ws = _fresh_codes(layers[1].weight)
        assert torch.equal(again[1].wq, wq) and torch.equal(again[1].ws, ws)
