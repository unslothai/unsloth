# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An RL rollout detaches the int8 / fp8 LoRA bases and the next for_training() re-attaches them: the parked state
(host master + codes) must come back bit for bit, and a master changed in between must be quantized again."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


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
    # New base weights through load_state_dict: the load hook quantizes them again, the host copy is now stale.
    new = _layer(seed = 1).weight.detach().cpu()
    layer.load_state_dict({"weight": new})
    assert fp8_lora.parked_code_bytes(layer) > 0
    fp8_lora.detach_fp8_lora_base(layer, park = True, codes_to = "host")
    again = int8_lora.attach_int8_lora_base(layer, offload = True)
    wq, ws = _fresh_codes(new)
    assert torch.equal(again.wq, wq) and torch.equal(again.ws, ws)
