# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

pytest.importorskip("torchao")

from torch._inductor import config as inductor  # noqa: E402
from torchao.quantization import Int8WeightOnlyConfig, quantize_  # noqa: E402
import unsloth  # noqa: E402, F401
from unsloth.models import loader_utils  # noqa: E402


@pytest.fixture(autouse = True)
def _tuner_off():
    before = inductor.coordinate_descent_tuning, inductor.coordinate_descent_check_all_directions
    inductor.coordinate_descent_tuning = inductor.coordinate_descent_check_all_directions = False
    yield
    inductor.coordinate_descent_tuning, inductor.coordinate_descent_check_all_directions = before


def test_torchao_turns_the_tuner_on():
    quantize_(torch.nn.Sequential(torch.nn.Linear(8, 8)), Int8WeightOnlyConfig())
    assert inductor.coordinate_descent_tuning


def test_settings_come_back_also_after_an_error():
    names = ("fx_graph_cache", "force_fuse_int_mm_with_mul")
    before = {name: getattr(inductor, name) for name in names}
    try:
        # Values torchao overwrites with True.
        for name in names:
            setattr(inductor, name, False)
        # Read back: TORCHINDUCTOR_FX_GRAPH_CACHE overrules writes, and pytest-xdist workers inherit it (Unsloth sets it).
        chosen = {name: getattr(inductor, name) for name in names}
        assert chosen["force_fuse_int_mm_with_mul"] is False
        with pytest.raises(RuntimeError), loader_utils.keep_compile_settings():
            quantize_(torch.nn.Sequential(torch.nn.Linear(8, 8)), Int8WeightOnlyConfig())
            assert inductor.force_fuse_int_mm_with_mul
            raise RuntimeError
        assert not inductor.coordinate_descent_tuning
        assert not inductor.coordinate_descent_check_all_directions
        assert {name: getattr(inductor, name) for name in names} == chosen
    finally:
        for name, value in before.items():
            setattr(inductor, name, value)


def test_float32_matmuls_stay_as_exact_as_before():
    before = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with loader_utils.keep_compile_settings():
            torch.set_float32_matmul_precision("high")
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(before)


def test_every_quantizing_load_keeps_them_also_when_it_fails():
    from types import SimpleNamespace
    with pytest.raises(RuntimeError):
        with loader_utils.sync_load_when_quantizing(object(), SimpleNamespace()):
            quantize_(torch.nn.Sequential(torch.nn.Linear(8, 8)), Int8WeightOnlyConfig())
            assert inductor.coordinate_descent_tuning
            raise RuntimeError
    assert not inductor.coordinate_descent_tuning


def test_saving_a_qat_model_leaves_the_tuner_off(tmp_path, monkeypatch):
    from unsloth import save

    def convert(model):
        quantize_(model, Int8WeightOnlyConfig())
        assert inductor.coordinate_descent_tuning
        raise InterruptedError

    monkeypatch.setattr(save, "_convert_torchao_model", convert)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    with pytest.raises(InterruptedError):
        save._unsloth_save_torchao_with_attached_config(model, str(tmp_path), None)
    assert not inductor.coordinate_descent_tuning


def _save(folder):
    from tokenizers import Tokenizer, models
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    config = LlamaConfig(
        vocab_size = 256,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(folder)
    words = Tokenizer(models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0"))
    PreTrainedTokenizerFast(tokenizer_object = words).save_pretrained(folder)


@pytest.mark.parametrize("mode", ["row", "block"])
def test_load_in_fp8_leaves_the_tuner_off(tmp_path, monkeypatch, mode):
    import torchao.float8.inference as hardware
    import torchao.quantization.quant_api as quant_api
    import transformers
    from unsloth_zoo.vllm_utils import _get_torchao_fp8_config

    for gate in ("is_sm_at_least_89", "is_MI300"):
        for module in (hardware, quant_api):
            monkeypatch.setattr(module, gate, lambda: True, raising = False)
    _save(tmp_path / "source")
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path))
    config = _get_torchao_fp8_config(mode)
    config.set_inductor_config = True  # as an unsloth_zoo without its own fix asks for it
    monkeypatch.setattr(loader_utils, "_get_torchao_fp8_config", lambda _: config)
    during = []
    load = transformers.AutoModelForCausalLM.from_pretrained

    def on_cpu(*args, **kwargs):
        load(*args, **{**kwargs, "device_map": "cpu"})
        during.append(inductor.coordinate_descent_tuning)
        raise InterruptedError

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", on_cpu)
    with pytest.raises(InterruptedError):
        loader_utils._offline_quantize_to_fp8(str(tmp_path / "source"), mode)
    assert during == [True]
    assert not inductor.coordinate_descent_tuning
