# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A trust_remote_code model saved under native FSDP2 keeps its own auto_map and modeling file.

fully_shard swaps the model's class for torch's synthesized FSDP<Class> (module torch...._fully_shard). transformers'
save_pretrained records `<module>.<Class>` of the instance in config.json's auto_map and copies that module's
files, so the checkpoint named `_fully_shard.FSDPTinyRCForCausalLM` and shipped torch's FSDP sources instead of
modeling_tinyrc.py: reloading it with trust_remote_code failed. One gloo rank, CPU."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "gloo over TCP localhost")

MODELING = """
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel


class TinyRCConfig(PretrainedConfig):
    model_type = "tinyrc"

    def __init__(self, hidden_size = 16, vocab_size = 32, **kw):
        self.hidden_size, self.vocab_size = hidden_size, vocab_size
        super().__init__(**kw)


class TinyRCBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.fc = nn.Linear(h, h)

    def forward(self, x):
        return x + self.fc(x)


class TinyRCForCausalLM(PreTrainedModel):
    config_class = TinyRCConfig
    _no_split_modules = ["TinyRCBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TinyRCBlock(config.hidden_size) for _ in range(2)])
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
        self.post_init()

    def forward(self, input_ids, **kw):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return (self.lm_head(h),)
"""


def _worker(port, code_dir, out_dir, result):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = "0", WORLD_SIZE = "1", LOCAL_RANK = "0"
    )
    import torch.distributed as dist

    dist.init_process_group("gloo", rank = 0, world_size = 1)
    try:
        sys.path.insert(0, code_dir)
        from modeling_tinyrc import TinyRCConfig, TinyRCForCausalLM

        TinyRCConfig.register_for_auto_class()
        TinyRCForCausalLM.register_for_auto_class("AutoModelForCausalLM")
        torch.manual_seed(0)
        model = TinyRCForCausalLM(TinyRCConfig())
        want = {k: v.detach().clone() for k, v in model.state_dict().items()}
        native = _load_native()
        model = native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32))
        # What Trainer.save_model does for a full finetune under native FSDP2.
        model.save_pretrained(out_dir, state_dict = native.native_full_state_dict(model))
        torch.save(
            want, os.path.join(code_dir, "want.pt")
        )  # tensors through a Queue die with the rank
        result.put({"class": type(model).__name__})
    except Exception as exc:
        import traceback
        result.put({"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


def test_native_fsdp2_save_keeps_the_remote_code_auto_map_and_files():
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as code_dir, tempfile.TemporaryDirectory() as out_dir:
        with open(os.path.join(code_dir, "modeling_tinyrc.py"), "w") as f:
            f.write(MODELING)
        result = ctx.Queue()
        p = ctx.Process(target = _worker, args = (_free_port(), code_dir, out_dir, result))
        p.start()
        res = result.get(timeout = 300)
        p.join(60)
        assert "crash" not in res, res["crash"]
        assert res["class"].startswith("FSDP")  # the save really ran on fully_shard's class
        config = json.load(open(os.path.join(out_dir, "config.json")))
        assert (
            config["auto_map"]["AutoModelForCausalLM"] == "modeling_tinyrc.TinyRCForCausalLM"
        ), config["auto_map"]
        files = sorted(os.listdir(out_dir))
        assert "modeling_tinyrc.py" in files, files
        assert not [f for f in files if f.startswith("_fsdp") or f == "_fully_shard.py"], files
        from transformers import AutoModelForCausalLM

        loaded = AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code = True)
        assert type(loaded).__name__ == "TinyRCForCausalLM"
        want = torch.load(os.path.join(code_dir, "want.pt"))
        for k, v in want.items():
            torch.testing.assert_close(loaded.state_dict()[k], v, rtol = 0, atol = 0, msg = k)
