# SPDX-License-Identifier: AGPL-3.0-only
"""An FSDP2 save of a LoRA trained with `load_in_fp8` names the original model too (two gloo ranks on the CPU). FSDP2,
tensor, expert and pipeline parallel saves all write the adapter through PeftModel.save_pretrained."""

import json
import os
import sys

import pytest

COPY_NAME = "tiny-fp8-block-0123456789ab"


def _rank(rank, port, copy, folder, out):
    # The parent may have picked the GPU route for itself.
    for name in ("UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH", "UNSLOTH_IS_PRESENT"):
        os.environ.pop(name, None)
    os.environ.update(
        CUDA_VISIBLE_DEVICES = "",
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = "2",
        UNSLOTH_FSDP2 = "1",
        UNSLOTH_FORCE_CPU = "1",
    )
    import traceback

    try:
        import torch
        import torch.distributed as dist

        import unsloth  # noqa: F401  (before transformers and peft)
        from peft import LoraConfig, get_peft_model
        from transformers import LlamaForCausalLM

        from unsloth._fp8_adapter import record_fp8_source
        from unsloth.models import fsdp2_native as native
        from unsloth.models._utils import save_lora_adapter

        dist.init_process_group("gloo", rank = rank, world_size = 2)
        model = LlamaForCausalLM.from_pretrained(copy)
        record_fp8_source(model, copy)
        model = get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj"]))
        model = native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32))
        sharded = any(c.__name__ == "FSDPModule" for m in model.modules() for c in type(m).__mro__)
        save_lora_adapter(model, folder)
        dist.barrier()
        dist.destroy_process_group()
        out.put((rank, "ok" if sharded else "not sharded"))
    except Exception:
        out.put((rank, traceback.format_exc()))


@pytest.mark.skipif(sys.platform == "win32", reason = "FSDP2 on gloo ranks, Linux / macOS")
def test_an_fsdp2_save_names_the_original(tmp_path):
    pytest.importorskip("peft")
    import torch.multiprocessing as mp
    from transformers import LlamaConfig, LlamaForCausalLM

    from tests._rendezvous_port import free_port

    copy = tmp_path / "unsloth-fp8-1000" / COPY_NAME
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    LlamaForCausalLM(config).save_pretrained(copy)
    source = {"model_name": "org/tiny", "revision": "v1.0"}
    (copy / "unsloth_fp8_source.json").write_text(json.dumps(source))

    context = mp.get_context("spawn")
    out, port, folder = context.Queue(), free_port(), tmp_path / "lora"
    ranks = [
        context.Process(target = _rank, args = (r, port, str(copy), str(folder), out)) for r in range(2)
    ]
    for process in ranks:
        process.start()
    results = dict(out.get(timeout = 300) for _ in ranks)
    for process in ranks:
        process.join(timeout = 60)
    assert results == {0: "ok", 1: "ok"}, results
    saved = json.loads((folder / "adapter_config.json").read_text())
    assert (saved["base_model_name_or_path"], saved["revision"]) == ("org/tiny", "v1.0")
    assert json.loads((folder / "unsloth_base_precision.json").read_text()) == {
        "load_in_fp8": "block",
        **source,
    }
    assert str(copy) not in (folder / "README.md").read_text(encoding = "utf-8")
