# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""push_to_hub of a LoRA split by pipeline parallel: only the LoRA is collected, and rank 0 alone uploads."""

import contextlib
import io
import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402


def _case(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import peft
    from huggingface_hub import HfApi
    from safetensors.torch import load
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.utils import hub
    from unsloth.models import pp_env, pp_native
    from unsloth.save import patch_saving_functions

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    lora = peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = "gaussian")
    model = peft.get_peft_model(LlamaForCausalLM(config), lora)
    want = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    pp_native.apply_pipeline_parallel(
        model, init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))["pp"], n_microbatches = 2
    )
    patch_saving_functions(model)
    whole, uploads = [], []
    pp_env.gather_replica = lambda *args, **kwargs: whole.append(args[1])
    import unsloth.save as unsloth_save

    unsloth_save.upload_to_huggingface = lambda *args, **kwargs: "u"
    card = peft.PeftModel.push_to_hub.__globals__
    for scope in (card, vars(hub)):
        if "create_and_tag_model_card" in scope:
            scope["create_and_tag_model_card"] = lambda *args, **kwargs: _Card()
    HfApi.create_repo = lambda self, repo_id, **kwargs: _Repo(repo_id)
    hub.create_repo = lambda repo_id, **kwargs: _Repo(repo_id)

    def upload(self, directory, repo_id, *args, **kwargs):
        with open(os.path.join(directory, "adapter_model.safetensors"), "rb") as file:
            uploads.append((repo_id, sorted(os.listdir(directory)), load(file.read())))

    hub.PushToHubMixin._upload_modified_files = upload
    model.push_to_hub("u/lora", token = "x")
    same = [
        len(state) == len(want)
        and all(torch.equal(state[k.replace(".default", "")], v) for k, v in want.items())
        for _, _, state in uploads
    ]
    later = os.path.join(tmp, "later")
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        model.save_pretrained(
            later, push_to_hub = True
        )  # collected again, not the copy of the upload
    torch.distributed.barrier()
    return {
        "whole": whole,
        "repos": [repo for repo, _, _ in uploads],
        "same": same,
        "config": all("adapter_config.json" in names for _, names, _ in uploads),
        "said": said.getvalue(),
        "later": os.path.exists(os.path.join(later, "adapter_model.safetensors")),
    }


class _Card:
    def save(self, path):
        with open(path, "w") as file:
            file.write("card")


class _Repo(str):
    @property
    def repo_id(self):
        return str(self)


def _worker(rank, world, port, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        torch.save(_case(rank, world, tmp), os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    tuple(map(int, torch.__version__.split(".")[:2])) < (2, 10),
    reason = "pipeline parallelism needs torch >= 2.10",
)
def test_push_collects_only_the_lora_and_rank0_uploads():
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, 2, port, tmp)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0, 0]
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False) for r in range(2)
        ]
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    rank0, rank1 = results
    assert rank0["whole"] == rank1["whole"] == []
    assert rank0["repos"] == ["u/lora"] and rank0["same"] == [True] and rank0["config"]
    assert rank1["repos"] == []
    assert rank0["later"]
    assert "NOT uploaded" in rank0["said"] and "hf upload" in rank0["said"]
    assert "uploaded" not in rank1["said"]


def test_save_pretrained_says_that_a_lora_is_not_uploaded(tmp_path, capsys):
    unsloth_save = pytest.importorskip("unsloth.save")
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
    )
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(r = 4, target_modules = ["q_proj"]))
    unsloth_save.patch_saving_functions(model)
    capsys.readouterr()
    model.save_pretrained(tmp_path / "plain")
    assert "uploaded" not in capsys.readouterr().out
    model.save_pretrained(tmp_path / "pushed", push_to_hub = True)
    out = capsys.readouterr().out
    assert out.count("NOT uploaded") == 1 and str(tmp_path / "pushed") in out
    assert (tmp_path / "pushed" / "adapter_model.safetensors").exists()
