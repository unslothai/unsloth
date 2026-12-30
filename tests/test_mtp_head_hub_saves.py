# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import shutil
import types
from concurrent.futures import Future

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.glm4_moe")
pytest.importorskip("unsloth_zoo.speculative.stitch")

import transformers.trainer as trainer_module
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    Glm4MoeConfig,
    Glm4MoeForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from unsloth.models.hub_saves import copy_for_hub
from unsloth.models.speculative import get_mtp_head

HEAD_FILES = ("mtp_head.safetensors", "mtp_head.json")


def _hub(monkeypatch, tmp_path):
    """Keeps every upload as a folder; nothing goes to the Hub."""
    uploads = []

    def upload_folder(
        folder_path,
        ignore_patterns = (),
        path_in_repo = None,
        **kwargs,
    ):
        folder = tmp_path / f"hub-{len(uploads)}-{path_in_repo}"
        shutil.copytree(folder_path, folder, ignore = shutil.ignore_patterns(*ignore_patterns))
        uploads.append((path_in_repo, folder))
        done = Future()
        done.set_result(None)
        return done

    hub = types.SimpleNamespace(
        create_repo = lambda repo_id, **kwargs: types.SimpleNamespace(repo_id = repo_id),
        upload_folder = upload_folder,
    )
    # transformers 5 goes through hf_api(), 4 calls the two functions.
    if hasattr(trainer_module, "hf_api"):
        monkeypatch.setattr(trainer_module, "hf_api", lambda: hub)
    else:
        monkeypatch.setattr(trainer_module, "create_repo", hub.create_repo)
        monkeypatch.setattr(trainer_module, "upload_folder", upload_folder)
    return uploads


def _model(lora):
    torch.manual_seed(0)
    config = Glm4MoeConfig(
        vocab_size = 97,
        hidden_size = 64,
        intermediate_size = 128,
        moe_intermediate_size = 32,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        num_hidden_layers = 2,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        n_shared_experts = 1,
        first_k_dense_replace = 1,
        num_nextn_predict_layers = 1,
        partial_rotary_factor = 0.5,
    )
    model = Glm4MoeForCausalLM(config)
    if lora:
        model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    return model


class _MoveHead(TrainerCallback):
    """Another head after every step, so a head of an earlier step is seen."""

    def __init__(self, head):
        self.head = head

    def on_step_end(self, args, state, control, **kwargs):
        with torch.no_grad():
            for parameter in self.head.parameters():
                parameter.add_(0.01)


@pytest.mark.parametrize("lora", [True, False])
@pytest.mark.parametrize("hub_strategy", ["end", "every_save", "checkpoint", "all_checkpoints"])
def test_hub_saves_hold_the_trained_mtp_head(tmp_path, monkeypatch, hub_strategy, lora):
    uploads = _hub(monkeypatch, tmp_path)
    rows = Dataset.from_list([{"input_ids": list(range(1, 9)), "labels": list(range(1, 9))}] * 4)

    def trainer(steps):
        model = _model(lora)
        head = get_mtp_head(model, random_init = True)
        args = TrainingArguments(
            output_dir = str(tmp_path / "run"),
            per_device_train_batch_size = 2,
            max_steps = steps,
            report_to = "none",
            use_cpu = True,
            save_steps = 1,
            push_to_hub = True,
            hub_model_id = "user/model",
            hub_strategy = hub_strategy,
        )
        return Trainer(
            model = model, args = args, train_dataset = rows, callbacks = [_MoveHead(head)]
        ), head

    first, head = trainer(2)
    first.train()
    folders = {
        "checkpoint": ["last-checkpoint"] * 2,
        "all_checkpoints": ["checkpoint-1", "checkpoint-2"],
    }.get(hub_strategy)
    during = [] if hub_strategy == "end" else [None, None]
    if folders:
        during = [None, folders[0], None, folders[1]]
    assert [path for path, _ in uploads] == during
    first.push_to_hub()
    assert len(uploads) == len(during) + 1

    steps = [1, 1, 2, 2] if folders else [1, 2]
    for step, (path, upload) in zip([*steps[: len(during)], 2], uploads):
        saved = tmp_path / "run" / f"checkpoint-{step}"
        # Full finetuning writes the head into the model's own weight files.
        names = {file.name for file in saved.glob("*.safetensors*")}
        assert set(HEAD_FILES[:1]) <= names if lora else "model.safetensors.index.json" in names
        for name in (*names, *(HEAD_FILES if lora else ())):
            assert (upload / name).read_bytes() == (saved / name).read_bytes(), (step, path, name)
        assert (upload / "optimizer.pt").exists() == (path is not None)
    if lora:
        reloaded = get_mtp_head(_model(True), source = str(uploads[-1][1]))
        for name, value in head.state_dict().items():
            assert torch.equal(reloaded.state_dict()[name], value), name
    if folders and lora:
        # Going on from the uploaded checkpoint gives the weights of a run that was never stopped.
        (whole, _), (resumed, _) = trainer(3), trainer(3)
        whole.train(resume_from_checkpoint = str(tmp_path / "run" / "checkpoint-2"))
        resumed.train(resume_from_checkpoint = str(uploads[3][1]))
        for name, value in whole.model.state_dict().items():
            assert torch.equal(resumed.model.state_dict()[name], value), name


@pytest.mark.parametrize(
    "main_process, running, always, copied, goes_on",
    [
        (True, False, False, True, True),
        (True, True, False, False, False),
        (True, True, True, True, True),
        (False, False, False, False, True),
    ],
)
def test_no_new_head_beside_an_older_upload(
    tmp_path, main_process, running, always, copied, goes_on
):
    (tmp_path / "run").mkdir()
    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "checkpoint" / "mtp_head.safetensors").write_bytes(b"new")
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(
            hub_strategy = "every_save", hub_always_push = always, output_dir = str(tmp_path / "run")
        ),
        is_world_process_zero = lambda: main_process,
    )
    if main_process:  # Trainer sets it on the main process only
        trainer.push_in_progress = types.SimpleNamespace(is_done = lambda: not running)
    assert copy_for_hub(trainer, str(tmp_path / "checkpoint"), HEAD_FILES) == goes_on
    assert (tmp_path / "run" / "mtp_head.safetensors").exists() == copied
