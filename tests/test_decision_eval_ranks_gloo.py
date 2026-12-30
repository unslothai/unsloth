# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A Clef on two ranks: metrics and predict see each question once, in the order of the dataset."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _rows(n):
    kinds = {
        "outage": ({"type": "noul", "instructions": "Is a service down?"}, True),
        "team": ({"type": "choice", "criteria": {"billing": "payments", "tech": "bugs"}}, "tech"),
        "mood": ({"type": "score", "criteria": ["calm", "annoyed", "angry"]}, 1),
    }
    rows = []
    for i in range(n):
        asked = list(kinds)[: 1 + i % 3]
        rows.append(
            {
                "state": f"ticket {i}: " + "the server is down again " * (1 + i % 4),
                "questions": {name: kinds[name][0] for name in asked},
                "gold": {name: kinds[name][1] for name in asked},
            }
        )
    return rows


def test_two_ranks_see_every_question_once(tmp_path):
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        PYTHONPATH = os.pathsep.join(
            [str(Path(__file__).parents[1]), str(Path(__file__).parent), env.get("PYTHONPATH", "")]
        ),
    )
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
    command += ["--master-port", str(free_port()), __file__, str(tmp_path)]
    proc = subprocess.run(
        command, env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 900
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    assert all((tmp_path / f"rank{rank}").exists() for rank in (0, 1))


def _worker(folder):
    import conftest  # noqa: F401  # the CUDA stand-in
    import numpy as np
    import torch
    from transformers import TrainingArguments

    from unsloth import DecisionTrainer, FastDecisionModel
    from unsloth.models import decision

    decision._device = lambda: torch.device("cpu")
    torch.manual_seed(0)
    model, processor = FastDecisionModel.from_pretrained(
        TINY, decision_head = "clef", head_width = 32, max_seq_length = 512
    )
    items, _ = FastDecisionModel.build_dataset(_rows(7), processor, model)

    def trainer(batch_size, **kwargs):
        args = TrainingArguments(
            output_dir = str(folder),
            per_device_eval_batch_size = batch_size,
            report_to = "none",
            use_cpu = True,
        )
        return DecisionTrainer(model = model, tokenizer = processor, args = args, **kwargs)

    collate = trainer(1).data_collator
    assert torch.distributed.get_world_size() == 2
    for tensor in model.state_dict().values():
        torch.distributed.broadcast(tensor, 0)
    model.eval()
    answers, targets = [], []
    for item in items:
        batch = collate([item])
        targets += batch.pop("target").argmax(-1).tolist()
        with torch.no_grad():
            answers += model(**batch)[0].argmax(-1).tolist()

    for records in (1, 4, 7):
        asked = sum(len(item["targets"]) for item in items[:records])
        for batch_size in (1, 4):
            seen = trainer(
                batch_size,
                eval_dataset = items[:records],
                compute_metrics = lambda p: {"questions": len(p.predictions)},
                preprocess_logits_for_metrics = lambda x, _: x.argmax(-1),
            )
            metrics = seen.evaluate()
            assert metrics["eval_questions"] == asked, (records, batch_size, metrics)
            loss = trainer(batch_size, eval_dataset = items[:records]).evaluate()["eval_loss"]
            assert metrics["eval_loss"] == loss
            got = seen.predict(items[:records])
            assert got.predictions.tolist() == answers[:asked], (records, batch_size)
            assert np.argmax(got.label_ids, -1).tolist() == targets[:asked], (records, batch_size)
    (folder / f"rank{os.environ['RANK']}").touch()


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
