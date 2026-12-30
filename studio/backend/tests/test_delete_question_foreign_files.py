# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The question before a training output or export is deleted names the files in it that Unsloth did not write."""

from __future__ import annotations

import ast
import asyncio
import re
import time
from pathlib import Path

import pytest

from hub.routes import inventory
from hub.services.models import local_model_actions, local_model_files
from hub.utils import host_paths
from utils import account_context
from utils.paths import storage_roots

BACKEND = Path(__file__).resolve().parents[1]
LORA = ["adapter_config.json", "adapter_model.safetensors", "README.md", "tokenizer.json"]
SAVED = ["config.json", "model.safetensors", "tokenizer.json", "export_metadata.json"]
STATE = ["optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"]
STEP = [f"checkpoint-10/{name}" for name in LORA + STATE]
# As Studio and its trainers leave them.
FOLDERS = {
    "lora": LORA
    + STEP
    + ["chat_template.jinja", "unsloth_base_precision.json", "unsloth_row_bound.json"],
    "full": SAVED[:3]
    + ["training_args.bin", "checkpoint-5/config.json", "checkpoint-5/model.safetensors"],
    "own code": ["config.json", "model.safetensors", "modeling_mine.py", "configuration_mine.py"],
    "stopped": STEP,
    "failed": ["unsloth_row_bound.json"],
    "diffusion": [
        "pytorch_lora_weights.safetensors",
        "ema/pytorch_lora_weights.safetensors",
        "samples/20261230-101112-a1b2c3/step-1-0.png",
        *(
            f"checkpoint-5/{n}"
            for n in ("adapter_model.safetensors", "ema_adapter.safetensors", "optimizer.pt")
        ),
        *(f"checkpoint-5/{n}" for n in ("scheduler.pt", "rng_state.pt", "trainer_state.json")),
        ".tmp-checkpoint-10-a1b2c3d4/adapter_model.safetensors",
    ],
    "drafter": LORA
    + ["drafter.json", "mtp_head.safetensors", "eagle3/model.safetensors", "dspark/config.json"],
    "mlx": [
        "adapter_config.json",
        "adapters.safetensors",
        "0000100_adapters.safetensors",
        "optimizer_state.safetensors",
    ],
    "several gpus": STEP
    + [
        f"checkpoint-10/{n}"
        for n in ("optimizer_dcp/__0_0.distcp", "unsloth_dcp_files.json", "ranks.json")
    ],
    "early stopping": LORA + ["checkpoint-10/studio_early_stopping/rank-0.safetensors"],
    "several loras": [f"{lora}/{name}" for lora in ("poems", "code") for name in LORA],
    "merged": SAVED + ["model-00001-of-00002.safetensors", "model.safetensors.index.json"],
    "pruned": SAVED + ["reap_report.json", ".unsloth_reap_owner", "mtp_head.safetensors"],
    "lora gguf": LORA
    + ["my-model-lora-f16.gguf", "unsloth_gguf_lora.json", "export_metadata.json"],
    "merged later": SAVED + [f"lora_adapter_before_merge/{name}" for name in LORA],
    "npu": [
        "m.Q4_K_M.gguf",
        "npu-q4nx/m.Q4_K_M-q4nx/model.q4nx",
        "npu-q4nx/m.Q4_K_M-q4nx/q4nx_source.json",
    ],
    "decision": LORA
    + ["unsloth_decision_config.json", "joint_head.safetensors", "joint_head_config.json"],
}


def _write(root: Path, files) -> Path:
    for name in files:
        path = root / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"{}")
    return root


def _ask(path):
    answer = asyncio.run(inventory.local_delete_plan(str(path), None, True, "t"))
    return answer.foreign, answer.foreign_count


@pytest.fixture
def outputs():
    return Path(storage_roots.outputs_root())


@pytest.mark.parametrize("kind", FOLDERS)
def test_a_folder_as_unsloth_left_it_adds_nothing_to_the_question(outputs, kind):
    assert _ask(_write(outputs / kind, FOLDERS[kind])) == ([], 0)


def test_own_files_and_folders_are_named_three_at_most(outputs):
    own = ["notes.txt", "my-data/a.csv", "my-data/deep/b.csv", "samples/mine.docx", "zz.mp3"]
    run = _write(outputs / "run", LORA + own)
    assert _ask(run) == ([("my-data", 2), ("notes.txt", None), ("samples/mine.docx", None)], 4)
    export = _write(Path(storage_roots.exports_root()) / "run/ck", SAVED + own[:1])
    assert _ask(export) == ([("notes.txt", None)], 1)
    assert _ask(host_paths.cache_reference(str(export))) == _ask(export)


@pytest.mark.parametrize("name", ["unsloth_notes.txt", "unsloth_data.csv", "my imatrix notes.md"])
def test_a_person_may_name_a_file_after_unsloth(outputs, name):
    assert _ask(_write(outputs / "run", [*LORA, "imatrix_unsloth.dat", name])) == (
        [(name, None)],
        1,
    )


def test_nothing_is_read_outside_the_folders_of_the_account_that_asks(outputs, tmp_path):
    run = _write(outputs / "run", LORA + ["notes.txt"])
    outside = _write(tmp_path / "mine", ["notes.txt"])
    assert _ask(outside) == _ask(outputs) == _ask(outputs / ".." / "..") == ([], 0)
    assert _ask(outputs / "gone") == ([], 0)
    try:
        (outputs / "link").symlink_to(outside, target_is_directory = True)
    except OSError:
        pass
    assert _ask(outputs / "link") == ([], 0)
    second = account_context.AccountContext("b" * 32, "second")
    assert account_context.run_as(second, _ask, run) == ([], 0)


def test_a_slow_or_unreadable_folder_leaves_the_question_as_it_is(outputs, monkeypatch):
    run = _write(outputs / "run", LORA + ["notes.txt"])
    monkeypatch.setattr(local_model_actions, "_FOREIGN_SECONDS", 0.1)
    real = local_model_files._walk

    def slow(*args):
        time.sleep(0.4)
        return real(*args)

    monkeypatch.setattr(local_model_files, "_walk", slow)
    assert _ask(run) == ([], 0)
    monkeypatch.setattr(
        local_model_files, "_walk", lambda *_: (_ for _ in ()).throw(PermissionError())
    )
    assert _ask(run) == ([], 0)


# Written elsewhere, or inside a folder that is Studio's as a whole.
ELSEWHERE = {
    "captions.jsonl",
    "metadata.jsonl",
    "metadata.json",
    "dataset_info.json",
    "dataset_infos.json",
    "state.json",
    "schema.json",
    "reap_staging.json",
    "minimax_h3_image_training_adapter_v1.safetensors",
    "weights.pt",
    "studio_early_stopping.safetensors",
}
WRITTEN_INTO = re.compile(r"out_?(?:put_)?dir|save_dir|folder|checkpoint|args\.output_dir")
FILE_NAME = re.compile(
    r"\w[\w.-]*\.(?:json|jsonl|pt|pth|bin|safetensors|png|gguf|q4nx|md|txt|jinja|csv|tmp)"
)


def _strings_in_the_writers():
    """File names anywhere; folder names from *_DIR constants and from joins onto an output folder."""
    files, folders = set(), set()
    for part in ("core/training", "core/export"):
        for source in (BACKEND / part).rglob("*.py"):
            for node in ast.walk(ast.parse(source.read_text(encoding = "utf-8"))):
                into, values = "", []
                if isinstance(node, ast.Constant) and FILE_NAME.fullmatch(str(node.value)):
                    files.add(node.value)
                elif isinstance(node, ast.Assign) and re.search(
                    r"_DIR(NAME)?$", ast.unparse(node.targets[0])
                ):
                    into, values = "folder", [node.value]
                elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    into, values = ast.unparse(node.left), [node.right]
                elif isinstance(node, ast.Call) and ast.unparse(node.func) == "os.path.join":
                    into, values = ast.unparse(node.args[0]), node.args[1:]
                if WRITTEN_INTO.search(into):
                    folders |= {v.value for v in values if isinstance(v, ast.Constant)}
    return files, {
        name for name in folders if re.fullmatch(r"[\w-]+", str(name)) and name != "Modelfile"
    }


def test_every_name_in_the_code_that_trains_and_exports_is_known(tmp_path):
    files, folders = _strings_in_the_writers()
    assert len(files) > 40 and {"eagle3", "samples", "ema", "npu-q4nx", "optimizer_dcp"} <= folders
    _write(tmp_path, [*files, *(f"{name}/README.md" for name in folders)])
    found = local_model_files.foreign_files(tmp_path)
    assert set(found) - ELSEWHERE == set(), "add the name to local_model_files, or to ELSEWHERE"
