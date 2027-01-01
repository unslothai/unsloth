# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import importlib  # noqa: E402
import types  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import pytest  # noqa: E402

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - stub unusable imports
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)


class _Tokenizer:
    chat_template = "{{ messages }}"
    eos_token = "</s>"


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    monkeypatch.setattr(tmod, "ensure_audio_decoding", lambda: True)
    t = tmod.UnslothTrainer()
    t.model_name = "Qwen2ForCausalLM"
    t.tokenizer = _Tokenizer()
    return t


_ROWS = [{"instruction": f"Say {w}", "input": "", "output": w} for w in ("hi", "yes", "no")]


@pytest.mark.parametrize("as_dict", [False, True])
def test_a_saved_to_disk_folder_trains_as_saved(trainer, tmp_path, as_dict):
    from datasets import Dataset, DatasetDict

    saved = tmp_path / "saved"
    dataset = Dataset.from_list(_ROWS)
    (DatasetDict(train = dataset) if as_dict else dataset).save_to_disk(str(saved))

    result = trainer.load_and_format_dataset(None, local_datasets = [str(saved)])

    assert result is not None
    dataset_info, _ = result
    assert dataset_info["final_format"] == "alpaca"
    assert len(dataset_info["dataset"]) == 3


@pytest.mark.parametrize("name", ["state.json", "dataset_dict.json"])
def test_a_folder_with_a_data_file_named_like_a_manifest_still_loads_its_rows(
    trainer, tmp_path, name
):
    folder = tmp_path / "rows"
    folder.mkdir()
    (folder / name).write_text("\n".join(json.dumps(row) for row in _ROWS))

    result = trainer.load_and_format_dataset(None, local_datasets = [str(folder)])

    assert result is not None
    assert len(result[0]["dataset"]) == 3


@pytest.mark.parametrize("layout", ["dataset", "dict", "state_json_rows"])
def test_the_saved_dataset_loader_shared_with_the_mlx_worker(tmp_path, layout):
    from datasets import Dataset, DatasetDict
    from utils.datasets.saved import load_saved_dataset

    folder = tmp_path / layout
    if layout == "state_json_rows":
        folder.mkdir()
        (folder / "state.json").write_text("\n".join(json.dumps(row) for row in _ROWS))
        assert load_saved_dataset(folder) is None
        return
    dataset = Dataset.from_list(_ROWS)
    (DatasetDict(train = dataset) if layout == "dict" else dataset).save_to_disk(str(folder))

    assert load_saved_dataset(folder)["output"] == ["hi", "yes", "no"]


def test_the_mlx_worker_resolves_a_studio_dataset_name_before_the_saved_probe(
    tmp_path, monkeypatch
):
    from datasets import Dataset
    import utils.paths
    from core.training.worker import _resolve_mlx_local_dataset_path
    from utils.datasets.saved import load_saved_dataset

    saved = tmp_path / "datasets" / "my_saved"
    Dataset.from_list(_ROWS).save_to_disk(str(saved))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils.paths, "resolve_dataset_path", lambda name: saved)

    assert load_saved_dataset("my_saved") is None
    assert load_saved_dataset(_resolve_mlx_local_dataset_path("my_saved"))["output"] == [
        "hi",
        "yes",
        "no",
    ]


@pytest.mark.parametrize("with_validation", [False, True])
def test_eval_saved_dict_uses_validation_then_test(trainer, tmp_path, with_validation):
    from datasets import Dataset, DatasetDict

    saved = tmp_path / "saved"
    data = DatasetDict(train = Dataset.from_list(_ROWS), test = Dataset.from_list(_ROWS[:1]))
    if with_validation:
        data["validation"] = Dataset.from_list(_ROWS[:2])
    data.save_to_disk(str(saved))

    train, held = trainer.load_and_format_dataset(
        None, local_datasets = [str(saved)], local_eval_datasets = [str(saved)], eval_steps = 0.5
    )

    assert len(train["dataset"]) == 3
    assert len(held) == (2 if with_validation else 1)


@pytest.mark.parametrize(
    "names",
    [
        ("train", "valid"),
        ("train", "val"),
        ("train", "dev"),
        ("train", "eval"),
        ("test", "train", "val"),
        ("train_sft", "test_sft"),
        ("train", "retrieval"),
        ("train",),
        ("only",),
    ],
)
def test_eval_split_names_match_a_folder_of_data_files(tmp_path, names):
    from datasets import Dataset, DatasetDict
    from utils.datasets.saved import load_saved_dataset
    from utils.paths import EVAL_SPLITS, dataset_files_in_dir

    saved, files = tmp_path / "saved", tmp_path / "files"
    files.mkdir()
    DatasetDict({name: Dataset.from_list([{"text": name}]) for name in names}).save_to_disk(
        str(saved)
    )
    for name in names:
        (files / f"{name}.jsonl").write_text(json.dumps({"text": name}))

    picked = [path.stem for path in dataset_files_in_dir(files, EVAL_SPLITS)]
    expected = picked[0] if len(picked) == 1 else "train"
    assert load_saved_dataset(saved, EVAL_SPLITS)["text"] == [expected]
    assert load_saved_dataset(saved)["text"] == ["train" if "train" in names else names[0]]


def test_the_mlx_worker_evaluates_on_the_held_out_split(tmp_path):
    import ast
    import inspect

    from core.training import worker
    from datasets import Dataset, DatasetDict, IterableDataset
    from utils.paths import EVAL_SPLITS

    # The function around _load_local only runs on Apple Silicon.
    tree = ast.parse(inspect.getsource(worker._run_mlx_training))
    load_local = next(n for n in ast.walk(tree) if getattr(n, "name", None) == "_load_local")
    statuses = []
    namespace = {
        **vars(worker),
        "dataset_streaming": False,
        "_send": lambda _kind, status_message: statuses.append(status_message),
    }
    exec(compile(ast.Module([load_local], []), "<mlx>", "exec"), namespace)

    saved = str(tmp_path / "saved")
    DatasetDict(train = Dataset.from_list(_ROWS), val = Dataset.from_list(_ROWS[:1])).save_to_disk(
        saved
    )
    assert len(namespace["_load_local"]([saved])) == 3
    assert len(namespace["_load_local"]([saved], EVAL_SPLITS)) == 1

    namespace["dataset_streaming"] = True
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row) + "\n" for row in _ROWS))
    for path in (saved, str(rows)):
        loaded = namespace["_load_local"]([path])
        assert isinstance(loaded, IterableDataset)
        assert list(loaded) == _ROWS
    assert len(list(namespace["_load_local"]([saved], EVAL_SPLITS))) == 1
    assert statuses == ["Streaming local files..."]


def test_a_saved_to_disk_eval_folder_loads_as_saved(trainer, tmp_path):
    from datasets import Dataset

    train, evals = tmp_path / "train", tmp_path / "eval"
    Dataset.from_list(_ROWS).save_to_disk(str(train))
    Dataset.from_list(_ROWS[:2]).save_to_disk(str(evals))

    result = trainer.load_and_format_dataset(
        None, local_datasets = [str(train)], local_eval_datasets = [str(evals)], eval_steps = 0.5
    )

    assert result is not None
    assert len(result[1]) == 2


@pytest.mark.parametrize("escape", ["state_file", "state_file_beside_dict", "dict_split"])
def test_a_saved_manifest_pointing_outside_its_folder_is_refused(tmp_path, escape):
    from datasets import Dataset, DatasetDict
    from utils.datasets.saved import load_saved_dataset

    Dataset.from_list(_ROWS).save_to_disk(str(tmp_path / "outside"))
    folder = tmp_path / "saved"
    if escape in ("state_file", "state_file_beside_dict"):
        Dataset.from_list(_ROWS).save_to_disk(str(folder))
        state = json.loads((folder / "state.json").read_text())
        arrow = next((tmp_path / "outside").glob("*.arrow")).name
        state["_data_files"] = [{"filename": f"../outside/{arrow}"}]
        (folder / "state.json").write_text(json.dumps(state))
        if escape == "state_file_beside_dict":
            # load_from_disk reads the folder's own state.json even when it also lists splits.
            Dataset.from_list(_ROWS).save_to_disk(str(folder / "part"))
            (folder / "dataset_dict.json").write_text(json.dumps({"splits": ["part"]}))
    else:
        DatasetDict(train = Dataset.from_list(_ROWS)).save_to_disk(str(folder))
        (folder / "dataset_dict.json").write_text(json.dumps({"splits": ["../outside"]}))

    with pytest.raises(ValueError, match = "outside its folder"):
        load_saved_dataset(folder)


@pytest.mark.skipif(os.name == "nt", reason = "Windows cannot name a folder with '::'")
@pytest.mark.parametrize("where", ["folder", "split"])
def test_a_url_chain_in_a_saved_dataset_path_is_refused(tmp_path, where):
    # datasets reads "notes::1" as the URL chain "notes" :: "1" and loads "notes", not the folder that was checked.
    from datasets import Dataset, DatasetDict
    from utils.datasets.saved import load_saved_dataset

    Dataset.from_list(_ROWS).save_to_disk(str(tmp_path / "outside"))
    arrow = next((tmp_path / "outside").glob("*.arrow"))
    decoy = tmp_path / "notes"
    Dataset.from_list(_ROWS).save_to_disk(str(decoy))
    state = json.loads((decoy / "state.json").read_text())
    state["_data_files"] = [{"filename": str(arrow)}]
    (decoy / "state.json").write_text(json.dumps(state))
    chained = tmp_path / "notes::1"
    chained.mkdir()
    (chained / "dataset_info.json").write_text((decoy / "dataset_info.json").read_text())
    (chained / "state.json").write_text(json.dumps({**state, "_data_files": []}))
    folder = chained
    if where == "split":
        folder = tmp_path
        (tmp_path / "dataset_dict.json").write_text(json.dumps({"splits": ["notes::1"]}))

    with pytest.raises(ValueError, match = "::"):
        load_saved_dataset(folder)


@pytest.mark.parametrize("where", ["dict_split", "state_file"])
@pytest.mark.parametrize("share", [r"\\attacker\share\x", "//attacker/share/x"])
def test_a_saved_manifest_naming_a_share_is_refused_before_any_probe(
    tmp_path, monkeypatch, where, share
):
    from datasets import Dataset, DatasetDict
    from utils.datasets.saved import load_saved_dataset

    folder = tmp_path / "saved"
    if where == "dict_split":
        DatasetDict(train = Dataset.from_list(_ROWS)).save_to_disk(str(folder))
        (folder / "dataset_dict.json").write_text(json.dumps({"splits": ["train", share]}))
    else:
        Dataset.from_list(_ROWS).save_to_disk(str(folder))
        state = json.loads((folder / "state.json").read_text())
        state["_data_files"] = [{"filename": share}]
        (folder / "state.json").write_text(json.dumps(state))

    touched = []
    for name in ("is_file", "is_dir", "exists", "resolve", "stat"):
        real = getattr(Path, name)

        def spy(
            self,
            *args,
            _real = real,
            **kwargs,
        ):
            if "attacker" in str(self):
                touched.append(str(self))
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, spy)

    with pytest.raises(ValueError, match = "network or device path"):
        load_saved_dataset(folder)
    assert touched == []
