# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest
import typer
import yaml
from typer.testing import CliRunner

import unsloth_cli.commands.eval as evalmod


def _tokenizer(**kw):
    return SimpleNamespace(
        encode = lambda text, add_special_tokens = True: text.split(),
        apply_chat_template = lambda messages, **_: " ".join(
            [kw.get("chat_template") or ""] + [m["content"] for m in messages]
        ),
        **kw,
    )


def _stub_seq2seq_names(monkeypatch, names):
    auto = types.ModuleType("transformers.models.auto.modeling_auto")
    auto.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES = dict.fromkeys(names)
    monkeypatch.setitem(sys.modules, "transformers.models.auto.modeling_auto", auto)


def _eval_app():
    cli = typer.Typer()
    cli.command()(evalmod.evaluate)
    return cli


def _run(*args):
    return CliRunner().invoke(_eval_app(), list(args))


@pytest.mark.parametrize(
    "content, expected",
    [
        (json.dumps({"base_model_name_or_path": "unsloth/Llama-3.2-1B"}), "unsloth/Llama-3.2-1B"),
        ("not json", None),
        ("[1, 2]", None),
    ],
)
def test_resolve_base_model_from_local_adapter(tmp_path, content, expected):
    (tmp_path / "adapter_config.json").write_text(content)
    assert evalmod.resolve_base_model(str(tmp_path)) == expected


def test_resolve_base_model_plain_dir_and_non_hub_name(tmp_path):
    assert evalmod.resolve_base_model(str(tmp_path)) is None
    assert evalmod.resolve_base_model("not a repo id") is None


@pytest.mark.parametrize(
    "key, expected",
    [
        ("question", "{{question}}"),
        ("expected answer", "expected answer"),
        ("if", "if"),
        ("none", "none"),
    ],
)
def test_doc_column(key, expected):
    assert evalmod._doc_column(key) == expected


def test_resolve_tasks_plain_names():
    names, includes = evalmod.resolve_tasks("gsm8k, mmlu ,", "q", "a", Path("/unused"))
    assert names == ["gsm8k", "mmlu"]
    assert includes == []


@pytest.mark.parametrize("tasks", ["", " , ", "gsm8k,gsm8k"])
def test_resolve_tasks_rejects_empty_and_duplicates(tasks, tmp_path):
    with pytest.raises(ValueError):
        evalmod.resolve_tasks(tasks, "q", "a", tmp_path)


def test_resolve_tasks_missing_files(tmp_path):
    for missing in ("nope.jsonl", "nope.yaml"):
        with pytest.raises(FileNotFoundError):
            evalmod.resolve_tasks(str(tmp_path / missing), "q", "a", tmp_path)


def _read_dataset_task(path):
    # Read the generated YAML without importing its !function target.
    return yaml.load(path.read_text(), Loader = yaml.BaseLoader)


def _indexed_task_name(path):
    # lm-eval names a task by the group:/task: key inside the file, never by its file name.
    cfg = _read_dataset_task(path)
    return cfg.get("group") or cfg["task"]


def _staged_custom_task(custom_dir):
    (staged,) = Path(custom_dir).glob("*.yaml")
    return staged


def test_dataset_task_yaml(tmp_path):
    data = tmp_path / "qa.jsonl"
    data.write_text('{"question": "1+1?", "answer": "2"}\n')
    names, includes = evalmod.resolve_tasks(str(data), "question", "answer", tmp_path / "tmp")
    assert names == ["qa"]
    spec = _read_dataset_task(Path(includes[0], "qa.yaml"))
    assert spec["dataset_path"] == "json"
    assert spec["dataset_kwargs"] == {"data_files": str(data.resolve())}
    assert spec["doc_to_text"] == "{{question}}"
    assert spec["fewshot_split"] == "train"
    assert spec["metric_list"][0]["metric"] == "exact_match"


@pytest.mark.parametrize(
    "answer, predictions, scores",
    [
        ('["red", "blue"]', ('["red", "blue"]', "red"), (1.0, 0.0)),
        ("red", ("red", "blue"), (1.0, 0.0)),
        (2, ("2", "3"), (1.0, 0.0)),
        (["red", "blue"], ("red", "green"), (1.0, 0.0)),
    ],
)
def test_local_dataset_scores_literal_answers_and_formats_fewshot(
    tmp_path, answer, predictions, scores
):
    tasks = pytest.importorskip("lm_eval.tasks")
    data = tmp_path / "qa.jsonl"
    other = ["green"] if isinstance(answer, list) else answer
    rows = [{"question": "First?", "answer": answer}, {"question": "Second?", "answer": other}]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")

    names, includes = evalmod.resolve_tasks(str(data), "question", "answer", tmp_path / "tasks")
    manager = tasks.TaskManager(include_defaults = False, include_path = includes)
    task = manager.load_task_or_group(names)["qa"]
    first, second = task.test_docs()

    assert (
        tuple(
            task.process_results(first, [prediction])["exact_match"] for prediction in predictions
        )
        == scores
    )

    task.set_fewshot_seed(0)
    display_answer = answer[0] if isinstance(answer, list) else str(answer)
    assert task.fewshot_context(second, num_fewshot = 1) == f"First? {display_answer}\n\nSecond?"


def test_csv_task_preserves_prompt_and_gold_text(tmp_path):
    tasks = pytest.importorskip("lm_eval.tasks")
    data = tmp_path / "codes.csv"
    data.write_text("item code,label,id\n001,007,1\n010,042,2\n011,NA,3\n", encoding = "utf-8")
    names, includes = evalmod.resolve_tasks(str(data), "item code", "label", tmp_path / "tasks")
    task = tasks.TaskManager(include_defaults = False, include_path = includes).load_task_or_group(
        names
    )["codes"]
    first, _, last = task.test_docs()
    assert task.doc_to_text(first) == "001"
    assert task.doc_to_target(first) == "007"
    assert task.process_results(first, ["007"])["exact_match"] == 1.0
    assert task.process_results(first, ["7"])["exact_match"] == 0.0
    assert task.doc_to_target(last) == "NA"
    assert first["id"] == 1


def test_csv_missing_values_across_reader_chunks(tmp_path):
    tasks = pytest.importorskip("lm_eval.tasks")
    data = tmp_path / "codes.csv"
    # Datasets reads 10,000 rows at a time. The first chunk establishes an integer id.
    data.write_text("question,answer,id\n" + "001,NA,1\n" * 10_000 + ",,NA\n", encoding = "utf-8")
    names, includes = evalmod.resolve_tasks(str(data), "question", "answer", tmp_path / "tasks")
    task = tasks.TaskManager(include_defaults = False, include_path = includes).load_task_or_group(
        names
    )["codes"]
    docs = task.test_docs()
    assert len(docs) == 10_001
    assert docs[0] == {"question": "001", "answer": "NA", "id": 1}
    assert docs[-1] == {"question": None, "answer": None, "id": None}
    assert task.process_results(docs[-1], [""])["exact_match"] == 0.0
    assert task.process_results(docs[-1], ["None"])["exact_match"] == 0.0


def _score_generation(tmp_path, rows, generation):
    tasks = pytest.importorskip("lm_eval.tasks")
    from lm_eval.api.instance import Instance

    data = tmp_path / "qa.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
    names, includes = evalmod.resolve_tasks(str(data), "question", "answer", tmp_path / "tasks")
    manager = tasks.TaskManager(include_defaults = False, include_path = includes)
    task = manager.load_task_or_group(names)["qa"]
    doc = task.test_docs()[0]
    for stop in task.config.generation_kwargs["until"]:
        generation = generation.split(stop)[0]
    instance = Instance("generate_until", doc, ("", {}), 0)
    instance.resps = [generation]
    for ensemble in task._filters:
        ensemble.apply([instance])
    return task.process_results(doc, [instance.filtered_resps["strip"]])["exact_match"]


@pytest.mark.parametrize(
    "answer, generation, score",
    [
        ("red\nblue", "red\nblue", 1.0),
        ("red\nblue", " red\nblue\n\nNext question?", 1.0),
        ("red\nblue", "red", 0.0),
        ("red\nblue\n", "red\nblue", 1.0),
        (["blue\nred\n"], "blue\nred", 1.0),
        ("    return 2", "return 2", 0.0),
        ("    return 2", "    return 2", 1.0),
        ("    return 2", "  return 2", 0.0),
        ("\n    return 2", "\n    return 2", 1.0),
        ("def f():\n\n    return 1", "def f():\n\n    return 1\n", 1.0),
        (["red\nblue", "blue\nred"], "blue\nred", 1.0),
        (["2", "two\nlines"], "2\nBecause 1+1 is 2.", 1.0),
        (["2", "two\nlines"], "two\nlines", 1.0),
        (["red", None], "None", 0.0),
        ([2, 3], "3", 1.0),
        ([["red", "blue"], ["green", "purple"]], "green", 1.0),
        ([], "[]", 1.0),
        ([["red"], [None]], "[None]", 0.0),
        ([[], [None]], "[[], [None]]", 1.0),
        (None, "None", 0.0),
        (None, "", 0.0),
    ],
)
def test_local_dataset_scores_multiline_answers(tmp_path, answer, generation, score):
    # the dataset loader needs one type per column
    other = answer if isinstance(answer, list) else "2"
    rows = [{"question": "Colors?", "answer": answer}, {"question": "1+1?", "answer": other}]
    assert _score_generation(tmp_path, rows, generation) == score


@pytest.mark.parametrize(
    "answer, response, expected_stop",
    [
        ("red\r\nblue", "red\nblue", "\n\n"),
        ("red\nblue", "red\r\nblue", "\n\n"),
        ("def f():\r\n\r\n    return 1", "def f():\n\n    return 1", "\n\n\n"),
        ("red\r\nblue", "red\r\nblue", "\r\n\r\n"),
    ],
)
def test_local_dataset_matches_windows_and_unix_line_endings(
    tmp_path, answer, response, expected_stop
):
    data = tmp_path / "qa.jsonl"
    row = {"question": "Write the answer", "answer": answer}
    data.write_text(json.dumps(row) + "\n", encoding = "utf-8")
    out = tmp_path / "tasks"
    evalmod.make_dataset_task(data, "question", "answer", out, "qa")

    spec = _read_dataset_task(out / "qa.yaml")
    stops = spec["generation_kwargs"]["until"]
    scorer = runpy.run_path(str(next(out.glob("_target_*.py"))))
    assert expected_stop in stops
    stop = expected_stop
    generated = (response + stop + "extra text").split(stop, 1)[0]
    assert scorer["process_results"](row, [generated])["exact_match"] == 1.0
    assert scorer["doc_to_target"](row) == answer


@pytest.mark.parametrize("other", ["4", "red\n\nblue"])
@pytest.mark.parametrize("generation, score", [("2\nBecause 1+1 is 2.", 1.0), ("\n2", 0.0)])
def test_single_line_answer_still_ends_at_the_first_newline(tmp_path, other, generation, score):
    rows = [{"question": "1+1?", "answer": "2\n"}, {"question": "2+2?", "answer": other}]
    assert _score_generation(tmp_path, rows, generation) == score


def test_fewshot_examples_end_on_the_stop_sequence(tmp_path):
    tasks = pytest.importorskip("lm_eval.tasks")
    data = tmp_path / "qa.jsonl"
    rows = [
        {"question": "First?", "answer": "def f():\n\n    return 1"},
        {"question": "Second?", "answer": "x"},
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
    names, includes = evalmod.resolve_tasks(str(data), "question", "answer", tmp_path / "tasks")
    manager = tasks.TaskManager(include_defaults = False, include_path = includes)
    task = manager.load_task_or_group(names)["qa"]
    task.set_fewshot_seed(0)
    context = task.fewshot_context(task.test_docs()[1], num_fewshot = 1)
    stop = task.config.generation_kwargs["until"][0]
    assert context == f"First? def f():\n\n    return 1{stop}Second?"


def test_fewshot_examples_show_gold_as_written(tmp_path):
    tasks = pytest.importorskip("lm_eval.tasks")
    data = tmp_path / "qa.jsonl"
    rows = [
        {"question": "def g():", "answer": "\n    return 2"},
        {"question": "Next?", "answer": "x"},
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
    names, includes = evalmod.resolve_tasks(str(data), "question", "answer", tmp_path / "tasks")
    task = tasks.TaskManager(include_defaults = False, include_path = includes).load_task_or_group(
        names
    )["qa"]
    task.set_fewshot_seed(0)
    assert (
        task.fewshot_context(task.test_docs()[1], num_fewshot = 1)
        == "def g(): \n    return 2\n\nNext?"
    )


def test_stop_sequence_reads_long_csv_fields_and_unicode_separators(tmp_path):
    csv_file = tmp_path / "qa.csv"
    csv_file.write_text(f'question,answer\n"{"x" * 200_000}","red\nblue"\n', encoding = "utf-8")
    assert evalmod._stop_sequence(csv_file, "answer") == "\n\n"
    jsonl = tmp_path / "qa.jsonl"
    # trailing newlines do not widen the stop
    rows = [{"question": "a\u2028b", "answer": "x\ny\n\n"}, {"question": "c", "answer": "3"}]
    jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii = False) + "\n" for r in rows), encoding = "utf-8"
    )
    assert evalmod._stop_sequence(jsonl, "answer") == "\n\n"


def test_stop_sequence_names_the_bad_jsonl_line(tmp_path):
    jsonl = tmp_path / "qa.jsonl"
    jsonl.write_text('{"question": "a", "answer": "b"}\n{"question": oops}\n', encoding = "utf-8")
    with pytest.raises(ValueError, match = r"qa\.jsonl' line 2 is not valid JSON"):
        evalmod._stop_sequence(jsonl, "answer")


def test_dataset_task_stays_clear_of_names_requested_alongside(tmp_path):
    (tmp_path / "gsm8k.jsonl").write_text("{}\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "gsm8k.csv").write_text("question,answer\n")
    names, _ = evalmod.resolve_tasks(
        f"gsm8k,{tmp_path / 'gsm8k.jsonl'},{tmp_path / 'sub' / 'gsm8k.csv'}",
        "q",
        "a",
        tmp_path / "tmp",
    )
    assert names == ["gsm8k", "gsm8k_2", "gsm8k_3"]


def test_dataset_tasks_keep_both_specs_when_stems_differ_only_by_case(tmp_path):
    data = [tmp_path / "qa.jsonl", tmp_path / "QA.csv"]
    data[0].write_text("{}\n")
    data[1].write_text("q,a\n")
    names, _ = evalmod.resolve_tasks(",".join(map(str, data)), "q", "a", tmp_path / "tmp")
    generated = tmp_path / "tmp" / "generated"
    specs = [_read_dataset_task(path) for path in generated.glob("*.yaml")]
    assert len(specs) == len(names) == 2
    assert {s["task"]: s["dataset_kwargs"]["data_files"] for s in specs} == {
        name: str(path.resolve()) for name, path in zip(names, data)
    }


def test_dataset_task_skips_occupied_spec_and_reserved_suffix(tmp_path):
    # Exercise an occupied path even on a case-sensitive filesystem.
    generated = tmp_path / "generated"
    generated.mkdir()
    existing = generated / "qa.yaml"
    existing.write_text("task: earlier\n")
    data = tmp_path / "qa.jsonl"
    data.write_text("{}\n")
    names, _ = evalmod.resolve_tasks(f"{data},qa_2", "q", "a", tmp_path)
    assert names == ["qa_3", "qa_2"]
    assert _indexed_task_name(existing) == "earlier"
    assert _indexed_task_name(generated / "qa_3.yaml") == "qa_3"


@pytest.mark.parametrize("suffix", [".yaml", ".yml"])
@pytest.mark.parametrize("dataset_first", [True, False])
def test_dataset_task_avoids_explicit_yaml_name(tmp_path, suffix, dataset_first):
    data = tmp_path / "qa.jsonl"
    data.write_text("{}\n")
    task = tmp_path / f"custom{suffix}"
    task.write_text("task: qa\ndataset_path: json\n")
    entries = [data, task] if dataset_first else [task, data]
    names, includes = evalmod.resolve_tasks(",".join(map(str, entries)), "q", "a", tmp_path / "tmp")
    assert names == (["qa_2", "qa"] if dataset_first else ["qa", "qa_2"])
    generated = (tmp_path / "tmp" / "generated").resolve()
    custom = (tmp_path / "tmp" / "custom").resolve()
    assert includes == list(map(str, [generated, custom] if dataset_first else [custom, generated]))
    spec = _read_dataset_task(generated / "qa_2.yaml")
    assert spec["task"] == "qa_2"
    assert spec["dataset_kwargs"] == {"data_files": str(data.resolve())}
    assert yaml.safe_load(_staged_custom_task(custom).read_text())["task"] == "qa"


@pytest.mark.parametrize("dataset_first", [True, False])
def test_dataset_task_avoids_explicit_group_name(tmp_path, dataset_first):
    data = tmp_path / "suite.csv"
    data.write_text("q,a\n")
    group = tmp_path / "custom.yaml"
    group.write_text("group: suite\ntask: [a, b]\n")
    entries = [data, group] if dataset_first else [group, data]
    names, includes = evalmod.resolve_tasks(",".join(map(str, entries)), "q", "a", tmp_path / "tmp")
    assert names == (["suite_2", "suite"] if dataset_first else ["suite", "suite_2"])
    generated = (tmp_path / "tmp" / "generated").resolve()
    assert includes == list(
        map(
            str,
            [generated, tmp_path.resolve()] if dataset_first else [tmp_path.resolve(), generated],
        )
    )
    spec = _read_dataset_task(generated / "suite_2.yaml")
    assert spec["task"] == "suite_2"
    assert spec["dataset_kwargs"]["data_files"] == str(data.resolve())


@pytest.mark.parametrize("dataset_first", [True, False])
def test_dataset_tasks_avoid_explicit_yaml_numeric_suffixes(tmp_path, dataset_first):
    data = [tmp_path / "qa.jsonl", tmp_path / "qa.csv"]
    data[0].write_text("{}\n")
    data[1].write_text("q,a\n")
    tasks = [tmp_path / "custom.yaml", tmp_path / "other.yaml"]
    tasks[0].write_text("task: qa\n")
    tasks[1].write_text("task: qa_2\n")
    entries = data + tasks if dataset_first else tasks + data
    names, _ = evalmod.resolve_tasks(",".join(map(str, entries)), "q", "a", tmp_path / "tmp")
    assert names == (
        ["qa_3", "qa_4", "qa", "qa_2"] if dataset_first else ["qa", "qa_2", "qa_3", "qa_4"]
    )
    for name, path in zip(["qa_3", "qa_4"], data):
        spec = _read_dataset_task(tmp_path / "tmp" / "generated" / f"{name}.yaml")
        assert spec["task"] == name
        assert spec["dataset_kwargs"]["data_files"] == str(path.resolve())


@pytest.mark.parametrize("duplicate", ["yaml", "same_yaml", "plain_first", "plain_last"])
def test_explicit_yaml_names_still_reject_duplicates(tmp_path, duplicate):
    task = tmp_path / "custom.yaml"
    task.write_text("task: qa\n")
    other = tmp_path / "other.yaml"
    other.write_text("task: qa\n")
    entries = {
        "yaml": [str(task), str(other)],
        "same_yaml": [str(task), str(task)],
        "plain_first": ["qa", str(task)],
        "plain_last": [str(task), "qa"],
    }[duplicate]
    with pytest.raises(ValueError, match = "Duplicate task 'qa' in --tasks"):
        evalmod.resolve_tasks(",".join(entries), "q", "a", tmp_path / "tmp")


def test_standalone_yaml_is_copied_alone(tmp_path):
    (tmp_path / "broken.yaml").write_text("task: [unclosed\n")
    task = tmp_path / "mine.yml"
    task.write_text("task: my_task\ndataset_path: json\n")
    names, includes = evalmod.resolve_tasks(str(task), "q", "a", tmp_path / "tmp")
    assert names == ["my_task"]
    (staged,) = Path(includes[0]).iterdir()
    assert staged.suffix == ".yaml" and staged.read_text() == task.read_text()
    assert _indexed_task_name(staged) == "my_task"


def test_group_yaml_puts_its_directory_on_the_include_path(tmp_path):
    group = tmp_path / "suite.yaml"
    group.write_text("group: suite\ntask: [a, b]\n")
    names, includes = evalmod.resolve_tasks(str(group), "q", "a", tmp_path / "tmp")
    assert names == ["suite"]
    assert includes == [str(tmp_path.resolve())]


def test_function_tag_yaml_uses_its_directory(tmp_path):
    task = tmp_path / "fn.yaml"
    task.write_text("task: fn_task\ndoc_to_text: !function utils.doc_to_text\n")
    names, includes = evalmod.resolve_tasks(str(task), "q", "a", tmp_path / "tmp")
    assert names == ["fn_task"]
    assert includes == [str(tmp_path.resolve())]


@pytest.mark.parametrize(
    "filename, content",
    [
        ("bad.yaml", "task: [unclosed\n"),
        ("list.yaml", "- a\n- b\n"),
        ("noname.yaml", "dataset_path: json\n"),
        ("group_no_name.yaml", "task: [a, b]\n"),
        ("sibling.yml", "group: g\ntask: [a]\n"),
    ],
)
def test_invalid_yaml_tasks(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_text(content)
    with pytest.raises(ValueError):
        evalmod.resolve_tasks(str(path), "q", "a", tmp_path / "tmp")


def _fake_torch(
    cuda_count = 0,
    mps = False,
    xpu_count = 0,
):
    xpu = SimpleNamespace(is_available = lambda: xpu_count > 0, device_count = lambda: xpu_count)
    return SimpleNamespace(
        cuda = SimpleNamespace(is_available = lambda: cuda_count > 0, device_count = lambda: cuda_count),
        backends = SimpleNamespace(mps = SimpleNamespace(is_available = lambda: mps)),
        xpu = xpu,
    )


@pytest.mark.parametrize(
    "device, ok",
    [
        ("cpu", True),
        ("cuda", True),
        ("cuda:1", True),
        ("cuda:2", False),
        ("cuda:01", False),
        ("cpu:0", False),
        ("mps", False),
        ("xpu", False),
        ("xpu:0", True),
        ("npu:0", False),
        ("tpu", False),
    ],
)
def test_hf_device_error(monkeypatch, device, ok):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda_count = 2, xpu_count = 1))
    assert (evalmod._hf_device_error(device) is None) is ok


def test_hflm_4bit_passes_a_quantization_config_not_load_in_4bit():
    # transformers without torch cannot build BitsAndBytesConfig (macOS runners)
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BitsAndBytesConfig

    class _Base:
        def _create_model(
            self,
            pretrained,
            quantization_config = None,
            **kwargs,
        ):
            self.seen = dict(kwargs, quantization_config = quantization_config)

    lm = evalmod._hflm_4bit(_Base)()
    lm._create_model(pretrained = "x", load_in_4bit = True, quantization_config = None)
    assert "load_in_4bit" not in lm.seen
    assert isinstance(lm.seen["quantization_config"], BitsAndBytesConfig)
    assert lm.seen["quantization_config"].load_in_4bit is True

    prequantized = object()
    lm._create_model(pretrained = "x", load_in_4bit = True, quantization_config = prequantized)
    assert lm.seen["quantization_config"] is prequantized


def test_metric_number_and_render(capsys):
    np = pytest.importorskip("numpy")
    assert evalmod._metric_number(np.float32(0.5)) == 0.5
    assert evalmod._metric_number("x") is None
    evalmod._render_results(
        {
            "results": {
                "gsm8k": {"exact_match,strict": np.float32(0.3), "exact_match_stderr,strict": 0.01}
            },
            "groups": {"mmlu": {"acc,none": 0.45, "alias": "mmlu"}},
        }
    )
    out = capsys.readouterr().out
    assert "0.3000" in out and "0.0100" in out and "0.4500" in out


def test_eval_missing_lm_eval_shows_hint(monkeypatch):
    monkeypatch.delitem(sys.modules, "lm_eval", raising = False)
    monkeypatch.setattr(evalmod, "find_spec", lambda name: None)
    result = _run("fake/model", "--tasks", "gsm8k")
    assert result.exit_code == 1, result.output
    assert "pip install unsloth[eval]" in result.output


@pytest.fixture
def env(monkeypatch):
    calls = {"task_managers": 0}

    class _FakeFLM:
        @classmethod
        def from_pretrained(
            cls,
            model_name = None,
            **kw,
        ):
            calls["model_name"] = model_name
            calls["load_kwargs"] = kw
            model = SimpleNamespace(
                get_input_embeddings = lambda: SimpleNamespace(weight = SimpleNamespace(shape = (10, 4))),
                resize_token_embeddings = lambda n: calls.__setitem__("resized", n),
            )
            return model, _tokenizer(name = "tok", chat_template = calls.get("chat_template"))

        @classmethod
        def for_inference(cls, model):
            calls["for_inference"] = True

    class _FakeHFLM:
        def __init__(
            self,
            pretrained = None,
            tokenizer = None,
            batch_size = None,
            max_length = None,
            enable_thinking = None,
            **kw,
        ):
            calls["hflm"] = dict(
                kw,
                pretrained = pretrained,
                batch_size = batch_size,
                max_length = max_length,
                enable_thinking = enable_thinking,
            )
            self.tokenizer = tokenizer

    class _FakeTaskManager:
        def __init__(
            self,
            include_path = None,
            include_defaults = True,
        ):
            calls["task_managers"] += 1
            calls["include_path"] = include_path
            calls["include_defaults"] = include_defaults
            self.all_tasks = ["gsm8k", "mmlu", "mmlu_a", "mmlu_b"] if include_defaults else []
            for directory in include_path or []:
                self.all_tasks += [_indexed_task_name(p) for p in Path(directory).glob("**/*.yaml")]

        def match_tasks(self, patterns):
            import fnmatch
            return [t for p in patterns for t in self.all_tasks if fnmatch.fnmatch(t, p)]

    def _simple_evaluate(
        model = None,
        model_args = None,
        tasks = None,
        confirm_run_unsafe_code = False,
        **kw,
    ):
        calls.update(model = model, model_args = model_args, tasks = tasks, kwargs = kw)
        calls["confirm_run_unsafe_code"] = confirm_run_unsafe_code
        np = pytest.importorskip("numpy")
        return {"results": {"gsm8k": {"exact_match,strict": np.float64(0.42)}}, "configs": {}}

    unsloth_mod = types.ModuleType("unsloth")
    unsloth_mod.FastLanguageModel = _FakeFLM
    lm_eval_mod = types.ModuleType("lm_eval")
    lm_eval_mod.simple_evaluate = _simple_evaluate
    hf_mod = types.ModuleType("lm_eval.models.huggingface")
    hf_mod.HFLM = _FakeHFLM
    tasks_mod = types.ModuleType("lm_eval.tasks")
    tasks_mod.TaskManager = _FakeTaskManager
    peft_mod = types.ModuleType("peft")
    peft_mod.PeftModel = SimpleNamespace(
        from_pretrained = lambda m, path: calls.__setitem__("peft", path) or m
    )
    hub_mod = types.ModuleType("huggingface_hub")
    hub_mod.hf_hub_download = hub_mod.list_repo_files = lambda *a, **k: (_ for _ in ()).throw(
        OSError()
    )
    for name, mod in {
        "unsloth": unsloth_mod,
        "torch": _fake_torch(),
        "huggingface_hub": hub_mod,
        "peft": peft_mod,
        "lm_eval": lm_eval_mod,
        "lm_eval.models": types.ModuleType("lm_eval.models"),
        "lm_eval.models.huggingface": hf_mod,
        "lm_eval.tasks": tasks_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(evalmod, "find_spec", lambda name: object())
    monkeypatch.setattr(evalmod, "_four_bit_runs_here", lambda: True)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    return calls


def test_unsloth_backend_writes_results(env, tmp_path):
    result = _run("fake/model", "--tasks", "gsm8k", "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["model_name"] == "fake/model"
    assert env["load_kwargs"]["load_in_4bit"] is True
    assert env["for_inference"]
    assert env["hflm"]["max_length"] == 2048 and env["hflm"]["batch_size"] == "auto"
    assert env["tasks"] == ["gsm8k"] and env["task_managers"] == 1
    assert env["kwargs"]["log_samples"] is False
    saved = json.loads((tmp_path / "out" / "results.json").read_text())
    assert saved["results"]["gsm8k"]["exact_match,strict"] == 0.42


def test_eval_dataset_before_yaml_with_same_task_name(env, tmp_path):
    data = tmp_path / "qa.jsonl"
    data.write_text("{}\n")
    task = tmp_path / "custom.yaml"
    task.write_text("task: qa\ndataset_path: json\n")
    result = _run("fake/model", "--tasks", f"{data},{task}", "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["tasks"] == ["qa_2", "qa"]
    assert env["task_managers"] == 1


@pytest.mark.parametrize(
    "template, tasks, flags, expected",
    [
        ("{{ messages }}", "qa.jsonl", [], True),
        ("{{ messages }}", "qa.jsonl,qa.csv", [], True),
        (None, "qa.jsonl", [], False),
        ("{{ messages }}", "gsm8k", [], False),
        ("{{ messages }}", "gsm8k,qa.jsonl", [], False),
        ("{{ messages }}", "qa.jsonl,gsm8k", [], False),
        ("{{ messages }}", "qa.jsonl", ["--no-chat-template"], False),
        ("{{ messages }}", "gsm8k", ["--chat-template"], True),
        ("{{ messages }}", "mmlu", ["--chat-template"], True),
    ],
)
def test_dataset_tasks_are_prompted_through_the_chat_template(
    env, tmp_path, template, tasks, flags, expected
):
    env["chat_template"] = template
    (tmp_path / "qa.jsonl").write_text('{"question": "q", "answer": "a"}\n')
    (tmp_path / "qa.csv").write_text("question,answer\nq,a\n")
    tasks = ",".join(t if "." not in t else str(tmp_path / t) for t in tasks.split(","))
    result = _run("fake/model", "--tasks", tasks, *flags, "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["kwargs"]["apply_chat_template"] is expected
    saved = json.loads((tmp_path / "out" / "results.json").read_text())
    assert saved["config"]["apply_chat_template"] is expected
    dataset_only = all(t.endswith((".jsonl", ".csv")) for t in tasks.split(","))
    assert env["hflm"]["enable_thinking"] is (False if dataset_only else None)
    assert ("alongside other tasks" in result.output) is (
        "gsm8k," in tasks or tasks.endswith(",gsm8k")
    )
    assert ("prompting with the model's chat template" in result.output) is (expected and not flags)


def test_explicit_chat_template_refuses_a_tokenizer_without_one(env, tmp_path):
    result = _run("fake/model", "--tasks", "gsm8k", "--chat-template", "-o", str(tmp_path / "o"))
    assert result.exit_code == 2 and "has no chat template" in result.output
    assert "kwargs" not in env


@pytest.mark.parametrize("template, expected", [("t", True), (None, False)])
def test_hf_backend_reads_chat_template_from_the_tokenizer_lm_eval_loads(
    env, tmp_path, monkeypatch, template, expected
):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    (adapter / "tokenizer.json").write_text("{}")
    loaded = []
    tok = types.ModuleType("transformers")
    tok.AutoTokenizer = SimpleNamespace(
        from_pretrained = lambda path, **kw: loaded.append((path, kw))
        or _tokenizer(chat_template = template)
    )
    tok.AutoConfig = SimpleNamespace(
        from_pretrained = lambda path, **kw: SimpleNamespace(model_type = "llama")
    )
    _stub_seq2seq_names(monkeypatch, {"t5"})
    monkeypatch.setitem(sys.modules, "transformers", tok)
    data = tmp_path / "qa.jsonl"
    data.write_text('{"question": "q", "answer": "a"}\n')
    result = _run(str(adapter), "--tasks", str(data), "--backend", "hf", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert loaded == [(str(adapter), {"trust_remote_code": False})]
    assert env["kwargs"]["apply_chat_template"] is expected
    assert env["model_args"]["enable_thinking"] is False


@pytest.mark.parametrize("flags, expected", [([], False), (["--chat-template"], True)])
def test_lm_eval_without_enable_thinking_keeps_datasets_off_the_chat_template(
    env, tmp_path, flags, expected
):
    class _OldHFLM:
        def __init__(
            self,
            pretrained = None,
            tokenizer = None,
            **kw,
        ):
            env["hflm"] = kw
            self.tokenizer = tokenizer

    sys.modules["lm_eval.models.huggingface"].HFLM = _OldHFLM
    env["chat_template"] = "{{ messages }}"
    data = tmp_path / "qa.jsonl"
    data.write_text('{"question": "q", "answer": "a"}\n')
    result = _run("fake/model", "--tasks", str(data), *flags, "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert env["kwargs"]["apply_chat_template"] is expected and "enable_thinking" not in env["hflm"]
    assert ("lm-eval 0.4.10" in result.output) is not expected


def test_default_output_keeps_every_run(env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evalmod, "time", SimpleNamespace(time = lambda: 1761480000), raising = False)
    for model in ("org/base", "org/tuned", "org/tuned"):
        result = _run(model, "--tasks", "gsm8k")
        assert result.exit_code == 0, result.output
    saved = sorted(p.parent.name for p in (tmp_path / "eval_results").rglob("results.json"))
    assert saved == ["org_base_1761480000", "org_tuned_1761480000", "org_tuned_1761480001"], saved


@pytest.mark.skipif(sys.version_info < (3, 10), reason = "the Studio backend needs Python 3.10+")
@pytest.mark.parametrize(
    "model", ["org/tuned", "./my model/ckpt-100", "/abs/lora/", "C:\\x\\y", "~/", "", "x" * 300]
)
def test_run_dir_name_matches_studio(model, monkeypatch):
    pytest.importorskip("structlog")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "studio" / "backend"))
    from utils.paths import default_run_dir_name

    assert evalmod._run_dir_name(model) == default_run_dir_name(model)


def _adapter(tmp_path, tokenizer = False):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    if tokenizer:
        (adapter / "tokenizer.json").write_text("{}")
    return adapter


def test_unsloth_backend_loads_adapter_through_unsloth(env, tmp_path):
    adapter = _adapter(tmp_path)
    result = _run(str(adapter), "--tasks", "gsm8k", "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["model_name"] == str(adapter)
    assert "peft" not in env and "resize_model_vocab" not in env["load_kwargs"]


def test_unsloth_backend_grows_vocab_for_added_tokens(env, tmp_path, monkeypatch):
    adapter = _adapter(tmp_path, tokenizer = True)
    tok = types.ModuleType("transformers")
    tok.AutoTokenizer = SimpleNamespace(from_pretrained = lambda path: [0] * 12)
    monkeypatch.setitem(sys.modules, "transformers", tok)
    monkeypatch.setattr(evalmod, "_base_vocab_size", lambda model: 10)
    assert _run(str(adapter), "--tasks", "gsm8k", "-o", str(tmp_path / "out")).exit_code == 0
    assert env["load_kwargs"]["resize_model_vocab"] == 12
    monkeypatch.setattr(evalmod, "_base_vocab_size", lambda model: 16)
    assert _run(str(adapter), "--tasks", "gsm8k", "-o", str(tmp_path / "out")).exit_code == 0
    assert "resize_model_vocab" not in env["load_kwargs"]


def test_base_model_override_attaches_adapter_manually(env, tmp_path, monkeypatch):
    adapter = _adapter(tmp_path, tokenizer = True)
    tok = types.ModuleType("transformers")
    tok.AutoTokenizer = SimpleNamespace(from_pretrained = lambda path: [0] * 8)
    monkeypatch.setitem(sys.modules, "transformers", tok)
    args = (
        str(adapter),
        "--tasks",
        "gsm8k",
        "--base-model",
        "org/other",
        "-o",
        str(tmp_path / "o"),
    )
    result = _run(*args)
    assert result.exit_code == 0, result.output
    assert env["model_name"] == "org/other" and env["peft"] == str(adapter)
    assert "resized" not in env
    tok.AutoTokenizer = SimpleNamespace(from_pretrained = lambda path: [0] * 11)
    assert _run(*args).exit_code == 0
    assert env["resized"] == 11


def test_unsloth_backend_reports_missing_bitsandbytes(env, tmp_path, monkeypatch):
    monkeypatch.setattr(evalmod, "_four_bit_runs_here", lambda: False)
    result = _run("fake/model", "--tasks", "gsm8k", "-o", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert "bitsandbytes is not installed" in result.output
    assert env["load_kwargs"]["load_in_4bit"] is False


@pytest.mark.parametrize(
    "run_config, expected",
    [
        ({"unsloth_training_method": "lora", "unsloth_load_in_4bit": False}, False),
        ({"unsloth_training_method": "qlora", "unsloth_load_in_4bit": True}, True),
        (None, True),
    ],
    ids = ["lora_16bit_run", "qlora_run", "unfinished_run"],
)
def test_checkpoint_follows_its_run(env, tmp_path, monkeypatch, run_config, expected):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    run = tmp_path / "studio" / "outputs" / "run"
    checkpoint = run / "checkpoint-15"
    checkpoint.mkdir(parents = True)
    base = {"base_model_name_or_path": "org/base"}
    (checkpoint / "adapter_config.json").write_text(json.dumps(base))
    if run_config is not None:
        (run / "adapter_config.json").write_text(json.dumps({**base, **run_config}))
    result = _run(str(checkpoint), "--tasks", "gsm8k", "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["load_kwargs"]["load_in_4bit"] is expected


@pytest.mark.parametrize(
    "where, expected",
    [
        ("outputs", False),
        ("linked", False),
        ("accounts/acct1/outputs", False),
        ("accounts/acct1/exports", True),
    ],
)
def test_full_finetune_in_any_account_outputs_loads_in_16bit(
    env, tmp_path, monkeypatch, where, expected
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    if where == "linked":
        (tmp_path / "disk").mkdir()
        (tmp_path / "studio").mkdir()
        (tmp_path / "studio" / "outputs").symlink_to(tmp_path / "disk", target_is_directory = True)
        where = "outputs"
    run = tmp_path / "studio" / where / "run"
    run.mkdir(parents = True)
    (run / "config.json").write_text(json.dumps({"model_type": "llama"}))
    result = _run(str(run), "--tasks", "gsm8k", "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["load_kwargs"]["load_in_4bit"] is expected


@pytest.mark.parametrize(
    "files, flags, in_outputs, expected",
    [
        ({"config.json": {"model_type": "llama"}}, [], True, False),
        ({"config.json": {"model_type": "llama"}}, [], False, True),
        ({"config.json": {"text_config": {"quantization_config": {}}}}, [], False, True),
        ({"config.json": {"quantization_config": {"load_in_4bit": True}}}, [], True, True),
        ({"adapter_config.json": {"unsloth_load_in_4bit": False}}, [], False, False),
        ({"adapter_config.json": {"unsloth_training_method": "lora"}}, [], False, False),
        ({"adapter_config.json": {"unsloth_load_in_4bit": True}}, [], True, True),
        ({"adapter_config.json": {}}, [], False, True),
        ({"config.json": {"model_type": "llama"}}, ["--load-in-4bit"], True, True),
        (
            {"adapter_config.json": {"unsloth_load_in_4bit": True}},
            ["--no-load-in-4bit"],
            True,
            False,
        ),
    ],
    ids = [
        "full_finetune",
        "downloaded_full_model",
        "downloaded_nested_quantized",
        "prequantized",
        "lora_16bit",
        "lora_method_only",
        "qlora",
        "unknown_adapter",
        "explicit_4bit",
        "explicit_16bit",
    ],
)
def test_checkpoint_loads_in_the_precision_it_was_trained_in(
    env, tmp_path, monkeypatch, files, flags, in_outputs, expected
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    run = (tmp_path / "studio" / "outputs" if in_outputs else tmp_path) / "run"
    run.mkdir(parents = True)
    for name, data in files.items():
        (run / name).write_text(json.dumps({"base_model_name_or_path": "org/base", **data}))
    result = _run(str(run), "--tasks", "gsm8k", *flags, "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["load_kwargs"]["load_in_4bit"] is expected


def _write_dataset(path, rows):
    if path.suffix == ".csv":
        import csv
        with path.open("w", newline = "", encoding = "utf-8") as f:
            writer = csv.DictWriter(f, fieldnames = ["question", "answer"])
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
@pytest.mark.parametrize("words", [3, 358])
def test_dataset_answers_are_generated_whole(env, tmp_path, monkeypatch, suffix, words):
    answer = " ".join(f"w{i}" for i in range(words))
    data = tmp_path / f"long{suffix}"
    _write_dataset(data, [{"question": "Repeat the words.", "answer": answer}])

    def generate(tasks = None, **kw):
        (spec_file,) = Path(env["include_path"][0]).glob("*.yaml")
        budget = int(_read_dataset_task(spec_file)["generation_kwargs"].get("max_gen_toks", 256))
        reply = " ".join(answer.split()[:budget])
        return {"results": {tasks[0]: {"exact_match": float(reply == answer)}}, "configs": {}}

    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", generate)
    result = _run("fake/model", "--tasks", str(data), "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "out" / "results.json").read_text())
    assert saved["results"]["long"]["exact_match"] == 1.0


@pytest.mark.parametrize(
    "question, answer, seq2seq, expected",
    [
        ("q", "a", False, 256),
        ("Read " * 400, "a", False, 112),
        ("q", "word " * 300, False, 316),
        ("q", ["a", "word " * 300], False, 316),
        ("Read " * 400, ["a", "word " * 300], False, 112),
        ("", ["ok", "word " * 600], False, 511),
        ("Read " * 400, "word " * 300, True, 316),
        ("Read " * 500, None, False, 12),
    ],
)
def test_dataset_budget_values(tmp_path, question, answer, seq2seq, expected):
    data = tmp_path / "qa.jsonl"
    _write_dataset(data, [{"question": question, "answer": answer}])
    budget = evalmod._completion_budget(
        data, "question", "answer", _tokenizer(), 512, seq2seq = seq2seq
    )
    assert budget == expected


def test_dataset_budget_sizes_crlf_answers_as_written(tmp_path):
    # few-shot shows CRLF golds as written, so a verbatim reply costs the raw answer's tokens
    data = tmp_path / "qa.jsonl"
    _write_dataset(data, [{"question": "q", "answer": "{}\r\n" * 300}])
    tokenizer = SimpleNamespace(encode = lambda text, add_special_tokens = True: list(text))
    assert evalmod._completion_budget(data, "question", "answer", tokenizer, 4096) == 1214


def test_dataset_budget_renders_each_question_through_the_chat_template(tmp_path):
    def render(messages, **_):
        if not messages[-1]["content"]:
            raise ValueError("empty user message")
        return "wrap " * 50 + messages[-1]["content"]

    tokenizer = _tokenizer()
    tokenizer.apply_chat_template = render
    data = tmp_path / "qa.jsonl"
    _write_dataset(
        data, [{"question": "q", "answer": "a"}, {"question": "Read " * 300, "answer": "a"}]
    )
    budget = evalmod._completion_budget(data, "question", "answer", tokenizer, 512, chat_kwargs = {})
    assert budget == 512 - 350


def test_dataset_budget_follows_a_symlinked_file_without_a_suffix(env, tmp_path, monkeypatch):
    blob = tmp_path / "blobs" / "3f2a9c"
    blob.parent.mkdir()
    _write_dataset(blob.with_suffix(".jsonl"), [{"question": "Repeat.", "answer": "word " * 300}])
    blob.with_suffix(".jsonl").rename(blob)
    data = tmp_path / "qa.jsonl"
    data.symlink_to(blob)
    seen = {}

    def generate(tasks = None, **kw):
        (spec_file,) = Path(env["include_path"][0]).glob("*.yaml")
        seen.update(_read_dataset_task(spec_file))
        return {"results": {tasks[0]: {"exact_match": 1.0}}, "configs": {}}

    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", generate)
    result = _run("fake/model", "--tasks", str(data), "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert seen["dataset_path"] == "json"
    assert seen["generation_kwargs"]["max_gen_toks"] == "316"


def test_dataset_example_longer_than_the_context_is_refused(env, tmp_path):
    data = tmp_path / "qa.jsonl"
    _write_dataset(
        data,
        [
            {"question": "1+1?", "answer": "2"},
            {"question": "Repeat " * 50, "answer": "word " * 500},
        ],
    )
    result = _run("fake/model", "--tasks", str(data), "--max-seq-length", "512")
    assert result.exit_code == 2, result.output
    assert "Example 2 of 'qa.jsonl'" in result.output and "--max-seq-length 512" in result.output
    assert "kwargs" not in env


def test_dataset_budget_never_cuts_another_prompt(env, tmp_path):
    data = tmp_path / "qa.jsonl"
    _write_dataset(
        data,
        [
            {"question": "Repeat.", "answer": "word " * 300},
            {"question": "Read " * 240, "answer": "a"},
        ],
    )
    result = _run("fake/model", "--tasks", str(data), "--max-seq-length", "512")
    assert result.exit_code == 2, result.output
    assert "longest prompt plus the longest answer it must fit" in result.output
    assert "kwargs" not in env


@pytest.mark.parametrize("template", [None, "t"])
def test_dataset_few_shot_examples_do_not_refuse_a_run(env, tmp_path, monkeypatch, template):
    env["chat_template"] = template
    data = tmp_path / "qa.jsonl"
    rows = [{"question": f"{n}+{n}?", "answer": str(2 * n)} for n in (2, 3)]
    _write_dataset(data, rows + [{"question": "1+1?", "answer": "word " * 300}])
    seen = {}

    def generate(
        tasks = None,
        num_fewshot = None,
        **kw,
    ):
        (spec_file,) = Path(env["include_path"][0]).glob("*.yaml")
        seen["budget"] = _read_dataset_task(spec_file)["generation_kwargs"]["max_gen_toks"]
        seen["num_fewshot"] = num_fewshot
        return {"results": {tasks[0]: {"exact_match": 1.0}}, "configs": {}}

    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", generate)
    flags = ("--max-seq-length", "512", "--num-fewshot", "2", "-o", str(tmp_path / "out"))
    result = _run("fake/model", "--tasks", str(data), *flags)
    assert result.exit_code == 0, result.output
    assert seen == {"budget": "316", "num_fewshot": 2}


@pytest.mark.parametrize("flags, code", [([], 2), (["--no-chat-template"], 0)])
def test_dataset_budget_counts_the_chat_template(env, tmp_path, flags, code):
    env["chat_template"] = "wrap " * 100
    data = tmp_path / "qa.jsonl"
    _write_dataset(data, [{"question": "Repeat.", "answer": "word " * 400}])
    flags = ("--max-seq-length", "512", *flags, "-o", str(tmp_path / "out"))
    result = _run("fake/model", "--tasks", str(data), *flags)
    assert result.exit_code == code, result.output


@pytest.mark.parametrize("model_type, code", [("t5", 0), ("llama", 2)])
def test_dataset_budget_leaves_an_encoder_decoder_prompt_whole(
    env, tmp_path, monkeypatch, model_type, code
):
    hf = types.ModuleType("transformers")
    hf.AutoTokenizer = SimpleNamespace(from_pretrained = lambda path, **kw: _tokenizer())
    configs = []
    hf.AutoConfig = SimpleNamespace(
        from_pretrained = lambda path, **kw: configs.append(kw)
        or SimpleNamespace(model_type = model_type)
    )
    monkeypatch.setitem(sys.modules, "transformers", hf)
    _stub_seq2seq_names(monkeypatch, {"t5"})
    data = tmp_path / "qa.jsonl"
    _write_dataset(data, [{"question": "Read " * 400, "answer": "word " * 120}])
    flags = ("--backend", "hf", "--max-seq-length", "512", "-o", str(tmp_path / "out"))
    result = _run("fake/model", "--tasks", str(data), *flags)
    assert result.exit_code == code, result.output
    assert configs == [{"trust_remote_code": False}]


@pytest.mark.parametrize("model_type, code", [("t5", 0), ("llama", 2)])
def test_dataset_budget_reads_a_loaded_model_config(env, tmp_path, monkeypatch, model_type, code):
    hflm = sys.modules["lm_eval.models.huggingface"].HFLM
    monkeypatch.setattr(hflm, "config", SimpleNamespace(model_type = model_type), raising = False)
    _stub_seq2seq_names(monkeypatch, {"t5"})
    data = tmp_path / "qa.jsonl"
    _write_dataset(data, [{"question": "Read " * 400, "answer": "word " * 120}])
    flags = ("--max-seq-length", "512", "-o", str(tmp_path / "out"))
    result = _run("fake/model", "--tasks", str(data), *flags)
    assert result.exit_code == code, result.output


@pytest.mark.parametrize("limit", ["1", "0.5"])
def test_dataset_limit_skips_unselected_examples(env, tmp_path, limit):
    data = tmp_path / "qa.jsonl"
    _write_dataset(
        data,
        [
            {"question": "1+1?", "answer": "2"},
            {"question": "Repeat " * 50, "answer": "word " * 500},
        ],
    )
    out = str(tmp_path / "out")
    result = _run(
        "fake/model", "--tasks", str(data), "--max-seq-length", "512", "--limit", limit, "-o", out
    )
    assert result.exit_code == 0, result.output
    assert env["kwargs"]["limit"] == float(limit)


def test_custom_dataset_builds_one_task_manager(env, tmp_path):
    data = tmp_path / "qa.jsonl"
    data.write_text('{"question": "q", "answer": "a"}\n')
    result = _run("fake/model", "--tasks", f"gsm8k,{data}", "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["tasks"] == ["gsm8k", "qa"]
    assert env["task_managers"] == 1 and len(env["include_path"]) == 1


@pytest.mark.parametrize(
    "tasks, expected",
    [
        ("qa.jsonl", False),
        ("qa.jsonl,qa.csv", False),
        ("gsm8k", True),
        ("gsm8k,qa.jsonl", True),
        ("qa.jsonl,custom.yaml", True),
    ],
)
def test_dataset_only_runs_skip_the_builtin_task_index(env, tmp_path, tasks, expected):
    (tmp_path / "qa.jsonl").write_text('{"question": "q", "answer": "a"}\n')
    (tmp_path / "qa.csv").write_text("question,answer\nq,a\n")
    (tmp_path / "custom.yaml").write_text("task: custom\ndataset_path: json\n")
    tasks = ",".join(t if "." not in t else str(tmp_path / t) for t in tasks.split(","))
    result = _run("fake/model", "--tasks", tasks, "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert env["include_defaults"] is expected and env["task_managers"] == 1


def test_lm_eval_without_include_defaults_keeps_the_full_index(env, tmp_path):
    class _OldTaskManager:
        def __init__(self, include_path = None):
            env["old_include_path"] = include_path
            self.all_tasks = ["gsm8k"] + [
                _indexed_task_name(p) for d in include_path for p in Path(d).glob("*.yaml")
            ]

    sys.modules["lm_eval.tasks"].TaskManager = _OldTaskManager
    data = tmp_path / "qa.jsonl"
    data.write_text('{"question": "q", "answer": "a"}\n')
    result = _run("fake/model", "--tasks", str(data), "-o", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert len(env["old_include_path"]) == 1 and env["tasks"] == ["qa"]


def test_glob_expands_and_unknown_task_errors(env, tmp_path):
    assert _run("fake/model", "--tasks", "mmlu_*", "-o", str(tmp_path)).exit_code == 0
    assert env["tasks"] == ["mmlu_a", "mmlu_b"]
    for tasks in ("nope", "zzz_*"):
        result = _run("fake/model", "--tasks", tasks)
        assert result.exit_code == 2 and "Error:" in result.output


def test_hf_backend_cpu(env, tmp_path):
    result = _run("fake/model", "--tasks", "gsm8k", "--backend", "hf", "-o", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert env["model"] == "hf"
    assert env["model_args"] == {"pretrained": "fake/model", "max_length": 2048}
    assert env["kwargs"]["device"] == "cpu" and env["kwargs"]["batch_size"] == 1
    assert "model_name" not in env


def test_hf_backend_cuda_4bit_builds_quantizing_hflm(env, tmp_path):
    sys.modules["torch"].cuda = SimpleNamespace(is_available = lambda: True, device_count = lambda: 1)
    result = _run(
        "fake/model",
        "--tasks",
        "gsm8k",
        "--backend",
        "hf",
        "--device",
        "cuda:0",
        "-o",
        str(tmp_path),
    )
    assert result.exit_code == 0, result.output
    assert type(env["model"]).__name__ == "_HFLM4bit"
    assert env["hflm"]["load_in_4bit"] is True and env["hflm"]["device"] == "cuda:0"
    assert env["hflm"]["enable_thinking"] is None


def test_hf_backend_adapter_uses_peft_arg(env, tmp_path):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    (adapter / "tokenizer.json").write_text("{}")
    result = _run(str(adapter), "--tasks", "gsm8k", "--backend", "hf", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert env["model_args"]["pretrained"] == "org/base"
    assert env["model_args"]["peft"] == env["model_args"]["tokenizer"] == str(adapter)


def test_mlx_falls_back_to_hf(env, tmp_path):
    sys.modules["unsloth"].DEVICE_TYPE = "mlx"
    result = _run("fake/model", "--tasks", "gsm8k", "-o", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert "falling back" in result.output and env["model"] == "hf"


def test_unsafe_code_flag_is_forwarded(env, tmp_path):
    assert (
        _run(
            "fake/model", "--tasks", "gsm8k", "--confirm-run-unsafe-code", "-o", str(tmp_path)
        ).exit_code
        == 0
    )
    assert env["confirm_run_unsafe_code"] is True


@pytest.mark.parametrize(
    "args",
    [
        ["--batch-size", "0"],
        ["--batch-size", "-1"],
        ["--batch-size", "big"],
        ["--backend", "tgi"],
        ["--backend", "vllm", "--gpu-memory-utilization", "1.5"],
        ["--num-fewshot", "-1"],
        ["--limit", "0"],
        ["--limit", "2.5"],
        ["--max-seq-length", "0"],
        ["--backend", "hf", "--device", "cuda:9"],
    ],
)
def test_invalid_arguments_exit_2(env, args):
    result = _run("fake/model", "--tasks", "gsm8k", *args)
    assert result.exit_code == 2, result.output
    assert "model" not in env


def test_fractional_and_whole_limits(env, tmp_path):
    assert (
        _run("fake/model", "--tasks", "gsm8k", "--limit", "0.25", "-o", str(tmp_path)).exit_code
        == 0
    )
    assert env["kwargs"]["limit"] == 0.25
    assert (
        _run("fake/model", "--tasks", "gsm8k", "--limit", "5", "-o", str(tmp_path)).exit_code == 0
    )
    assert env["kwargs"]["limit"] == 5 and isinstance(env["kwargs"]["limit"], int)


def test_unsloth_backend_refuses_multi_process(env, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    result = _run("fake/model", "--tasks", "gsm8k")
    assert result.exit_code == 2 and "--backend hf" in result.output


@pytest.fixture
def vllm_env(env, monkeypatch):
    sys.modules["torch"].cuda = SimpleNamespace(is_available = lambda: True, device_count = lambda: 1)
    monkeypatch.setattr(evalmod.sys, "platform", "linux")
    monkeypatch.setattr(evalmod, "version", lambda name: "0.4.13", raising = False)
    vllm_mod = types.ModuleType("lm_eval.models.vllm_causallms")
    vllm_mod.VLLM = lambda pretrained = None, enable_thinking = None: None
    monkeypatch.setitem(sys.modules, "lm_eval.models.vllm_causallms", vllm_mod)
    return env


def test_vllm_backend_builds_lm_eval_vllm(vllm_env, tmp_path):
    result = _run(
        "fake/model",
        "--tasks",
        "gsm8k",
        "--backend",
        "vllm",
        "--max-seq-length",
        "4096",
        "--gpu-memory-utilization",
        "0.5",
        "-o",
        str(tmp_path),
    )
    assert result.exit_code == 0, result.output
    assert vllm_env["model"] == "vllm"
    assert vllm_env["model_args"] == {
        "pretrained": "fake/model",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.5,
    }
    assert vllm_env["kwargs"]["batch_size"] == "auto"
    assert "model_name" not in vllm_env and "hflm" not in vllm_env


def test_vllm_backend_serves_adapter_as_lora(vllm_env, tmp_path):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "unsloth/Qwen3-8B-unsloth-bnb-4bit", "r": 64})
    )
    (adapter / "tokenizer.json").write_text("{}")
    result = _run(
        str(adapter), "--tasks", "gsm8k", "--backend", "vllm", "-b", "8", "-o", str(tmp_path / "o")
    )
    assert result.exit_code == 0, result.output
    args = vllm_env["model_args"]
    assert args["pretrained"] == "unsloth/Qwen3-8B"
    assert args["lora_local_path"] == args["tokenizer"] == str(adapter.resolve())
    assert args["max_lora_rank"] == 64
    assert vllm_env["kwargs"]["batch_size"] == 8


# vLLM's own MistralTokenizer (tekken.json repos) has no chat_template attribute
@pytest.mark.parametrize(
    "tokenizer, tasks, expected",
    [
        (_tokenizer(chat_template = "t"), "qa.jsonl", True),
        (_tokenizer(chat_template = None), "qa.jsonl", False),
        (_tokenizer(), "qa.jsonl", False),
        (_tokenizer(chat_template = "t"), "qa.jsonl,gsm8k", False),
    ],
)
def test_vllm_backend_probes_the_tokenizer_vllm_loads(
    vllm_env, tmp_path, tokenizer, tasks, expected
):
    loaded = []
    vllm_mod = sys.modules["lm_eval.models.vllm_causallms"]
    vllm_mod.get_tokenizer = lambda path: loaded.append(path) or tokenizer
    (tmp_path / "qa.jsonl").write_text('{"question": "q", "answer": "a"}\n')
    tasks = tasks.replace("qa.jsonl", str(tmp_path / "qa.jsonl"))
    result = _run("fake/model", "--tasks", tasks, "--backend", "vllm", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert vllm_env["kwargs"]["apply_chat_template"] is expected
    assert vllm_env["model_args"].get("enable_thinking") is (None if "," in tasks else False)
    assert loaded == ["fake/model"]


def test_vllm_backend_probes_the_adapter_tokenizer(vllm_env, tmp_path):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    (adapter / "tokenizer.json").write_text("{}")
    loaded = []
    sys.modules["lm_eval.models.vllm_causallms"].get_tokenizer = lambda path: (
        loaded.append(path) or _tokenizer(chat_template = "t")
    )
    data = tmp_path / "qa.jsonl"
    data.write_text('{"question": "q", "answer": "a"}\n')
    result = _run(str(adapter), "-t", str(data), "--backend", "vllm", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert loaded == [str(adapter.resolve())] and vllm_env["kwargs"]["apply_chat_template"] is True


@pytest.mark.parametrize(
    "tokenizer, code", [(SimpleNamespace(chat_template = None), 0), (object(), 2)]
)
def test_vllm_explicit_chat_template_refuses_only_mistral_tokenizers(
    vllm_env, tmp_path, tokenizer, code
):
    sys.modules["lm_eval.models.vllm_causallms"].get_tokenizer = lambda path: tokenizer
    result = _run(
        "fake/model", "-t", "gsm8k", "--backend", "vllm", "--chat-template", "-o", str(tmp_path)
    )
    assert result.exit_code == code, result.output
    assert code or vllm_env["kwargs"]["apply_chat_template"] is True
    assert code or "enable_thinking" not in vllm_env["model_args"]
    assert ("kwargs" in vllm_env) is (code == 0)


def test_vllm_backend_keeps_default_lora_rank_and_ignores_4bit(vllm_env, tmp_path):
    adapter = _adapter(tmp_path)
    result = _run(
        str(adapter),
        "--tasks",
        "gsm8k",
        "--backend",
        "vllm",
        "--load-in-4bit",
        "-o",
        str(tmp_path / "o"),
    )
    assert result.exit_code == 0, result.output
    assert vllm_env["model_args"]["pretrained"] == "org/base"
    assert (
        "max_lora_rank" not in vllm_env["model_args"] and "tokenizer" not in vllm_env["model_args"]
    )
    assert "16-bit" in result.output


def _rank_adapter(tmp_path, **config):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base", **config})
    )
    return adapter


@pytest.mark.parametrize(
    "config, expected",
    [
        ({}, None),
        ({"r": 16}, None),
        ({"r": 24}, 32),
        ({"r": 32}, 32),
        ({"r": 257}, 320),
        ({"r": 300}, 320),
        ({"r": 512}, 512),
    ],
)
def test_vllm_backend_rounds_adapter_rank_to_a_supported_value(
    vllm_env, tmp_path, config, expected
):
    result = _run(
        str(_rank_adapter(tmp_path, **config)),
        "--tasks",
        "gsm8k",
        "--backend",
        "vllm",
        "-o",
        str(tmp_path / "o"),
    )
    assert result.exit_code == 0, result.output
    if expected is None:
        assert "max_lora_rank" not in vllm_env["model_args"]
    else:
        assert vllm_env["model_args"]["max_lora_rank"] == expected


@pytest.mark.parametrize(
    "config, rank",
    [
        ({"r": 513}, "513"),
        ({"r": 1024}, "1024"),
        ({"r": 16, "rank_pattern": {"down_proj": 640}}, "640"),
    ],
)
def test_vllm_backend_rejects_adapter_rank_above_its_limit(vllm_env, tmp_path, config, rank):
    result = _run(
        str(_rank_adapter(tmp_path, **config)),
        "--tasks",
        "gsm8k",
        "--backend",
        "vllm",
        "-o",
        str(tmp_path / "o"),
    )
    assert result.exit_code == 2, result.output
    assert f"rank {rank}" in result.output and "512" in result.output
    assert "--backend unsloth" in result.output and "--backend hf" in result.output
    assert "--format merged-16bit" in result.output
    assert "model" not in vllm_env


@pytest.mark.parametrize(
    "config, ok",
    [
        ({"r": 16, "lora_alpha": 32, "rank_pattern": {}, "alpha_pattern": {}}, True),
        ({"r": 16, "lora_alpha": 32, "rank_pattern": {"v_proj": 16}}, True),
        (
            {
                "r": 16,
                "lora_alpha": 32,
                "rank_pattern": {"v_proj": 64},
                "alpha_pattern": {"v_proj": 128},
            },
            True,
        ),
        ({"r": 16, "rank_pattern": {"v_proj": 64}}, True),
        ({"r": 16, "lora_alpha": 32, "rank_pattern": {"v_proj": 64}}, False),
        ({"r": 16, "lora_alpha": 32, "alpha_pattern": {"q_proj": 64}}, False),
        ({"r": 16, "lora_alpha": 32, "use_rslora": True, "rank_pattern": {"v_proj": 64}}, False),
        (
            {
                "r": 16,
                "lora_alpha": 32,
                "use_rslora": True,
                "rank_pattern": {"v_proj": 64},
                "alpha_pattern": {"v_proj": 64},
            },
            True,
        ),
    ],
)
def test_vllm_backend_rejects_per_module_lora_scale(vllm_env, tmp_path, config, ok):
    # vLLM before 0.32 applies lora_alpha / r to every module, so rank_pattern / alpha_pattern that change a module's scale score wrong
    result = _run(
        str(_rank_adapter(tmp_path, **config)),
        "--tasks",
        "gsm8k",
        "--backend",
        "vllm",
        "-o",
        str(tmp_path / "o"),
    )
    if ok:
        assert result.exit_code == 0, result.output
        assert vllm_env["model"] == "vllm"
    else:
        assert result.exit_code == 2, result.output
        assert "rank_pattern / alpha_pattern" in result.output and "--backend hf" in result.output
        assert "model" not in vllm_env


@pytest.mark.parametrize(
    "vllm_version, ok",
    [
        ("0.31.1", False),
        ("0.32.0rc0", True),
        ("0.32.0", True),
        ("0.34.0", True),
        ("", False),
        (None, False),
    ],
)
def test_vllm_backend_scores_per_module_lora_scale_on_vllm_that_applies_it(
    vllm_env, tmp_path, monkeypatch, vllm_version, ok
):
    def fake_version(name):
        if name != "vllm":
            return "0.4.13"
        if vllm_version is None:
            raise evalmod.PackageNotFoundError(name)
        # dist-info without a Version field: importlib.metadata.version returns None
        return vllm_version or None

    monkeypatch.setattr(evalmod, "version", fake_version)
    adapter = _rank_adapter(tmp_path, r = 16, lora_alpha = 32, rank_pattern = {"v_proj": 64})
    result = _run(str(adapter), "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path / "o"))
    if ok:
        assert result.exit_code == 0, result.output
        assert vllm_env["model_args"]["lora_local_path"] == str(adapter.resolve())
        assert vllm_env["model_args"]["max_lora_rank"] == 64
    else:
        assert result.exit_code == 2, result.output
        assert "0.32" in result.output and "model" not in vllm_env


@pytest.mark.parametrize("vllm_version, expected", [("0.31.0", None), ("0.32.0", 64)])
def test_vllm_backend_sizes_max_lora_rank_to_every_rank_pattern_on_vllm_that_validates_it(
    vllm_env, tmp_path, monkeypatch, vllm_version, expected
):
    # gate_proj is not adapted, but vLLM 0.32+ still checks its rank against max_lora_rank
    monkeypatch.setattr(
        evalmod, "version", lambda name: vllm_version if name == "vllm" else "0.4.13"
    )
    adapter = _rank_adapter(
        tmp_path,
        r = 8,
        lora_alpha = 16,
        target_modules = ["q_proj", "v_proj"],
        rank_pattern = {"gate_proj": 64},
        alpha_pattern = {"gate_proj": 128},
    )
    result = _run(str(adapter), "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert vllm_env["model_args"].get("max_lora_rank") == expected


def _write_lora_header(
    adapter,
    modules,
    rank = 1,
):
    # safetensors header only: _adapter_module_names / _adapter_rank never read tensor data
    header = {
        f"base_model.model.{m}.lora_{ab}.weight": {
            "dtype": "F32",
            "shape": [rank, 8] if ab == "A" else [8, rank],
            "data_offsets": [0, 4],
        }
        for m in modules
        for ab in "AB"
    }
    raw = json.dumps(header).encode()
    (adapter / "adapter_model.safetensors").write_bytes(
        len(raw).to_bytes(8, "little") + raw + b"\0" * 4
    )


_ATTN = [f"model.layers.{i}.self_attn.{p}" for i in range(2) for p in ("q_proj", "v_proj")]


@pytest.mark.parametrize(
    "patterns, ok",
    [
        # PEFT resolves each pattern against the module name, so different suffix keys hit the same module
        ({"rank_pattern": {"v_proj": 64}, "alpha_pattern": {"self_attn.v_proj": 128}}, True),
        (
            {
                "rank_pattern": {r"layers\.0\.self_attn\.v_proj": 64},
                "alpha_pattern": {"v_proj": 128},
            },
            False,
        ),
        ({"rank_pattern": {"v_proj": 64}, "alpha_pattern": {"mlp.v_proj": 128}}, False),
        # a pattern no module matches leaves every scale at lora_alpha / r
        ({"rank_pattern": {"down_proj": 64}}, True),
    ],
)
def test_vllm_backend_resolves_lora_patterns_per_module(vllm_env, tmp_path, patterns, ok):
    adapter = _rank_adapter(tmp_path, r = 16, lora_alpha = 32, **patterns)
    _write_lora_header(adapter, _ATTN)
    result = _run(str(adapter), "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path / "o"))
    if ok:
        assert result.exit_code == 0, result.output
        assert vllm_env["model"] == "vllm"
    else:
        assert result.exit_code == 2, result.output
        assert "rank_pattern / alpha_pattern" in result.output
        assert "model" not in vllm_env


@pytest.mark.parametrize(
    "config, header_rank, expected",
    [
        # no adapted module matches the pattern: every saved module keeps r
        ({"target_modules": ["q_proj"], "rank_pattern": {"down_proj": 640}}, 16, None),
        ({"target_modules": ["q_proj"], "rank_pattern": {"down_proj": 640}}, None, None),
        # an earlier matching key shadows the higher-rank one, as in PEFT
        ({"rank_pattern": {"q_proj": 32, "self_attn.q_proj": 640}}, 32, 32),
        # the saved lora_A rows are what vLLM loads
        ({"rank_pattern": {"q_proj": 64}}, 64, 64),
        # a fused-expert A stack has E * r rows (128 experts x r 16): the rank is still r
        ({"target_modules": ["q_proj"]}, 128 * 16, None),
        # adapter_model.bin: a regex pattern may match full module names that the short targets do not
        (
            {
                "target_modules": ["q_proj"],
                "rank_pattern": {r"layers\.\d+\.self_attn\.(q|v)_proj": 64},
            },
            None,
            64,
        ),
        # adapter_model.bin: an unescaped dot is a regex wildcard, so "q.proj" matches q_proj as in PEFT
        ({"target_modules": ["q_proj"], "rank_pattern": {"q.proj": 64}}, None, 64),
    ],
)
def test_vllm_backend_reads_the_saved_lora_rank(vllm_env, tmp_path, config, header_rank, expected):
    adapter = _rank_adapter(tmp_path, r = 16, **config)
    if header_rank is not None:
        _write_lora_header(adapter, [m for m in _ATTN if m.endswith("q_proj")], header_rank)
    result = _run(str(adapter), "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert vllm_env["model_args"].get("max_lora_rank") == expected


def test_vllm_backend_refuses_multi_process(vllm_env, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    result = _run("fake/model", "--tasks", "gsm8k", "--backend", "vllm")
    assert result.exit_code == 2 and "--backend hf" in result.output
    assert "model" not in vllm_env


@pytest.mark.parametrize("installed, ok", [("0.4.11", False), ("0.4.12", True)])
def test_vllm_backend_needs_lm_eval_0_4_12(vllm_env, monkeypatch, tmp_path, installed, ok):
    monkeypatch.setattr(evalmod, "version", lambda name: installed)
    result = _run("fake/model", "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path))
    if ok:
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 2 and "model" not in vllm_env
        assert installed in result.output and "pip install -U lm-eval" in result.output


def test_vllm_engine_failure_prints_the_engine_log(vllm_env, monkeypatch, tmp_path):
    def _fail_in_engine(**kwargs):
        os.write(2, b"ValueError: No available memory for the cache blocks.\n")
        raise RuntimeError("Engine core initialization failed. See root cause above.")

    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", _fail_in_engine)
    result = _run("fake/model", "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path))
    assert result.exit_code != 0
    assert "No available memory for the cache blocks" in result.output


def test_vllm_gpu_probe_leaves_cuda_uninitialised(vllm_env, monkeypatch, tmp_path):
    monkeypatch.delenv("PYTORCH_NVML_BASED_CUDA_CHECK", raising = False)
    seen = []
    sys.modules["torch"].cuda = SimpleNamespace(
        is_available = lambda: seen.append(os.environ.get("PYTORCH_NVML_BASED_CUDA_CHECK")) or True,
        device_count = lambda: 1,
    )
    result = _run("fake/model", "--tasks", "gsm8k", "--backend", "vllm", "-o", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert seen == ["1"]


@pytest.mark.parametrize(
    "platform, cuda, vllm_installed, hint",
    [
        ("linux", True, False, "pip install vllm"),
        ("linux", False, True, "--backend hf"),
        ("darwin", True, True, "On a Mac use --backend hf"),
    ],
)
def test_vllm_backend_refuses_where_it_cannot_run(
    env, monkeypatch, platform, cuda, vllm_installed, hint
):
    sys.modules["torch"].cuda = SimpleNamespace(is_available = lambda: cuda, device_count = lambda: 1)
    monkeypatch.setattr(evalmod.sys, "platform", platform)
    monkeypatch.setattr(evalmod, "version", lambda name: "0.4.13", raising = False)
    monkeypatch.setattr(
        evalmod,
        "find_spec",
        lambda name: None if name == "vllm" and not vllm_installed else object(),
    )
    result = _run("fake/model", "--tasks", "gsm8k", "--backend", "vllm")
    assert result.exit_code == 2, result.output
    assert hint in result.output and "model" not in env


def test_silence_keeps_the_reconfigured_stdout_encoding(tmp_path):
    import subprocess

    script = tmp_path / "enc.py"
    script.write_text(
        "import sys\n"
        "sys.stdout.reconfigure(encoding='utf-8')\n"
        "from unsloth_cli.commands.eval import _silence\n"
        "with _silence() as c:\n"
        "    c.print('Evaluating gsm8k\\u2026')\n"
    )
    env = dict(os.environ, PYTHONPATH = str(_REPO_ROOT), PYTHONCOERCECLOCALE = "0", LC_ALL = "C")
    proc = subprocess.run(
        [sys.executable, "-X", "utf8=0", str(script)], capture_output = True, env = env
    )
    assert proc.returncode == 0, proc.stderr.decode(errors = "replace")
    assert "Evaluating gsm8k\u2026" in proc.stdout.decode("utf-8")


@pytest.mark.parametrize("backend", ["unsloth", "hf"])
def test_gpu_memory_utilization_says_it_only_applies_to_vllm(env, monkeypatch, tmp_path, backend):
    """Only vllm forwards it, so a cap dropped on other backends would read as an OOM."""
    result = _run(
        "org/model",
        "--tasks",
        "gsm8k",
        "--backend",
        backend,
        "--gpu-memory-utilization",
        "0.5",
        "-o",
        str(tmp_path / "o"),
    )
    assert result.exit_code == 0, result.output
    assert "--gpu-memory-utilization applies to --backend vllm" in result.output
    assert "gpu_memory_utilization" not in (env["model_args"] or {})


@pytest.mark.parametrize("backend", ["unsloth", "hf"])
def test_compare_base_scores_adapter_then_base(env, tmp_path, monkeypatch, backend):
    adapter = str(_adapter(tmp_path))
    seen = []
    scores = {adapter: 0.75, "org/base": 0.5}

    def score(model_args = None, **kw):
        if backend == "hf":
            assert model_args["pretrained"] == "org/base"
            name = model_args.get("peft", model_args["pretrained"])
        else:
            name = env["model_name"]
            assert env["load_kwargs"]["load_in_4bit"] is False
        seen.append(name)
        return {
            "results": {
                "gsm8k": {"exact_match,strict": scores[name], "exact_match_stderr,strict": 0.01}
            }
        }

    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", score)
    out = tmp_path / "out"
    result = _run(
        adapter,
        "--tasks",
        "gsm8k",
        "--backend",
        backend,
        "--no-load-in-4bit",
        "--compare-base",
        "-o",
        str(out),
    )
    assert result.exit_code == 0, result.output
    assert seen == [adapter, "org/base"]
    assert env["task_managers"] == 1
    for filename, name in [("results.json", adapter), ("base_results.json", "org/base")]:
        saved = json.loads((out / filename).read_text(encoding = "utf-8"))
        assert saved["results"]["gsm8k"]["exact_match,strict"] == scores[name]
        assert saved["config"]["apply_chat_template"] is False
    (row,) = json.loads((out / "comparison.json").read_text(encoding = "utf-8"))
    assert row["task"] == "gsm8k" and row["metric"] == "exact_match,strict"
    assert row["base"] == 0.5 and row["fine_tuned"] == 0.75 and row["delta"] == pytest.approx(0.25)
    csv_lines = (out / "comparison.csv").read_text(encoding = "utf-8").splitlines()
    assert csv_lines == [
        "task,metric,base,base_stderr,fine_tuned,fine_tuned_stderr,delta",
        'gsm8k,"exact_match,strict",0.5,0.01,0.75,0.01,0.25',
    ]
    assert "Base vs fine-tuned" in result.output


@pytest.mark.parametrize(
    "expected",
    [
        {"revision": "v1"},
        {"gguf_file": "q4/model.gguf", "gguf_packed": True},
        {"gguf_file": "model.gguf", "gguf_packed": False},
    ],
)
def test_compare_base_reuses_loaded_base(env, tmp_path, monkeypatch, expected):
    adapter = str(_adapter(tmp_path))
    flm = sys.modules["unsloth"].FastLanguageModel
    load = flm.from_pretrained
    calls = []

    def pinned(model_name, **kwargs):
        calls.append({k: kwargs[k] for k in expected if k in kwargs})
        model, tokenizer = load(model_name, **kwargs)
        if model_name == adapter:
            if "revision" in expected:
                model._unsloth_fp8_source = {"model_name": "org/base", **expected}
            else:
                model._unsloth_gguf_load_args = expected
        return model, tokenizer

    monkeypatch.setattr(flm, "from_pretrained", staticmethod(pinned))
    result = _run(
        adapter, "-t", "gsm8k", "--compare-base", "--no-load-in-4bit", "-o", str(tmp_path)
    )
    assert result.exit_code == 0, result.output
    assert calls == [{}, expected]


@pytest.mark.parametrize("revision", [None, "v1"])
def test_compare_base_follows_legacy_fp8_source(env, tmp_path, monkeypatch, revision):
    adapter = _adapter(tmp_path)
    copy = tmp_path / "model-fp8-row"
    copy.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(copy)}), encoding = "utf-8"
    )
    (copy / "unsloth_fp8_source.json").write_text(
        json.dumps({"model_name": "org/original", "revision": revision}), encoding = "utf-8"
    )
    fp8 = runpy.run_path(str(_REPO_ROOT / "unsloth" / "_fp8_adapter.py"))
    monkeypatch.setitem(sys.modules, "unsloth._fp8_adapter", SimpleNamespace(**fp8))
    result = _run(
        str(adapter), "-t", "gsm8k", "--compare-base", "--no-load-in-4bit", "-o", str(tmp_path)
    )
    assert result.exit_code == 0, result.output
    assert env["model_name"] == "org/original"
    assert env["load_kwargs"].get("revision") == revision


def test_compare_base_workers_run_both_models_without_writing(env, tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    seen = []

    def score(model_args, **kwargs):
        seen.append(model_args.get("peft") or model_args["pretrained"])

    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", score)
    out = tmp_path / "out"
    result = _run(
        str(_adapter(tmp_path)),
        "--tasks",
        "gsm8k",
        "--backend",
        "hf",
        "--base-model",
        "org/moved",
        "--compare-base",
        "-o",
        str(out),
    )
    assert result.exit_code == 0, result.output
    assert seen == [str(tmp_path / "lora"), "org/moved"]
    assert not out.exists()


def test_compare_base_keeps_adapter_results_when_base_fails(env, tmp_path, monkeypatch):
    adapter = str(_adapter(tmp_path))
    args = (adapter, "--tasks", "gsm8k", "--compare-base", "-o", str(tmp_path))
    assert _run(*args).exit_code == 0
    previous = (tmp_path / "results.json").read_bytes()
    responses = iter([{"results": {}}, None])
    monkeypatch.setattr(sys.modules["lm_eval"], "simple_evaluate", lambda **kw: next(responses))
    result = _run(*args)
    assert result.exit_code == 1
    assert "evaluation returned no results" in result.output
    assert (tmp_path / "results.json").read_bytes() == previous
    (new_run,) = tmp_path.glob("run_*")
    assert {p.name for p in new_run.iterdir()} == {"results.json"}


def test_compare_base_without_an_adapter_is_refused(env, tmp_path):
    result = _run("fake/model", "--tasks", "gsm8k", "--compare-base", "-o", str(tmp_path))
    assert result.exit_code == 2
    assert "--compare-base needs a LoRA adapter" in result.output
    assert "tasks" not in env


def test_compare_base_refuses_vllm(env, tmp_path):
    adapter = _adapter(tmp_path)
    result = _run(str(adapter), "--tasks", "gsm8k", "--backend", "vllm", "--compare-base")
    assert result.exit_code == 2
    assert "--compare-base is not supported with --backend vllm" in result.output


def test_compare_results_keeps_metrics_only_one_run_reports():
    base = {
        "results": {"a": {"sample_len": 10, "acc,none": 0.9}},
        "groups": {"b": {"acc,none": 0.1}},
    }
    tuned = {"results": {"a": {"acc,none": 0.7, "acc_stderr,none": 0.02}, "c": {"f1,none": 0.3}}}
    rows = {(r["task"], r["metric"]): r for r in evalmod.compare_results(base, tuned)}
    assert list(rows) == [("a", "acc,none"), ("c", "f1,none"), ("b", "acc,none")]
    assert rows[("a", "acc,none")]["delta"] == pytest.approx(-0.2)
    assert rows[("a", "acc,none")]["fine_tuned_stderr"] == 0.02
    assert rows[("a", "acc,none")]["base_stderr"] is None
    assert rows[("c", "f1,none")]["base"] is None and rows[("c", "f1,none")]["delta"] is None
    assert rows[("b", "acc,none")]["fine_tuned"] is None
