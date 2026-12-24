# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.training import rewards
from routes.rewards import router

GOOD = "<reasoning>\n48 + 24 = 72\n</reasoning>\n<answer>\n72\n</answer>"


@pytest.fixture
def user_root(tmp_path, monkeypatch):
    root = tmp_path / "rewards"
    monkeypatch.setattr(rewards, "_user_root", lambda: root)
    return root


@pytest.fixture
def client(user_root):
    app = FastAPI()
    app.include_router(router, prefix = "/api/rewards")
    app.dependency_overrides[get_current_subject] = lambda: "test"
    return TestClient(app)


def _md(
    name: str,
    body: str,
    kind: str = "rule",
) -> str:
    return f"---\nname: {name}\nkind: {kind}\ndescription: test\n---\n{body}"


def test_bundled_rewards_all_parse(user_root):
    records = rewards.list_rewards()
    names = {r["name"] for r in records}
    assert {"strict-xml-format", "soft-xml-format", "exact-answer", "numeric-close"} <= names
    assert all(r["valid"] for r in records), [r["error"] for r in records if not r["valid"]]


def test_bundled_rewards_score_a_correct_and_a_wrong_reply(user_root):
    specs = {r["name"]: r for r in rewards.list_rewards()}
    assert rewards.score_rule(specs["strict-xml-format"]["rule"], GOOD) == 0.5
    assert rewards.score_rule(specs["exact-answer"]["rule"], GOOD, "72") == 2.0
    assert rewards.score_rule(specs["exact-answer"]["rule"], GOOD, "73") == 0.0
    assert rewards.score_rule(specs["numeric-close"]["rule"], "<answer>75</answer>", "72") == 1.5
    assert rewards.score_rule(specs["numeric-close"]["rule"], "no tags", "72") == -2.0
    assert rewards.score_rule(specs["strict-xml-format"]["rule"], "It's 72") == 0.0


@pytest.mark.parametrize(
    "body, text, reference, expected",
    [
        (
            "type: regex\nmode: search\npattern: 'foo'\nscore: {match: 1, miss: -1}",
            "a foo b",
            None,
            1.0,
        ),
        ("type: regex\npattern: 'foo'\nscore: {match: 1, miss: -1}", "a foo b", None, -1.0),
        (
            "type: exact_match\nnormalize: [strip, lower, remove_commas]\nscore: {match: 2}",
            " 1,000 ",
            "1000",
            2.0,
        ),
        (
            "type: exact_match\nextract: {regex: 'is (\\d+)'}\nscore: {match: 2}",
            "it is 7",
            "7",
            2.0,
        ),
        ("type: numeric\nbands: [{within: 0.0, score: 1}]\nelse: -1", "0", "0", 1.0),
        (
            "type: json_schema\nschema: {required: [tool]}\nscore: {match: 1, miss: -1}",
            '```json\n{"tool": "x"}\n```',
            None,
            1.0,
        ),
        (
            "type: json_schema\nschema: {required: [tool]}\nscore: {match: 1, miss: -1}",
            "{nope",
            None,
            -1.0,
        ),
        ("type: length\nmax_chars: 3\nscore: {over: -1, under: 0}", "abcd", None, -1.0),
    ],
)
def test_rule_types(body, text, reference, expected):
    spec = rewards.parse_reward_markdown(_md("t", body))
    assert rewards.score_rule(spec["rule"], text, reference) == expected


@pytest.mark.parametrize(
    "raw, message",
    [
        ("type: regex\npattern: x", "frontmatter"),
        (_md("t", "type: shell\ncmd: rm"), "type must be one of"),
        (_md("t", "type: regex\npattern: '('"), "Invalid regex"),
        (_md("t", "type: regex\npattern: x", kind = "python"), "named 'reward'"),
        (_md("t", "import os\nimport sys", kind = "python"), "named 'reward'"),
        (_md("t", "type: regex\npattern: x", kind = "shell"), "kind must be"),
        (_md("Bad Name", "type: regex\npattern: x"), "lowercase"),
        (_md("t", "type: numeric\nbands: []"), "bands"),
        (_md("t", "type: numeric\nbands: [1, 2]"), "band"),
        (_md("t", "type: numeric\nbands: [{within: -0.1, score: 1}]"), "within can't be negative"),
        (_md("t", "type: length\nmax_chars: -1"), "max_chars can't be negative"),
        (_md("t", "type: length\nmax_chars: -0.5"), "max_chars can't be negative"),
        (_md("t", "type: length\nmax_chars: 3.9"), "max_chars must be a whole number"),
        (_md("t", "type: exact_match\ncompare_to: completions"), "TRL reserves"),
        (_md("t", "type: exact_match\ncompare_to: image"), "TRL reserves"),
        (_md("t", "type: exact_match\ncompare_to: tools"), "Studio uses"),
        (_md("t", "type: exact_match\ncompare_to: chat_template_kwargs"), "Studio uses"),
        (_md("t", "type: exact_match\ncompare_to: _studio_source"), "Studio uses"),
        (
            _md("t", "type: numeric\ncompare_to: _studio_prefill\nbands: [{within: 0, score: 1}]"),
            "Studio uses",
        ),
        (
            _md("t", "type: json_schema\nextract: {regex: '(.*)'}\nschema: {type: [object]}"),
            "schema.type",
        ),
        (
            _md("t", "type: json_schema\nextract: {regex: '(.*)'}\nschema: {type: objcet}"),
            "schema.type",
        ),
        (
            _md("t", "type: json_schema\nextract: {regex: '(.*)'}\nschema: {required: [[a, b]]}"),
            "schema.required",
        ),
    ],
)
def test_invalid_rewards_are_refused(raw, message):
    with pytest.raises(rewards.RewardError, match = message):
        rewards.parse_reward_markdown(raw)


def test_bundled_rewards_read_gsm8k_style_references(user_root):
    specs = {r["name"]: r for r in rewards.list_rewards()}
    gsm8k = "Natalia sold 48/2 = 24 clips in May.\n#### 72"
    assert rewards.score_rule(specs["exact-answer"]["rule"], GOOD, gsm8k) == 2.0
    assert rewards.score_rule(specs["numeric-close"]["rule"], GOOD, gsm8k) == 3.0
    # Only a final "#### <answer>" line is the answer; a "####" heading above the body is not.
    heading = "#### Working\nNatalia sold 48/2 = 24 clips in May, 72 in all."
    assert (
        rewards.score_rule(specs["exact-answer"]["rule"], "<answer>Working</answer>", heading)
        == 0.0
    )


def test_make_reward_func_reads_the_reference_column_and_conversational_completions():
    spec = rewards.parse_reward_markdown(
        _md(
            "exact",
            "type: exact_match\nextract: {between: ['<answer>', '</answer>']}\nscore: {match: 2}",
        )
    )
    func = rewards.make_reward_func(spec)
    assert func.__name__ == "exact"
    scores = func(
        prompts = [None, None, None],
        completions = [[{"role": "assistant", "content": GOOD}], "<answer>5</answer>", "none"],
        answer = ["72", "6", "1"],
    )
    assert scores == [2.0, 0.0, 0.0]


def test_import_export_roundtrip_and_shadowing(client, user_root):
    raw = _md("exact-answer", "type: exact_match\nscore: {match: 9}")
    # A bundled name is taken too: shadowing it is an explicit overwrite, as in the editor.
    assert client.post("/api/rewards", json = {"markdown": raw}).status_code == 409
    assert not (user_root / "exact-answer").exists()
    created = client.post("/api/rewards", json = {"markdown": raw, "overwrite": True})
    assert created.status_code == 201, created.text
    assert (user_root / "exact-answer" / "REWARD.md").is_file()
    # The same markdown again is a no-op, not a clash.
    again = client.post("/api/rewards", json = {"markdown": raw})
    assert (again.status_code, again.json()["source"]) == (201, "user")

    listed = [r for r in client.get("/api/rewards").json() if r["name"] == "exact-answer"]
    assert [(r["source"], r["shadowed"]) for r in listed] == [("user", False), ("bundled", True)]
    assert rewards.get_reward("exact-answer")["rule"]["score"]["match"] == 9.0

    exported = client.get("/api/rewards/exact-answer/export").json()["markdown"]
    assert (
        rewards.parse_reward_markdown(exported)["rule"]
        == rewards.get_reward("exact-answer")["rule"]
    )

    assert client.delete("/api/rewards/exact-answer").status_code == 204
    assert client.delete("/api/rewards/strict-xml-format").status_code == 404


def test_preview_scores_and_weights(client):
    response = client.post(
        "/api/rewards/preview",
        json = {
            "rewards": [{"name": "strict-xml-format", "weight": 2}, {"name": "exact-answer"}],
            "completion": GOOD,
            "reference": "72",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [s["weighted"] for s in body["scores"]] == [1.0, 2.0]
    assert body["total"] == 3.0


_MISSING = object()
_CELLS = [
    pytest.param("72", id = "str"),
    pytest.param("", id = "empty"),
    pytest.param(None, id = "none"),
    pytest.param(True, id = "bool"),
    pytest.param(5, id = "int"),
    pytest.param(2.5, id = "float"),
    pytest.param([1, 2], id = "list"),
    pytest.param({"x": 1}, id = "object"),
    pytest.param(_MISSING, id = "missing"),
]


@pytest.mark.parametrize("column", ["answer", "ref"])
@pytest.mark.parametrize("cell", _CELLS)
def test_try_it_gives_rewards_the_inputs_training_does(column, cell):
    import json

    from datasets import Dataset

    from core.training.rl import format_rl_dataset, grpo_reward_inputs, reward_keep_columns

    raw = {"question": "q", "answer": "7", "ref": "7"}
    if cell is _MISSING:
        del raw[column]
    else:
        raw[column] = cell
    rule = rewards.validate_rule(
        {"type": "exact_match", "compare_to": column, "score": {"match": 1, "miss": -1}}
    )
    specs = [{"name": "same", "kind": "rule", "rule": rule}]
    mapping = {"question": "prompt"}
    dataset = Dataset.from_list([raw])
    # Try it's row is the dataset preview's: the stored row as JSON.
    preview_row = json.loads(json.dumps(dataset[0]))
    if cell is _MISSING:
        with pytest.raises(ValueError) as trained:
            format_rl_dataset(dataset, "grpo", mapping, reward_keep_columns(specs))
        with pytest.raises(ValueError) as previewed:
            grpo_reward_inputs(preview_row, specs, mapping)
        assert str(previewed.value) == str(trained.value)
        return
    formatted, _ = format_rl_dataset(dataset, "grpo", mapping, reward_keep_columns(specs))
    # What TRL hands each reward: the prompt, and every other column as a list.
    trained = formatted[0]
    training_args = ([trained.pop("prompt")], {k: [v] for k, v in trained.items()})
    assert grpo_reward_inputs(preview_row, specs, mapping) == training_args
    # The cell's own text, so the rule scores a match wherever str() agrees on both sides.
    completion = str(cell)
    reward = rewards.make_reward_func(specs[0])
    completions = [[{"role": "assistant", "content": completion}]]
    results, _ = rewards.preview_scores(specs, completion, preview_row, mapping)
    assert results == [
        {
            "name": "same",
            "score": reward(training_args[0], completions, **training_args[1])[0],
            "error": None,
        }
    ]


def test_try_it_scores_the_prefill_of_an_assistant_ended_prompt():
    # Training continues the assistant turn and scores the prefill plus the reply.
    spec = {"name": "same", "kind": "rule", "rule": rewards.validate_rule({"type": "exact_match"})}
    spec["rule"]["score"] = {"match": 1.0, "miss": -1.0}
    turns = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "It is "}]
    row = {"messages": turns, "answer": "It is 72"}
    [result], _ = rewards.preview_scores([spec], "72", row, {"messages": "prompt"})
    assert result["score"] == 1.0


def test_bundled_root_is_packaged():
    pyproject = Path(rewards.__file__).parents[4] / "pyproject.toml"
    assert "backend/core/training/bundled_rewards/**/*.md" in pyproject.read_text("utf-8")


def test_a_backtracking_regex_rule_gives_up_instead_of_pinning_the_thread(monkeypatch):
    # (a+)+$ against a long near-match backtracks for minutes; a Try it request would hold a worker.
    import time

    monkeypatch.setattr(rewards, "MATCH_TIMEOUT_S", 0.2)
    rule = rewards.validate_rule(
        {"type": "regex", "pattern": "(a+)+$", "mode": "search", "score": {"match": 1, "miss": 0}}
    )
    started = time.monotonic()
    assert rewards.score_rule(rule, "a" * 40 + "!") == 0
    assert time.monotonic() - started < 5
    assert rewards.score_rule(rule, "aaa") == 1


def test_preview_reads_each_rules_compare_to_column_like_training():
    rule = {
        "type": "exact_match",
        "extract": None,
        "compare_to": "gold",
        "score": {"match": 1, "miss": 0},
    }
    spec = {"name": "gold-match", "kind": "rule", "rule": rewards.validate_rule(rule)}
    row = {"question": "q", "answer": "72", "gold": "yes"}
    trained = rewards.make_reward_func(spec)(
        completions = ["yes"], **{k: [v] for k, v in row.items()}
    )
    scores, _ = rewards.preview_scores([spec], "yes", reference = "72", row = row)
    assert scores[0]["score"] == trained[0] == 1


@pytest.mark.parametrize("bands", [[None], ["x"], [None, {"within": 1, "score": 1}]])
def test_numeric_bands_must_all_be_mappings(bands):
    with pytest.raises(rewards.RewardError, match = "band"):
        rewards.validate_rule({"type": "numeric", "extract": None, "bands": bands})


def test_a_backtracking_extract_regex_gives_up_too(monkeypatch):
    import time

    monkeypatch.setattr(rewards, "MATCH_TIMEOUT_S", 0.2)
    rule = rewards.validate_rule(
        {
            "type": "exact_match",
            "extract": {"regex": "((a+)+)$"},
            "score": {"match": 1, "miss": 0},
        }
    )
    started = time.monotonic()
    assert rewards.score_rule(rule, "a" * 40 + "!", "aaa") == rule["missing"]
    assert time.monotonic() - started < 5
    assert rewards.score_rule(rule, "aaa", "aaa") == 1


def test_json_schema_types_are_checked_or_refused():
    def rule(kind):
        return rewards.validate_rule(
            {"type": "json_schema", "schema": {"type": kind}, "score": {"match": 1, "miss": 0}}
        )

    assert rewards.score_rule(rule("integer"), "3") == 1
    assert rewards.score_rule(rule("integer"), '"three"') == 0
    assert rewards.score_rule(rule("integer"), "3.5") == 0
    assert rewards.score_rule(rule("boolean"), "true") == 1
    assert rewards.score_rule(rule("boolean"), "1") == 0
    assert rewards.score_rule(rule("number"), "true") == 0
    assert rewards.score_rule(rule("null"), "null") == 1
    with pytest.raises(rewards.RewardError, match = "schema.type"):
        rule("objcet")


def test_json_schema_refuses_nan_huge_ints_and_a_scalar_required():
    def rule(kind, **schema):
        return rewards.validate_rule(
            {
                "type": "json_schema",
                "schema": {"type": kind, **schema},
                "score": {"match": 1, "miss": 0},
            }
        )

    # Python's json.loads takes NaN / Infinity, which are not JSON.
    assert rewards.score_rule(rule("number"), "NaN") == 0
    assert rewards.score_rule(rule("number"), "-Infinity") == 0
    assert rewards.score_rule(rule("number"), "1e999") == 0
    assert rewards.score_rule(rule("number"), "2.5") == 1
    # A whole number past float range is still an integer, and must not raise.
    assert rewards.score_rule(rule("integer"), "9" * 400) == 1
    for bad in ("id", False, None, 0, ""):
        with pytest.raises(rewards.RewardError, match = "required"):
            rule("object", required = bad)


def test_bundled_strict_format_scores_whitespace_runs_quickly(user_root):
    import time

    specs = {r["name"]: r for r in rewards.list_rewards()}
    ws = "\n" * 150
    text = (
        f"<reasoning>\nSo 16 - 3 - 4 = 9.\n{ws}</reasoning>\n<answer>\n{ws}9{ws}</answer>\nThanks"
    )
    start = time.perf_counter()
    assert rewards.score_rule(specs["strict-xml-format"]["rule"], text) == 0.0
    assert time.perf_counter() - start < 0.5
    assert (
        rewards.score_rule(
            specs["strict-xml-format"]["rule"], "<reasoning>a</reasoning>\n<answer>9</answer>"
        )
        == 0.5
    )


def test_catastrophic_user_regex_times_out_as_a_miss(monkeypatch):
    import time

    pytest.importorskip("regex")
    monkeypatch.setattr(rewards, "MATCH_TIMEOUT_S", 0.2)
    rule = rewards.parse_reward_markdown(_md("t", "type: regex\npattern: '(a+)+$'\nmode: search"))[
        "rule"
    ]
    start = time.perf_counter()
    assert rewards.score_rule(rule, "a" * 40 + "!") == rule["score"]["miss"]
    assert time.perf_counter() - start < 5


def test_regex_rule_is_refused_without_the_timeout_engine(monkeypatch):
    monkeypatch.setattr(rewards, "_rx", None)
    with pytest.raises(rewards.RewardError, match = "regex"):
        rewards.parse_reward_markdown(_md("t", "type: regex\npattern: '(a+)+$'"))
    with pytest.raises(rewards.RewardError, match = "regex"):
        rewards._match("(a+)+$", "a" * 40 + "!")


@pytest.mark.parametrize("pattern", ["a{10000000}", "((a{1000}){1000}){1000}"])
def test_regex_repeats_that_unroll_huge_are_refused_before_compiling(pattern):
    pytest.importorskip("regex")
    with pytest.raises(rewards.RewardError, match = "repeat"):
        rewards.parse_reward_markdown(_md("t", f"type: regex\npattern: '{pattern}'"))
    with pytest.raises(rewards.RewardError, match = "repeat"):
        rewards._match(pattern, "a")
    assert rewards._match("[a-z]{2,64}", "ab")


def test_yaml_aliases_and_merge_keys_are_refused_before_they_expand(user_root):
    rewards.import_reward(_md("big", "type: length\nmax_chars: 9"))
    marker = "x" * 17_000
    aliased = (
        "---\nname: big\ndescription: d\n---\ntype: numeric\n"
        f"extract: {{between: [&s '{marker}', *s]}}\n"
        "reference_extract: {between: [*s, *s]}\nbands: [{within: 0, score: 1}]\n"
    )
    with pytest.raises(rewards.RewardError, match = "alias"):
        rewards.import_reward(aliased, overwrite = True)
    assert rewards.get_reward("big")["rule"]["type"] == "length"
    merges = "m0: &m0 {x: 1}\n" + "".join(
        f"m{i}: &m{i} {{<<: [*m{i - 1}, *m{i - 1}]}}\n" for i in range(1, 25)
    )
    with pytest.raises(rewards.RewardError, match = "alias"):
        rewards.parse_reward_markdown(f"---\nname: x\n{merges}---\ntype: length\nmax_chars: 9\n")


def test_an_empty_extracted_reference_still_matches_an_empty_answer():
    between = {"between": ["<answer>", "</answer>"]}
    rule = rewards.validate_rule(
        {
            "type": "exact_match",
            "extract": between,
            "reference_extract": between,
            "score": {"match": 2.0, "miss": 0.0},
        }
    )
    assert rewards.score_rule(rule, "<answer></answer>", "<answer></answer>") == 2.0
    assert rewards.score_rule(rule, "<answer>72</answer>", "72") == 2.0


def test_import_refuses_a_reward_that_grows_past_the_limit_once_saved(user_root, monkeypatch):
    rewards.import_reward(_md("big", "type: length\nmax_chars: 9"))
    monkeypatch.setattr(rewards, "MAX_REWARD_MD_BYTES", 120)
    with pytest.raises(rewards.RewardError, match = "once saved"):
        rewards.import_reward(
            "---\nname: big\ndescription: d\n---\ntype: exact_match\n", overwrite = True
        )
    monkeypatch.setattr(rewards, "MAX_REWARD_MD_BYTES", 64 * 1024)
    assert rewards.get_reward("big")["rule"]["type"] == "length"


def test_import_refuses_to_write_through_a_linked_reward(user_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = rewards._user_root()
    root.mkdir(parents = True, exist_ok = True)
    (root / "linked").symlink_to(outside, target_is_directory = True)
    with pytest.raises(rewards.RewardError, match = "link"):
        rewards.import_reward(_md("linked", "type: regex\npattern: x"), overwrite = True)
    assert not (outside / "REWARD.md").exists()


def test_a_linked_library_cannot_delete_outside_the_account(tmp_path, monkeypatch):
    from utils import paths
    from utils.paths import storage_roots

    account = tmp_path / "accounts" / "a1"
    account.mkdir(parents = True)
    outside = tmp_path / "elsewhere"
    (outside / "victim").mkdir(parents = True)
    (outside / "victim" / "REWARD.md").write_text("keep", encoding = "utf-8")
    (account / "rewards").symlink_to(outside, target_is_directory = True)
    monkeypatch.setattr(storage_roots, "is_owner_context", lambda: False)
    monkeypatch.setattr(storage_roots, "workspace_root", lambda: account)
    monkeypatch.setattr(paths, "workspace_root", lambda: account)
    monkeypatch.setattr(storage_roots, "project_workspaces_root", lambda: tmp_path / "projects")
    monkeypatch.setattr(storage_roots, "tmp_root", lambda: tmp_path / "tmp")

    with pytest.raises(rewards.RewardError):
        rewards.delete_reward("victim")
    assert (outside / "victim" / "REWARD.md").read_text(encoding = "utf-8") == "keep"
    assert all(r["source"] == "bundled" for r in rewards.list_rewards())


def test_alias_tree_name_is_refused_before_expansion():
    levels = ["l0: &l0 [xxxxxxxx, xxxxxxxx]"] + [
        f"l{i}: &l{i} [*l{i - 1}, *l{i - 1}]" for i in range(1, 40)
    ]
    raw = "---\n" + "\n".join(levels) + "\nname: *l39\nkind: rule\n---\ntype: regex\npattern: a\n"
    with pytest.raises(rewards.RewardError, match = "alias"):
        rewards.parse_reward_markdown(raw)


def test_import_refuses_a_full_library_but_still_replaces(user_root, monkeypatch):
    monkeypatch.setattr(rewards, "MAX_REWARDS_PER_ROOT", 2)
    for name in ("a-one", "a-two"):
        rewards.import_reward(_md(name, "type: exact_match"))
    with pytest.raises(rewards.RewardError, match = "library is full"):
        rewards.import_reward(_md("z-three", "type: exact_match"))
    rewards.import_reward(_md("a-two", "type: exact_match\nscore: {match: 3}"), overwrite = True)
    assert rewards.get_reward("a-two")["rule"]["score"]["match"] == 3.0


def test_failed_overwrite_keeps_the_saved_reward(user_root, monkeypatch):
    rewards.import_reward(_md("keep-me", "type: exact_match\nscore: {match: 4}"))

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(rewards.os, "replace", boom)
    with pytest.raises(OSError):
        rewards.import_reward(
            _md("keep-me", "type: exact_match\nscore: {match: 5}"), overwrite = True
        )
    assert rewards.get_reward("keep-me")["rule"]["score"]["match"] == 4.0
    assert [p.name for p in (user_root / "keep-me").iterdir()] == ["REWARD.md"]


def test_json_rule_misses_on_nan_and_infinity():
    rule = rewards.validate_rule(
        {
            "type": "json_schema",
            "schema": {"type": "object", "required": ["answer"]},
            "score": {"match": 1, "miss": -1},
        }
    )
    for text in ('{"answer": NaN}', '{"answer": Infinity}', '{"answer": -Infinity}'):
        assert rewards.score_rule(rule, text, None) == -1.0
    assert rewards.score_rule(rule, '{"answer": 1}', None) == 1.0


def test_json_rule_misses_on_deeply_nested_output():
    rule = rewards.validate_rule(
        {
            "type": "json_schema",
            "schema": {"type": "array", "required": []},
            "score": {"match": 1, "miss": -1},
        }
    )
    assert rewards.score_rule(rule, "[" * 10_000, None) == -1.0


@pytest.mark.parametrize("column", ["chosen", "rejected", "messages", "label"])
def test_compare_to_refuses_trl_dataset_keys(column):
    with pytest.raises(rewards.RewardError, match = "reserves that name"):
        rewards.validate_rule({"type": "exact_match", "compare_to": column})


def test_compare_to_is_trimmed_so_a_stray_space_does_not_score_every_row_missing():
    spec = rewards.parse_reward_markdown(
        _md(
            "exact",
            "type: exact_match\nextract: {between: ['<answer>', '</answer>']}\n"
            "compare_to: 'answer '\nmissing: -9\nscore: {match: 2}",
        )
    )
    assert spec["rule"]["compare_to"] == "answer"
    func = rewards.make_reward_func(spec)
    assert func(prompts = [None], completions = ["<answer>72</answer>"], answer = ["72"]) == [2.0]
    with pytest.raises(rewards.RewardError, match = "name a dataset column"):
        rewards.validate_rule({"type": "exact_match", "compare_to": "  "})


def test_failed_first_save_leaves_no_folder_and_can_be_retried(user_root, monkeypatch):
    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(rewards.os, "replace", boom)
        with pytest.raises(OSError):
            rewards.import_reward(_md("fresh", "type: exact_match"))
    assert not (user_root / "fresh").exists()
    rewards.import_reward(_md("fresh", "type: exact_match"))
    assert rewards.get_reward("fresh")["name"] == "fresh"


def test_json_schema_refuses_keywords_it_does_not_enforce():
    with pytest.raises(rewards.RewardError, match = "properties"):
        rewards.validate_rule(
            {
                "type": "json_schema",
                "schema": {"type": "object", "properties": {"answer": {"type": "number"}}},
            }
        )


def test_regex_rules_keep_and_apply_their_extraction():
    from core.training.rewards import score_rule, validate_rule

    rule = validate_rule(
        {
            "type": "regex",
            "pattern": "[0-9]+",
            "mode": "fullmatch",
            "extract": {"between": ["<answer>", "</answer>"]},
            "score": {"match": 1.0, "miss": 0.0},
        }
    )
    assert rule["extract"] == {"between": ["<answer>", "</answer>"]}
    assert score_rule(rule, "<reasoning>2+2=4</reasoning><answer>4</answer>") == 1.0
    assert score_rule(rule, "<answer>four</answer>") == 0.0
    assert score_rule(rule, "4") == 0.0  # no answer tags: nothing to match
    plain = validate_rule(
        {"type": "regex", "pattern": "[0-9]+", "score": {"match": 1.0, "miss": 0.0}}
    )
    assert "extract" not in plain and score_rule(plain, "4") == 1.0


def test_rules_that_score_the_whole_reply_refuse_an_extraction_step():
    rule = {
        "type": "length",
        "max_chars": 10,
        "score": {"over": -1, "under": 1},
        "extract": {"between": ["<answer>", "</answer>"]},
    }
    with pytest.raises(rewards.RewardError, match = "length rules take no extract"):
        rewards.validate_rule(rule)


def test_a_misspelled_score_key_is_refused():
    rule = {"type": "exact_match", "extract": None, "score": {"match": 1.0, "mis": -1.0}}
    with pytest.raises(rewards.RewardError, match = "score.mis"):
        rewards.validate_rule(rule)
    length = {"type": "length", "max_chars": 10, "score": {"over": -1, "uder": 1}}
    with pytest.raises(rewards.RewardError, match = "score.uder"):
        rewards.validate_rule(length)


def test_a_misspelled_rule_field_is_refused():
    rule = {"type": "exact_match", "normalise": ["lower"], "score": {"match": 1.0}}
    with pytest.raises(rewards.RewardError, match = "exact_match rules take no normalise"):
        rewards.validate_rule(rule)
    numeric = {"type": "numeric", "bands": [{"within": 0, "score": 1}], "normalize": ["strip"]}
    with pytest.raises(rewards.RewardError, match = "numeric rules take no normalize"):
        rewards.validate_rule(numeric)


@pytest.mark.parametrize(
    "extract",
    [
        {"between": ["<a>", "</a>"], "regex": "([0-9]+)"},
        {"between": ["<a>", "</a>"], "strip": True},
        {"regx": "([0-9]+)"},
    ],
)
def test_an_extract_takes_exactly_one_known_step(extract):
    rule = {"type": "exact_match", "extract": extract, "score": {"match": 1.0}}
    with pytest.raises(rewards.RewardError, match = "extract takes exactly one of"):
        rewards.validate_rule(rule)


def test_fullmatch_regex_keeps_boundary_whitespace_a_pattern_requires():
    from core.training.rewards import score_rule, validate_rule

    rule = validate_rule(
        {
            "type": "regex",
            "pattern": "<answer>\\n[0-9]+\\n</answer>\\n",
            "mode": "fullmatch",
            "score": {"match": 1.0, "miss": 0.0},
        }
    )
    assert score_rule(rule, "<answer>\n4\n</answer>\n") == 1.0
    loose = validate_rule(
        {
            "type": "regex",
            "pattern": "[0-9]+",
            "mode": "fullmatch",
            "score": {"match": 1.0, "miss": 0.0},
        }
    )
    assert score_rule(loose, "  4\n") == 1.0  # stray padding still tolerated


def test_json_schema_scoring_stays_fast_on_an_unclosed_fence():
    import time

    from core.training.rewards import score_rule, validate_rule

    rule = validate_rule(
        {"type": "json_schema", "schema": {"type": "object"}, "score": {"match": 1.0, "miss": 0.0}}
    )
    assert score_rule(rule, '```json\n{"a": 1}\n```') == 1.0
    start = time.perf_counter()
    assert score_rule(rule, "```json\n" + " " * 65000) == 0.0
    assert time.perf_counter() - start < 1.0


def test_deeply_nested_yaml_is_a_400_not_a_500(client):
    raw = _md("deep", "type: length\nmax_chars: 10\nscore: {over: 0, under: 1}\nx: " + "[" * 400)
    with pytest.raises(rewards.RewardError, match = "invalid YAML"):
        rewards.parse_reward_markdown(raw)
    response = client.post("/api/rewards", json = {"markdown": raw})
    assert response.status_code == 400, response.text


# 500 groups overflow re's parser; 400 pass it and overflow regex's, which does the scoring.
@pytest.mark.parametrize("depth", [400, 500])
def test_deeply_nested_regex_groups_are_a_400_not_a_500(client, depth):
    pattern = "(" * depth + "a" + ")" * depth
    assert len(pattern) < rewards.MAX_PATTERN_CHARS
    raw = _md("deep", f"type: regex\npattern: '{pattern}'")
    with pytest.raises(rewards.RewardError, match = "nested too deeply"):
        rewards.parse_reward_markdown(raw)
    assert client.post("/api/rewards", json = {"markdown": raw}).status_code == 400
    preview = {"rewards": [{"markdown": raw}], "completion": "a"}
    assert client.post("/api/rewards/preview", json = preview).status_code == 400


def test_an_integer_past_the_float_range_is_a_400_not_a_500(client):
    raw = _md("big", "type: length\nmax_chars: 10\nscore: {over: 0, under: " + "9" * 401 + "}")
    with pytest.raises(rewards.RewardError, match = "finite number"):
        rewards.parse_reward_markdown(raw)
    assert client.post("/api/rewards", json = {"markdown": raw}).status_code == 400
    raw = _md("big", "type: length\nmax_chars: " + "9" * 401 + "\nscore: {over: 0, under: 1}")
    assert client.post("/api/rewards", json = {"markdown": raw}).status_code == 400


def test_a_currency_sign_does_not_cost_a_correct_answer(user_root):
    specs = {r["name"]: r for r in rewards.list_rewards()}
    numeric, exact = specs["numeric-close"]["rule"], specs["exact-answer"]["rule"]
    gsm8k = "Each costs $9, so 2 cost $18.\n#### 18"
    assert rewards.score_rule(numeric, "<answer>$18</answer>", gsm8k) == 3.0
    assert rewards.score_rule(exact, "<answer>$18</answer>", gsm8k) == 2.0
    # A wrong number with a thousands separator still scores below the right one.
    assert rewards.score_rule(numeric, "<answer>1,800</answer>", gsm8k) == -1.0
    assert rewards.score_rule(numeric, "<answer>18</answer>", "$1,800") == -1.0
    assert rewards.score_rule(numeric, "<answer>€1,800</answer>", "1800") == 3.0


def test_export_names_the_reward_as_the_library_lists_it(client, user_root):
    response = client.get("/api/rewards/Exact-Answer/export")
    assert response.status_code == 200, response.text
    assert response.json()["name"] == "exact-answer"


def test_a_merge_key_of_an_inline_mapping_parses():
    spec = rewards.parse_reward_markdown(
        _md("merged", "type: length\nmax_chars: 9\nscore: {<<: {over: -1}, under: 1}")
    )
    assert spec["rule"]["score"] == {"over": -1.0, "under": 1.0}


def test_a_score_too_large_to_weight_is_refused_not_a_500(client):
    md = _md("huge", "type: exact_match\nscore: {match: 1.0e+308, miss: 0.0}")
    response = client.post(
        "/api/rewards/preview",
        json = {
            "rewards": [{"markdown": md, "weight": 10}],
            "completion": "72",
            "reference": "72",
        },
    )
    assert response.status_code == 400, response.text
    assert "score.match must be between" in response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        "type: exact_match\nmissing: -2000000",
        "type: numeric\nbands: [{within: 0, score: 2000000}]",
        "type: numeric\nbands: [{within: 0, score: 1}]\nelse: 2000000",
    ],
)
def test_every_rule_score_is_bounded(body):
    with pytest.raises(rewards.RewardError, match = "must be between"):
        rewards.parse_reward_markdown(_md("t", body))


def test_try_it_without_a_row_compares_every_column_to_the_reference(client):
    # A one-reward tester sends one reward and the cell of its own compare_to column.
    md = _md("cat", "type: exact_match\ncompare_to: category\nscore: {match: 1.0, miss: -1.0}")
    body = {"rewards": [{"markdown": md}], "completion": "math", "reference": "math"}
    response = client.post("/api/rewards/preview", json = body)
    assert response.status_code == 200, response.text
    assert response.json()["scores"][0]["score"] == 1.0


def test_a_float_answer_column_scores_like_its_whole_number():
    # A decimal anywhere in the column makes it float64, so 72 arrives as 72.0.
    from datasets import Dataset

    from core.training.rl import format_rl_dataset
    from core.training.rl import reward_keep_columns as rewards_keep

    spec = rewards.get_reward("exact-answer")
    rows = Dataset.from_list(
        [
            {"question": "48 + 24?", "answer": 72.0, "total": 72.0},
            {"question": "3 / 2?", "answer": 1.5, "total": None},
        ]
    )
    out, _ = format_rl_dataset(rows, "grpo", keep_columns = (*rewards_keep([spec]), "total"))
    assert [r["answer"] for r in out] == ["72", "1.5"]
    assert [r["total"] for r in out] == ["72", None]
    [score], _ = rewards.preview_scores(
        [spec], "<answer>72</answer>", {"question": "q", "answer": 72.0}
    )
    assert score["score"] == 2.0
    assert rewards.reference_text(float("nan")) is None and rewards.reference_text(7.25) == "7.25"


def test_strip_runs_after_currency_removal_in_any_order():
    spec = rewards.get_reward("exact-answer")
    [score], _ = rewards.preview_scores(
        [spec], "<answer>$ 72</answer>", {"question": "q", "answer": "72"}
    )
    assert score["score"] == 2.0
    assert rewards._normalize(" $ 1,000 ", ["strip", "remove_currency", "remove_commas"]) == "1000"


def test_one_score_shares_one_regex_time_budget(monkeypatch):
    # Catastrophic backtracking; the padded text also triggers the stripped fullmatch retry.
    monkeypatch.setattr(rewards, "MATCH_TIMEOUT_S", 0.5)
    rule = {
        "type": "regex",
        "pattern": r"\s*(a|aa)+$",
        "mode": "fullmatch",
        "score": {"match": 1.0, "miss": 0.0},
    }
    start = time.monotonic()
    assert rewards.score_rule(rule, " " + "a" * 60 + "b ") == 0.0
    assert time.monotonic() - start < 0.85  # two separate 0.5 s timeouts took ~1.1 s


@pytest.mark.parametrize(
    "answer, reference",
    [
        ("1/2", "0.5"),
        ("\\frac{3}{4}", "0.75"),
        ("0.5", "1/2"),
        ("72 clips", "72"),
        ("\\boxed{72}", "#### 72"),
        ("\u22125", "-5"),
        ("72", "72 apples"),
    ],
)
def test_numeric_reads_fractions_units_and_minus_signs(user_root, answer, reference):
    rule = rewards.get_reward("numeric-close")["rule"]
    assert rewards.score_rule(rule, f"<answer>{answer}</answer>", reference) == 3.0
    assert rewards.score_rule(rule, "<answer>unknown</answer>", reference) == rule["missing"]
