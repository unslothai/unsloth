# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.benchmark.parse import (
    _sample_correct,
    extract_samples,
    parse_run_summary,
    pick_default_metric,
)


def _m(*names):
    return [{"name": n, "score": 0.5, "stderr": None} for n in names]


def test_priority_prefers_normalized_then_strict():
    assert pick_default_metric(_m("acc", "acc_norm")) == "acc_norm"
    assert (
        pick_default_metric(_m("exact_match,flexible-extract", "exact_match,strict-match"))
        == "exact_match,strict-match"
    )


def test_priority_order_across_families():
    # acc_norm wins over exact_match even when the latter is listed first.
    assert pick_default_metric(_m("exact_match,strict-match", "acc_norm")) == "acc_norm"
    # The list is a strict rank: exact_match beats pass@1, which beats f1.
    assert pick_default_metric(_m("f1", "pass@1", "exact_match")) == "exact_match"
    assert pick_default_metric(_m("f1", "pass@1")) == "pass@1"


def test_unmapped_or_empty_metrics_yield_no_default():
    assert pick_default_metric([]) == ""
    assert pick_default_metric(_m("brier_score", "word_perplexity")) == ""


def test_sample_correct_uses_the_same_priority():
    # A sample is correct when the highest-priority metric present hits 1.0;
    # lower-priority fields never override the headline choice.
    assert _sample_correct({"acc_norm": 0.0, "acc": 1.0}) is False
    assert _sample_correct({"acc_norm": 1.0, "acc": 0.0}) is True
    assert _sample_correct({"exact_match,strict-match": 1.0}) is True
    assert _sample_correct({}) is False


def test_task_specific_filters_still_get_a_headline():
    assert (
        pick_default_metric(_m("exact_match,custom-extract", "exact_match_stderr,custom-extract"))
        == "exact_match,custom-extract"
    )
    assert pick_default_metric(_m("exact_match,none")) == "exact_match,none"
    assert pick_default_metric(_m("exact_match,get-answer")) == "exact_match,get-answer"
    ifeval = _m(
        "inst_level_loose_acc,none",
        "prompt_level_loose_acc,none",
        "inst_level_strict_acc,none",
        "prompt_level_strict_acc,none",
    )
    assert pick_default_metric(ifeval) == "prompt_level_strict_acc,none"


def _gsm8k(filters):
    samples = []
    for doc_id in range(2):
        for filt, em in filters:
            samples.append(
                {
                    "doc_id": doc_id,
                    "doc": {"question": f"q{doc_id}"},
                    "target": "4",
                    "filter": filt,
                    "metrics": ["exact_match"],
                    "exact_match": em,
                    "filtered_resps": [filt],
                    "resps": [["raw"]],
                }
            )
    return {
        "results": {
            "gsm8k": {
                "exact_match,strict-match": 0.0,
                "exact_match,flexible-extract": 1.0,
            }
        },
        "samples": {"gsm8k": samples},
    }


def test_samples_keep_only_the_headline_filter():
    data = _gsm8k([("strict-match", 0.0), ("flexible-extract", 1.0)])
    samples = extract_samples(data, "gsm8k")
    assert [s["doc_id"] for s in samples] == [0, 1]
    assert {s["response"] for s in samples} == {"strict-match"}
    assert not any(s["correct"] for s in samples)


def test_samples_with_one_filter_are_untouched():
    samples = extract_samples(_gsm8k([("strict-match", 1.0)]), "gsm8k")
    assert len(samples) == 2 and all(s["correct"] for s in samples)


def _choice_sample(target, logprobs, **metrics):
    prompt = "The man turned on the faucet therefore"
    conts = [" the toilet filled with water.", " water flowed from the spout."]
    return {
        "doc_id": 0,
        "doc": {"question": "effect"},
        "target": target,
        "arguments": [(prompt, c) for c in conts],
        "resps": [[(x, False)] for x in logprobs],
        "filtered_resps": [(x, False) for x in logprobs],
        **metrics,
    }


def _one(sample):
    (row,) = extract_samples(
        {"results": {"copa": {"acc,none": 1.0}}, "samples": {"copa": [sample]}}, "copa"
    )
    return row


@pytest.mark.parametrize("target", [" water flowed from the spout.", 1, "1"])
def test_a_multiple_choice_sample_reads_as_its_choices(target):
    row = _one(_choice_sample(target, [-22.5, -25.5], acc = 0.0))
    assert row["question"] == "The man turned on the faucet therefore"
    assert row["response"] == "the toilet filled with water."
    assert row["target"] == "water flowed from the spout."
    assert row["raw_response"].splitlines()[0] == "the toilet filled with water.: -22.50"
    assert row["correct"] is False


def test_a_length_normalised_score_picks_by_the_normalised_logprob():
    sample = _choice_sample(0, [-29.0, -28.5], acc = 0.0, acc_norm = 1.0)
    row = _one(sample)
    assert row["correct"] and row["response"] == row["target"] == "the toilet filled with water."


def test_a_pick_that_disagrees_with_the_score_keeps_the_logged_pairs():
    row = _one(_choice_sample(0, [-22.5, -25.5], acc = 0.4))
    assert row["response"] == "[[-22.5, false], [-25.5, false]]"


@pytest.mark.parametrize("suffix", ["", "_a1b2c3"])
def test_a_run_is_dated_from_its_id(suffix):
    data = {"results": {"copa": {"acc,none": 0.8}}, "configs": {"copa": {}}}
    run = parse_run_summary(f"benchmark_copa_20261229_101112{suffix}", data)
    assert run["created_at"] == "2026-12-29T10:11:12"


@pytest.mark.parametrize("kind, connector", [("cause", "because"), ("effect", "therefore")])
@pytest.mark.parametrize("shots", [0, 1, 3])
def test_copa_shows_the_scored_prompt_without_demonstrations(kind, connector, shots):
    sample = _choice_sample(0, [-1, -2], acc = 1.0)
    sample["doc"] = {"question": kind, "premise": "The light changed."}
    prompt = f"The light changed {connector}"
    context = "A different cause had an effect therefore it happened.\n\n" * shots + prompt
    sample["arguments"] = [(context, c) for _, c in sample["arguments"]]
    row = _one(sample)
    assert row["question"] == prompt
    assert row["target"] == row["response"] == "the toilet filled with water."
    assert row["correct"] and row["score"] == 1.0


def test_other_tasks_keep_the_full_multiline_prompt():
    sample = _choice_sample(0, [-1, -2], acc = 1.0)
    sample["doc"] = {}
    context = "A passage.\n\nWhat follows?"
    sample["arguments"] = [(context, c) for _, c in sample["arguments"]]
    assert extract_samples({"samples": {"other": [sample]}}, "other")[0]["question"] == context
