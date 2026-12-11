# SPDX-License-Identifier: AGPL-3.0-only
"""Voice mode on a Decision fine-tune: state shapes match the v2 training set, answers map to the app's wire."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from core.inference import voice_decisions as vd


def _voice(monkeypatch, answers):
    from core.systemone import catalog

    monkeypatch.setattr(catalog, "resolve", lambda name: SimpleNamespace(name = name, layout = "laya"))
    calls = []

    def decide(checkpoint, state, question):
        calls.append((state, json.loads(json.dumps(question))))
        return {
            "answers": {next(iter(question)): answers[next(iter(question))]},
            "truncated": False,
        }

    return vd.DecisionVoice("laya-ft:run", decide = decide), calls


def test_states_match_training_builder():
    assert vd.judge_state("Go to the") == "Go to the"
    assert vd.filler_state("yes", True) == "(the assistant just asked them a question)\nyes"
    assert vd.filler_state("what is love", False) == "what is love"
    assert vd.interject_state("how do i x", "and in python", 4.6) == (
        "Request: how do i x\nSpoken over the thinking (5 seconds into thinking): and in python"
    )
    assert (
        vd.interject_state("how do i x", "ok", 0)
        == "Request: how do i x\nSpoken over the thinking: ok"
    )


def test_judge_is_the_noul_probability(monkeypatch):
    voice, calls = _voice(
        monkeypatch, {"turn_done": {"type": "noul", "noul": 0.83, "confidence": 0.83}}
    )
    assert voice.judge("are you there") == pytest.approx(0.83)
    assert calls[0][1] == vd.TURN_DONE


def test_filler_class_and_its_probability(monkeypatch):
    bank = {"classes": {"minimal": {"desc": "short"}, "none": {"desc": "nothing"}}}
    voice, calls = _voice(
        monkeypatch,
        {
            "filler": {
                "type": "choice",
                "choice": "minimal",
                "confidence": 0.4,
                "probabilities": {"minimal": 0.7, "none": 0.3},
            }
        },
    )
    clf = vd.DecisionFillerClassifier(voice, bank)
    assert clf.classify("what's the point of art", False) == ("minimal", 0.7)
    assert calls[0][1]["filler"]["criteria"] == {"minimal": "short", "none": "nothing"}


@pytest.mark.parametrize(
    ("choice", "action", "merged"),
    [
        ("amend", "restart", "write a poem\nabout cats"),
        ("replace", "restart", "about cats"),
        ("queue", "queue", None),
        ("ignore", "ignore", None),
    ],
)
def test_interject_maps_four_classes_onto_three_actions(monkeypatch, choice, action, merged):
    probs = {"amend": 0.1, "replace": 0.2, "queue": 0.3, "ignore": 0.4}
    probs[choice] = 0.9
    voice, _ = _voice(
        monkeypatch,
        {
            "interject": {
                "type": "choice",
                "choice": choice,
                "confidence": 0.5,
                "probabilities": probs,
            }
        },
    )
    out = vd.DecisionInterject(voice).predict("write a poem", "about cats", 3.0)
    assert out["action"] == action and out["kind"] == choice
    assert out["merged_prompt"] == merged
    assert out["confidence"] == 0.9
    assert out["probs"]["restart"] == pytest.approx(probs["amend"] + probs["replace"])


def test_voice_models_routes_through_the_checkpoint(monkeypatch, tmp_path):
    from core.inference import voice_models as vm
    from core.systemone import catalog

    monkeypatch.setenv(vd.ENV_CHECKPOINT, "laya-ft:run")
    monkeypatch.setattr(catalog, "resolve", lambda name: SimpleNamespace(name = name, layout = "laya"))
    monkeypatch.setattr(
        vd.DecisionVoice,
        "ask",
        lambda self, state, q: {"type": "noul", "noul": 0.9, "confidence": 0.9},
    )
    models = vm.VoiceModels(root = tmp_path)
    assert models.judge("done") == pytest.approx(0.9)
    assert models.backend("judge") == "decision:laya"
    assert models.status()["backends"]["judge"] == "decision:laya"


def test_unset_env_keeps_the_v1_loaders(monkeypatch, tmp_path):
    import sys

    import numpy as np

    from core.inference import voice_models as vm

    monkeypatch.delenv(vd.ENV_CHECKPOINT, raising = False)
    judge = tmp_path / "judge" / "models" / vm.JUDGE_ONNX
    (judge / "onnx").mkdir(parents = True)
    (judge / "onnx" / "model_int8.onnx").write_bytes(b"")
    (judge / "tokenizer.json").write_text("{}")

    class _Tokenizer:
        def __init__(self, path):
            pass

        def enable_truncation(
            self,
            n,
            direction = "right",
        ):
            pass

        def encode(self, text):
            return SimpleNamespace(ids = [1, 2, 3], attention_mask = [1, 1, 1])

    class _Session:
        def __init__(self, path, so, providers):
            pass

        def get_inputs(self):
            return [SimpleNamespace(name = "input_ids"), SimpleNamespace(name = "attention_mask")]

        def run(self, outputs, feed):
            return [np.array([[0.0, 2.0]], dtype = np.float32)]

    monkeypatch.setitem(
        sys.modules, "tokenizers", SimpleNamespace(Tokenizer = SimpleNamespace(from_file = _Tokenizer))
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions = lambda: SimpleNamespace(intra_op_num_threads = 0),
            InferenceSession = _Session,
        ),
    )
    models = vm.VoiceModels(root = tmp_path)
    assert models.available("judge") is True
    assert models.backend("judge") == "onnx"
    assert models.judge("are you done") == pytest.approx(0.8808, abs = 1e-4)


def test_a_non_owner_first_call_resolves_the_installation_wide_pick(monkeypatch, tmp_path):
    """The pick is the owner's; a managed account calling first must not cache a failure for all."""
    from core.inference import voice_models
    from core.systemone import catalog
    from utils.account_context import OWNER, AccountContext, current_account, run_as

    ft = catalog.Checkpoint("laya-ft:my_run", str(tmp_path / "my_run"), None, "", layout = "laya")

    def owner_only_fine_tune(name):
        return ft if name == ft.name and current_account() == OWNER else None

    monkeypatch.setattr(catalog, "fine_tune", owner_only_fine_tune)
    monkeypatch.setattr(vd, "checkpoint_name", lambda: ft.name)
    models = voice_models.VoiceModels(hub = None)
    models.root = None
    alice = AccountContext("acct-alice", "alice")

    assert run_as(alice, models.available, "judge")
    assert run_as(OWNER, models.available, "judge")


def test_row_meta_reuses_the_folder_size_until_the_folder_changes(monkeypatch, tmp_path):
    import os

    folder = tmp_path / "laya-ft"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"x" * 10)
    checkpoint = SimpleNamespace(source = str(folder), layout = "laya", download_bytes = None)
    vd._folder_bytes.cache_clear()
    walks = []
    real_rglob = type(folder).rglob
    monkeypatch.setattr(
        type(folder), "rglob", lambda self, p: walks.append(p) or real_rglob(self, p)
    )
    assert vd.row_meta(checkpoint)["size_bytes"] == 10
    assert vd.row_meta(checkpoint)["size_bytes"] == 10 and len(walks) == 1
    (folder / "extra.bin").write_bytes(b"y" * 5)
    stamp = folder.stat().st_mtime_ns + 1_000_000_000
    os.utime(folder, ns = (stamp, stamp))
    assert vd.row_meta(checkpoint)["size_bytes"] == 15 and len(walks) == 2


def test_row_meta_reads_past_a_broken_clef_config(tmp_path):
    folder = tmp_path / "clef"
    folder.mkdir()
    (folder / "unsloth_decision_config.json").write_text("[1, 2]", encoding = "utf-8")
    checkpoint = SimpleNamespace(source = str(folder), layout = "clef", download_bytes = None)
    meta = vd.row_meta(checkpoint)
    assert meta["family"] == "Clef" and meta["params"] is None


def _laya_tokenizer():
    """The stock Laya tokenizer, which every voice-decisions Laya fine-tune ships unchanged; skipped if never downloaded."""
    import os
    from pathlib import Path

    tokenizers = pytest.importorskip("tokenizers")
    # The suite points HF_HOME at a temp dir, so the user's cache is looked up by path.
    pinned = os.environ.get("UNSLOTH_LAYA_TOKENIZER")
    hub = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--convaiinnovations--laya"
        / "snapshots"
    )
    found = [Path(pinned)] if pinned else sorted(hub.glob("*/tokenizer/tokenizer.json"))
    if not found or not found[0].is_file():
        pytest.skip("no convaiinnovations/laya tokenizer.json (set UNSLOTH_LAYA_TOKENIZER to one)")
    return tokenizers.Tokenizer.from_file(str(found[0]))


def test_the_laya_filler_question_fits_its_budget_and_matches_what_training_saw():
    from core.inference.voice_models import _phrase_bank
    from core.systemone import laya_runtime as lr

    tok = _laya_tokenizer()
    count = lambda text: tok.encode(text, add_special_tokens = False).ids
    head_max_len = 256  # rl_agent_config.json of voice-decisions-laya v2, v3 and v4

    def measure(question):
        q = question["filler"]
        sizes = [
            1 + min(lr._LAYA_OPTION_TOKENS, len(count(f" {o}"))) for o in lr._export_options(q)
        ]
        head = count(f"{q['type']} question: {q['instructions']}")
        return sizes, head

    bank = _phrase_bank(None)
    sizes, full = measure(vd.filler_question(bank))
    # The full line is what Qwen learned, and what made every Laya filler answer 503.
    assert lr._cut_problem(sizes, len(full), head_max_len) is not None
    sizes, laya = measure(vd.filler_question(bank, "laya"))
    assert lr._cut_problem(sizes, len(laya), head_max_len) is None
    # build_sequence kept max(8, budget - options) tokens of the full line in training: the same ids.
    assert laya == full[: max(8, head_max_len - sum(sizes))]


def test_only_laya_is_asked_the_cut_filler_line(monkeypatch):
    bank = {"classes": {"none": {"desc": "nothing"}}}
    for layout, line in (("laya", vd.LAYA_FILLER_INSTRUCTIONS), ("clef", vd.FILLER_INSTRUCTIONS)):
        voice = SimpleNamespace(checkpoint = SimpleNamespace(layout = layout))
        assert vd.DecisionFillerClassifier(voice, bank).question["filler"]["instructions"] == line
