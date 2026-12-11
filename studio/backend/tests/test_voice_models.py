# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
from pathlib import Path

import pytest

from core.inference import voice_models as vm


class _FakeJudge:
    def __call__(self, text):
        return 0.9 if text.endswith("?") else 0.2


class _FakeFiller:
    def predict(
        self,
        text,
        prev_q = False,
    ):
        return {
            "say": True,
            "class": "code",
            "confidence": 0.8,
            "phrase": "On it.",
            "slot": None,
            "echo": False,
            "ms": 0.1,
        }


class _FakeInterject:
    def predict(
        self,
        prompt,
        utterance,
        elapsed_s = 2.0,
    ):
        return {
            "action": "ignore",
            "confidence": 0.7,
            "probs": {"restart": 0.1, "ignore": 0.7, "queue": 0.2},
            "merged_prompt": None,
        }


def _stubbed(tmp_path, monkeypatch, **loaders):
    missing = {name: _boom for name in vm.MODELS}
    monkeypatch.setattr(vm.VoiceModels, "_loaders", {**missing, **loaders})
    return vm.VoiceModels(tmp_path)


def _boom(root):
    raise RuntimeError("no torch here")


def test_missing_dir_marks_every_model_unavailable(tmp_path):
    models = vm.VoiceModels(tmp_path / "nope")
    status = models.status()
    assert status["judge"] is False and status["filler"] is False and status["interject"] is False
    assert status["dir"] == str(tmp_path / "nope")
    assert "not found" in models.reason("judge")


def test_a_loader_failure_is_remembered_and_never_raises(tmp_path, monkeypatch):
    calls = []

    def flaky(root):
        calls.append(root)
        raise ImportError("No module named torch")

    models = _stubbed(tmp_path, monkeypatch, judge = flaky, filler = lambda root: _FakeFiller())
    assert models.available("judge") is False
    assert models.available("judge") is False
    assert len(calls) == 1
    assert "ImportError" in models.reason("judge")
    assert models.status()["filler"] is True
    assert models.status()["errors"]["judge"].startswith("ImportError")


def test_a_failed_load_is_retried_after_the_cooldown(tmp_path, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(vm.time, "monotonic", lambda: clock["now"])
    attempts = []

    def flaky(root):
        attempts.append(root)
        if len(attempts) == 1:
            raise OSError("disk was not mounted yet")
        return _FakeJudge()

    models = _stubbed(tmp_path, monkeypatch, judge = flaky)
    assert models.available("judge") is False
    clock["now"] += vm.LOAD_RETRY_SECONDS - 1
    assert models.available("judge") is False and len(attempts) == 1
    clock["now"] += 2
    assert models.available("judge") is True and models.reason("judge") == ""
    assert len(attempts) == 2


def test_an_unavailable_model_raises_its_reason(tmp_path, monkeypatch):
    models = _stubbed(tmp_path, monkeypatch)
    for call in (
        lambda: models.judge("hi"),
        lambda: models.filler("hi"),
        lambda: models.interject("a", "b"),
    ):
        with pytest.raises(RuntimeError, match = "no torch here"):
            call()


def test_calls_go_through_to_the_loaded_models(tmp_path, monkeypatch):
    models = _stubbed(
        tmp_path,
        monkeypatch,
        judge = lambda root: _FakeJudge(),
        filler = lambda root: _FakeFiller(),
        interject = lambda root: _FakeInterject(),
    )
    assert models.judge("are you there?") == 0.9
    assert models.filler("write me a snake game")["class"] == "code"
    assert models.interject("write a poem", "ok", 1.0)["action"] == "ignore"
    status = models.status()
    assert {k: status[k] for k in vm.MODELS} == {"judge": True, "filler": True, "interject": True}
    assert status["dir"] == str(tmp_path) and status["errors"] == {}
    assert status["backends"] == {
        "judge": None,
        "filler": None,
        "interject": None,
        "filler_echo": None,
    }


def test_local_dir_wins_and_the_hub_is_the_fallback(tmp_path, monkeypatch):
    local = tmp_path / "interject" / "models" / "tfidf_lr"
    local.mkdir(parents = True)
    (local / "model.pkl").write_bytes(b"x")
    assert vm.resolve_model_dir("interject", tmp_path, "someone") == tmp_path / "interject"
    with pytest.raises(FileNotFoundError):
        vm.resolve_model_dir("judge", tmp_path / "nope", None)
    assert vm.resolve_model_dir("judge", tmp_path, None) == tmp_path / "judge"
    seen = {}
    import huggingface_hub

    def fake_download(repo, allow_patterns):
        seen["repo"], seen["patterns"] = repo, allow_patterns
        return str(tmp_path / "snap")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    assert vm.resolve_model_dir("judge", tmp_path, "someone") == tmp_path / "snap"
    assert seen["repo"] == "someone/voice-judge" and seen["patterns"] == vm.HUB_FILES["judge"]


def test_env_var_picks_the_models_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(vm.ENV_DIR, str(tmp_path))
    assert vm.models_dir() == tmp_path
    monkeypatch.delenv(vm.ENV_DIR)
    assert vm.models_dir() is None


def test_local_torch_judge_weights_win_over_the_hub(tmp_path, monkeypatch):
    weights = tmp_path / "judge" / "models" / "modernbert_base"
    weights.mkdir(parents = True)
    (weights / "config.json").write_text("{}")
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("fetched")
    )
    assert vm.resolve_model_dir("judge", tmp_path, "someone") == tmp_path / "judge"


def test_nothing_is_fetched_without_a_dir_or_hub(monkeypatch):
    import huggingface_hub

    monkeypatch.delenv(vm.ENV_DIR, raising = False)
    monkeypatch.delenv(vm.ENV_HUB, raising = False)
    monkeypatch.delenv("UNSLOTH_VOICE_DECISION_CHECKPOINT", raising = False)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("fetched")
    )
    assert vm.models_hub() is None
    models = vm.VoiceModels()
    assert [models.available(name) for name in vm.MODELS] == [False, False, False]
    assert "no voice models configured" in models.reason("judge")
    assert models.status()["dir"] is None


def test_decision_filler_uses_the_bundled_bank_without_a_dir(monkeypatch):
    from types import SimpleNamespace

    from core.inference import voice_decisions as vd
    from core.systemone import catalog

    monkeypatch.delenv(vm.ENV_DIR, raising = False)
    monkeypatch.delenv(vm.ENV_HUB, raising = False)
    monkeypatch.setenv(vd.ENV_CHECKPOINT, "laya-ft:run")
    monkeypatch.setattr(catalog, "resolve", lambda name: SimpleNamespace(name = name, layout = "laya"))
    monkeypatch.setattr(
        vd.DecisionVoice,
        "ask",
        lambda self, state, q: {
            "type": "choice",
            "choice": "code",
            "confidence": 0.9,
            "probabilities": {"code": 0.9},
        },
    )
    out = vm.VoiceModels().filler("write me a snake game in python")
    assert out["say"] and out["class"] == "code" and out["phrase"]


def test_a_decision_filler_reads_only_the_bank_and_echo_tagger(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from core.inference import voice_decisions as vd
    from core.systemone import catalog

    monkeypatch.setenv(vd.ENV_CHECKPOINT, "laya-ft:run")
    monkeypatch.setattr(catalog, "resolve", lambda name: SimpleNamespace(name = name, layout = "laya"))
    monkeypatch.setattr(
        vd.DecisionVoice,
        "ask",
        lambda self, state, q: {
            "choice": "code",
            "confidence": 0.9,
            "probabilities": {"code": 0.9},
        },
    )
    for classifier in ("_OnnxClassifier", "_TfidfClassifier"):
        monkeypatch.setattr(vm, classifier, lambda d: pytest.fail("loaded the filler classifier"))
    seen = {}

    def fake_download(repo, allow_patterns):
        seen["patterns"] = allow_patterns
        snap = tmp_path / "snap"
        snap.mkdir(exist_ok = True)
        (snap / "phrases.json").write_text(vm.BUNDLED_PHRASES.read_text(encoding = "utf-8"))
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    # The folder has the phrase bank but no classifier: the checkpoint classifies, so that is enough.
    out = vm.VoiceModels(hub = "someone").filler("write me a snake game in python")
    assert out["say"] and out["class"] == "code"
    assert seen["patterns"] == vm.FILLER_BANK_FILES
    assert not any(vm.FILLER_ONNX in p for p in seen["patterns"])


def test_featurize_adds_the_context_token():
    assert vm.featurize("  Hello There ") == "hello there <end>"
    assert vm.featurize("the second one", prev_q = True) == "<prevq> the second one <end>"


@pytest.mark.parametrize(
    "text, slot",
    [
        ("write me a snake game in python", "a snake game"),
        ("why is my install failing with this error", "the install error"),
        ("can you plan my week", "your week"),
        ("what's your skill level", "my skill level"),
        ("tell me about your training data", "my training data"),
        ("hello", None),
        ("the second one", None),
    ],
)
def test_echo_slot_rules(text, slot):
    got, conf = vm.extract_slot(text)
    assert got == slot
    assert (conf > 0) == (slot is not None)


def test_filler_phrase_and_echo_come_from_the_bank(tmp_path, monkeypatch):
    bank = {
        "classes": {
            "code": {"phrases": [{"text": "On it.", "weight": 1}]},
            "minimal": {"phrases": [{"text": "Sure.", "weight": 1}]},
        },
        "echo_templates": {
            "templates": [{"text": "okay, {slot}.", "weight": 1}],
            "mix": {"echo_when_slot": 1.0},
        },
    }
    (tmp_path / "filler").mkdir()
    (tmp_path / "filler" / "phrases.json").write_text(json.dumps(bank))

    import numpy as np

    class _Gate:
        def predict_proba(self, xs):
            return np.array([[0.1, 0.9]] if "snake" in xs[0] or "hi" in xs[0] else [[0.8, 0.2]])

    class _Cls:
        classes_ = ["code", "minimal"]

        def predict_proba(self, xs):
            return np.array([[0.7, 0.3]] if "snake" in xs[0] else [[0.2, 0.8]])

    def fake_pickle_load(unpickler):
        return {"gate": _Gate(), "cls": _Cls()}

    monkeypatch.setattr(vm._SklearnUnpickler, "load", fake_pickle_load)
    (tmp_path / "filler" / "models" / "tfidf_lr").mkdir(parents = True)
    (tmp_path / "filler" / "models" / "tfidf_lr" / "model.pkl").write_bytes(b"")
    filler = vm._Filler(tmp_path / "filler", seed = 0)
    assert filler.backend == "tfidf" and filler.echo_backend == "rules"

    out = filler.predict("write me a snake game in python")
    assert out["say"] and out["class"] == "code" and out["echo"] is True
    assert out["slot"] == "a snake game" and out["phrase"] == "Okay, a snake game."
    out = filler.predict("hi there friend")
    assert out["class"] == "minimal" and out["phrase"] == "Sure." and out["slot"] is None
    out = filler.predict("yeah")
    assert out == {
        "say": False,
        "class": "none",
        "confidence": 0.8,
        "phrase": "",
        "slot": None,
        "echo": False,
        "ms": out["ms"],
    }


def test_merge_prompt_keeps_corrections_and_additions_apart():
    assert (
        vm.merge_prompt("write a poem about the sea.", "no wait, about mountains")
        == "write a poem about the sea. Correction: no wait, about mountains"
    )
    assert (
        vm.merge_prompt("write a poem", "and also make it rhyme")
        == "write a poem. Also: make it rhyme"
    )


def test_runtime_bias_rules():
    even = {"restart": 1 / 3, "ignore": 1 / 3, "queue": 1 / 3}
    corr = vm.apply_runtime_bias(even, "no make it shorter", 3.0)
    assert max(corr, key = corr.get) == "restart"
    fast = vm.apply_runtime_bias(even, "and the title", 0.5)
    assert fast["ignore"] > fast["restart"] == fast["queue"]
    bare = vm.apply_runtime_bias(even, "no no um", 3.0)
    assert bare["restart"] == pytest.approx(bare["ignore"])
    other = vm.apply_runtime_bias(even, "no not you honey", 3.0)
    assert other["ignore"] > 0.6
    assert sum(other.values()) == pytest.approx(1.0)


def test_hand_feature_layout_is_fixed():
    f = vm.hand_features("write a poem", "no wait", 1.0)
    assert len(f) == 21 + 34
    assert f[9] == 1.0 and f[13] == 1.0 and f[17] == 1.0


def test_a_model_pickled_as_train_tfidf_loads_for_interject(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.delenv("UNSLOTH_VOICE_DECISION_CHECKPOINT", raising = False)
    _write_trained_interject(tmp_path / "interject")
    models = vm.VoiceModels(tmp_path)
    assert models.available("interject") is True
    verdict = models.interject("write a poem about the sea", "no wait make it about mountains")
    assert verdict["action"] == "restart"


def _write_trained_interject(root: Path) -> None:
    """A model.pkl shaped like train_tfidf.Model, pickled under that module name."""
    import pickle
    import sys
    import types

    import numpy as np
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    module = types.ModuleType("train_tfidf")

    class Model:
        pass

    Model.__module__ = "train_tfidf"
    Model.__qualname__ = "Model"
    module.Model = Model
    sys.modules["train_tfidf"] = module
    try:
        rows = [
            ("write a poem about the sea", "no wait make it about mountains", 2.0, "restart"),
            ("summarize this article", "mm hmm", 1.0, "ignore"),
            ("explain recursion", "and also show an example in python", 3.0, "queue"),
        ] * 2
        m = Model()
        m.vu_w = TfidfVectorizer().fit([r[1] for r in rows])
        m.vu_c = TfidfVectorizer(analyzer = "char_wb", ngram_range = (2, 3)).fit([r[1] for r in rows])
        m.vp_w = TfidfVectorizer().fit([r[0] for r in rows])
        h = np.array([vm.hand_features(r[0], r[1], r[2]) for r in rows])
        m.sc = StandardScaler().fit(h)
        x = sp.hstack(
            [
                m.vu_w.transform([r[1] for r in rows]),
                m.vu_c.transform([r[1] for r in rows]),
                0.4 * m.vp_w.transform([r[0] for r in rows]),
                sp.csr_matrix(m.sc.transform(h)),
            ]
        ).tocsr()
        m.clf = LogisticRegression(max_iter = 200).fit(x, [r[3] for r in rows])
        folder = root / "models" / "tfidf_lr"
        folder.mkdir(parents = True)
        (folder / "model.pkl").write_bytes(pickle.dumps(m))
    finally:
        del sys.modules["train_tfidf"]


def test_interject_loads_a_trained_sklearn_pickle(tmp_path):
    pytest.importorskip("sklearn")
    _write_trained_interject(tmp_path)
    verdict = vm._Interject(tmp_path).predict(
        "write a poem about the sea", "no wait make it about mountains"
    )
    assert verdict["action"] in vm.INTERJECT_ACTIONS


def test_filler_tfidf_loads_a_trained_sklearn_pickle(tmp_path):
    pytest.importorskip("sklearn")
    import pickle

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    texts = [vm.featurize(t) for t in ("write some code", "hello there", "fix this bug", "thanks")]
    gate = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, [1, 0, 1, 0])
    cls = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(
        texts, ["code", "chat", "code", "chat"]
    )
    (tmp_path / "model.pkl").write_bytes(pickle.dumps({"gate": gate, "cls": cls}))
    label, confidence = vm._TfidfClassifier(tmp_path).classify("write some code", False)
    assert label in ("code", "chat", "none") and 0.0 <= confidence <= 1.0


class _RunsCode:
    def __reduce__(self):
        return (os.system, ("true",))


@pytest.mark.parametrize("loader", ["interject", "filler"])
def test_voice_pickles_refuse_a_function_global(tmp_path, loader):
    import pickle

    folder = tmp_path / "models" / "tfidf_lr" if loader == "interject" else tmp_path
    folder.mkdir(parents = True, exist_ok = True)
    (folder / "model.pkl").write_bytes(pickle.dumps({"gate": _RunsCode(), "cls": None}))
    with pytest.raises(pickle.UnpicklingError, match = "not allowed"):
        if loader == "interject":
            vm._Interject(tmp_path)
        else:
            vm._TfidfClassifier(tmp_path)


class _FakeSession:
    """Stands in for onnxruntime: 12 class logits, or per-token B/I/O logits."""

    def __init__(self, logits_for):
        self.logits_for = logits_for

    def get_inputs(self):
        return [type("I", (), {"name": "input_ids"})(), type("I", (), {"name": "attention_mask"})()]

    def run(self, _outputs, feed):
        assert set(feed) == {"input_ids", "attention_mask"}
        assert feed["input_ids"].dtype.name == "int64"
        return [self.logits_for(feed["input_ids"].shape[1])]


class _FakeTokenizer:
    def __init__(self, path):
        self.max = None
        self.direction = "right"

    def enable_truncation(
        self,
        n,
        direction = "right",
    ):
        self.max, self.direction = n, direction

    def encode(self, text):
        words, ids, offsets, pos = text.split(), [], [], 0
        for w in words:
            a = text.index(w, pos)
            ids.append(len(ids) + 5)
            offsets.append((a, a + len(w)))
            pos = a + len(w)
        if self.max is not None:
            keep = slice(-self.max, None) if self.direction == "left" else slice(None, self.max)
            ids, offsets = ids[keep], offsets[keep]
        return type("E", (), {"ids": ids, "attention_mask": [1] * len(ids), "offsets": offsets})()


def _onnx_layout(tmp_path, classes):
    for name in (vm.FILLER_ONNX, vm.ECHO_ONNX):
        d = tmp_path / "filler" / "models" / name
        d.mkdir(parents = True)
        (d / "model_int8.onnx").write_bytes(b"")
        (d / "tokenizer.json").write_text("{}")
    (tmp_path / "filler" / "models" / vm.FILLER_ONNX / "classes.json").write_text(
        json.dumps(classes)
    )
    (tmp_path / "filler" / "phrases.json").write_text(
        json.dumps(
            {
                "classes": {"code": {"phrases": [{"text": "On it.", "weight": 1}]}},
                "echo_templates": {
                    "templates": [{"text": "okay, {slot}.", "weight": 1}],
                    "mix": {"echo_when_slot": 1.0},
                },
            }
        )
    )


def test_onnx_filler_is_preferred_when_its_folder_exists(tmp_path, monkeypatch):
    import numpy as np
    import types

    classes = ["none", "minimal", "code"]
    _onnx_layout(tmp_path, classes)

    def cls_logits(n):
        return np.array([[0.0, 0.0, 4.0]], dtype = np.float32)

    def tag_logits(
        n,
    ):  # "write me a snake game in python": B on "a", I on "snake", "game", O elsewhere
        bio = np.zeros((1, n, 3), dtype = np.float32)
        bio[0, :, 0] = 3.0
        if n >= 5:
            bio[0, 2] = [0, 3.0, 0]
            bio[0, 3] = [0, 0, 3.0]
            bio[0, 4] = [0, 0, 3.0]
        return bio

    sessions = iter([_FakeSession(cls_logits), _FakeSession(tag_logits)])
    monkeypatch.setitem(
        __import__("sys").modules,
        "onnxruntime",
        types.SimpleNamespace(
            SessionOptions = lambda: types.SimpleNamespace(intra_op_num_threads = 0),
            InferenceSession = lambda path, so, providers: next(sessions),
        ),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "tokenizers",
        types.SimpleNamespace(Tokenizer = types.SimpleNamespace(from_file = _FakeTokenizer)),
    )

    filler = vm._Filler(tmp_path / "filler", seed = 0)
    assert filler.backend == "onnx" and filler.echo_backend == "onnx"
    out = filler.predict("write me a snake game in python")
    assert out["say"] and out["class"] == "code" and out["confidence"] > 0.9
    assert (
        out["slot"] == "a snake game"
        and out["echo"] is True
        and out["phrase"] == "Okay, a snake game."
    )
    assert set(out) == {"say", "class", "confidence", "phrase", "slot", "echo", "ms"}


def test_onnx_echo_tagger_falls_back_to_rules_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(
        vm,
        "_OnnxClassifier",
        lambda d: type("C", (), {"classify": lambda self, t, q: ("code", 0.9)})(),
    )
    (tmp_path / "filler" / "models" / vm.FILLER_ONNX).mkdir(parents = True)
    (tmp_path / "filler" / "phrases.json").write_text(
        json.dumps(
            {
                "classes": {"code": {"phrases": [{"text": "On it.", "weight": 1}]}},
                "echo_templates": {
                    "templates": [{"text": "okay, {slot}.", "weight": 1}],
                    "mix": {"echo_when_slot": 0.0},
                },
            }
        )
    )
    filler = vm._Filler(tmp_path / "filler", seed = 0)
    assert filler.backend == "onnx" and filler.echo_backend == "rules"
    out = filler.predict("why is my install failing with this error")
    assert out["slot"] == "the install error" and out["echo"] is False and out["phrase"] == "On it."


@pytest.mark.skipif(
    vm.models_dir() is None or not vm.models_dir().is_dir(), reason = "voice models dir not set"
)
def test_real_models_end_to_end():
    models = vm.VoiceModels()
    assert all(models.available(name) for name in vm.MODELS), models.status()
    status = models.status()
    assert {k: status[k] for k in vm.MODELS} == {
        "judge": True,
        "filler": True,
        "interject": True,
    }, status
    assert status["errors"] == {} and status["dir"] == str(vm.models_dir())
    assert status["backends"] == {
        "judge": "onnx",
        "filler": "onnx",
        "interject": "tfidf",
        "filler_echo": "onnx",
    }
    assert models.judge("what's the capital of france") > models.judge("what's the capital of")
    out = models.filler("write me a snake game in python")
    assert out["say"] and out["class"] == "code" and out["phrase"]
    assert (
        out["slot"] == models._models["filler"].echo.extract("write me a snake game in python")[0]
    )
    assert out["ms"] < 100
    out = models.interject("write a poem about the sea", "no wait make it about the mountains", 1.0)
    assert out["action"] == "restart" and out["merged_prompt"].startswith(
        "write a poem about the sea. Correction:"
    )
    assert models.interject("write a poem about the sea", "ok", 0.5)["action"] == "ignore"
    assert models.root == vm.models_dir()


_AGREEMENT_OR_REFUSAL = (
    r"\b(ok|okay|sure|got it|alright|all right|yes|yeah|yep|no|nope|no problem|sounds good"
    r"|will do|on it|of course|absolutely|good question|(?<!if )i can do that|can't|cannot"
    r"|right|almost there|here we go)\b"
)


def test_filler_bank_never_sounds_like_an_answer():
    # The model decides yes or no; a filler said before it must not. This is the bank that ships.
    import re

    bank = json.loads(vm.BUNDLED_PHRASES.read_text(encoding = "utf-8"))
    texts = [p["text"] for c in bank["classes"].values() for p in c["phrases"]]
    texts += [t["text"] for t in bank["echo_templates"]["templates"]]
    assert len(texts) > 50
    bad = [t for t in texts if re.search(_AGREEMENT_OR_REFUSAL, t, re.I)]
    assert bad == []


def _global_call(module: str, name: str, arg: str) -> bytes:
    """A protocol 4 pickle calling ``module`` / ``name`` (a dotted name allowed) with one argument."""
    import pickle

    def text(x):
        b = x.encode()
        return b"\x8c" + bytes([len(b)]) + b

    args = pickle.dumps((arg,), protocol = 4)[2:-1]
    return b"\x80\x04" + text(module) + text(name) + b"\x93" + args + b"R."


@pytest.mark.parametrize(
    "module,name",
    [
        ("numpy.f2py", "subprocess.Popen"),
        ("scipy._lib._testutils", "subprocess.Popen"),
        ("numpy", "testing.Tester"),
    ],
)
def test_voice_pickles_refuse_a_dotted_or_foreign_global(tmp_path, module, name):
    import pickle
    (tmp_path / "model.pkl").write_bytes(_global_call(module, name, "true"))
    with pytest.raises(pickle.UnpicklingError, match = "not allowed"):
        vm._TfidfClassifier(tmp_path)


@pytest.mark.parametrize(
    "module,name",
    [("numpy", "memmap"), ("scipy.io", "FortranFile"), ("numpy.lib.npyio", "NpzFile")],
)
def test_voice_pickles_refuse_classes_that_open_files(tmp_path, module, name):
    import pickle

    target = tmp_path / "victim.txt"
    target.write_text("keep me", encoding = "utf-8")
    (tmp_path / "model.pkl").write_bytes(_global_call(module, name, str(target)))
    with pytest.raises(pickle.UnpicklingError, match = "not allowed"):
        vm._TfidfClassifier(tmp_path)
    assert target.read_text(encoding = "utf-8") == "keep me"


class _TailSession:
    def get_inputs(self):
        return [type("I", (), {"name": "input_ids"})(), type("I", (), {"name": "attention_mask"})()]

    def run(self, _outputs, feed):
        import numpy as np
        ends = 104 in feed["input_ids"][0]
        return [np.array([[0.0, 2.0 if ends else -2.0]], dtype = np.float32)]


class _HFTokenizer:
    truncation_side = "right"

    def __call__(self, texts, truncation, max_length, return_tensors):
        import numpy as np

        tok = _FakeTokenizer(None)
        if truncation:
            tok.enable_truncation(max_length, direction = self.truncation_side)
        ids = tok.encode(texts[0]).ids
        return {
            "input_ids": np.array([ids], dtype = np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype = np.int64),
        }


class _HFModel:
    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        import numpy as np
        logits = np.array([[0.0, 2.0 if 104 in input_ids[0] else -2.0]], dtype = np.float32)
        return type("Out", (), {"logits": type("L", (), {"float": lambda s: logits})()})()


@pytest.mark.parametrize("backend", ["onnx", "modernbert"])
def test_the_turn_judges_keep_the_end_of_a_long_transcript(tmp_path, monkeypatch, backend):
    import contextlib
    import sys
    import types

    import numpy as np

    text = " ".join(f"w{i}" for i in range(100))
    monkeypatch.delenv("UNSLOTH_VOICE_DECISION_CHECKPOINT", raising = False)
    if backend == "onnx":
        weights = tmp_path / "judge" / "models" / "modernbert_full"
        (weights / "onnx").mkdir(parents = True)
        (weights / "onnx" / "model_int8.onnx").write_bytes(b"")
        (weights / "tokenizer.json").write_text("{}")
        monkeypatch.setitem(
            sys.modules,
            "tokenizers",
            types.SimpleNamespace(Tokenizer = types.SimpleNamespace(from_file = _FakeTokenizer)),
        )
        monkeypatch.setitem(
            sys.modules,
            "onnxruntime",
            types.SimpleNamespace(
                SessionOptions = lambda: types.SimpleNamespace(intra_op_num_threads = 0),
                InferenceSession = lambda path, so, providers: _TailSession(),
            ),
        )
    else:
        (tmp_path / "judge" / "models" / "modernbert_base").mkdir(parents = True)
        monkeypatch.setitem(
            sys.modules,
            "torch",
            types.SimpleNamespace(
                set_num_threads = lambda n: None,
                no_grad = contextlib.nullcontext,
                softmax = lambda x, dim: np.exp(x) / np.exp(x).sum(axis = dim, keepdims = True),
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "transformers",
            types.SimpleNamespace(
                AutoTokenizer = types.SimpleNamespace(from_pretrained = lambda d: _HFTokenizer()),
                AutoModelForSequenceClassification = types.SimpleNamespace(
                    from_pretrained = lambda d, attn_implementation: _HFModel()
                ),
            ),
        )
    models = vm.VoiceModels(tmp_path)
    assert models.backend("judge") == backend
    assert models.judge(text) == pytest.approx(0.8808, abs = 1e-4)


def test_status_reports_without_loading_anything(tmp_path, monkeypatch):
    def never(root):
        pytest.fail("status loaded a model")

    models = _stubbed(tmp_path, monkeypatch, judge = never, filler = never, interject = never)
    status = models.status()
    assert {k: status[k] for k in vm.MODELS} == {"judge": True, "filler": True, "interject": True}
    assert status["loaded"] == {"judge": False, "filler": False, "interject": False}
    assert status["backends"]["judge"] is None and status["errors"] == {}
    assert vm.VoiceModels(tmp_path / "nope").status()["judge"] is False
