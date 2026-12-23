# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL < 0.29 DPO asks for every layer's hidden states and never reads them. The trainer Unsloth generates must not ask
for them, and must train the same."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import os
import re
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")

_SPEC = importlib.util.spec_from_file_location(
    "_dpo_chunked_logprobs", Path(__file__).with_name("test_dpo_chunked_logprobs.py")
)
chunked = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chunked)

ASKS = re.compile(r"""(\["output_hidden_states"\] = |\boutput_hidden_states=)True\b""")
READS = re.compile(r"\.hidden_states\b")


def _edits(trainer_file):
    source = chunked.SOURCE_PATH.read_text(encoding = "utf-8")
    names = re.findall(rf'^RL_FUNCTIONS\["{trainer_file}"\]\.append\((\w+)\)', source, re.MULTILINE)
    names = [
        n
        for n in names
        if n in ("dpo_trainer_chunked_logprobs", "rl_trainer_last_hidden_state_only")
    ]
    ns = chunked._helpers()
    extra = names + [
        "_ALL_HIDDEN_STATES",
        "_READS_ALL_HIDDEN_STATES",
        "_RETURNED_HIDDEN_STATES",
    ]
    nodes = [
        n
        for n in ast.parse(source).body
        if (isinstance(n, ast.FunctionDef) and n.name in extra)
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in extra)
    ]
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(chunked.SOURCE_PATH), "exec"), ns)
    return ns, [ns[n] for n in names]


def _generated(trainer_file, name, source):
    ns, edits = _edits(trainer_file)
    for edit in edits:
        source = edit(name, source)
    return ns, source


def _stock_trainer(stem, cls):
    for path in (f"trl.trainer.{stem}_trainer", f"trl.experimental.{stem}.{stem}_trainer"):
        try:
            mod = importlib.import_module(path)
            if "class " + cls in inspect.getsource(mod):
                return mod, chunked._stock(mod, cls)
        except Exception:
            continue
    pytest.skip(f"this TRL has no {cls}")


@pytest.mark.parametrize("stem, cls", [("dpo", "DPOTrainer"), ("gkd", "GKDTrainer")])
def test_no_generated_method_asks_for_unread_hidden_states(stem, cls):
    _, stock = _stock_trainer(stem, cls)
    for name, function in vars(stock).items():
        try:
            source = inspect.getsource(function) if inspect.isfunction(function) else ""
        except OSError:
            continue  # wrapped by a library without source: the generator leaves such a method alone too
        if ASKS.search(source) and not READS.search(source):
            assert not ASKS.search(_generated(f"{stem}_trainer", name, source)[1]), name


@pytest.fixture
def forward():
    dpo_mod, stock = _stock_trainer("dpo", "DPOTrainer")
    if not hasattr(stock, "concatenated_forward"):
        pytest.skip("TRL >= 0.29 has no concatenated_forward and asks for no hidden states")
    ns, source = _generated(
        "dpo_trainer", "concatenated_forward", inspect.getsource(stock.concatenated_forward)
    )
    g = {**vars(chunked._stock_module(dpo_mod)), **{k: v for k, v in ns.items() if k[:2] != "__"}}
    exec(compile(textwrap.dedent(source), "<generated>", "exec"), g)
    return dpo_mod, g["concatenated_forward"]


@pytest.mark.parametrize("honour", [True, False], ids = ["scored_from_hidden", "scored_from_logits"])
def test_every_pass_returns_only_what_the_loss_reads(forward, monkeypatch, honour):
    dpo_mod, concatenated_forward = forward
    returned = []

    def wrap(model):
        """Unsloth's forward: the last hidden state as ``.logits`` under UNSLOTH_RETURN_HIDDEN_STATES=1."""
        original, last = model.forward, []
        model.model.register_forward_hook(lambda m, a, out: last.append(out[0]))

        def run(*args, **kwargs):
            last.clear()
            out = original(*args, **kwargs)
            returned.append(len(out.hidden_states or ()))
            if honour and os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
                out.logits = last[0]
            return out

        model.forward = run
        return model

    monkeypatch.setattr(chunked, "_honour_hidden_states", wrap)
    case = {"loss_type": "sigmoid"}
    _, base_loss, base_metrics, base_grads = chunked._run(dpo_mod, None, case, chunked = False)
    returned.clear()
    trainer, loss, metrics, grads = chunked._run(dpo_mod, concatenated_forward, case, chunked = True)
    assert (getattr(trainer, "_unsloth_dpo_chunked_calls", 0) > 0) == honour
    assert len(returned) == 2, "one policy and one reference pass"
    assert returned == [
        0,
        0,
    ], f"hidden states kept by the policy and the reference pass: {returned}"
    assert torch.allclose(loss, base_loss, atol = 1e-5, rtol = 1e-5)
    assert metrics.keys() == base_metrics.keys() and grads.keys() == base_grads.keys()
    for name in grads:
        assert torch.allclose(grads[name], base_grads[name], atol = 1e-5, rtol = 1e-3), name


@pytest.mark.parametrize(
    "read",
    [
        "out.hidden_states[-1]",
        "out.decoder_hidden_states[-1]",
        'out["hidden_states"]',
        "out.get('hidden_states')",
        'getattr(out, "hidden_states", None)',
    ],
)
def test_a_body_that_reads_them_keeps_the_request(read):
    asks = 'kw["output_hidden_states"] = True\nout = base(output_hidden_states=True, **kw)\n'
    edit = _edits("dpo_trainer")[0]["rl_trainer_last_hidden_state_only"]
    assert edit("f", asks + f"x = {read}\n") == asks + f"x = {read}\n"
    last = asks + "x = out.last_hidden_state\n"
    assert edit("f", last) == last.replace("True", "False")


def test_gkd_student_outputs_handed_to_the_caller_keep_them():
    edit = _edits("gkd_trainer")[0]["rl_trainer_last_hidden_state_only"]
    body = (
        'student_outputs = base_student(\n    input_ids=inputs["input_ids"],\n    output_hidden_states=True,\n)\n'
        "teacher_outputs = base_teacher(\n    output_hidden_states=True,\n)\n"
        "return (loss, student_outputs) if return_outputs else loss\n"
    )
    expected = body.replace("True", "return_outputs", 1).replace("True", "False")
    assert edit("compute_loss", body) == expected
