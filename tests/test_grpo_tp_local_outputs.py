# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Colocated vLLM with TRL's vllm_tensor_parallel_size > 1: convert only this rank's logprobs, same results."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "unsloth" / "models" / "rl_replacements.py"
WORKER = Path(__file__).resolve().parent / "_grpo_tp_local_outputs_worker.py"
NAMES = {
    "_TP_OUTPUT_ROWS",
    "_TP_OUTPUT_BOUNDS",
    "_unsloth_tp_rows_local_ok",
    "_unsloth_tp_local_outputs",
}


def _load():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))
    ]
    ns = {"re": re, "os": os, "textwrap": textwrap}
    exec(compile(ast.Module(body = body, type_ignores = []), str(SOURCE_PATH), "exec"), ns)
    return ns


# The two offset layouts TRL has shipped: count-based (current) and rank * orig_size (TRL 0.28 to 1.19).
LAYOUTS = {
    "counts": "start = sum(len(rank_prompts) for rank_prompts in gathered_prompts[:local_rank_in_group])\n"
    "        tp_slice = slice(start, start + orig_size)",
    "uniform": "tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)",
}
GENERATE = """def generate(self, prompts):
    orig_size = len(prompts)
    gathered_prompts = self.gathered
    all_outputs = self.outputs
    all_prompt_ids = [output.prompt_token_ids for output in all_outputs]
    all_completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
    all_logprobs, all_logprob_token_ids = extract_logprobs(all_outputs)
    if self.tensor_parallel_size > 1:
        local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
        {bounds}
        prompt_ids = all_prompt_ids[tp_slice]
        completion_ids = all_completion_ids[tp_slice]
        logprobs = all_logprobs[tp_slice] if all_logprobs is not None else None
    else:
        prompt_ids, completion_ids, logprobs = all_prompt_ids, all_completion_ids, all_logprobs
    return prompt_ids, completion_ids, logprobs
"""


def _extract(seen):
    def extract_logprobs(all_outputs):
        out = []
        for request in all_outputs:
            for output in request.outputs:
                if output.logprobs is None:
                    return None, None
                seen.append(output.token_ids[0])
                out.append(list(output.logprobs))
        return out, out

    return extract_logprobs


def _request(
    i,
    scored = True,
    n = 1,
):
    outputs = [
        types.SimpleNamespace(token_ids = [i, c], logprobs = [-0.5 * i] if scored else None)
        for c in range(n)
    ]
    return types.SimpleNamespace(prompt_token_ids = [i], outputs = outputs)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize(
    "case", ["scored", "one_unscored", "unscored", "two_completions", "opt_out"]
)
def test_local_rows_match_trl_and_skip_other_ranks(layout, rank, case, monkeypatch):
    ns = _load()
    source = GENERATE.replace("{bounds}", LAYOUTS[layout])
    patched = ns["_unsloth_tp_local_outputs"](source)
    assert patched.count("_unsloth_local_tp_outputs") == 3
    counts = [3, 3, 3] if layout == "uniform" else [2, 0, 4]
    gathered = [[None] * c for c in counts]
    total = sum(counts)
    requests = [
        _request(
            i,
            scored = not (case == "unscored" or (case == "one_unscored" and i == total - 1)),
            n = 2 if case == "two_completions" else 1,
        )
        for i in range(total)
    ]
    if case == "opt_out":
        monkeypatch.setenv("UNSLOTH_VLLM_TP_LOCAL_OUTPUTS", "0")
    results = {}
    for arm, code in (("base", source), ("head", patched)):
        seen = []
        torch = types.SimpleNamespace(
            distributed = types.SimpleNamespace(get_rank = lambda group = None: rank)
        )
        g = {
            "torch": torch,
            "extract_logprobs": _extract(seen),
            "_unsloth_tp_rows_local_ok": ns["_unsloth_tp_rows_local_ok"],
        }
        exec(code, g)
        me = types.SimpleNamespace(
            gathered = gathered, outputs = requests, tensor_parallel_size = 3, tp_group = None
        )
        results[arm] = (g["generate"](me, [None] * counts[rank]), seen)
    assert results["head"][0] == results["base"][0]
    if case == "scored":
        start = sum(counts[:rank])
        assert results["base"][1] == list(range(total))
        assert results["head"][1] == list(range(start, start + counts[rank]))
    elif case in ("two_completions", "opt_out"):
        assert results["head"][1] == results["base"][1]


def test_unknown_layout_is_left_alone():
    ns = _load()
    with pytest.raises(ValueError):
        ns["_unsloth_tp_local_outputs"](
            GENERATE.replace("{bounds}", "tp_slice = self.rank_slice()")
        )
    with pytest.raises(ValueError):
        ns["_unsloth_tp_local_outputs"]("def generate(self):\n    return None\n")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("nproc,counts", [(2, "4,4"), (4, "2,0,1,3")])
def test_real_trl_generate_tensor_parallel_gloo(tmp_path, nproc, counts):
    try:
        found = importlib.util.find_spec("trl.generation.vllm_generation") is not None
    except Exception:
        found = False
    if not found:
        pytest.skip("this TRL has no trl.generation.vllm_generation (TRL < 0.28)")
    if len(set(counts.split(","))) > 1:
        import inspect

        from trl.generation.vllm_generation import VLLMGeneration
        if "gathered_prompts[:local_rank_in_group]" not in inspect.getsource(
            VLLMGeneration.generate
        ):
            pytest.skip("this TRL slices by rank * orig_size, so TP ranks always hold equal counts")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", TP_COUNTS = counts)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--nproc-per-node",
        str(nproc),
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(_free_port()),
        str(WORKER),
        str(tmp_path),
    ]
    r = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 600, cwd = tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for i in range(nproc):
        report = json.load(open(tmp_path / f"r{i}.json"))
        assert all(v["same"] for v in report.values()), report
        # Only this rank's rows are converted.
        assert report["scores"]["head_sorts"] < report["scores"]["base_sorts"], report
        assert report["two_completions"]["head_sorts"] == report["two_completions"]["base_sorts"]
