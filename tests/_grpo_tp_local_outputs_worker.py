# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""torchrun (gloo) worker: TRL's colocated tensor parallel generate, original vs Unsloth's local output slice."""

import ast
import inspect
import json
import math
import os
import re
import sys
import textwrap
import types
from pathlib import Path

import torch
import torch.distributed as dist

SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAMES = {
    "_SERVER_PROCESS_SLICE",
    "_unsloth_rank_count_process_slice",
    "_TP_OUTPUT_ROWS",
    "_TP_OUTPUT_BOUNDS",
    "_unsloth_tp_rows_local_ok",
    "_unsloth_tp_local_outputs",
}


def load():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))
    ]
    ns = {"re": re, "os": os, "textwrap": textwrap}
    exec(compile(ast.Module(body = body, type_ignores = []), str(SOURCE), "exec"), ns)
    return ns


SORTS = [0]


class Scores(dict):
    def items(self):
        SORTS[0] += 1
        return super().items()


def fake_outputs(
    prompts,
    k,
    none_rows = (),
    n = 1,
):
    """Deterministic RequestOutput stand-ins: completion and scores are a function of the prompt."""
    out = []
    for i, row in enumerate(prompts):
        ids = row["prompt_token_ids"] if isinstance(row, dict) else row
        ids = [ord(c) for c in ids] if isinstance(ids, str) else ids
        seed = sum(ids) % 97
        completions = []
        for c in range(n):
            tokens = [(seed + 7 * t + c) % 50 for t in range(12 + seed % 5)]
            logprobs = (
                None
                if i in none_rows
                else [
                    Scores(
                        {
                            tok + j: types.SimpleNamespace(
                                logprob = float("nan")
                                if (t + j) % 9 == 0
                                else -0.25 * (j + 1) - 0.01 * t,
                                rank = k + 1 - j,
                            )
                            for j in range(k + 1)
                        }
                    )
                    for t, tok in enumerate(tokens)
                ]
            )
            completions.append(
                types.SimpleNamespace(token_ids = tokens, logprobs = logprobs, sampling_mask = None)
            )
        out.append(types.SimpleNamespace(prompt_token_ids = list(ids), outputs = completions))
    return out


def run_case(generate, make_self, prompts, case):
    SORTS[0] = 0
    if "images" in inspect.signature(generate).parameters:
        result = generate(make_self(case), prompts, None, num_generations = 1)
    else:  # TRL < 1.0: text prompts
        result = generate(
            make_self(case), [" ".join(map(str, p)) for p in prompts], num_generations = 1
        )
    return [list(x) if x is not None else None for x in result[:4]], SORTS[0]


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    ns = load()
    import trl.generation.vllm_generation as vg

    VLLMGeneration = vg.VLLMGeneration
    src = textwrap.dedent(inspect.getsource(VLLMGeneration.generate))
    # Unsloth patches the server slice first on the TRL releases that still have the old one.
    if ns["_SERVER_PROCESS_SLICE"].search(src):
        src = ns["_unsloth_rank_count_process_slice"](src)
    arms = {}
    for arm, code in (("base", src), ("head", ns["_unsloth_tp_local_outputs"](src))):
        g = dict(vg.__dict__)
        g["_unsloth_tp_rows_local_ok"] = ns["_unsloth_tp_rows_local_ok"]
        exec(compile(code, f"<{arm}>", "exec"), g)
        arms[arm] = (g, g["generate"])
    original, patched = arms["base"][1], arms["head"][1]
    os.environ.setdefault("UNSLOTH_VLLM_TP_LOCAL_OUTPUTS", "1")

    class SP:
        def __init__(self, **kw):
            self.kw = kw

    vg.SamplingParams = SP
    for g, _ in arms.values():
        g["SamplingParams"] = SP
        # TRL 0.28 to 0.29 read vllm.__version__ inside generate; the module name is unset without vLLM.
        g.setdefault("vllm", types.SimpleNamespace(__version__ = "0.11.0"))
        g.setdefault("StructuredOutputsParams", SP)

    def make_self(case):
        # Attributes this TRL release reads that the colocated path does not need default to None.
        class Generation(VLLMGeneration):
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return None

        self = object.__new__(Generation)
        llm = types.SimpleNamespace()
        llm.generate = lambda prompts, sampling_params = None, use_tqdm = False: fake_outputs(
            prompts, case["k"], case.get("none_rows", ()), case.get("n", 1)
        )
        llm.chat = llm.generate
        attrs = dict(
            accelerator = types.SimpleNamespace(
                process_index = rank,
                local_process_index = 0,
                num_processes = world,
                is_main_process = rank == 0,
            ),
            temperature = 1.0,
            top_p = 1.0,
            top_k = -1,
            min_p = None,
            repetition_penalty = 1.0,
            max_completion_length = 16,
            rollout_func = None,
            chat_template = None,
            chat_template_kwargs = None,
            tools = None,
            mode = "colocate",
            enable_sleep_mode = False,
            _llm_weights_sleeping = False,
            generation_kwargs = {},
            logprobs = case["k"],
            structured_outputs_regex = None,
            tensor_parallel_size = world,
            tp_group = dist.group.WORLD,
            llm = llm,
            model = torch.nn.Linear(1, 1),
            return_sampling_mask = False,
            guided_decoding_regex = None,
            use_transformers_paged = False,
            num_generations = 1,
        )
        for key, value in attrs.items():
            setattr(self, key, value)
        return self

    cases = [
        dict(name = "scores", k = 0),
        dict(name = "top3", k = 3),
        dict(name = "one_row_unscored", k = 0, none_rows = (0,)),
        dict(name = "unscored", k = 0, none_rows = tuple(range(64))),
        dict(name = "two_completions", k = 0, n = 2),
    ]
    report = {}
    counts = [int(c) for c in os.environ.get("TP_COUNTS", ",".join(["4"] * world)).split(",")]
    prompts = [[100 * rank + 3 * i + 1, i, rank] for i in range(counts[rank])]
    for case in cases:
        base, base_sorts = run_case(original, make_self, prompts, case)
        head, head_sorts = run_case(patched, make_self, prompts, case)
        same = json.dumps(base, default = str) == json.dumps(head, default = str)
        report[case["name"]] = dict(
            same = same,
            base_sorts = base_sorts,
            head_sorts = head_sorts,
            rows = len(base[1]),
            logprobs_none = base[2] is None,
        )
    json.dump(report, open(os.path.join(sys.argv[1], f"r{rank}.json"), "w"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
