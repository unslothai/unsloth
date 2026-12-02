# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""2-rank gloo repro of TRL's GRPO tool loop under vLLM server mode (mock server on rank 0).
Runs TRL's real GRPOTrainer._tool_call_loop and VLLMGeneration.generate sources, unpatched (base) or with
unsloth's source transforms (head, lifted by ast from rl_replacements.py). Rank 0 holds 2 tool rollouts
(2 rounds each), rank 1 holds 1 tool rollout (1 round) and 1 without tools."""

import ast, datetime, os, re, sys, textwrap, inspect
import torch, torch.distributed as dist

ARM, RR = sys.argv[1], sys.argv[2]
from accelerate import PartialState

state = PartialState(cpu = True, backend = "gloo", timeout = datetime.timedelta(seconds = 20))
rank = state.process_index
assert state.num_processes == 2 and dist.get_rank() == rank, (
    state.num_processes,
    dist.get_rank(),
    rank,
)
import trl
from trl.trainer import grpo_trainer as gt
from trl.generation import vllm_generation as vg

ns = {"re": re, "os": os}
tree = ast.parse(open(RR).read())
want = {
    "_TOOL_LOOP_WHILE",
    "_TOOL_LOOP_EMPTY_BREAK",
    "_TOOL_LOOP_MULTIMODAL",
    "_SERVER_PROCESS_SLICE",
    "_unsloth_sync_server_tool_loop",
    "_unsloth_rank_count_process_slice",
}
body = [
    n
    for n in tree.body
    if (isinstance(n, ast.FunctionDef) and n.name in want)
    or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in want for t in n.targets))
]
exec(compile(ast.Module(body = body, type_ignores = []), RR, "exec"), ns)

loop_src = textwrap.dedent(inspect.getsource(gt.GRPOTrainer._tool_call_loop))
gen_src = textwrap.dedent(inspect.getsource(vg.VLLMGeneration.generate))
if ARM == "head":
    new_loop = ns["_unsloth_sync_server_tool_loop"](loop_src)
    new_gen = ns["_unsloth_rank_count_process_slice"](gen_src)
    assert (
        new_loop != loop_src and "_unsloth_sync_tool_ranks" in new_loop
    ), "loop patch did not engage"
    assert new_gen != gen_src and "_unsloth_rank_counts" in new_gen, "slice patch did not engage"
    loop_src, gen_src = new_loop, new_gen

SCEN = sys.argv[3] if len(sys.argv) > 3 else "slice"
# slice: unequal tool counts in round 1 (2 vs 1). exit: equal counts, then rank 1 runs out first.
# idle: rank 1 starts with no tool calls at all.
wanted_rounds = {
    "slice": {100: 2, 101: 2, 1100: 1, 1101: 0},
    "exit": {100: 3, 101: 0, 1100: 1, 1101: 0},
    "idle": {100: 2, 101: 0, 1100: 0, 1101: 0},
}[SCEN]
seen = {}


def fake_parse_response(
    tok,
    ids,
    prefix = None,
    tools = None,
):
    echo = ids[0]
    seen[echo] = seen.get(echo, 0) + 1
    msg = {"role": "assistant", "content": f"r{echo}"}
    if seen[echo] < wanted_rounds.get(echo, 0):
        msg["tool_calls"] = [
            {"type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}}
        ]
    return msg


gns = dict(gt.__dict__)
gns["parse_response"] = fake_parse_response
exec(compile(loop_src, "<loop>", "exec"), gns)
vns = dict(vg.__dict__)
exec(compile(gen_src, "<gen>", "exec"), vns)


class Client:
    def generate(
        self,
        prompts,
        features = None,
        **kw,
    ):
        return {
            "prompt_ids": prompts,
            "completion_ids": [[p[0], 5] for p in prompts],
            "logprobs": None,
        }


class VG:
    accelerator = state
    temperature = 1.0
    top_p = 1.0
    top_k = -1
    min_p = None
    repetition_penalty = 1.0
    max_completion_length = 64
    mode = "server"
    enable_sleep_mode = False
    logprobs = 0
    structured_outputs_regex = None
    generation_kwargs = {}
    return_sampling_mask = False
    vllm_client = Client() if rank == 0 else None


VG.generate = vns["generate"]


class Cfg:
    max_position_embeddings = 4096


class Model:
    config = Cfg()


class T:
    use_vllm = True
    vllm_mode = "server"
    accelerator = state
    max_tool_calling_iterations = 5
    max_completion_length = 64
    _is_vlm = False
    tools = []
    environment_factories = None
    _tokenizer = None
    processing_class = None
    model = Model()

    def __init__(self, n):
        self._sync_tool_dicts = [{"add": lambda a, b: a + b} for _ in range(n)]
        self._async_tool_dicts = [{} for _ in range(n)]
        self.vg = VG()

    def _get_tool_suffix_ids(self, msgs):
        return [7]

    def _generate_single_turn(
        self,
        ids,
        images,
        mm,
        num_generations = 1,
        has_tool_images = False,
    ):
        c = self.vg.generate(prompts = ids, images = images, num_generations = num_generations)[1]
        return (c, None, None) if self._gen_returns == 3 else (c, None)


T._tool_call_loop = gns["_tool_call_loop"]
T._gen_returns = 3 if "post_tool_sampling_mask" in loop_src else 2

ids = [100 + 1000 * rank + i for i in range(2)]
prompts = [[{"role": "user", "content": "q"}] for _ in ids]
prompt_ids = [[i, 1, 2] for i in ids]
completion_ids = [[i, 5] for i in ids]
completions = []
for i in ids:
    seen[i] = 0
    msg = {"role": "assistant", "content": ""}
    if wanted_rounds[i] > 0:
        msg["tool_calls"] = [
            {"type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}}
        ]
    completions.append([msg])
status = "ok"
try:
    params = list(inspect.signature(T._tool_call_loop).parameters)[1:]
    vals = {
        "prompts": prompts,
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "completions": completions,
        "logprobs": None,
        "sampling_mask": None,
        "images": None,
        "multimodal_fields": {},
    }
    out = T(2)._tool_call_loop(*[vals[p] for p in params])
    tool_mask, completions, completion_ids = out[0], out[1], out[2]
    for i, c in zip(ids, completion_ids):
        foreign = sorted(set(c) - {5, 7, i})
        if foreign:
            status = f"WRONG ROWS: sample {i} holds tokens of {foreign}"
        n_tool = sum(m.get("role") == "tool" for m in completions[ids.index(i)])
        if n_tool != wanted_rounds[i]:
            status = (
                f"WRONG ROUNDS: sample {i} ran {n_tool} tool rounds, wanted {wanted_rounds[i]}"
                if status == "ok"
                else status
            )
except Exception as e:
    status = f"ERROR {type(e).__name__}: {str(e)[:200]}"
print(f"[{ARM} {SCEN} trl={trl.__version__} rank={rank}] {status}", flush = True)
try:
    res = [None, None]
    dist.all_gather_object(res, status)
    if rank == 0:
        print(
            f"[{ARM} {SCEN}] VERDICT {'PASS' if all(r == 'ok' for r in res) else 'FAIL'} {res}",
            flush = True,
        )
except Exception as e:
    print(f"[{ARM} rank={rank}] final gather failed: {type(e).__name__}", flush = True)
