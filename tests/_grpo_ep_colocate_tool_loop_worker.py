# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two gloo ranks run TRL's real GRPO tool loop against a colocated engine that steps every rank together, as an
expert or tensor parallel vLLM engine does (each forward is a collective over all ranks). argv: ARM RR SCEN EP ATTR."""

import ast, datetime, inspect, os, re, sys, textwrap
import torch, torch.distributed as dist

ARM, RR, SCEN, EP, ATTR = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
from accelerate import PartialState

state = PartialState(cpu = True, backend = "gloo", timeout = datetime.timedelta(seconds = 20))
rank = state.process_index
assert state.num_processes == 2 and dist.get_rank() == rank
import trl
from trl.trainer import grpo_trainer as gt

ns = {"ast": ast, "re": re, "os": os}
tree = ast.parse(open(RR, encoding = "utf-8").read())
want = {
    "_TOOL_LOOP_WHILE",
    "_TOOL_LOOP_EMPTY_BREAK",
    "_TOOL_LOOP_MULTIMODAL",
    "_unsloth_sync_server_tool_loop",
}
body = [
    n
    for n in tree.body
    if (isinstance(n, ast.FunctionDef) and n.name in want)
    or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in want for t in n.targets))
]
exec(compile(ast.Module(body = body, type_ignores = []), RR, "exec"), ns)
loop_src = textwrap.dedent(inspect.getsource(gt.GRPOTrainer._tool_call_loop))
new_loop = ns["_unsloth_sync_server_tool_loop"](loop_src)
assert (
    new_loop != loop_src and "_unsloth_tool_engine_spans_ranks" in new_loop
), "loop patch did not engage"

# Tool rounds per sample id: rank 0 holds 100 / 101, rank 1 holds 1100 / 1101.
wanted_rounds = {
    "uneven": {100: 2, 101: 1, 1100: 0, 1101: 0},
    "both": {100: 2, 101: 0, 1100: 1, 1101: 3},
}[SCEN]
seen = {}
STEPS = {"engine": 0, "empty": 0}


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
exec(compile(new_loop, "<loop>", "exec"), gns)

TAG = 7919


class Engine:
    """A rank with no prompts still steps (a dummy batch) while any peer has requests; every step is a collective."""

    llm_engine = type("E", (), {"model_config": type("C", (), {"max_model_len": 4096})()})()

    def generate(self, prompts):
        if EP > 1:
            while True:
                t = torch.tensor([TAG, len(prompts)], dtype = torch.int64)
                out = [torch.zeros(2, dtype = torch.int64) for _ in range(2)]
                dist.all_gather(out, t)
                if any(int(x[0]) != TAG for x in out):
                    raise RuntimeError("a peer did not join the engine step")
                STEPS["engine"] += 1
                if len(prompts) == 0:
                    STEPS["empty"] += 1
                break
        return [[p[0], 5] for p in prompts]


class VG:
    llm = Engine()


setattr(Engine, ATTR, EP)


class Args:
    vllm_tensor_parallel_size = 1


class Cfg:
    max_position_embeddings = 4096


class Model:
    config = Cfg()


class T:
    use_vllm = True
    vllm_mode = "colocate"
    accelerator = state
    max_tool_calling_iterations = 5
    max_completion_length = 64
    _is_vlm = False
    tools = []
    environment_factories = None
    _tokenizer = None
    processing_class = None
    model = Model()
    args = Args()

    def __init__(self, n):
        self._sync_tool_dicts = [{"add": lambda a, b: a + b} for _ in range(n)]
        self._async_tool_dicts = [{} for _ in range(n)]
        self.vllm_generation = VG()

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
        c = self.vllm_generation.llm.generate(ids)
        return (c, None, None) if self._gen_returns == 3 else (c, None)


T._tool_call_loop = gns["_tool_call_loop"]
T._gen_returns = 3 if "post_tool_sampling_mask" in new_loop else 2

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
    completions, completion_ids = out[1], out[2]
    for i, c in zip(ids, completion_ids):
        foreign = sorted(set(c) - {5, 7, i})
        if foreign:
            status = f"WRONG ROWS: sample {i} holds tokens of {foreign}"
        n_tool = sum(m.get("role") == "tool" for m in completions[ids.index(i)])
        if n_tool != wanted_rounds[i] and status == "ok":
            status = f"WRONG ROUNDS: sample {i} ran {n_tool} tool rounds, wanted {wanted_rounds[i]}"
except Exception as e:
    status = f"ERROR {type(e).__name__}: {str(e)[:200]}"
# A trainer forward right after the loop is itself a collective: it must not meet a peer still in the engine.
try:
    t = torch.tensor([-1, -1], dtype = torch.int64)
    out_ = [torch.zeros(2, dtype = torch.int64) for _ in range(2)]
    dist.all_gather(out_, t)
    if any(int(x[0]) != -1 for x in out_) and status == "ok":
        status = "DESYNC: a peer was still inside an engine step"
except Exception as e:
    status = status if status != "ok" else f"ERROR after loop {type(e).__name__}"
print(
    f"[{ARM} {SCEN} ep={EP} trl={trl.__version__} rank={rank}] {status} steps={STEPS}", flush = True
)
try:
    res = [None, None]
    dist.all_gather_object(res, (status, STEPS["engine"]))
    if rank == 0:
        ok = all(r[0] == "ok" for r in res) and len({r[1] for r in res}) == 1
        print(f"[{ARM} {SCEN} ep={EP}] VERDICT {'PASS' if ok else 'FAIL'} {res}", flush = True)
except Exception as e:
    print(f"[{ARM} rank={rank}] final gather failed: {type(e).__name__}", flush = True)
