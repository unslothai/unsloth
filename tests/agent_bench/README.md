# Harbor Awards agent benchmark

Run from the Unsloth checkout with Python 3.11+, CLI dependencies, PyYAML and pytest.

```sh
python tests/agent_bench/agent_bench.py --model fixture-local \
  --agents claude,codex,opencode,pi,dsh,openclaw,vibe,hermes \
  --context auto --suite agentic --out results.jsonl
python tests/agent_bench/agent_bench.py --model fixture-local --context sweep --out sweep.jsonl
python -m pytest -o addopts= --confcutdir=tests/agent_bench tests/agent_bench -q
```

Default synthetic mode calls each launcher's actual config writer or metadata builder with a fixture model. Auto uses a simulated 32,768-token served window. Sweep covers auto and each of 15 windows from 2,048 to 262,144 with both adjacent integers. Hermes advertises a larger window for small models. The configured output limit describes the profile and may exceed the budget left after a client's system prompt.

The reference agent runs the same deterministic task for every profile. It serializes and restores a bounded record around tool calls, keeping two calls pending across a checkpoint and executing them sequentially. The worker is a separate Python process. This tests fixture logic and profile generation only. No agent binary or model runs. A passing synthetic case says nothing about a client's ability to fit the window or summarize successfully.

## Live inference

Use a dedicated, disposable environment with the selected client installed and a local Studio instance. Set `UNSLOTH_API_KEY` for that instance. The launcher can load the named model and change the resident model. Use an absolute path or an already cached model ID. Run from a clean checkout. The agent can run commands and write files with the invoking user's permissions. A temporary project and home isolate state but provide no OS sandbox.

```sh
UNSLOTH_STUDIO_URL=http://127.0.0.1:8888 \
python tests/agent_bench/agent_bench.py --mode live --model /absolute/path/model.gguf \
  --agents claude,codex --context auto --timeout 600 --out live.jsonl
```

Live calls this checkout's `unsloth start` with `--no-serve`. Auto omits the window override. Explicit values pass through to the launcher. The archive size scales with the requested window, using 32,768 as the auto workload size. Shell permissions, CLI versions and client output formatting affect results. The benchmark never enables unrestricted approval mode.

The loopback HTTP observer counts token usage and tool calls when reported. It inspects the last tool-enabled request for category, winner and a fresh confirmation code. Clients sending only a continuation ID can fail this strict test. A smaller request might reflect pruning, so `history_shrinks` alone never establishes compaction. Native compaction, native delegation and hardware memory need separate instrumentation. In both modes the research worker and conversation archive are fixture tools. Their execution counts differ from native tool selections because one shell invocation may run multiple actions. The benchmark assumes a cooperative agent. Fixture files and logs are visible inside the project.

## Reading results

Each JSONL row records the mode, agent, model, requested context, checks, and failure reasons. Exit 1 means at least one row failed. A zero client exit with failed checks counts as false completion. Verification requires recovery after the failed search, a draft snapshot, worker result, long archive read, source recovery, a successful final file check, and an exact FINAL line including both citations. An observed one-token cap fails the run. Unknown metrics are null. Times include startup. First useful action measures the first successful fixture call. Per-success tokens include cache hits. For an aggregate, divide all measured input and output tokens including failed attempts by verified successes only when all usage is available.

## Optional synthetic LoRA smoke recipe

```sh
python tests/agent_bench/agent_bench.py --model fixture-local --export-training harbor.jsonl
```

Export requires a passing synthetic run and a new output file. It writes eleven hand-authored examples from fixed strings. No session logs or live responses enter the dataset. Validation checks tool signatures, nonempty values and summary facts. The target format is a JSON tool selection for an instructional task. Native tool calling needs the target model's corresponding template and schema.

For a smoke run use a separate trainable base checkpoint with a chat template. Load the JSONL as a conversational dataset, retaining only `messages`. Use Unsloth FastLanguageModel with a 2,048-token context and rank-8 LoRA on q_proj and v_proj, alpha 16, dropout 0, seed 3407. Apply the model's chat template and train only assistant tokens with TRL SFTTrainer, batch size 1, gradient accumulation 2, learning rate 0.0001 and one epoch. Check the mask on rendered rows before training. Keep the adapter separate. Compare base and adapter on held-out awards with new facts, IDs and failure sequences. Measure schema validity, repeated calls, recovery and verified completion. Eleven examples are suitable for testing the pipeline only.
