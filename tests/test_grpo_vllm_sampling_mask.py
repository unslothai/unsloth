# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO with TRL >= 1.18 and vLLM >= 0.28: vLLM returns the candidates each token was sampled from (sampling_mask). A
server and structured outputs give log-probs normalised over them, so the trainer must too. A colocated engine patched by
Unsloth gives log-probs from before top_k / top_p, which must stay scored over the vocabulary. A reference sampler with
both conventions stands in for vLLM (CPU)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")

REPO = Path(__file__).resolve().parents[1]
SKIP = 77

SCRIPT = textwrap.dedent(
    """
    import copy, inspect, math, os, sys, types
    import unsloth
    from unsloth import PatchFastRL
    mode, extra = sys.argv[1], eval(sys.argv[2])
    os.environ["UNSLOTH_ALLOW_CPU"] = "0"
    PatchFastRL("GRPO", None)
    os.environ["UNSLOTH_ALLOW_CPU"] = "1"
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    try:
        from trl.generation.vllm_generation import VLLMGeneration
    except ImportError:
        VLLMGeneration = None
    if VLLMGeneration is None or "return_sampling_mask" not in inspect.signature(VLLMGeneration.__init__).parameters:
        print("this TRL reads no sampling_mask")
        sys.exit(77)
    try:
        import unsloth_zoo.rl_replacements as zoo
        import unsloth_zoo.vllm_utils as vllm_utils
        zoo.grpo_sampling_mask_support
        tok = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
    except (OSError, AttributeError) as exc:  # checkpoint not cached and no network, or an older unsloth_zoo
        print("unavailable:", exc)
        sys.exit(77)

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size = len(tok), hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 2, head_dim = 16, tie_word_embeddings = False, max_position_embeddings = 256,
    )).float()
    torch.nn.init.normal_(model.lm_head.weight)
    if not hasattr(Qwen3ForCausalLM, "warnings_issued"):
        Qwen3ForCausalLM.warnings_issued = {}
    model = get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj", "v_proj"]))
    for m in (model, model.base_model.model):
        m.for_training = lambda *a, **k: (model.train(), model)[1]
        m.for_inference = lambda *a, **k: (model.eval(), model)[1]
    grammar = "vllm_structured_outputs_regex" in extra
    # No vLLM here: the sampler below follows the switch as the patched engine does.
    untruncated = vllm_utils.UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS
    untruncated["installed"] = True

    def init(self, **kw):
        self.model, self.sampler = kw["model"], copy.deepcopy(kw["model"]).eval()
        self.top_k, self.top_p, self.return_sampling_mask = kw["top_k"], kw["top_p"], kw["return_sampling_mask"]
        config = {"logprobs_mode": "processed_logprobs", "return_sampling_mask": True}
        if mode == "server":
            self.vllm_client = types.SimpleNamespace(get_server_info = lambda: {"model_config": config})
        else:
            engine = types.SimpleNamespace(model_config = types.SimpleNamespace(**config))
            self.llm = types.SimpleNamespace(llm_engine = engine)

    def generate(self, prompts, **kw):
        assert self.return_sampling_mask
        rng = torch.Generator().manual_seed(0)
        completions, logprobs, masks = [], [], []
        for row, prompt in enumerate(prompts):
            ids, logps, sets = list(prompt), [], []
            for _ in range(6 - row % 2):
                with torch.no_grad(), torch.autocast("cpu", enabled = False):
                    z = self.sampler(input_ids = torch.tensor([ids])).logits[0, -1].float()
                if grammar:
                    z[100:].fill_(-math.inf)
                before = z.log_softmax(-1)
                z[z < z.topk(self.top_k).values[-1]] = -math.inf
                values, order = z.sort()
                values[values.softmax(-1).cumsum(-1) <= 1 - self.top_p] = -math.inf
                logp = z.scatter(0, order, values).log_softmax(-1)
                ids.append(int(torch.multinomial(logp.exp(), 1, generator = rng)))
                logps.append([float((before if untruncated["on"] and mode == "colocate" else logp)[ids[-1]])])
                sets.append(torch.isfinite(logp).nonzero()[:, 0].tolist())
            completions.append(ids[len(prompt):]); logprobs.append(logps); masks.append(sets)
        return prompts, completions, logprobs, None, masks

    VLLMGeneration.__init__, VLLMGeneration.generate = init, generate
    VLLMGeneration.sync_weights = lambda self: None
    from trl import GRPOConfig, GRPOTrainer
    module = sys.modules[GRPOTrainer.__module__]
    module.is_vllm_available = lambda *a, **k: True
    config = dict(
        output_dir = "out", per_device_train_batch_size = 4, gradient_accumulation_steps = 1, num_generations = 2,
        max_completion_length = 6, max_steps = 1, report_to = [], use_cpu = True, bf16 = False, fp16 = False,
        save_strategy = "no", logging_steps = 1, optim = "sgd", use_vllm = True, vllm_mode = mode,
        top_k = 64, top_p = 0.9,
    )
    config.update(extra)
    trainer = GRPOTrainer(
        model = model, args = GRPOConfig(**config), processing_class = tok,
        train_dataset = Dataset.from_dict({"prompt": ["A small thing", "Tell me about the very large thing"] * 4}),
        reward_funcs = lambda completions, **k: [float(i % 3) for i in range(len(completions))],
    )
    assert type(trainer).__name__ == "UnslothGRPOTrainer"
    trainer._autocast_enabled, trainer._autocast_dtype, trainer._autocast_force_float32 = False, torch.bfloat16, False
    trainer.train()
    logs = next(entry for entry in trainer.state.log_history if "loss" in entry)
    # First step: policy, reference and sampler share weights, so every ratio is 1 and the KL is 0.
    ratio = {k: v for k, v in logs.items() if "importance_sampling_ratio/m" in k}
    print("RATIO", ratio, "UNTRUNCATED", untruncated["on"])
    assert untruncated["on"] == (mode == "colocate" and not grammar)
    assert ratio and all(abs(value - 1.0) < 1e-3 for value in ratio.values()), ratio
    assert abs(logs.get("kl", 0.0)) < 1e-6, logs["kl"]
    """
)


@pytest.mark.parametrize(
    "mode, extra",
    [
        ("server", {"beta": 0.04, "num_iterations": 2}),
        ("colocate", {"beta": 0.04, "num_iterations": 2}),
        ("colocate", {"vllm_structured_outputs_regex": "a"}),
    ],
)
def test_importance_ratio_starts_at_one(tmp_path, mode, extra):
    env = dict(
        os.environ, PYTHONPATH = os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")])
    )
    env.update(UNSLOTH_ALLOW_CPU = "1", UNSLOTH_FORCE_GPU_PATH = "1", CUDA_VISIBLE_DEVICES = "")
    env.pop("UNSLOTH_GRPO_TRUNCATED_SUPPORT", None)
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, mode, repr(extra)],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    if result.returncode == SKIP:
        pytest.skip(result.stdout.strip().splitlines()[-1])
    assert result.returncode == 0 and "RATIO" in result.stdout, (
        result.stdout[-500:] + result.stderr[-3000:]
    )
