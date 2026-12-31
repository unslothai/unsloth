# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One process or two pipeline stages: DPO with an evaluation after every step, then generation."""

import os
import sys

out, root = sys.argv[1:3]
sys.path[:0] = [root, os.path.dirname(os.path.abspath(__file__))]

import unsloth  # noqa: E402
from unsloth import FastModel  # noqa: E402
from unsloth.models import pp_driver  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import transformers  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
torch.set_num_threads(1)
rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
if world > 1 and not dist.is_initialized():
    dist.init_process_group("gloo")
fixture = os.path.join(out, "tiny")
if not os.path.isdir(fixture):  # the run of one process comes first
    import _tiny_own_layers

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 512)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words = transformers.PreTrainedTokenizerFast(
        tokenizer_object = backend,
        pad_token = "<pad>",
        bos_token = "<s>",
        eos_token = "</s>",
        unk_token = "<unk>",
        model_input_names = ["input_ids", "attention_mask"],
    )
    _tiny_own_layers.save("deepseek_v41", fixture, words, 512)

from trl import DPOConfig, DPOTrainer  # noqa: E402

model, _ = FastModel.from_pretrained(
    fixture,
    max_seq_length = 64,
    dtype = torch.float32,
    load_in_4bit = False,
    use_gradient_checkpointing = False,
)
model = FastModel.get_peft_model(
    model, r = 8, lora_alpha = 16, use_gradient_checkpointing = False, random_state = 0
)
text = lambda base, n: " ".join(f"w{base + j}" for j in range(n))
rows = [
    dict(
        prompt = text(100 + 7 * k, 3 + k % 4),
        chosen = " " + text(200 + 5 * k, 4 + k % 5),
        rejected = " " + text(300 + 3 * k, 6 - k % 3),
    )
    for k in range(12)
]


class Trainer(DPOTrainer):
    def _get_train_sampler(self, *args, **kwargs):
        return torch.utils.data.SequentialSampler(self.train_dataset)


trainer = Trainer(
    model = model,
    ref_model = None,
    args = DPOConfig(
        output_dir = os.path.join(out, f"dpo_{world}"),
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        per_device_train_batch_size = 4,
        per_device_eval_batch_size = 2,
        max_steps = 2,
        eval_strategy = "steps",
        eval_steps = 1,
        logging_steps = 1,
        learning_rate = 1e-3,
        adam_epsilon = 1e-4,
        lr_scheduler_type = "constant",
        gradient_checkpointing = False,
        optim = "adamw_torch",
        report_to = "none",
        save_strategy = "no",
        disable_tqdm = True,
        max_length = 64,
    ),
    train_dataset = Dataset.from_list(rows[:8]),
    eval_dataset = Dataset.from_list(rows[8:]),
    processing_class = transformers.PreTrainedTokenizerFast.from_pretrained(fixture),
)
trainer.train()
model = trainer.model
driver = pp_driver.driver_of(model)
assert (driver is not None) == (world > 1)
decoder = model.base_model.model.model


def everywhere(call):
    return call() if driver is None else driver.run(call)


def counted(call):
    """(result, what the driver counted during the call)."""
    before = {} if driver is None else dict(driver.stats)
    result = everywhere(call)
    after = {} if driver is None else driver.stats
    return result, {k: v - before[k] for k, v in after.items()}


prompt = torch.tensor([[104, 204, 304, 404, 111], [0, 0, 105, 205, 305], [0, 106, 206, 306, 406]])
left = dict(input_ids = prompt, attention_mask = (prompt != 0).long())
right = dict(input_ids = prompt.flip(1), attention_mask = left["attention_mask"].flip(1))
greedy = dict(max_new_tokens = 9, min_new_tokens = 9, do_sample = False, pad_token_id = 0)
found = {}


def scores(batch, states = False):
    def call():
        model.eval()
        with torch.no_grad():
            out = model(**batch, output_hidden_states = states)
        return out.hidden_states[-1] if states else out.logits.float()

    return call


def generate(**more):
    return lambda: model.generate(**left, **greedy, **more)


class Stop(Exception):
    pass


def broken_off():
    """An error between two tokens, after which the caller goes on."""

    def fail(ids, scores):
        if ids.shape[1] == prompt.shape[1] + 3:
            raise Stop
        return scores

    try:
        model.generate(**left, **greedy, logits_processor = [fail])
    except Stop:
        return True


found["plain"] = counted(scores(right))
found["left"] = counted(scores(left))
found["left_states"] = counted(scores(left, states = True))
found["generated"] = counted(generate())
found["broken_off"] = counted(broken_off)
found["again"] = counted(generate())
found["held"] = 0 if driver is None else len(driver.caches)
os.environ["UNSLOTH_DSV41_KV_CACHE"] = "0"
found["uncached"] = counted(generate())
del os.environ["UNSLOTH_DSV41_KV_CACHE"]
found["stage_past"] = "_unsloth_stage_past" in decoder.__dict__

if world > 1:  # a layer fails inside a token's forward

    def fail(module, args, output):
        if driver.stats["decode_steps"] - start == 3:
            raise Stop("inside a layer")

    start = driver.stats["decode_steps"]
    if driver.is_driver:
        decoder.layers[driver.stage.end - 1].register_forward_hook(fail)
    try:
        everywhere(generate())
    except (Exception,) as error:
        found["error"] = f"{type(error).__name__}: {error}"
    found["stage_past_after_error"] = "_unsloth_stage_past" in decoder.__dict__
history = trainer.state.log_history
found["losses"] = [h["loss"] for h in history if "loss" in h]
found["eval_losses"] = [h["eval_loss"] for h in history if "eval_loss" in h]
torch.save(found, os.path.join(out, f"{world}_{rank}.pt"))
os._exit(0)  # a stage may still wait for the pass that broke off
