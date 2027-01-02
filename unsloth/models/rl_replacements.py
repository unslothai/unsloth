# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "RL_EXTRA_ARGS",
    "RL_FUNCTIONS",
    "RL_PRE_ITEMS",
    "RL_CONFIG_CHANGES",
    "RL_METRICS_CHANGES",
]

import functools
import os
import re
import torch
import inspect
import linecache
from collections import defaultdict
from unsloth_zoo.rl_replacements import (
    RL_REPLACEMENTS,
    left_pack_padding,
    create_completion_attention_mask,
    chunked_selective_log_softmax,
    chunked_hidden_states_selective_log_softmax,
    _unsloth_get_mm_token_id,
    _unsloth_fix_mm_token_type_ids,
)
from unsloth_zoo.utils import Version
from trl import __version__ as trl_version_raw
from importlib.metadata import version as importlib_version
from unsloth_zoo.log import logger
from unsloth_zoo.device_type import device_synchronize

try:
    from unsloth_zoo.device_map_planner import detect_logit_transforms
except ImportError:
    detect_logit_transforms = None
import importlib.util
from ..device_type import (
    is_hip,
    get_device_type,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
)
import textwrap
from ._utils import _get_inference_mode_context_manager, UNSLOTH_ENABLE_LOGGING
from ._grpo_subclass_loss import grpo_subclass_compute_loss as _unsloth_grpo_subclass_owner
import ast
import sys


def _class_source(cls):
    """inspect.getsource(cls) without the whole-module ast.parse of Python < 3.13; falls back when ambiguous."""
    if sys.version_info >= (3, 13):
        return inspect.getsource(cls)
    try:
        name = cls.__name__
        if not isinstance(cls, type) or cls.__qualname__ != name or hasattr(cls, "__wrapped__"):
            return inspect.getsource(cls)
        module = sys.modules.get(cls.__module__)
        if module is None or not getattr(module, "__file__", None):
            return inspect.getsource(cls)
        lines, _ = inspect.findsource(module)
        # Indented hits count too: inspect returns the first one (e.g. a TYPE_CHECKING stub).
        pattern = re.compile(r"[ \t]*class\s+" + re.escape(name) + r"\b")
        hits = [i for i, line in enumerate(lines) if pattern.match(line)]
        if len(hits) != 1 or lines[hits[0]][:1] in (" ", "\t"):
            return inspect.getsource(cls)
        start = hits[0]
        decorator = re.compile(r"@[A-Za-z_][\w.]*(\([^()\[\]{}#'\"\\]*\))?[ \t]*\r?\n?$")
        while start > 0 and decorator.match(lines[start - 1]):
            start -= 1
        # Code above must compile alone, else a split decorator may still belong to the class.
        prev = start
        for attempt in range(8):
            prev -= 1
            while prev >= 0 and lines[prev][:1] in ("", " ", "\t", "\n", "\r", "#", "\f"):
                prev -= 1
            if prev < 0:
                if attempt:
                    return inspect.getsource(cls)
                break
            if lines[prev].startswith("@"):
                return inspect.getsource(cls)
            try:
                ast.parse("".join(lines[prev:start]), "<unsloth_class_source>", "exec")
                break
            except SyntaxError:
                continue
        else:
            return inspect.getsource(cls)
        block = inspect.getblock(lines[start:])
        end = start + len(block)
        # At least one own method, all inside the block: rules out a match inside a string.
        filename = inspect.getsourcefile(cls)
        verified = False
        for value in vars(cls).values():
            func = getattr(value, "__func__", value)
            code = getattr(func, "__code__", None)
            if code is None or code.co_filename != filename:
                continue
            if not (start < code.co_firstlineno <= end):
                return inspect.getsource(cls)
            verified = True
        if not verified:
            return inspect.getsource(cls)
        return "".join(block)
    except Exception:
        return inspect.getsource(cls)


# Mirrored into the generated trainer cache via RL_PRE_ITEMS.
UNSLOTH_GRPO_SEQ_PACKING_ON = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in (
    "0",
    "false",
    "no",
    "off",
)
# Packing needs zoo#840's masked-column guard in grpo_compute_loss.
try:
    UNSLOTH_ZOO_HAS_MASKED_COL_GUARD = "torch.where(_keep, new" in inspect.getsource(
        RL_REPLACEMENTS["grpo_compute_loss"]
    )
except Exception:
    UNSLOTH_ZOO_HAS_MASKED_COL_GUARD = False
# Zoo >= unslothai/unsloth-zoo#1685 scores a biased output head; mirrored via RL_PRE_ITEMS.
try:
    UNSLOTH_ZOO_HAS_HEAD_BIAS = (
        "lm_head_bias" in inspect.signature(chunked_hidden_states_selective_log_softmax).parameters
    )
except Exception:
    UNSLOTH_ZOO_HAS_HEAD_BIAS = False
# Any import failure turns PrefixGrouper off.
_pg_build_layout = _pg_enabled_fn = _pg_verify_on = _pg_tol_ok = _PG_TOL_KILL = None
UNSLOTH_GRPO_PREFIX_GROUPER_ON = os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in (
    "0",
    "false",
    "no",
    "off",
)
# UNSLOTH_GRPO_PREFIX_GROUPER_VLLM=0 skips PrefixGrouper under vLLM.
UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON = os.environ.get(
    "UNSLOTH_GRPO_PREFIX_GROUPER_VLLM", "1"
).lower() not in ("0", "false", "no", "off")
if UNSLOTH_GRPO_PREFIX_GROUPER_ON:
    try:
        from ..utils.prefix_grouper import (
            build_group_layout as _pg_build_layout,
            prefix_grouper_enabled as _pg_enabled_fn,
            verify_on as _pg_verify_on,
            tol_ok as _pg_tol_ok,
            TOL_KILL as _PG_TOL_KILL,
        )
    except Exception:
        UNSLOTH_GRPO_PREFIX_GROUPER_ON = False

RL_EXTRA_ARGS = defaultdict(list)
RL_FUNCTIONS = defaultdict(list)
RL_PRE_ITEMS = defaultdict(list)


def _unsloth_clear_stateful_mrope(model):
    modules = getattr(model, "modules", None)
    if modules is None:
        return False

    cleared = False
    for module in modules():
        if hasattr(module, "compute_3d_position_ids") and hasattr(module, "rope_deltas"):
            module.rope_deltas = None
            cleared = True
    return cleared


RL_CONFIG_CHANGES = defaultdict(list)
RL_METRICS_CHANGES = defaultdict(list)
RL_ADDITIONAL_FUNCTIONS = defaultdict(list)

_DPO_VISION_KEYS = (
    "pixel_position_ids",
    "image_position_ids",
    "mm_token_type_ids",
    # Qwen2-VL / Qwen2.5-VL / Qwen3-VL: one (t, h, w) row per image; TRL < 0.29 DPO drops it.
    "image_grid_thw",
)
# TRL < 0.29 names neither of the first two, so `remove_unused_columns` (on by default) dropped the pictures.
_DPO_PICTURE_COLUMNS = ("pixel_values", "pixel_attention_mask", *_DPO_VISION_KEYS)

torch_compile_options = {
    "epilogue_fusion": True,
    "max_autotune": False,  # May give speedups, but may have issues in Colab.
    "shape_padding": True,
    "trace.enabled": False,
    "triton.cudagraphs": False,
}

try:
    trl_version = Version(trl_version_raw)
except Exception:
    try:
        trl_version = Version(importlib_version("trl"))
    except Exception:
        trl_version = Version("0.0.0")


def sft_trainer_fix_untrained_tokens(call_args, extra_args):
    if "model" in call_args and "train_dataset" in call_args:
        fix_tokenizer = (
            "IGNORED_TOKENIZER_NAMES = os.environ.get('UNSLOTH_IGNORED_TOKENIZER_NAMES', '').split('\\n')\n"
            "from unsloth.tokenizer_utils import fix_untrained_tokens\n"
            "from unsloth_zoo.training_utils  import fix_zero_training_loss\n"
            "if 'tokenizer' not in locals(): tokenizer = processing_class\n"
            "fix_untrained_tokens(model, tokenizer, train_dataset, IGNORED_TOKENIZER_NAMES, eps = 1e-16)\n"
            "fix_zero_training_loss(model, tokenizer, train_dataset)\n"
        )
        return fix_tokenizer
    return ""


RL_EXTRA_ARGS["sft_trainer"].append(sft_trainer_fix_untrained_tokens)


# vLLM's include-all top_k is -1; GRPOConfig's default of 0 errors in SamplingParams (huggingface/trl#4695).
def grpo_config_fix_vllm_top_k(old_RLTrainer_source, old_RLConfig_source):
    return "if use_vllm and (top_k is None or top_k == 0): top_k = -1\n"


RL_CONFIG_CHANGES["grpo_trainer"].append(grpo_config_fix_vllm_top_k)


def gkd_trainer_mask_prompt(function_name, function):
    if function_name != "generate_on_policy_outputs":
        return function
    prompt_mask = 'new_labels[:, : inputs["prompts"].shape[1]] = -100'
    if prompt_mask in function or "new_labels[:, :prompt_length] = -100" in function:
        return function
    for line in function.splitlines():
        if line.strip() == "new_labels = generated_tokens.clone()":
            indent = line.partition("new_labels")[0]
            return function.replace(line, f"{line}\n{indent}{prompt_mask}", 1)
    return function


RL_FUNCTIONS["gkd_trainer"].append(gkd_trainer_mask_prompt)


def gkd_trainer_text_tokenizer(call_args, extra_args):
    # GKD is text only and TRL reads tokenizer attributes off processing_class: pass a processor's tokenizer.
    if "processing_class" not in call_args:
        return ""
    return (
        "from transformers import ProcessorMixin as _UnslothProcessorMixin\n"
        "if isinstance(processing_class, _UnslothProcessorMixin) and getattr(processing_class, 'tokenizer', None) is not None:\n"
        "    processing_class = processing_class.tokenizer\n"
        "if isinstance(locals().get('tokenizer'), _UnslothProcessorMixin) and getattr(tokenizer, 'tokenizer', None) is not None:\n"
        "    tokenizer = tokenizer.tokenizer\n"
    )


RL_EXTRA_ARGS["gkd_trainer"].append(gkd_trainer_text_tokenizer)


def distillation_trainer_adapter_off_teacher(call_args, extra_args):
    # teacher_model = "base" means the LoRA student's base weights with the adapter disabled.
    if "teacher_model" not in call_args or "model" not in call_args:
        return ""
    return (
        "from unsloth.models._on_policy_distillation import resolve_teacher_model as _unsloth_resolve_teacher\n"
        "teacher_model = _unsloth_resolve_teacher(teacher_model, model, args, type(self).__name__)\n"
    )


RL_EXTRA_ARGS["gkd_trainer"].append(distillation_trainer_adapter_off_teacher)
RL_EXTRA_ARGS["distillation_trainer"].append(distillation_trainer_adapter_off_teacher)


def distillation_trainer_teacher_tokenizer(call_args, extra_args):
    # TRL checks only vocab_size: Qwen2.5 and Qwen3 share 151936 rows but Qwen3 adds <think> / </think>.
    if "teacher_model" not in call_args or "processing_class" not in call_args:
        return ""
    return (
        "from unsloth.models._on_policy_distillation import check_teacher_tokenizer as _unsloth_check_teacher_tokenizer\n"
        # The superclass gets `tokenizer` when the caller used that alias (rl.py), so check the same object.
        "_unsloth_check_teacher_tokenizer(teacher_model, locals().get('tokenizer') if locals().get('tokenizer') is not None else processing_class, type(self).__name__)\n"
    )


RL_EXTRA_ARGS["gkd_trainer"].append(distillation_trainer_teacher_tokenizer)
RL_EXTRA_ARGS["distillation_trainer"].append(distillation_trainer_teacher_tokenizer)


def grpo_trainer_distillation_teacher(call_args, extra_args):
    # For unsloth_distillation_coef; TRL's GRPOTrainer has no teacher_model argument.
    return "_unsloth_grpo_teacher_model = kwargs.pop('teacher_model', None)\n"


RL_EXTRA_ARGS["grpo_trainer"].append(grpo_trainer_distillation_teacher)


def gkd_trainer_generate_before_counting(function_name, function):
    if function_name != "training_step":
        return function
    start = re.search(
        r"^        if (?:self\.seq_kd|random\.random\(\) <= self\.lmbda):", function, re.M
    )
    end = function.find("        loss = super().training_step(")
    if start is None or end < start.start():
        return function
    start = start.start()
    generation = function[start:end]
    function = (
        function[:start]
        + """        pending = getattr(self, "_unsloth_gkd_pending_batches", None)
        if pending is not None:
            batches, batch_args, batch_kwargs = pending
            self._unsloth_gkd_pending_batches = None

            def prepared_batches():
                for batch in batches:
                    self._unsloth_prepare_gkd_batch(model, batch)
                    yield batch

            _, count = super().get_batch_samples(
                prepared_batches(), len(batches), *batch_args, **batch_kwargs
            )
            # TRL 1.7-1.8 mask EOS when it is the pad token, so an all-EOS window counts 0: sum / 0 is NaN.
            if torch.is_tensor(count):
                count = count.clamp_min(1)
            elif count is not None:
                count = max(count, 1)
            for batch in batches:
                batch["_unsloth_gkd_num_items"] = count

        if "_unsloth_gkd_num_items" in inputs:
            num_items_in_batch = inputs.pop("_unsloth_gkd_num_items")
        else:
            self._unsloth_prepare_gkd_batch(model, inputs)
"""
        + function[end:]
    )
    # Keep generation in training_step, after checkpoint RNG restoration.
    return (
        function
        + "\n    def _unsloth_prepare_gkd_batch(self, model, inputs):\n"
        + generation
        + """
    def get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
        batches, count = super().get_batch_samples(epoch_iterator, num_batches, *args, **kwargs)
        if self.lmbda > 0 or self.seq_kd:
            self._unsloth_gkd_pending_batches = (batches, args, kwargs)
        return batches, count
"""
    )


RL_FUNCTIONS["gkd_trainer"].append(gkd_trainer_generate_before_counting)


def ppo_trainer_free_rollout_logits(function_name, function):
    # TRL keeps the float32 (batch, response_length, vocab) generation logits alive through every PPO epoch.
    if function_name != "train" or "logitss" not in function:
        return function
    old = "del (logprob, ref_logprob, full_value, value, score, unwrapped_model)"
    new = "del (logprob, ref_logprob, full_value, value, score, unwrapped_model, logitss)"
    return function.replace(old, new, 1)


RL_FUNCTIONS["ppo_trainer"].append(ppo_trainer_free_rollout_logits)


def _unsloth_replace_block(function, old_lines, new_lines):
    """Replace the one run of lines matching old_lines when stripped; None unless it occurs exactly once."""
    lines = function.split("\n")
    stripped = [line.strip() for line in lines]
    n = len(old_lines)
    hits = [i for i in range(len(lines) - n + 1) if stripped[i : i + n] == list(old_lines)]
    if len(hits) != 1:
        return None
    i = hits[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    return "\n".join(
        lines[:i] + [indent + line if line else line for line in new_lines] + lines[i + n :]
    )


_PPO_FUSED_IMPORT = (
    "from unsloth.models._fused_rl_logprobs import (",
    "    ppo_route as _unsloth_ppo_route_of,",
    "    ppo_batch_generation as _unsloth_ppo_batch_generation,",
    "    ppo_forward as _unsloth_ppo_forward,",
    "    ppo_score as _unsloth_ppo_score,",
    "    ppo_policy_logprobs as _unsloth_ppo_policy_logprobs,",
    "    PPOSampledLogprobs as _UnslothPPOSampledLogprobs,",
    ")",
    "_unsloth_ppo_route = _unsloth_ppo_route_of(self)",
)
_PPO_FUSED_BLOCKS = (
    # The route is decided once per train() before the first rollout.
    (
        ("for update in range(1, args.num_total_batches + 1):",),
        _PPO_FUSED_IMPORT + ("for update in range(1, args.num_total_batches + 1):",),
    ),
    (
        ("query_responses, logitss = batch_generation(",),
        (
            "query_responses, logitss = _unsloth_ppo_batch_generation(",
            "    _unsloth_ppo_route, batch_generation,",
        ),
    ),
    (
        (
            "logits = logitss[i : i + args.local_rollout_forward_batch_size]",
            "logprob = selective_log_softmax(logits, response)",
            "del logits",
        ),
        (
            "if _unsloth_ppo_route is not None and logitss is None:",
            "    logprob = _unsloth_ppo_policy_logprobs(",
            "        _unsloth_ppo_route, forward, selective_log_softmax, model, query_response, response,",
            "        context_length, processing_class.pad_token_id, args.temperature + 1e-7,",
            "    )",
            "elif isinstance(logitss, _UnslothPPOSampledLogprobs):",
            "    logprob = logitss.logprobs[i : i + args.local_rollout_forward_batch_size]",
            "else:",
            "    logits = logitss[i : i + args.local_rollout_forward_batch_size]",
            "    logprob = selective_log_softmax(logits, response)",
            "    del logits",
        ),
    ),
    (
        ("ref_output = forward(model.policy, query_response, processing_class.pad_token_id)",),
        (
            "ref_output = _unsloth_ppo_forward(",
            "    _unsloth_ppo_route, forward, model.policy, query_response, processing_class.pad_token_id",
            ")",
        ),
    ),
    (
        ("ref_output = forward(ref_policy, query_response, processing_class.pad_token_id)",),
        (
            "ref_output = _unsloth_ppo_forward(",
            "    _unsloth_ppo_route, forward, ref_policy, query_response, processing_class.pad_token_id",
            ")",
        ),
    ),
    (
        (
            "ref_logits = ref_output.logits[:, context_length - 1 : -1]",
            "ref_logits /= args.temperature + 1e-7",
            "ref_logprob = selective_log_softmax(ref_logits, response)",
            "del ref_output, ref_logits",
        ),
        (
            "_unsloth_scored = _unsloth_ppo_score(",
            "    _unsloth_ppo_route, model if ref_policy is None else ref_policy,",
            "    ref_output.logits[:, context_length - 1 : -1], response, args.temperature + 1e-7,",
            ")",
            "if _unsloth_scored is None:",
            "    ref_logits = ref_output.logits[:, context_length - 1 : -1]",
            "    ref_logits /= args.temperature + 1e-7",
            "    ref_logprob = selective_log_softmax(ref_logits, response)",
            "    del ref_output, ref_logits",
            "else:",
            "    ref_logprob = _unsloth_scored[0]",
            "    del ref_output, _unsloth_scored",
        ),
    ),
    # Training pass: the value head still reads the critic backbone; only the policy head is fused.
    (
        ("output, vpred_temp = forward(model, mb_query_responses, processing_class.pad_token_id)",),
        (
            "output, vpred_temp = _unsloth_ppo_forward(",
            "    _unsloth_ppo_route, forward, model, mb_query_responses, processing_class.pad_token_id",
            ")",
        ),
    ),
    (
        (
            "logits = output.logits[:, context_length - 1 : -1]",
            "logits /= args.temperature + 1e-7",
            "new_logprobs = selective_log_softmax(logits, mb_responses)",
        ),
        (
            "_unsloth_scored = _unsloth_ppo_score(",
            "    _unsloth_ppo_route, model, output.logits[:, context_length - 1 : -1], mb_responses,",
            "    args.temperature + 1e-7, entropy = True,",
            ")",
            "if _unsloth_scored is None:",
            "    logits = output.logits[:, context_length - 1 : -1]",
            "    logits /= args.temperature + 1e-7",
            "    new_logprobs = selective_log_softmax(logits, mb_responses)",
            "else:",
            "    logits = None",
            "    new_logprobs, _unsloth_entropy = _unsloth_scored",
            "    del _unsloth_scored",
        ),
    ),
    # The entropy metric comes out of the same kernel pass (detached, temperature-scaled like TRL's).
    (
        (
            "prob_dist = torch.nn.functional.softmax(logits, dim=-1)",
            "entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)",
        ),
        (
            "if logits is None:",
            "    prob_dist = None",
            "    entropy = _unsloth_entropy",
            "else:",
            "    prob_dist = torch.nn.functional.softmax(logits, dim=-1)",
            "    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)",
        ),
    ),
)


def ppo_trainer_fused_logprobs(function_name, function):
    """Every anchor must match exactly once, else TRL's source is returned untouched."""
    if function_name != "train" or "_unsloth_ppo_route" in function:
        return function
    new = function
    for old_lines, new_lines in _PPO_FUSED_BLOCKS:
        new = _unsloth_replace_block(new, old_lines, new_lines)
        if new is None:
            return function
    return new


RL_FUNCTIONS["ppo_trainer"].append(ppo_trainer_fused_logprobs)


_RLOO_LOGPS_DEF = re.compile(
    r"^(?P<indent>[ \t]*)def _get_per_token_logps_and_entropies\(", re.MULTILINE
)


def rloo_trainer_fused_logprobs(function_name, function):
    """For RLOOTrainer in TRL < 1.15; TRL >= 1.15 calls its own fused lm_head, served by the zoo kernel."""
    if function_name != "_get_per_token_logps_and_entropies":
        return function
    if "fused_lm_head=True" in function or "_unsloth_rloo" in function:
        return function
    match = list(_RLOO_LOGPS_DEF.finditer(function))
    if len(match) != 1 or ".logits" not in function or "self.temperature" not in function:
        return function
    indent = match[0].group("indent")
    try:
        from unsloth.models._fused_rl_logprobs import rloo_stock_traits
    except Exception:
        return function
    traits = rloo_stock_traits(function)
    stock = _RLOO_LOGPS_DEF.sub(
        lambda m: m.group("indent") + "def _unsloth_stock_get_per_token_logps_and_entropies(",
        function,
        count = 1,
    )
    body = [
        "def _get_per_token_logps_and_entropies(",
        "    self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False,",
        "    *args, **kwargs,",
        "):",
        "    try:",
        "        from unsloth.models._fused_rl_logprobs import rloo_fused_logps as _unsloth_rloo_fused_logps",
        "    except Exception:",
        "        _unsloth_rloo_fused_logps = None",
        "    if _unsloth_rloo_fused_logps is not None:",
        "        _out = _unsloth_rloo_fused_logps(",
        f"            self, {traits!r}, model, input_ids, attention_mask, logits_to_keep, batch_size,",
        "            compute_entropy, args, kwargs,",
        "        )",
        "        if _out is not None:",
        "            return _out",
        "    return self._unsloth_stock_get_per_token_logps_and_entropies(",
        "        model, input_ids, attention_mask, logits_to_keep, batch_size, compute_entropy, *args, **kwargs",
        "    )",
    ]
    dispatcher = "\n".join(indent + line for line in body) + "\n\n"
    return dispatcher + stock


def _unsloth_drop_empty_images(
    model_inputs,
    num_images = None,
    start = 0,
):
    pixel_values = model_inputs.get("pixel_values", None)
    if pixel_values is None:
        return model_inputs
    if num_images is not None:
        if sum(num_images[start : start + model_inputs["input_ids"].shape[0]]) > 0:
            return model_inputs
    # Idefics / SmolVLM pad text rows with all-zero images, 5-D.
    elif pixel_values.any() if pixel_values.ndim == 5 else len(pixel_values) > 0:
        return model_inputs
    image_keys = (
        "pixel_values",
        "image_grid_thw",
        "image_position_ids",
        "pixel_position_ids",
        "pixel_attention_mask",
        "spatial_shapes",
        "image_sizes",
    )
    return {key: value for key, value in model_inputs.items() if key not in image_keys}


def rl_trainer_text_only_micro_batches(function_name, function):
    if function_name == "_get_per_token_logps_and_entropies" and "num_images" in function:
        call, extra = "model(**model_inputs", ", num_images, start"
    elif function_name == "_get_last_hidden_state":
        call, extra = "backbone(**model_inputs", ""
    else:
        return function
    return function.replace(
        call, call.replace("model_inputs", f"_unsloth_drop_empty_images(model_inputs{extra})")
    )


# Before rloo_trainer_fused_logprobs, which renames TRL's body.
RL_FUNCTIONS["rloo_trainer"].append(rl_trainer_text_only_micro_batches)
RL_FUNCTIONS["distillation_trainer"].append(rl_trainer_text_only_micro_batches)
RL_PRE_ITEMS["rloo_trainer"].append(inspect.getsource(_unsloth_drop_empty_images))
RL_PRE_ITEMS["distillation_trainer"].append(inspect.getsource(_unsloth_drop_empty_images))
RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer_fused_logprobs)


# log(float32 max) / 2: exp(cap) squared (gradient norm) still fits in float32.
_RLOO_LOG_RATIO_CAP = 44.361419677734375
_RLOO_PPO_LOSS = "per_sequence_loss = -torch.min(per_sequence_loss1, per_sequence_loss2)"
# exp(log-ratio) overflows fp32 past ~88.7 nats; for positive advantages TRL's min is constant past the cap.
_RLOO_SAFE_PPO_LOSS = (
    "_unsloth_log_ratio_cap = torch.where(advantages > 0, "
    "torch.full_like(log_ratio, float(self.epsilon_high)).log1p(), "
    "torch.full_like(log_ratio, " + repr(_RLOO_LOG_RATIO_CAP) + "))\n"
    "{i}_unsloth_coef_1 = torch.exp(torch.minimum(log_ratio, _unsloth_log_ratio_cap))\n"
    "{i}per_sequence_loss = -torch.min(_unsloth_coef_1 * advantages, "
    "torch.clamp(_unsloth_coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high) * advantages)"
)


def rloo_trainer_safe_sequence_ratio(function_name, function):
    if function_name != "_compute_loss":
        return function
    if function.count(_RLOO_PPO_LOSS) != 1 or "log_ratio = logps - old_logps" not in function:
        return function
    match = re.search(r"^([ \t]*)" + re.escape(_RLOO_PPO_LOSS), function, flags = re.MULTILINE)
    if match is None:
        return function
    indent = match.group(1)
    return function.replace(_RLOO_PPO_LOSS, _RLOO_SAFE_PPO_LOSS.format(i = indent), 1)


RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer_safe_sequence_ratio)


def _unsloth_rloo_mark_scored(trainer):
    """Store the scored step on state (None when off or stochastic): a second train() replaces state while buffered answers carry over."""
    import os
    from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic

    on = os.environ.get("UNSLOTH_RLOO_ON_POLICY_RATIO", "1") != "0"
    # Rollout scoring disables NEFTune, but the training forward sees noisy embeddings.
    on = on and not getattr(trainer.args, "neftune_noise_alpha", None)
    on = on and not grpo_policy_is_stochastic(trainer.model)
    trainer.state._unsloth_rloo_scored_at = trainer.state.global_step if on else None


def rloo_trainer_on_policy_ratio(function_name, function):
    """Keep the ratio exactly 1 until the first update: bf16 rounds scoring and training batches differently."""
    if function_name == "_prepare_inputs":
        return re.sub(
            r"^([ \t]*)generation_batch = self\._generate_and_score_completions\(generation_batch\)$",
            r"\g<0>\n\1_unsloth_rloo_mark_scored(self)",
            function,
            flags = re.MULTILINE,
        )
    if function_name == "_compute_loss":
        return re.sub(
            r"^([ \t]*)log_ratio = logps - old_logps$",
            r"\1if self.model.training and getattr(self.state, '_unsloth_rloo_scored_at', None) == self.state.global_step:\n"
            r"\1    old_logps = logps.detach()\n\g<0>",
            function,
            flags = re.MULTILINE,
        )
    return function


RL_PRE_ITEMS["rloo_trainer"].append(inspect.getsource(_unsloth_rloo_mark_scored))
RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer_on_policy_ratio)


def dpo_trainer_fix_columns(call_args, extra_args):
    if "model" in call_args and "train_dataset" in call_args:
        fix_dpo = (
            "if getattr(train_dataset, 'column_names', None) is not None:\n"
            "    column_names = set(train_dataset.column_names)\n"
            "    check = ['chosen', 'rejected', 'prompt', 'chosen_input_ids', 'chosen_attention_mask',\n"
            "             'chosen_labels', 'rejected_input_ids', 'rejected_attention_mask', 'rejected_labels',\n"
            "             'prompt_input_ids', 'prompt_attention_mask']\n"
            "    if all(x in column_names for x in check):\n"
            "        train_dataset = train_dataset.remove_columns(['chosen', 'rejected', 'prompt'])\n"
            "    del check, column_names\n"
        )
        return fix_dpo
    return ""


RL_EXTRA_ARGS["dpo_trainer"].append(dpo_trainer_fix_columns)


def dpo_trainer_fix_data_collator(call_args, extra_args):
    if (
        "data_collator" in call_args
        and "train_dataset" in call_args
        and "processing_class" in call_args
    ):
        fix_collator = (
            "from unsloth.models._own_collator import is_own_collator\n"
            "if (isinstance(data_collator, TransformersDataCollatorForLanguageModeling)\n"
            "        and not is_own_collator(data_collator, TransformersDataCollatorForLanguageModeling)\n"
            "        and hasattr(train_dataset, 'column_names')):\n"
            "    column_names = set(_unsloth_dataset_column_names(train_dataset))\n"
            "    is_dpo_dataset = ({'chosen', 'rejected'}.issubset(column_names) or\n"
            "                      {'prompt_input_ids', 'chosen_input_ids', 'rejected_input_ids'}.issubset(column_names))\n"
            "    if is_dpo_dataset:\n"
            "        data_collator = None\n"
            "    del is_dpo_dataset, column_names\n"
        )
        return fix_collator
    return ""


RL_EXTRA_ARGS["dpo_trainer"].append(dpo_trainer_fix_data_collator)


def dpo_trainer_vision_process_row(
    features,
    processing_class,
    max_prompt_length = None,
    max_completion_length = None,
    add_special_tokens = True,
    is_chat = False,
):
    text = features.get("prompt", "")
    images = features.get("images")
    if images is None and features.get("image") is not None:
        images = [features["image"]]
    processor, tokenizer = processing_class, processing_class.tokenizer
    processed_features = processor(
        images = images,
        text = text,
        add_special_tokens = False,
    )

    prompt_input_ids = processed_features["input_ids"][0]
    chosen_input_ids = tokenizer(features["chosen"], add_special_tokens = False)["input_ids"]
    rejected_input_ids = tokenizer(features["rejected"], add_special_tokens = False)["input_ids"]

    if add_special_tokens:
        if tokenizer.bos_token_id is not None:
            prompt_input_ids = [tokenizer.bos_token_id] + prompt_input_ids
        if tokenizer.eos_token_id is not None:
            prompt_input_ids = prompt_input_ids + [tokenizer.eos_token_id]
    if not is_chat and tokenizer.eos_token_id is not None:
        chosen_input_ids = chosen_input_ids + [tokenizer.eos_token_id]
        rejected_input_ids = rejected_input_ids + [tokenizer.eos_token_id]

    # `images` can be an array, which has no truth value.
    pictured = images is not None and (not hasattr(images, "__len__") or len(images) > 0)
    picture = getattr(processor, "image_token_id", None) if pictured else None
    if pictured and picture is None and getattr(processor, "image_token", None):
        token_id = getattr(tokenizer, "convert_tokens_to_ids", None)
        picture = token_id(processor.image_token) if token_id is not None else None
    if picture is not None and picture not in list(prompt_input_ids):
        if str(getattr(processor, "image_token", None)) not in str(text):
            raise ValueError(
                "Unsloth: a row has pictures, but its prompt does not say where they belong, so the model "
                'would not see them. Put {"type": "image"} into the content of the user message, once per picture.'
            )
    if max_prompt_length is not None:
        if picture is not None and picture in list(prompt_input_ids[:-max_prompt_length]):
            raise ValueError(
                f"Unsloth: `max_prompt_length = {max_prompt_length}` cuts into the picture of a row whose prompt "
                f"has {len(prompt_input_ids)} tokens. Set `max_prompt_length = None` in DPOConfig, and "
                "`max_length` to at least the longest prompt plus its answer."
            )
        prompt_input_ids = prompt_input_ids[-max_prompt_length:]
    if max_completion_length is not None:
        chosen_input_ids = chosen_input_ids[:max_completion_length]
        rejected_input_ids = rejected_input_ids[:max_completion_length]

    output = {
        "prompt_input_ids": prompt_input_ids,
        "chosen_input_ids": chosen_input_ids,
        "rejected_input_ids": rejected_input_ids,
    }
    if "image_grid_thw" in processed_features:
        # Grid processors flatten all patch rows into one (patches, dim) array: [0] would keep a single patch row.
        output["pixel_values"] = processed_features["pixel_values"]
        output["image_grid_thw"] = processed_features["image_grid_thw"]
    elif "pixel_values" in processed_features:
        output["pixel_values"] = processed_features["pixel_values"][0]
    if "pixel_attention_mask" in processed_features:
        output["pixel_attention_mask"] = processed_features["pixel_attention_mask"][0]
    if "image_sizes" in processed_features:
        output["image_sizes"] = processed_features["image_sizes"][0]
    if "token_type_ids" in processed_features:
        token_type_ids = processed_features["token_type_ids"][0]
        if max_prompt_length is not None:
            token_type_ids = token_type_ids[-max_prompt_length:]
        output["token_type_ids"] = token_type_ids
    if "pixel_position_ids" in processed_features:
        output["pixel_position_ids"] = processed_features["pixel_position_ids"][0]
    if "image_position_ids" in processed_features:
        output["image_position_ids"] = processed_features["image_position_ids"][0]
    if "mm_token_type_ids" in processed_features:
        mm_token_type_ids = processed_features["mm_token_type_ids"][0]
        if max_prompt_length is not None:
            mm_token_type_ids = mm_token_type_ids[-max_prompt_length:]
        output["mm_token_type_ids"] = mm_token_type_ids

    return output


def dpo_trainer_vision_signature_columns(function_name, function):
    if function_name != "_set_signature_columns_if_needed":
        return function

    if all(_k in function for _k in _DPO_PICTURE_COLUMNS):
        return function

    _extra_columns = "".join(f'                "{_k}",\n' for _k in _DPO_PICTURE_COLUMNS)
    new_function = function.replace(
        '                "image_sizes",\n                "token_type_ids",\n',
        f'                "image_sizes",\n{_extra_columns}                "token_type_ids",\n',
    )
    if new_function != function:
        return new_function
    return function.replace(
        '                "image_sizes",\n                "ref_chosen_logps",\n',
        f'                "image_sizes",\n{_extra_columns}                "ref_chosen_logps",\n',
    )


def dpo_trainer_concatenated_inputs(function_name, function):
    if function_name != "concatenated_inputs":
        return function

    if all(_k in function for _k in _DPO_VISION_KEYS):
        return function

    _extra_inputs = "".join(
        f'        if "{_k}" in batch:\n'
        f'            output["{_k}"] = torch.cat((batch["{_k}"], batch["{_k}"]), dim=0)\n'
        for _k in _DPO_VISION_KEYS
    )

    image_sizes_block = (
        '        if "image_sizes" in batch:\n'
        '            output["image_sizes"] = torch.cat([batch["image_sizes"], batch["image_sizes"]], dim=0)\n'
    )
    new_function = function.replace(
        image_sizes_block + '        if "token_type_ids" in batch:\n',
        image_sizes_block + _extra_inputs + '        if "token_type_ids" in batch:\n',
    )
    if new_function != function:
        return new_function
    if image_sizes_block in function:
        return function.replace(image_sizes_block, image_sizes_block + _extra_inputs, 1)
    return function


def _unsloth_dpo_align_mm_token_type_ids(prompt_input_ids, mm_token_type_ids, input_ids):
    # Legacy DPO rows keep mm_token_type_ids at prompt width: relabel final ids by the prompt's (id, type) pairs.
    if not isinstance(mm_token_type_ids, torch.Tensor) or not isinstance(input_ids, torch.Tensor):
        return mm_token_type_ids
    if mm_token_type_ids.shape == input_ids.shape:
        return mm_token_type_ids
    if (
        not isinstance(prompt_input_ids, torch.Tensor)
        or prompt_input_ids.shape != mm_token_type_ids.shape
    ):
        return mm_token_type_ids
    mm_token_type_ids = mm_token_type_ids.to(input_ids.device)
    prompt_input_ids = prompt_input_ids.to(input_ids.device)
    rebuilt = torch.zeros(input_ids.shape, dtype = mm_token_type_ids.dtype, device = input_ids.device)
    is_media = mm_token_type_ids != 0
    pairs = torch.stack(
        (prompt_input_ids[is_media], mm_token_type_ids[is_media].to(prompt_input_ids.dtype))
    )
    for token_id, token_type in torch.unique(pairs, dim = 1).t().tolist():
        rebuilt.masked_fill_(input_ids == token_id, token_type)
    return rebuilt


def _dpo_trainer_align_mm_token_type_ids(function):
    if "_unsloth_dpo_align_mm_token_type_ids" in function:
        return function
    anchor = (
        "            else:\n" '                model_kwargs["attention_mask"] = attention_mask\n'
    )
    return function.replace(
        anchor,
        anchor
        + '            if "mm_token_type_ids" in model_kwargs:\n'
        + '                model_kwargs["mm_token_type_ids"] = _unsloth_dpo_align_mm_token_type_ids(\n'
        + '                    concatenated_batch["prompt_input_ids"], model_kwargs["mm_token_type_ids"], input_ids\n'
        + "                )\n",
        1,
    )


def _dpo_trainer_extend_vision_model_kwargs(function):
    function = _dpo_trainer_align_mm_token_type_ids(function)
    if all(_k in function for _k in _DPO_VISION_KEYS):
        return function

    _extra_forward = "".join(
        f'        if "{_k}" in concatenated_batch:\n'
        f'            model_kwargs["{_k}"] = concatenated_batch["{_k}"]\n'
        for _k in (
            "pixel_values",
            "pixel_attention_mask",
            "image_sizes",
            *_DPO_VISION_KEYS,
        )
    )

    return function.replace(
        '        if "pixel_values" in concatenated_batch:\n'
        '            model_kwargs["pixel_values"] = concatenated_batch["pixel_values"]\n'
        '        if "pixel_attention_mask" in concatenated_batch:\n'
        '            model_kwargs["pixel_attention_mask"] = concatenated_batch["pixel_attention_mask"]\n'
        '        if "image_sizes" in concatenated_batch:\n'
        '            model_kwargs["image_sizes"] = concatenated_batch["image_sizes"]\n',
        f"{_extra_forward}",
    )


def _unsloth_dpo_set_token_types(config, model_kwargs, input_ids, loss_mask):
    # TRL < 0.24 drops token_type_ids, 0.24 - 0.28 mislabels PaliGemma's completion: set them on the final ids.
    if "pixel_values" not in model_kwargs:
        return
    model_type = getattr(config, "model_type", None)
    if model_type == "gemma3":
        model_kwargs["token_type_ids"] = (input_ids == config.image_token_id).to(input_ids.dtype)
    elif model_type == "paligemma":
        model_kwargs["token_type_ids"] = loss_mask.to(input_ids.dtype)


def dpo_trainer_concatenated_forward(function_name, function):
    if function_name != "concatenated_forward":
        return function
    function = _dpo_trainer_extend_vision_model_kwargs(function)
    anchor = '                model_kwargs["attention_mask"] = attention_mask\n'
    return function.replace(
        anchor,
        anchor
        + "                _unsloth_dpo_set_token_types(self.model.config, model_kwargs, input_ids, loss_mask)\n",
        1,
    )


def dpo_trainer_compute_loss_liger(function_name, function):
    if function_name != "_compute_loss_liger":
        return function
    return _dpo_trainer_extend_vision_model_kwargs(function)


def dpo_trainer_data_collator_vision_keys(call_args, extra_args):
    if "data_collator" not in call_args:
        return ""

    _vision_keys = str(_DPO_VISION_KEYS)
    return (
        "from trl.trainer.dpo_trainer import DataCollatorForPreference\n"
        "if not hasattr(DataCollatorForPreference, '_unsloth_vision_keys_patch'):\n"
        "    _old_dpo_collator_torch_call = DataCollatorForPreference.torch_call\n"
        "\n"
        "    def _unsloth_dpo_torch_call(self, examples):\n"
        "        output = _old_dpo_collator_torch_call(self, examples)\n"
        "        import torch as _unsloth_torch\n"
        "        try:\n"
        "            from trl.trainer.utils import pad as _unsloth_trl_pad\n"
        "        except Exception:\n"
        "            _unsloth_trl_pad = None\n"
        "        if all('image_grid_thw' in example for example in examples):\n"
        # Concatenate patch rows (vision tower + image_grid_thw layout), never a (batch, patches, dim) block.
        "            _padded = output.get('pixel_values', None)\n"
        "            _rows = []\n"
        "            if isinstance(_padded, _unsloth_torch.Tensor) and _padded.dim() >= 2 and _padded.shape[0] == len(examples):\n"
        "                for _i, example in enumerate(examples):\n"
        "                    _pv = example['pixel_values']\n"
        "                    _probe = _unsloth_torch.as_tensor(_pv[:1])\n"
        "                    if (\n"
        "                        len(_pv) == 0 or _padded.dim() != _probe.dim() + 1 or _probe.dtype != _padded.dtype\n"
        "                        or len(_pv) > _padded.shape[1] or _probe.shape[1:] != _padded.shape[2:]\n"
        "                        or not _unsloth_torch.equal(_padded[_i, :1], _probe)\n"
        "                        or not _unsloth_torch.equal(_padded[_i, len(_pv) - 1:len(_pv)], _unsloth_torch.as_tensor(_pv[-1:]))\n"
        "                    ):\n"
        "                        _rows = []\n"
        "                        break\n"
        "                    _rows.append(_padded[_i, :len(_pv)])\n"
        "            if len(_rows) != len(examples):\n"
        "                _rows = [_unsloth_torch.as_tensor(example['pixel_values']) for example in examples]\n"
        "            output['pixel_values'] = _unsloth_torch.cat(_rows, dim=0)\n"
        "            del _padded, _rows\n"
        "            output['image_grid_thw'] = _unsloth_torch.cat(\n"
        "                [_unsloth_torch.as_tensor(example['image_grid_thw']).reshape(-1, 3) for example in examples], dim=0\n"
        "            )\n"
        "        for _k in " + _vision_keys + ":\n"
        "            if _k == 'image_grid_thw' or not all(_k in example for example in examples):\n"
        "                continue\n"
        "            _is_position_key = _k.endswith('position_ids')\n"
        "            _padding_value = -1 if _is_position_key else 0\n"
        "            _padding_side = 'right' if _is_position_key else 'left'\n"
        "            _values = [_unsloth_torch.as_tensor(example[_k]) for example in examples]\n"
        "            try:\n"
        "                if _unsloth_trl_pad is not None:\n"
        "                    output[_k] = _unsloth_trl_pad(_values, padding_value=_padding_value, padding_side=_padding_side)\n"
        "                else:\n"
        "                    from torch.nn.utils.rnn import pad_sequence as _unsloth_pad_sequence\n"
        "                    output[_k] = _unsloth_pad_sequence(_values, batch_first=True, padding_value=_padding_value)\n"
        "            except Exception:\n"
        "                from torch.nn.utils.rnn import pad_sequence as _unsloth_pad_sequence\n"
        "                output[_k] = _unsloth_pad_sequence(_values, batch_first=True, padding_value=_padding_value)\n"
        "        return output\n"
        "\n"
        "    DataCollatorForPreference.torch_call = _unsloth_dpo_torch_call\n"
        "    DataCollatorForPreference._unsloth_vision_keys_patch = True\n"
    )


def _unsloth_dpo_is_vision_model(
    model,
    processing_class,
    train_dataset = None,
):
    # TRL before 0.29 asks the model type alone, but a vision model can come with a plain tokenizer for text rows.
    from transformers.models.auto import modeling_auto

    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if not any(
        model_type in getattr(modeling_auto, names, {})
        for names in (
            "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES",
            "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES",
        )
    ):
        return False
    if (
        getattr(processing_class, "image_processor", None) is not None
        and getattr(processing_class, "tokenizer", None) is not None
    ):
        return True
    if train_dataset is not None:
        columns = getattr(train_dataset, "column_names", None) or next(iter(train_dataset), {})
        if "image" in columns or "images" in columns:
            raise ValueError(
                "Unsloth: the dataset has an `image` or `images` column, but the trainer got a plain tokenizer, so the "
                "model would not see the pictures. Pass the model's processor as `processing_class`, or remove the "
                "column to train on text only."
            )
    return False


def dpo_trainer_vision_model_detection(function_name, function):
    if function_name != "__init__":
        return function
    return re.sub(
        r"self\.is_vision_model = model\.config\.model_type in MODEL_FOR_(?:VISION_2_SEQ|IMAGE_TEXT_TO_TEXT)_MAPPING_NAMES\.keys\(\)",
        "self.is_vision_model = _unsloth_dpo_is_vision_model(model, processing_class, train_dataset)",
        function,
    )


def dpo_trainer_prepare_dataset(function_name, function):
    if function_name != "_prepare_dataset":
        return function

    legacy_call = "self.tokenize_row if not self.is_vision_model else self.process_row"
    if legacy_call not in function:
        return function

    function = function.replace(
        legacy_call,
        "self.tokenize_row if not self.is_vision_model else dpo_trainer_vision_process_row",
    )

    legacy_tokenize_block = (
        "            # Tokenize the dataset\n"
        "            if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`\n"
        '                map_kwargs["desc"] = f"Tokenizing {dataset_name} dataset"\n'
        "\n"
        "            dataset = dataset.map(\n"
        "                self.tokenize_row if not self.is_vision_model else dpo_trainer_vision_process_row,\n"
    )
    patched_tokenize_block = (
        "            # Tokenize the dataset\n"
        "            if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`\n"
        '                map_kwargs["desc"] = f"Tokenizing {dataset_name} dataset"\n'
        "            if self.is_vision_model:\n"
        '                map_kwargs.pop("num_proc", None)\n'
        "\n"
        "            dataset = dataset.map(\n"
        "                self.tokenize_row if not self.is_vision_model else dpo_trainer_vision_process_row,\n"
    )
    if legacy_tokenize_block in function:
        function = function.replace(legacy_tokenize_block, patched_tokenize_block, 1)
    return function


def _unsloth_dpo_reference_loadable(
    policy_sd,
    ref_sd,
    policy = None,
):
    # Equal tying: an untied policy loaded into a tied reference writes twice into one tensor.
    if policy_sd.keys() != ref_sd.keys():
        return False
    policy_first, ref_first = {}, {}
    params = None
    for key, value in policy_sd.items():
        ref = ref_sd[key]
        if type(ref) is not torch.Tensor or ref.is_meta:
            return False
        if type(value) is torch.Tensor:
            source = value.data_ptr()
        else:
            if policy is None or not hasattr(value, "device_mesh"):
                return False
            from torch.distributed.tensor import DTensor

            # _local_tensor, not to_local(): its view fails on some subclasses and hides Params4bit under grad.
            if (
                type(value) is not DTensor
                or type(getattr(value, "_local_tensor", None)) is not torch.Tensor
            ):
                return False
            if params is None:
                from unsloth.models import fsdp2_native, tp_native
                if not (
                    tp_native.is_tensor_parallel(policy) or fsdp2_native.is_native_fsdp2(policy)
                ):
                    return False
                params = dict(policy.named_parameters(remove_duplicate = False))
            if key not in params:
                return False
            # Empty local shards have a null data_ptr: detect ties by parameter identity.
            source = ("shard", id(params[key]))
        if value.shape != ref.shape or value.is_meta:
            return False
        if policy_first.setdefault(source, key) != ref_first.setdefault(ref.data_ptr(), key):
            return False
    return True


def _unsloth_sync_reference_rope(model, ref):
    """Share the policy's rotary modules and RoPE config: TRL's reload drops them, state dicts lack inv_freq."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    while hasattr(ref, "_orig_mod"):
        ref = ref._orig_mod

    def frequencies(module):
        return {
            k: v
            for k, v in getattr(module, "_buffers", {}).items()
            if "inv_freq" in k and v is not None
        }

    pairs, differs = [], False
    for name, module in model.named_modules(remove_duplicate = False):
        source = frequencies(module)
        if not source or not name or next(module.parameters(), None) is not None:
            continue
        try:
            target = ref.get_submodule(name)
        except AttributeError:
            continue
        current = frequencies(target)
        if not current or target is module:
            continue
        pairs.append(name)
        differs = (
            differs
            or type(module) is not type(target)
            or source.keys() != current.keys()
            or any(
                v.shape != current[k].shape
                or not torch.equal(v.detach().cpu(), current[k].detach().cpu())
                for k, v in source.items()
            )
        )
    configs = [(getattr(model, "config", None), getattr(ref, "config", None))]
    if all(hasattr(c, "get_text_config") for c in configs[0]):
        text = (configs[0][0].get_text_config(), configs[0][1].get_text_config())
        if text[0] is not configs[0][0]:
            configs.append(text)
    fields = (
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "max_position_embeddings",
        "original_max_position_embeddings",
    )
    changes = [
        (dst, field, getattr(src, field))
        for src, dst in configs
        if src is not None and dst is not None
        for field in fields
        if hasattr(src, field) and repr(getattr(src, field)) != repr(getattr(dst, field, None))
    ]
    if not pairs or not (differs or changes):
        return False
    import copy

    for name in pairs:
        parent, _, child = name.rpartition(".")
        setattr(ref.get_submodule(parent) if parent else ref, child, model.get_submodule(name))
    for dst, field, value in changes:
        try:
            setattr(dst, field, copy.deepcopy(value))
        except Exception:
            pass
    return True


def _unsloth_dpo_copy_policy_into_reference(
    ref_model,
    policy_sd,
    policy = None,
):
    # Recast first: load_state_dict would round FP32 norms into a BF16 reference; .data keeps ties.
    tensors = dict(ref_model.named_parameters(remove_duplicate = False))
    tensors.update(ref_model.named_buffers(remove_duplicate = False))
    layouts = None
    for key, value in policy_sd.items():
        tensor = tensors.get(key)
        if tensor is not None and tensor.dtype != value.dtype:
            tensor.data = tensor.data.to(value.dtype)
        if type(value) is not torch.Tensor:
            if layouts is None:
                from unsloth.models.tp_native import _full, _param_layouts
                layouts = _param_layouts(policy)
                params = dict(policy.named_parameters(remove_duplicate = False))
            param = params[key]
            local = value._local_tensor
            mesh_type = value.device_mesh.device_type
            if local.device.type == "cpu" and mesh_type != "cpu":
                # FSDP2 CPUOffloadPolicy keeps shards on the host; NCCL can only gather device tensors.
                device = torch.device(mesh_type, getattr(torch, mesh_type).current_device())
                value = type(value).from_local(
                    local.to(device),
                    value.device_mesh,
                    value.placements,
                    shape = value.shape,
                    stride = value.stride(),
                )
            tensor.detach().copy_(_full(value, param, layouts.get(id(param))))
            # Alias the reference's storage: this temporary state dict keeps no gathered weights.
            policy_sd[key] = tensor.detach()
    ref_model.load_state_dict(policy_sd)
    # Without the policy's bf16 autocast, the reference's FP32 norm outputs would reach BF16 projections.
    compute_dtype = getattr(type(policy), "_unsloth_autocast_dtype", None)
    if compute_dtype is not None and getattr(policy, "_unsloth_bf16_autocast_wrapped", False):
        try:
            from unsloth_zoo.training_utils import _wrap_forward_in_bf16_autocast
        except ImportError:
            return
        _wrap_forward_in_bf16_autocast(ref_model, compute_dtype)


def _unsloth_complete_reference_adapter(model):
    # PEFT gives "ref" per-expert Linears, not a stack, so copy the policy's stack slice by slice.
    if "ref" not in (getattr(model, "peft_config", None) or {}):
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith((".lora_A.default.weight_stack", ".lora_B.default.weight_stack")):
                owner = model.get_submodule(name.rsplit(".", 1)[0])
                projs = getattr(owner, "_unsloth_stack_projs", None)
                if projs is not None:
                    attr = name.rsplit(".", 3)[1]
                    for i, proj in enumerate(projs):
                        getattr(proj, attr)["ref"].weight.copy_(param[i])
                    continue
            if ".default." in name:
                model.get_parameter(name.replace(".default.", ".ref.")).copy_(param)
                continue
            # PEFT ParameterDict names end in ".default".
            if not name.endswith(".default"):
                continue
            try:
                ref = model.get_parameter(name[: -len("default")] + "ref")
            except AttributeError:
                continue
            if ref is not param and ref.shape == param.shape:
                ref.copy_(param)
    model._unsloth_trainer_ref = True


def _unsloth_drop_trainer_reference(model):
    # Their reference is the base model; a DPO / KTO copy would also enter the checkpoints and come back on resume.
    if getattr(model, "_unsloth_trainer_ref", False) and "ref" in model.peft_config:
        model.delete_adapter("ref")


def _adapter_owners(model):
    yield model
    yield model.base_model
    for module in model.modules():
        if isinstance(getattr(module, "adapter_layer_names", None), (tuple, list)):
            yield module


def _adapter_containers(model):
    """(owner, attribute, container) of what PEFT keys by adapter name; adapter_layer_names misses DoRA's variants."""
    for owner in _adapter_owners(model):
        # Skip the module's own tables: a submodule named "ref" looks like an adapter.
        fields = [(k, v) for k, v in vars(owner).items() if isinstance(v, (dict, set))]
        for name, value in fields:
            if name not in ("_modules", "_parameters", "_buffers"):
                yield owner, name, value
        for name, value in owner._modules.items():
            if hasattr(type(value), "keys"):
                yield owner, name, value


def _remember_model(model):
    """Returns what puts the adapters, requires_grad and training mode back. Local: no rank waits for another."""
    if not isinstance(model, torch.nn.Module):
        return lambda: None
    modes = [(module, module.training) for module in model.modules()]

    def restore_modes():
        for module, training in modes:
            module.training = training

    if not hasattr(model, "peft_config") or not hasattr(model, "delete_adapter"):
        return restore_modes
    kept = {
        (id(owner), name): None if isinstance(values, set) else values["ref"]
        for owner, name, values in _adapter_containers(model)
        if "ref" in values
    }
    fields = [
        (owner, name, vars(owner)[name])
        for owner in _adapter_owners(model)
        for name in ("active_adapter", "_active_adapter", "_disable_adapters")
        if name in vars(owner)
    ]
    for name in ("_unsloth_trainer_ref", "_unsloth_copied_ref"):
        fields.append((model, name, getattr(model, name, False)))
    grads = [(param, param.requires_grad) for param in model.parameters()]

    def restore():
        for owner, name, values in list(_adapter_containers(model)):
            if (id(owner), name) not in kept:
                if "ref" in values:
                    values.remove("ref") if isinstance(values, set) else values.__delitem__("ref")
            elif isinstance(values, set):
                values.add("ref")
            else:
                values["ref"] = kept[id(owner), name]
        for owner, name, value in fields:
            setattr(owner, name, value)
        for param, requires_grad in grads:
            if param.requires_grad != requires_grad:
                param.requires_grad_(requires_grad)
        restore_modes()

    return restore


def refused_trainer_leaves_model(drop = False):
    """For a trainer's __init__: if it raises, the model is as before. drop: GRPO / RLOO, which use no "ref"."""

    def decorate(init):
        place = list(inspect.signature(init).parameters).index("model") - 1

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            model = args[place] if len(args) > place else kwargs.get("model")
            restore = _remember_model(model)
            try:
                if drop:
                    _unsloth_drop_trainer_reference(model)
                init(self, *args, **kwargs)
            except BaseException:
                restore()
                raise

        return __init__

    return decorate


def preference_trainer_private_reference_scores(function_name, function):
    """Every rank reads the scores, so the first rank of each distinct cache path must write them, not just rank 0."""
    if function_name != "_precompute_ref_logps" or "Dataset.from_file(cache_file)" not in function:
        return function
    if "cache_file_name" not in function:  # TRL 1.6 - 1.8: the writer picks another private path
        path = "new_fingerprint=fingerprint, cache_file_name=cache_file,"
        function = function.replace("new_fingerprint=fingerprint,", path)
    return re.sub(
        r"(?m)^([ \t]*)if self\.accelerator\.is_main_process:(?=\s+def add_ref_logps\()",
        r"\1from accelerate.utils import gather_object\n"
        r"\1if gather_object([cache_file]).index(cache_file) == self.accelerator.process_index:",
        function,
    )


def preference_trainer_complete_reference_adapter(function_name, function):
    # DPO / KTO only: Unsloth's GRPO / RLOO drop TRL's "ref" adapter (the base model is their reference).
    if function_name != "__init__":
        return re.sub(
            r"(adapter_name\s*=\s*[\"']ref[\"'] if )(?=[\"']ref[\"'] in )",
            r'\1not getattr(self, "_unsloth_base_reference", False) and ',
            function,
        )
    if "_unsloth_complete_reference_adapter(model)" in function:
        return function
    return re.sub(
        r"(?m)^(?P<add>(?P<indent>[ \t]*)model\.add_adapter\(\s*[\"']ref[\"'][^\n]*\n)"
        r"(?P=indent)for name, param in model\.named_parameters\(\):\n"
        r"(?:(?P=indent)[ \t]+[^\n]*\n)*?"
        r"(?P=indent)[ \t]+ref_param\.data\.copy_\(param\.data\)[ \t]*\n",
        lambda m: m["add"] + m["indent"] + "_unsloth_complete_reference_adapter(model)\n",
        function,
        count = 1,
    )


def _unsloth_resize_reference_vocab(policy, ref_model, policy_sd, ref_sd):
    # TRL reloads the reference at the checkpoint's vocabulary size, but the policy's tables may have grown.
    if policy_sd.keys() != ref_sd.keys():
        return False
    mismatched = [
        key
        for key, value in policy_sd.items()
        if type(value) is torch.Tensor
        and type(ref_sd[key]) is torch.Tensor
        and value.shape != ref_sd[key].shape
    ]
    if not mismatched or not callable(getattr(ref_model, "resize_token_embeddings", None)):
        return False
    pairs = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        left = getattr(policy, getter, lambda: None)()
        right = getattr(ref_model, getter, lambda: None)()
        if left is None and right is None:
            continue
        if type(left) is not type(right) or getattr(left, "weight", None) is None:
            return False
        pairs.append((left.weight, right.weight))
        if getattr(left, "bias", None) is not None and getattr(right, "bias", None) is not None:
            pairs.append((left.bias, right.bias))
    allowed = {(a.data_ptr(), b.data_ptr()) for a, b in pairs}
    rows = {a.shape[0] for a, _ in pairs}
    for key in mismatched:
        src, dst = policy_sd[key], ref_sd[key]
        if (
            (src.data_ptr(), dst.data_ptr()) not in allowed
            or src.ndim != dst.ndim
            or src.shape[1:] != dst.shape[1:]
        ):
            return False
    if len(rows) != 1:
        return False
    # The policy overwrites every new row next: keep their random init off the training RNG.
    device = pairs[0][1].device
    with torch.random.fork_rng(devices = [device] if device.type == "cuda" else []):
        ref_model.resize_token_embeddings(rows.pop(), mean_resizing = False)
    return True


def dpo_trainer_reference_snapshot(function_name, function):
    if function_name != "__init__" or "_unsloth_dpo_model_is_instance" in function:
        return function
    # TRL reloads the checkpoint: copy the policy's weights. Not deepcopy: forward patches close over its modules.
    function, count = re.subn(
        r"(?m)^(?P<indent>[ \t]*)(?:ref_model_init_kwargs = [^\n]+\n"
        r"(?:(?P=indent)[^\n]*\n)*?"
        r"(?P=indent)self\.ref_model = create_model_from_path\(ref_model_path, \*\*ref_model_init_kwargs\)"
        r"|self\.ref_model = create_model_from_path\(get_config_model_id\(self\.model\.config\), \*\*model_init_kwargs\)"
        r"|self\.ref_model = architecture\.from_pretrained\(model_id, \*\*model_init_kwargs\))\n",
        lambda m: m[0]
        + textwrap.indent(
            "from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled\n"
            "if _unsloth_dpo_model_is_instance and not is_deepspeed_zero3_enabled():\n"
            "    _unsloth_sync_reference_rope(self.model, self.ref_model)\n"
            # Unbound calls: rl.py strips every literal `.state_dict()` (legacy vLLM weight loads).
            "    _unsloth_policy_sd = torch.nn.Module.state_dict(self.model)\n"
            "    _unsloth_resize_reference_vocab(self.model, self.ref_model, _unsloth_policy_sd, torch.nn.Module.state_dict(self.ref_model))\n"
            # Checked first: load_state_dict writes matching tensors before raising on the rest.
            "    if _unsloth_dpo_reference_loadable(_unsloth_policy_sd, torch.nn.Module.state_dict(self.ref_model), self.model):\n"
            "        _unsloth_dpo_copy_policy_into_reference(self.ref_model, _unsloth_policy_sd, self.model)\n"
            "    else:\n"
            # Aliased: a bare `import warnings` here would shadow TRL's module-level one in all of __init__.
            "        import warnings as _unsloth_warnings\n"
            "        _unsloth_warnings.warn(\n"
            '            "Unsloth: the in-memory policy\'s parameters do not match its checkpoint (resized, untied or "\n'
            '            "sharded), so the reference uses the checkpoint weights."\n'
            "        )\n"
            "    del _unsloth_policy_sd\n",
            m["indent"],
        ),
        function,
        count = 1,
    )
    if count:
        function = _insert_after_docstring(
            function, ["_unsloth_dpo_model_is_instance = not isinstance(model, str)"]
        )
    return function


for _preference_trainer in ("dpo_trainer", "kto_trainer", "grpo_trainer", "rloo_trainer"):
    RL_FUNCTIONS[_preference_trainer].append(dpo_trainer_reference_snapshot)
    RL_PRE_ITEMS[_preference_trainer].append(inspect.getsource(_unsloth_dpo_reference_loadable))
    RL_PRE_ITEMS[_preference_trainer].append(inspect.getsource(_unsloth_sync_reference_rope))
    RL_PRE_ITEMS[_preference_trainer].append(
        inspect.getsource(_unsloth_dpo_copy_policy_into_reference)
    )
    RL_PRE_ITEMS[_preference_trainer].append(inspect.getsource(_unsloth_resize_reference_vocab))
for _preference_trainer in ("dpo_trainer", "kto_trainer"):
    RL_FUNCTIONS[_preference_trainer].append(preference_trainer_complete_reference_adapter)
    RL_FUNCTIONS[_preference_trainer].append(preference_trainer_private_reference_scores)
    RL_PRE_ITEMS[_preference_trainer].append(inspect.getsource(_unsloth_complete_reference_adapter))
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_vision_model_detection)
RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(_unsloth_dpo_is_vision_model))
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_prepare_dataset)
RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(dpo_trainer_vision_process_row))
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_vision_signature_columns)
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_concatenated_inputs)
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_concatenated_forward)
RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(_unsloth_dpo_align_mm_token_type_ids))
RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(_unsloth_dpo_set_token_types))
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_compute_loss_liger)
RL_EXTRA_ARGS["dpo_trainer"].append(dpo_trainer_data_collator_vision_keys)


def _insert_after_docstring(function, lines):
    import ast

    try:
        node = ast.parse(textwrap.dedent(function)).body[0]
    except SyntaxError:
        return function
    if not isinstance(node, ast.FunctionDef) or not node.body:
        return function
    first = node.body[0]
    has_docstring = (
        isinstance(first, ast.Expr)
        and isinstance(getattr(first, "value", None), ast.Constant)
        and isinstance(first.value.value, str)
    )
    source_lines = function.split("\n")
    anchor = node.body[1] if has_docstring and len(node.body) > 1 else first
    indent = re.match(r"[ \t]*", source_lines[anchor.lineno - 1]).group(0)
    insert_at = first.end_lineno if has_docstring else first.lineno - 1
    block = [indent + line for line in lines]
    return "\n".join(source_lines[:insert_at] + block + source_lines[insert_at:])


def _fused_preference_dispatch(function_name, function, call, signature):
    if function_name != "concatenated_forward" or signature not in function:
        return function
    if os.environ.get("UNSLOTH_FUSED_PREFERENCE_LOSS", "0") != "1":
        return function
    if "_unsloth_fused_output" in function:
        return function
    return _insert_after_docstring(
        function,
        [
            "from unsloth.models.dpo import " + call.split("(")[0],
            "_unsloth_fused_output = " + call,
            "if _unsloth_fused_output is not None:",
            "    return _unsloth_fused_output",
        ],
    )


def dpo_trainer_fused_preference_forward(function_name, function):
    return _fused_preference_dispatch(
        function_name,
        function,
        "unsloth_fused_dpo_concatenated_forward(self, model, batch, is_ref_model)",
        "is_ref_model",
    )


def orpo_trainer_fused_preference_forward(function_name, function):
    return _fused_preference_dispatch(
        function_name,
        function,
        'unsloth_fused_orpo_concatenated_forward(self, model, batch, method = "orpo")',
        "batch",
    )


def cpo_trainer_fused_preference_forward(function_name, function):
    return _fused_preference_dispatch(
        function_name,
        function,
        'unsloth_fused_orpo_concatenated_forward(self, model, batch, method = "cpo")',
        "batch",
    )


# The replacement reproduces exactly these metric keys; any other source keeps TRL's function.
_DPO_V1_METRIC_KEYS = frozenset(
    (
        "aux_loss",
        "entropy",
        "num_tokens",
        "logits/chosen",
        "logits/rejected",
        "mean_token_accuracy",
        "rewards/chosen",
        "rewards/rejected",
        "rewards/accuracies",
        "rewards/margins",
        "logps/chosen",
        "logps/rejected",
    )
)
# Each entry: the spellings (whitespace-insensitive) one of which must appear.
_DPO_V1_SOURCE_MARKERS = (
    (
        "per_token_logps = selective_log_softmax(shift_logits, shift_labels)",
        "per_token_logps, per_token_entropies = selective_log_softmax_and_entropy( shift_logits, shift_labels,",
    ),
    (
        "ref_per_token_logps = selective_log_softmax(ref_shift_logits, shift_labels)",
        "ref_per_token_logps = selective_log_softmax( ref_shift_logits, shift_labels, row_mask=shift_completion_mask )",
    ),
    (
        "per_token_entropy = entropy_from_logits(shift_logits.detach())",
        "per_token_entropy = per_token_entropies",
    ),
    ("predictions = chosen_logits.argmax(dim=-1)",),
)
# Sources the replacement does not reproduce.
_DPO_V1_DECLINE_MARKERS = ("self._truncate_inputs(", "fused_lm_head=True")
# TRL < 1.10 drops the constants of the forward_kl / js f-divergence scores.
_DPO_V1_FDIV_SCORES_MARKER = "chosen_scores = 1 - torch.exp(-chosen_logratios)"
_DPO_V1_FDIV_LEGACY_MARKER = "chosen_scores = -torch.exp(-chosen_logratios)"
# TRL < 1.3 logs the entropy as a mean of the masked per-token entropies.
_DPO_V1_ENTROPY_MEAN_MARKER = "entropy = per_token_entropy[shift_completion_mask.bool()].mean()"


def _dpo_v1_semantics(function):
    """TRL-release differences the fused _compute_loss must follow; None when the source is not reproducible."""
    flat = " ".join(function.split())
    if any(marker in flat for marker in _DPO_V1_DECLINE_MARKERS):
        return None
    for spellings in _DPO_V1_SOURCE_MARKERS:
        if not any(" ".join(spelling.split()) in flat for spelling in spellings):
            return None
    if _DPO_V1_FDIV_SCORES_MARKER in flat:
        legacy_fdiv = False
    elif _DPO_V1_FDIV_LEGACY_MARKER in flat:
        legacy_fdiv = True
    else:
        return None
    return {
        "legacy_fdiv": legacy_fdiv,
        "entropy_mean": _DPO_V1_ENTROPY_MEAN_MARKER in flat,
        "tp_size": "// self._tp_size" in flat,
    }


def dpo_trainer_fused_preference_compute_loss(function_name, function):
    if function_name != "_compute_loss":
        return function
    if os.environ.get("UNSLOTH_FUSED_PREFERENCE_LOSS", "0") != "1":
        return function
    if "_unsloth_fused_output" in function:
        return function
    if not re.search(r"def _compute_loss\(self, model, inputs, return_outputs\)", function):
        return function
    semantics = _dpo_v1_semantics(function)
    if semantics is None:
        return function
    keys = set(re.findall(r'self\._metrics\[mode\]\["([^"]+)"\]', function))
    if not keys or not keys.issubset(_DPO_V1_METRIC_KEYS):
        return function
    return _insert_after_docstring(
        function,
        [
            "from unsloth.models.dpo import unsloth_fused_dpo_compute_loss_v1",
            "_unsloth_fused_output = unsloth_fused_dpo_compute_loss_v1("
            f"self, model, inputs, return_outputs, trl_semantics = {semantics!r})",
            "if _unsloth_fused_output is not None:",
            "    return _unsloth_fused_output",
        ],
    )


RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_fused_preference_forward)
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_fused_preference_compute_loss)
RL_FUNCTIONS["orpo_trainer"].append(orpo_trainer_fused_preference_forward)
RL_FUNCTIONS["cpo_trainer"].append(cpo_trainer_fused_preference_forward)


# Unsloth's training forward drops the 2D mask, so right-align Online DPO rows before scoring.
_ONLINE_DPO_MODEL_CALL = re.compile(
    r"^(?P<indent>[ \t]*)output = model\(prompt_completion_ids, "
    r"(?P<kwargs>attention_mask=prompt_completion_mask|\*\*model_kwargs)\)[ \t]*$",
    flags = re.MULTILINE,
)
# TRL 0.18-0.19 slice from `prompt_ids.size(1) - 1`, TRL 0.20+ name it start_idx.
_ONLINE_DPO_LOGITS_SLICE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<line>logits = output\.logits\[:, "
    r"(?P<start>start_idx|prompt_ids\.size\(1\) - 1) ?: ?(?:end_idx|-1)\])[ \t]*$",
    flags = re.MULTILINE,
)


def online_dpo_trainer__forward(function_name, function):
    if function_name != "_forward" or "_unsloth_left_pad" in function:
        return function
    call = _ONLINE_DPO_MODEL_CALL.search(function)
    logits_slice = _ONLINE_DPO_LOGITS_SLICE.search(function)
    if call is None or logits_slice is None:
        _warn_once(
            "online_dpo_trainer._forward",
            "Unsloth: Online DPO's _forward changed upstream, so left-padded prompts are scored "
            "without right-aligning them. Please file a bug report.",
        )
        return function
    i = call.group("indent")
    # Vision rows keep TRL's layout: image tokens are placed by position.
    has_vision = call.group("kwargs") == "**model_kwargs"
    pack = (
        f"{i}_unsloth_left_pad = None\n"
        f"{i}if {'not vision_inputs' if has_vision else 'True'}:\n"
        f"{i}    _unsloth_left_pad = (prompt_mask == 0).sum(dim = 1)\n"
        f"{i}    _unsloth_order = torch.argsort(prompt_completion_mask != 0, dim = 1, descending = True, stable = True)\n"
        f"{i}    prompt_completion_ids = prompt_completion_ids.gather(1, _unsloth_order)\n"
        f"{i}    prompt_completion_mask = prompt_completion_mask.gather(1, _unsloth_order)\n"
        + (
            f'{i}    model_kwargs["attention_mask"] = prompt_completion_mask\n'
            if has_vision
            else ""
        )
        + call.group(0)
    )
    j = logits_slice.group("indent")
    gather = (
        f"{j}if _unsloth_left_pad is not None:\n"
        f"{j}    _unsloth_index = ({logits_slice.group('start')} - _unsloth_left_pad).unsqueeze(1) + torch.arange(\n"
        f"{j}        completion_ids.size(1), device = completion_ids.device\n"
        f"{j}    ).unsqueeze(0)\n"
        f"{j}    _unsloth_index = _unsloth_index.clamp(0, output.logits.size(1) - 1)\n"
        # index_select, as advanced indexing is slower and take_along_dim keeps a [B, C, V] int64 index.
        f"{j}    _unsloth_rows, _unsloth_len = output.logits.shape[:2]\n"
        f"{j}    _unsloth_index = _unsloth_index + _unsloth_len * torch.arange(\n"
        f"{j}        _unsloth_rows, device = _unsloth_index.device\n"
        f"{j}    ).unsqueeze(1)\n"
        f"{j}    logits = output.logits.reshape(_unsloth_rows * _unsloth_len, -1).index_select(\n"
        f"{j}        0, _unsloth_index.reshape(-1)\n"
        f"{j}    ).view(_unsloth_rows, -1, output.logits.size(-1))\n"
        # Drop [B, L, V] before log_softmax, else the copy above raises peak memory.
        f"{j}    output = None\n"
        f"{j}else:\n"
        f"{j}    {logits_slice.group('line')}"
    )
    function = function[: logits_slice.start()] + gather + function[logits_slice.end() :]
    return function[: call.start()] + pack + function[call.end() :]


RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer__forward)


# Unsloth generates without checkpointing, so keep the cache. This env variable is read once, at import.
_EXPERIMENTAL_FAST_GENERATE = os.environ.get("UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE", "1") != "0"
_GC_GATED_USE_CACHE = re.compile(
    r"(?P<key>[\"']use_cache[\"']\s*:\s*|use_cache\s*=\s*)"
    r"(?:True if not (?:self\.)?args\.gradient_checkpointing else False"
    r"|False if (?:self\.)?args\.gradient_checkpointing else True)"
)


def rl_generation_config_use_cache(function_name, function):
    if function_name != "__init__" or "gradient_checkpointing" not in function:
        return function
    return _GC_GATED_USE_CACHE.sub(
        lambda m: m.group("key")
        + "(_EXPERIMENTAL_FAST_GENERATE or not args.gradient_checkpointing)",
        function,
    )


RL_FUNCTIONS["online_dpo_trainer"].append(rl_generation_config_use_cache)
RL_FUNCTIONS["gkd_trainer"].append(rl_generation_config_use_cache)
for _rollout_trainer in ("online_dpo_trainer", "gkd_trainer"):
    RL_PRE_ITEMS[_rollout_trainer].append(
        "from unsloth.models.rl_replacements import _EXPERIMENTAL_FAST_GENERATE"
    )


def _unsloth_online_dpo_mm_types(self, model, prompt_ids, completion_ids, vision_inputs):
    """Transformers 5.x M-RoPE models refuse image_grid_thw without mm_token_type_ids, which TRL < 1.17 omits."""
    if not isinstance(vision_inputs, dict) or "mm_token_type_ids" in vision_inputs:
        return None
    if vision_inputs.get("image_grid_thw") is None and vision_inputs.get("video_grid_thw") is None:
        return None
    base = model
    try:
        base = self.accelerator.unwrap_model(model)
    except Exception:
        pass
    get_base_model = getattr(base, "get_base_model", None)
    if callable(get_base_model):
        try:
            base = get_base_model()
        except Exception:
            pass
    try:
        if "mm_token_type_ids" not in inspect.signature(type(base).forward).parameters:
            return None
    except (TypeError, ValueError):
        return None
    prompt_types = _unsloth_fix_mm_token_type_ids(
        getattr(self, "processing_class", None), prompt_ids, None
    )
    if not isinstance(prompt_types, torch.Tensor) or prompt_types.shape != prompt_ids.shape:
        return None
    return torch.cat([prompt_types, prompt_types.new_zeros(completion_ids.shape)], dim = 1)


_ONLINE_DPO_VISION_CALL = re.compile(
    r"^(?P<indent>[ \t]*)output = model\(prompt_completion_ids, \*\*model_kwargs\)[ \t]*$",
    flags = re.MULTILINE,
)


def online_dpo_trainer__forward_mm_token_type_ids(function_name, function):
    """Pass mm_token_type_ids, which TRL < 1.17 omits and transformers 5.x M-RoPE models require."""
    if function_name != "_forward" or "_unsloth_online_dpo_mm_types" in function:
        return function
    if "vision_inputs" not in function:
        return function  # TRL without vision Online DPO
    calls = list(_ONLINE_DPO_VISION_CALL.finditer(function))
    if len(calls) != 1:
        return function
    i = calls[0].group("indent")
    block = (
        f'{i}if vision_inputs is not None and "mm_token_type_ids" not in model_kwargs:\n'
        f"{i}    _unsloth_mm_token_type_ids = _unsloth_online_dpo_mm_types(\n"
        f"{i}        self, model, prompt_ids, completion_ids, vision_inputs\n"
        f"{i}    )\n"
        f"{i}    if _unsloth_mm_token_type_ids is not None:\n"
        f'{i}        model_kwargs["mm_token_type_ids"] = _unsloth_mm_token_type_ids\n'
    )
    return function[: calls[0].start()] + block + function[calls[0].start() :]


RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer__forward_mm_token_type_ids)
for _online_dpo_mm_item in (
    _unsloth_get_mm_token_id,
    _unsloth_fix_mm_token_type_ids,
    _unsloth_online_dpo_mm_types,
):
    RL_PRE_ITEMS["online_dpo_trainer"].append(inspect.getsource(_online_dpo_mm_item))


_WRAPPED_PACKING_SETUP = (
    "    import inspect as _inspect\n"
    "    try:\n"
    '        _unsloth_pack_has_strategy = "strategy" in _inspect.signature(pack_dataset).parameters\n'
    "    except Exception:\n"
    "        _unsloth_pack_has_strategy = True\n"
    "    _unsloth_wrapped_packing = packing and (\n"
    # bfd_split and its TRL 0.29 name bfd-requeue split overflow into later rows, so early truncation drops it.
    '        getattr(args, "packing_strategy", None) in ("wrapped", "bfd_split", "bfd-requeue")\n'
    "        or not _unsloth_pack_has_strategy\n"
    "    )\n"
)

_WARNED_MISSING_ANCHORS = set()


def _warn_once(where, message):
    if where in _WARNED_MISSING_ANCHORS:
        return
    _WARNED_MISSING_ANCHORS.add(where)
    logger.warning(message)


def _comment_tolerant_anchor(old):
    """`old` as a regex that still matches once a line grows a trailing comment.

    A literal anchor stops matching the moment the Zoo appends a comment to one of
    its lines, and this repo edits comments in bulk: unsloth_zoo #1192 put a
    `# noqa: F821` on the `pack_dataset(` call while building a lint gate, which
    was enough to drop the whole patched SFT trainer. Nothing about the code
    changed, so nothing about the match should have.

    Every line is allowed an optional trailing comment, including lines that
    already carry one, so a comment being added, reworded or removed upstream is
    drift this survives.
    """
    return re.compile(
        "\n".join(re.escape(line.rstrip()) + r"[ \t]*(?:\#[^\n]*)?" for line in old.split("\n"))
    )


def _require_replace(
    function,
    old,
    new,
    *,
    count = 1,
    required = True,
    where = "",
):
    """str.replace that raises (required) or warns once (optional) when the anchor is missing."""
    if old in function:
        return function.replace(old, new, count)

    function, applied = _comment_tolerant_anchor(old).subn(
        lambda _match: new,
        function,
        count = count,
    )
    if applied:
        return function

    detail = f" ({where})" if where else ""
    if required:
        raise RuntimeError(
            f"Unsloth: source anchor not found{detail}; the patched function is out "
            "of sync with this TRL / unsloth_zoo version. Please file a bug report."
        )
    _warn_once(
        where,
        f"Unsloth: skipped an optional source edit{detail} (anchor not found).",
    )
    return function


# Fallback anchor: the line every unsloth_zoo sft_prepare_dataset ends its worker count on.
_ZOO_MAP_NUM_PROC_ASSIGNMENT = re.compile(
    r"^(?P<indent>[ \t]*)map_kwargs\[\"num_proc\"\][ \t]*=[ \t]*[^\n]+$",
    flags = re.MULTILINE,
)

# rl.py hands TRL >= 1.0.0 a None max_length, so normalise it or nothing truncates.
_ZOO_MAX_LENGTH_SEED = re.compile(
    r"^(?P<indent>[ \t]*)max_seq_length[ \t]*=[ \t]*getattr\(args,[ \t]*[\"']max_length[\"'],[ \t]*0\)[ \t]*$",
    flags = re.MULTILINE,
)


def _same_source(text):
    """Normalise quote style, so a Zoo already carrying the replacement in single quotes still matches."""
    return text.replace("'", '"')


def _replace_or_fallback(
    function,
    old,
    new,
    *,
    fallback_pattern,
    fallback_new,
    where = "",
    required = False,
    consequence = "",
):
    """Try the wide anchor, then `fallback_pattern`; `fallback_new` is an re.sub template."""
    # Must run first: `old` can be a prefix of `new`, so replacing again would append a second `or 0`.
    if _same_source(new) in _same_source(function):
        return function
    if old in function:
        return function.replace(old, new, 1)

    function, applied = fallback_pattern.subn(fallback_new, function)
    if applied:
        _warn_once(
            where,
            f"Unsloth: the source block for {where} moved in this unsloth_zoo; "
            "applied the narrower anchor instead. Please file a bug report.",
        )
        return function

    if required:
        raise RuntimeError(
            f"Unsloth: failed to apply a required source edit ({where}) "
            f"(anchor not found){consequence}; please file a bug report."
        )
    _warn_once(
        where,
        f"Unsloth: skipped an optional source edit ({where}) (anchor not found); "
        "dataset tokenization may fork a worker process this host asked it not "
        "to. Please file a bug report.",
    )
    return function


def sft_trainer_prepare_dataset(function_name, function):
    if function_name != "_prepare_non_packed_dataloader" and function_name != "_prepare_dataset":
        return function

    fast_sft_prepare_dataset = RL_REPLACEMENTS.get("sft_prepare_dataset", None)
    if fast_sft_prepare_dataset is not None:
        params = inspect.signature(fast_sft_prepare_dataset).parameters.keys()
        params = ".*?".join(params)
        matched = re.match(
            r"[\s]{0,}def _prepare_dataset\(.*?" + params + r".*?\)",
            function,
            flags = re.MULTILINE | re.DOTALL,
        )
        if matched:
            function = inspect.getsource(fast_sft_prepare_dataset)
            # Anchor on the signature, which always exists; a newer Zoo may move the license comment.
            function, _n_setup = re.subn(
                r"(def sft_prepare_dataset\s*\(.*?\)\s*(?:->[^:\n]*)?:[ \t]*\n)",
                lambda match: match.group(1) + _WRAPPED_PACKING_SETUP,
                function,
                count = 1,
                flags = re.DOTALL,
            )
            if _n_setup != 1:
                raise RuntimeError(
                    "Unsloth: failed to install wrapped-packing support into "
                    "sft_prepare_dataset (signature not found); please file a bug report."
                )
            function = _replace_or_fallback(
                function,
                '    max_seq_length = getattr(args, "max_length", 0)',
                '    max_seq_length = getattr(args, "max_length", 0) or 0',
                fallback_pattern = _ZOO_MAX_LENGTH_SEED,
                fallback_new = r'\g<indent>max_seq_length = getattr(args, "max_length", 0) or 0',
                where = "sft_prepare_dataset max_length seed",
                # The generated trainer clears args.max_length for padding-free, so an unrewritten seed reads None, not 0.
                required = True,
                consequence = ", so `max_length` would not be enforced for raw "
                "datasets under padding-free batching",
            )
            function = _require_replace(
                function,
                "truncation = do_truncation,",
                "truncation = do_truncation and not _unsloth_wrapped_packing,",
                where = "sft_prepare_dataset truncation flag",
            )
            function = _require_replace(
                function,
                "if do_truncation and max_seq_length > 0:",
                "if do_truncation and not _unsloth_wrapped_packing and max_seq_length > 0:",
                where = "sft_prepare_dataset truncation guard",
            )
            # pack_dataset may be non-introspectable, so reuse the guarded _unsloth_pack_has_strategy.
            function = _require_replace(
                function,
                """dataset = pack_dataset(
            dataset.select_columns(used_column_names),
            max_seq_length,
            getattr(args, "packing_strategy", "bfd"),
            map_kwargs,
        )""",
                """_pack_kwargs = {"map_kwargs": map_kwargs}
        if _unsloth_pack_has_strategy:
            _pack_kwargs["strategy"] = getattr(args, "packing_strategy", "bfd")
        dataset = pack_dataset(
            dataset.select_columns(used_column_names),
            max_seq_length,
            **_pack_kwargs,
        )""",
                where = "sft_prepare_dataset pack_dataset call",
            )
            # The Zoo copy checks stdlib multiprocessing's start method, but the datasets library uses multiprocess's.
            function = _replace_or_fallback(
                function,
                """if not isinstance(dataset, IterableDataset):
            import multiprocessing as _mp
            dataset_num_proc = getattr(args, "dataset_num_proc", None)
            if dataset_num_proc is None:
                if _mp.get_start_method() != 'fork':
                    dataset_num_proc = None
                else:
                    import psutil
                    dataset_num_proc = min(max((psutil.cpu_count() or 1)+4, 2), 64)
                    memory_gb_left = psutil.virtual_memory().available / (1024**3)
                    if memory_gb_left <= 2:
                        dataset_num_proc = 1
                    else:
                        dataset_num_proc = min(dataset_num_proc, int(memory_gb_left))
            map_kwargs["num_proc"] = dataset_num_proc""",
                """if not isinstance(dataset, IterableDataset):
            try:
                from unsloth_zoo.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc
            except ImportError:
                from unsloth.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc
            map_kwargs["num_proc"] = _unsloth_get_dataset_num_proc(
                getattr(args, "dataset_num_proc", None)
            )""",
                # The config encodes serial as 1, which an un-rewritten Zoo would hand to Dataset.map unchanged.
                fallback_pattern = _ZOO_MAP_NUM_PROC_ASSIGNMENT,
                fallback_new = r"""\g<indent>try:
\g<indent>    from unsloth_zoo.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc
\g<indent>except ImportError:
\g<indent>    from unsloth.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc
\g<indent>map_kwargs["num_proc"] = _unsloth_get_dataset_num_proc(
\g<indent>    getattr(args, "dataset_num_proc", None)
\g<indent>)""",
                where = "sft_prepare_dataset dataset_num_proc selection",
            )
            # datasets reports "subprocesses has abruptly died"; add the worker count, start method and memory.
            function = _require_replace(
                function,
                """            with _w.catch_warnings():
                _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")""",
                """            try:
                from unsloth_zoo.dataset_num_proc import map_failure_diagnostics as _unsloth_map_diagnostics
            except ImportError:
                from unsloth.dataset_num_proc import map_failure_diagnostics as _unsloth_map_diagnostics
            with _w.catch_warnings(), _unsloth_map_diagnostics(map_kwargs.get("num_proc")):
                _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")""",
                count = 2,
                where = "sft_prepare_dataset tokenizing map() calls",
                # Not required: a missing diagnostic must not fail a run when a Zoo release moves its anchor.
                required = False,
            )
            function = function.split("\n")
            function = "\n".join(" " * 4 + x for x in function)
            function = function.replace("def sft_prepare_dataset", "def _prepare_dataset")
            return function

    check_text = (
        "if 'skip_prepare_dataset' in locals() and skip_prepare_dataset:\n"
        "    return dataset\n"
        "if 'tokenizer'          not in locals(): tokenizer = processing_class\n"
        "if 'formatting_func'    not in locals(): raise RuntimeError('Unsloth: Please file a bug report - `formatting_func` does not exist!')\n"
        "if 'dataset_text_field' not in locals() and 'args' in locals(): dataset_text_field = args.dataset_text_field\n"
        "if 'dataset_text_field' not in locals(): dataset_text_field = None\n"
        "if formatting_func is None and dataset_text_field is None and 'prompt' in dataset[0] and 'completion' in dataset[0]:\n"
        "    test_text = (dataset[0]['prompt'] + dataset[0]['completion']) if (isinstance(dataset[0]['prompt'], str) and isinstance(dataset[0]['completion'], str)) else None\n"
        "elif formatting_func is None and dataset_text_field is not None:\n"
        "    test_text = dataset[0][dataset_text_field]\n"
        "elif formatting_func is not None:\n"
        "    test_text = formatting_func(dataset[0])[0]\n"
        "else:\n"
        "    test_text = None\n"
        "chat_template = getattr(tokenizer, 'chat_template', None)\n"
        "chat_template = '' if chat_template is None else chat_template\n"
        "has_bos_token_already = ((test_text is not None and test_text.startswith(tokenizer.bos_token)) or tokenizer.bos_token in chat_template) "
        "if getattr(tokenizer, 'bos_token', None) is not None else False\n"
        "if 'add_special_tokens' not in locals() and has_bos_token_already:\n"
        "    from functools import partial\n"
        "    tokenizer_call = tokenizer.__call__\n"
        "    tokenizer.__call__ = partial(tokenizer_call, add_special_tokens = False)\n"
        "    processing_class = tokenizer\n"
        "else:\n"
        "    tokenizer_call = None\n"
        "    add_special_tokens = False if has_bos_token_already else locals().get('add_special_tokens', False)\n"
    )

    check_text = check_text.split("\n")
    check_text = "\n".join(" " * 8 + x for x in check_text)
    check_text = check_text.rstrip() + "\n"

    replacer = re.findall(
        r"def " + function_name + r"\(.*?\).*?\:\n",
        function,
        flags = re.MULTILINE | re.DOTALL,
    )
    if len(replacer) != 0:
        replacer = replacer[0]
        function = function.replace(replacer, replacer + check_text)

    return_state = "if tokenizer_call is not None: tokenizer.__call__ = tokenizer_call\n"
    function = re.sub(
        r"\n([ ]{4,})(return .*?[\s]{0,})$",
        rf"\1{return_state}\1\2",
        function,
    )
    return function


RL_FUNCTIONS["sft_trainer"].append(sft_trainer_prepare_dataset)


def sft_trainer_compute_loss(function_name, function):
    if function_name != "compute_loss" or "_unsloth_trl_compute_loss" in function:
        return function

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        # TRL >= 1.18 requests router logits per forward, not via config; do the same so aux_loss is kept.
        if getattr(self, "aux_loss_enabled", False):
            inputs = {**inputs, "output_router_logits": True}
        # TRL >= 1.15 computes DFT only in compute_loss; label smoothing must not opt dft out.
        if getattr(self.args, "loss_type", None) == "dft" and self.compute_loss_func is None:
            import trl.trainer.utils as _trl_utils
            if hasattr(_trl_utils, "add_fused_lm_head"):
                # TRL's fused head projects with lm_head.weight directly, skipping QAT fake quantization.
                try:
                    head = model.get_output_embeddings()
                except Exception:
                    head = None
                try:
                    from unsloth.models.llama import lm_head_needs_forward as _needs_forward
                except Exception:
                    _needs_forward = lambda module: False
                if head is not None and (
                    _needs_forward(head)
                    or any(
                        getattr(m, "activation_fake_quantizer", None) is not None
                        or getattr(m, "weight_fake_quantizer", None) is not None
                        for m in head.modules()
                    )
                ):
                    raise NotImplementedError(
                        "Unsloth: loss_type = 'dft' runs on TRL's fused LM head, which skips the QAT fake "
                        "quantization of lm_head. Leave lm_head out of QAT or use loss_type = 'nll'."
                    )
                inputs = {**inputs, "use_cache": False}
                outputs = model(**inputs, fused_lm_head = True)
                if getattr(outputs, "log_probs", None) is None:
                    raise RuntimeError(
                        "Unsloth: loss_type = 'dft' needs TRL's fused LM head, but the model returned no "
                        "per-token log-probabilities. Use loss_type = 'nll'."
                    )
                per_token_loss = -outputs.log_probs * outputs.log_probs.exp().detach()
                # Trainer divides by gradient accumulation itself when the model does not take num_items_in_batch.
                if not getattr(self, "model_accepts_loss_kwargs", True):
                    num_items_in_batch = None
                num_tokens = (
                    outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
                )
                loss = per_token_loss.sum() / torch.as_tensor(num_tokens).clamp(min = 1)
                if self.args.average_tokens_across_devices and num_items_in_batch is not None:
                    from unsloth.models._utils import counted_processes
                    loss = loss * counted_processes(self)
                aux_loss = getattr(outputs, "aux_loss", None)
                if getattr(self, "aux_loss_enabled", False) and aux_loss is not None:
                    # Eval accumulates nothing, and Trainer sets the attribute only inside the training loop (#2464).
                    steps = (
                        self.current_gradient_accumulation_steps
                        if num_items_in_batch is not None and getattr(model, "training", True)
                        else 1
                    )
                    loss = loss + self.router_aux_loss_coef * aux_loss / steps
                # Unsloth's prediction_step sets UNSLOTH_RETURN_LOGITS=1 only when it keeps the logits (#1801).
                if return_outputs and os.environ.get("UNSLOTH_RETURN_LOGITS", "0") == "1":
                    # prediction_step / compute_metrics read logits, which the fused head never builds.
                    with torch.no_grad():
                        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
                return (loss, outputs) if return_outputs else loss
        # MoE VLMs read the coefficient from config.text_config; set it for this forward only, so it is never saved.
        _aux_coef = getattr(self, "router_aux_loss_coef", None)
        _aux_restore = []
        if _aux_coef is not None and hasattr(model, "modules"):
            _aux_configs = getattr(self, "_unsloth_aux_coef_configs", None)
            if _aux_configs is None or _aux_configs[0] is not model:
                _seen = {}
                for _module in model.modules():
                    _config = getattr(_module, "config", None)
                    if hasattr(_config, "get_text_config"):
                        _text_config = _config.get_text_config()
                        if hasattr(_text_config, "router_aux_loss_coef"):
                            _seen[id(_text_config)] = _text_config
                _aux_configs = (model, list(_seen.values()))
                self._unsloth_aux_coef_configs = _aux_configs
            for _text_config in _aux_configs[1]:
                if _text_config.router_aux_loss_coef != _aux_coef:
                    _aux_restore.append((_text_config, _text_config.router_aux_loss_coef))
                    _text_config.router_aux_loss_coef = _aux_coef
        _parent_compute_loss = super().compute_loss
        try:
            # With label_smoothing_factor, use the fused CE with smoothing: LabelSmoother would need the full logits.
            from unsloth.models.fused_label_smoothing import (
                fused_label_smoothing_compute_loss as _fused_label_smoothing,
            )
            outputs = _fused_label_smoothing(
                self,
                model,
                inputs,
                return_outputs,
                num_items_in_batch,
                lambda: _parent_compute_loss(
                    model,
                    inputs,
                    return_outputs = return_outputs,
                    num_items_in_batch = num_items_in_batch,
                ),
            )
        finally:
            for _text_config, _old_coef in _aux_restore:
                _text_config.router_aux_loss_coef = _old_coef
        return outputs

    function = inspect.getsource(compute_loss)
    return function


RL_FUNCTIONS["sft_trainer"].append(sft_trainer_compute_loss)


# TRL >= 1.15 prediction_step skips super(): metrics got EmptyLogits, eval loss stayed attached (trl#8246).
def sft_trainer_prediction_step(function_name, function):
    if function_name != "prediction_step" or "super().prediction_step" in function:
        return function

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys = None,
    ):
        # With label_names = [] Unsloth's step would take its unlabelled branch and read inputs["prompt"].
        label_names = getattr(self, "label_names", None)
        relabel = (
            label_names is not None and len(label_names) == 0 and inputs.get("labels") is not None
        )
        if relabel:
            self.label_names = ["labels"]
        # TRL's step returned outputs.logits only; Unsloth's keeps every non-loss field (aux_loss, router_logits).
        captured = []
        had_own = "compute_loss" in self.__dict__
        compute_loss = self.compute_loss

        def capture_compute_loss(*args, **kwargs):
            result = compute_loss(*args, **kwargs)
            if kwargs.get("return_outputs") and isinstance(result, tuple) and len(result) == 2:
                outputs = result[1]
                if isinstance(outputs, dict):
                    captured.append(outputs.get("logits"))
                else:
                    captured.append(getattr(outputs, "logits", None))
            return result

        if not prediction_loss_only:
            self.compute_loss = capture_compute_loss
        try:
            loss, logits, labels = super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys = ignore_keys
            )
        finally:
            if relabel:
                self.label_names = label_names
            if not prediction_loss_only:
                if had_own:
                    self.compute_loss = compute_loss
                else:
                    del self.compute_loss
        if captured and captured[-1] is not None:
            logits = captured[-1].detach()
        return loss, logits, labels

    return inspect.getsource(prediction_step)


RL_FUNCTIONS["sft_trainer"].append(sft_trainer_prediction_step)


# With a multimodal processor, tokenize ORPO/CPO rows through its text tokenizer (#4952).
def orpo_trainer_text_tokenizer(function_name, function):
    if function_name == "build_tokenized_answer":
        function = re.sub(
            r"(?m)^([ \t]*)full_tokenized = self\.processing_class\(prompt \+ answer, add_special_tokens=False\)\n"
            r'\1prompt_input_ids = self\.processing_class\(prompt, add_special_tokens=False\)\["input_ids"\]\n',
            r'\1tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)'
            "\n"
            r"\1full_tokenized = tokenizer(prompt + answer, add_special_tokens=False)"
            "\n"
            r'\1prompt_input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]'
            "\n",
            function,
            count = 1,
        )
        return function

    if function_name != "tokenize_row":
        return function

    if (
        'tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)'
        not in function
    ):
        new_function = re.sub(
            r"(?m)^([ \t]*)batch = \{\}\n",
            r"\1batch = {}"
            "\n"
            r'\1tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)'
            "\n",
            function,
            count = 1,
        )
        if new_function == function:
            return function
        function = new_function
    function = function.replace("self.processing_class(", "tokenizer(")
    function = function.replace("self.processing_class.bos_token_id", "tokenizer.bos_token_id")
    function = function.replace("self.processing_class.eos_token_id", "tokenizer.eos_token_id")
    return function


RL_FUNCTIONS["orpo_trainer"].append(orpo_trainer_text_tokenizer)
RL_FUNCTIONS["cpo_trainer"].append(orpo_trainer_text_tokenizer)


# TRL 0.29+ ORPO/CPO never truncate the prompt, so rows can exceed max_length and crash the log-prob gather.
_ORPO_ROW_CAP = (
    "_unsloth_ul = max(len(chosen_tokens['input_ids']), len(rejected_tokens['input_ids']))\n"
    "_unsloth_pl = max(len(chosen_tokens['prompt_input_ids']), len(rejected_tokens['prompt_input_ids']))\n"
    "if self.max_length is not None and _unsloth_pl + _unsloth_ul > self.max_length:\n"
    "    _unsloth_keep = min(_unsloth_pl, max(self.max_length - _unsloth_ul, self.max_length // 2))\n"
    "    _unsloth_keep_start = getattr(self, 'truncation_mode', 'keep_end') == 'keep_start'\n"
    "    for answer_tokens in [chosen_tokens, rejected_tokens, prompt_tokens]:\n"
    "        for k in ['prompt_input_ids', 'prompt_attention_mask']:\n"
    "            answer_tokens[k] = answer_tokens[k][:_unsloth_keep] if _unsloth_keep_start else answer_tokens[k][max(0, len(answer_tokens[k]) - _unsloth_keep):]\n"
    "    for answer_tokens in [chosen_tokens, rejected_tokens]:\n"
    "        for k in ['input_ids', 'attention_mask']:\n"
    "            answer_tokens[k] = answer_tokens[k][: self.max_length - _unsloth_keep]\n"
)


def orpo_trainer_row_cap(function_name, function):
    if (
        function_name != "tokenize_row"
        or "_unsloth_ul" in function
        or "max_prompt_length" in function
    ):
        return function
    # Before TRL's own response cut: its negative slice end can empty the shorter answer.
    match = re.search(r"(?m)^([ \t]*)longer_response_length = max\(", function)
    if match is None:
        # TRL 1.15+ cuts answers but never the prompt, so a long prompt still overflows max_length.
        match = re.search(
            r"(?m)^([ \t]*)for answer_tokens in \[chosen_tokens, rejected_tokens\]:\n"
            r"\1[ \t]+if len\(answer_tokens\[\"prompt_input_ids\"\]\) \+ len\(answer_tokens\[\"input_ids\"\]\) > self\.max_length:",
            function,
        )
    if match is None:
        return function
    indent = match.group(1)
    block = "".join(indent + line + "\n" for line in _ORPO_ROW_CAP.splitlines())
    return function[: match.start()] + block + function[match.start() :]


RL_FUNCTIONS["orpo_trainer"].append(orpo_trainer_row_cap)
RL_FUNCTIONS["cpo_trainer"].append(orpo_trainer_row_cap)


# Multimodal processors lack pad_token_id, so read it from the inner tokenizer.
_PAD_FALLBACK = (
    "(getattr(processing_class, 'pad_token_id', None) "
    "if getattr(processing_class, 'pad_token_id', None) is not None "
    "else getattr(getattr(processing_class, 'tokenizer', None), 'pad_token_id', None))"
)


def orpo_trainer_processor_pad_token(function_name, function):
    if function_name != "__init__":
        return function
    # Multimodal processors expose pad_token / eos_token on .tokenizer; older TRL lacks this block.
    function = re.sub(
        r"(?m)^([ \t]*)if processing_class\.pad_token is None:\n"
        r"\1[ \t]+processing_class\.pad_token\s*=\s*processing_class\.eos_token\n",
        r"\1_unsloth_proc_tok = getattr(processing_class, 'tokenizer', processing_class)\n"
        r"\1if getattr(_unsloth_proc_tok, 'pad_token', None) is None:\n"
        r"\1    _unsloth_proc_tok.pad_token = getattr(_unsloth_proc_tok, 'eos_token', None)\n",
        function,
        count = 1,
    )
    if "processing_class.pad_token_id" not in function:
        return function
    return function.replace("processing_class.pad_token_id", _PAD_FALLBACK)


RL_FUNCTIONS["orpo_trainer"].append(orpo_trainer_processor_pad_token)
RL_FUNCTIONS["cpo_trainer"].append(orpo_trainer_processor_pad_token)


# On transformers 5.0+ to_dict() omits push_to_hub_token, so a bare pop raises KeyError.
def sft_trainer_push_to_hub_token(function_name, function):
    if function_name != "__init__":
        return function
    return function.replace(
        'dict_args.pop("push_to_hub_token")', 'dict_args.pop("push_to_hub_token", None)'
    )


RL_FUNCTIONS["sft_trainer"].append(sft_trainer_push_to_hub_token)


# assistant_only_loss: TRL raises for unknown chat templates; use Zoo's train_on_responses_only masks.
_SFT_TRAINING_TEMPLATE = re.compile(
    r"^(?P<indent>[ \t]*)self\.chat_template = get_training_chat_template\((?P<call>processing_class(?:,[^()\n]*)?)\)[ \t]*$",
    flags = re.MULTILINE,
)
_SFT_STOP_TOKEN_CHECK = re.compile(
    r"if args\.assistant_only_loss and not is_chat_template_stop_token_trained\("
)


def _zoo_reads_assistant_mask_fallback():
    # An older unsloth_zoo never reads the flag, so suppressing TRL's error there would train on every token.
    try:
        from unsloth_zoo.dataset_utils import sft_prepare_dataset
        return "_unsloth_assistant_mask_fallback" in inspect.getsource(sft_prepare_dataset)
    except Exception:
        return False


def sft_trainer_assistant_mask_fallback(function_name, function):
    if function_name != "__init__" or "_unsloth_assistant_mask_fallback" in function:
        return function
    if _SFT_TRAINING_TEMPLATE.search(function) is None or not _zoo_reads_assistant_mask_fallback():
        return function

    def _replace(match):
        i = match.group("indent")
        return (
            f"{i}try:\n"
            f"{i}    self.chat_template = get_training_chat_template({match.group('call')})\n"
            f"{i}except ValueError:\n"
            # Zoo's text preparation reads the flag; vision datasets and skip_prepare_dataset never reach it.
            f"{i}    if getattr(self, '_is_vision_dataset', False) or (getattr(args, 'dataset_kwargs', None) or {{}}).get('skip_prepare_dataset'): raise\n"
            f"{i}    self.chat_template = None\n"
            f"{i}    self._unsloth_assistant_mask_fallback = True\n"
            f"{i}    print('Unsloth: TRL has no training chat template for this tokenizer, so assistant_only_loss masks non-assistant tokens with train_on_responses_only markers.')"
        )

    function = _SFT_TRAINING_TEMPLATE.sub(_replace, function, count = 1)
    function = _SFT_STOP_TOKEN_CHECK.sub(
        "if args.assistant_only_loss and not getattr(self, '_unsloth_assistant_mask_fallback', False) and not is_chat_template_stop_token_trained(",
        function,
        count = 1,
    )
    return function


RL_FUNCTIONS["sft_trainer"].append(sft_trainer_assistant_mask_fallback)


def _unsloth_grpo_autocast_forced_float32(self):
    # UNSLOTH_FORCE_FLOAT32 is process wide, so read the per-model stamp set by from_pretrained.
    from unsloth.models._utils import _model_forced_float32
    return _model_forced_float32(getattr(self, "model", None))


def _unsloth_seq_packing_verify_verdict(model, kind, diff, result, ref, cmask):
    """Returns kill/cap/skip; one narrow mismatch (few tokens, small share) on verified packing only skips."""
    strikes_attr = f"_unsloth_seq_packing_{kind}_strikes"
    strikes = int(getattr(model, strikes_attr, 0) or 0)
    verified_T_attr = f"_unsloth_seq_packing_{kind}_verified_T"
    verified = int(getattr(model, verified_T_attr, 0) or 0) > 0
    if verified and strikes < 1:
        live = cmask > 0
        bad = int((((result.detach().float() - ref.float()).abs() >= 7e-1) & live).sum())
        if bad <= 2 and bad * 100 <= int(live.sum()):
            setattr(model, strikes_attr, strikes + 1)
            # Even a smaller batch must verify again before its packed scores can be trusted.
            setattr(model, verified_T_attr, 0)
            setattr(model, f"_unsloth_seq_packing_{kind}_verified_seg", 0)
            return "skip"
    setattr(model, strikes_attr, strikes + 1)
    return "kill" if diff >= 1.5 else "cap"


def _unsloth_seq_packing_moe_noise(model, result, ref, cmask):
    """True when a failed MoE self-verify looks like sparse top-k routing noise, not a cross-document leak."""
    import os

    if os.environ.get("UNSLOTH_GRPO_PACKING_MOE_NOISE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        config = getattr(model, "config", None)
        configs = [config]
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            configs.append(get_text_config())
        keys = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
        if not any(
            isinstance(getattr(c, k, None), int) and getattr(c, k) > 1
            for c in configs
            if c is not None
            for k in keys
        ):
            return False
        live = cmask > 0
        n = int(live.sum())
        if n < 64:
            return False
        d = (result.detach().float() - ref.detach().float()).abs().masked_fill(~live, 0.0)
        if not bool(d.isfinite().all()):
            return False
        if float(d.sum()) > 0.1 * n or int((d >= 0.7).sum()) * 50 > n:
            return False
        row_n = live.sum(dim = -1)
        row_bad = (d >= 0.25).sum(dim = -1)
        if bool(((row_n >= 8) & (row_bad * 2 >= row_n)).any()):
            return False
    except Exception:
        return False
    model._unsloth_seq_packing_moe_noise_passes = (
        int(getattr(model, "_unsloth_seq_packing_moe_noise_passes", 0) or 0) + 1
    )
    return True


def _unsloth_seq_packing_shape_noise(model, result, ref, cmask):
    """cuBLAS rounds a row differently inside a packed stream; a real packing bug shifts whole-document means."""
    import os

    if os.environ.get("UNSLOTH_GRPO_PACKING_SHAPE_NOISE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        live = cmask > 0
        n = int(live.sum())
        if n < 64:
            return False
        d = (result.detach().float() - ref.detach().float()).abs().masked_fill(~live, 0.0)
        if not bool(d.isfinite().all()):
            return False
        if int((d >= 0.7).sum()) * 100 > n:
            return False
        row_n = live.sum(dim = -1)
        rows = row_n >= 8
        if not bool(rows.any()):
            return False
        if float((d.sum(dim = -1)[rows] / row_n[rows]).max()) > 0.1:
            return False
    except Exception:
        return False
    model._unsloth_seq_packing_shape_noise_passes = (
        int(getattr(model, "_unsloth_seq_packing_shape_noise_passes", 0) or 0) + 1
    )
    return True


def _unsloth_seq_packing_rows_agree(result, ref, cmask):
    live = cmask > 0
    if int(live.sum()) < 64:
        return False
    d = (result.detach().float() - ref.detach().float()).abs().masked_fill(~live, 0.0)
    if not bool(d.isfinite().all()):
        return False
    row_n = live.sum(dim = -1)
    row_bad = (d >= 0.25).sum(dim = -1)
    return not bool(((row_n >= 8) & (row_bad * 2 >= row_n)).any())


def _unsloth_seq_packing_rounding(
    model,
    input_ids,
    keep,
    lengths,
    bins,
    result,
    ref,
    cmask,
    autocast = None,
):
    """Rounding, not a leak: bf16 MoE moved one token 6.9 nats packed against alone (gpt-oss-20b)."""
    import os

    if os.environ.get("UNSLOTH_GRPO_PACKING_ROUNDING", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        from unsloth.models.rl_replacements import _unsloth_seq_packing_rows_agree
        from unsloth.utils.packing import packed_texts_stay_apart

        if not _unsloth_seq_packing_rows_agree(result, ref, cmask):
            return False
        lo, hi = max(
            bins or [(0, len(lengths))], key = lambda b: sum(1 for n in lengths[b[0] : b[1]] if n > 0)
        )
        flat = input_ids[lo:hi][keep[lo:hi]].unsqueeze(0)
        apart = packed_texts_stay_apart(model, flat, [n for n in lengths[lo:hi] if n > 0], autocast)
        if UNSLOTH_ENABLE_LOGGING:
            print(f"[Unsloth] GRPO seq-packing: only rounding = {apart}", flush = True)
        if not apart:
            return False
    except Exception as error:
        if UNSLOTH_ENABLE_LOGGING:
            print(
                f"[Unsloth] GRPO seq-packing: the check for rounding could not run ({error!r})",
                flush = True,
            )
        return False
    model._unsloth_seq_packing_rounding_passes = (
        int(getattr(model, "_unsloth_seq_packing_rounding_passes", 0) or 0) + 1
    )
    return True


def _unsloth_seq_packing_verify_rows(
    lengths,
    completion_counts,
    trusted,
    limit = 3,
    model = None,
):
    """A trusted re-verify scores the last row (leaks reach it); every row if RoPE switches with length."""
    import os

    rows = [i for i, (n, c) in enumerate(zip(lengths, completion_counts)) if n >= 2 and c > 0]
    if (
        (not trusted)
        or limit is None
        or limit <= 0
        or len(rows) <= limit
        or os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") == "1"
        or (model is not None and _unsloth_seq_packing_rope_switch(model) is not None)
    ):
        return [i for i, n in enumerate(lengths) if n >= 2]
    pick = [rows[-1]]
    for i in (
        max(rows, key = lambda r: lengths[r]),
        max(rows, key = lambda r: completion_counts[r]),
    ):
        if i not in pick:
            pick.append(i)
    for i in sorted(rows, key = lambda r: -completion_counts[r]):
        if len(pick) >= limit:
            break
        if i not in pick:
            pick.append(i)
    return sorted(pick)


def _unsloth_seq_packing_rope_switch(model):
    """Length where the model's RoPE changes its frequencies (LongRoPE, dynamic NTK), else None."""
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        try:
            config = config.get_text_config()
        except Exception:
            pass
    scalings = []
    for scaling in (
        getattr(config, "rope_scaling", None),
        getattr(config, "rope_parameters", None),
    ):
        if isinstance(scaling, dict):
            # transformers 5 can key rope_parameters by layer type
            scalings.append(scaling)
            scalings.extend(v for v in scaling.values() if isinstance(v, dict))
    for scaling in scalings:
        if str(scaling.get("rope_type", scaling.get("type", ""))).lower() in (
            "longrope",
            "su",
            "dynamic",
        ):
            switch = (
                scaling.get("original_max_position_embeddings", None)
                or getattr(config, "original_max_position_embeddings", None)
                or getattr(config, "max_position_embeddings", None)
            )
            return int(switch) if switch else None
    return None


def _unsloth_seq_packing_trusted_bound(model, value):
    """Never widen across a RoPE frequency switch: a verify on one side does not cover the other."""
    import os

    value = int(value)
    # UNSLOTH_GRPO_SEQ_PACKING_VERIFY_GROWTH=1 trusts only the exact verified shape.
    try:
        growth = float(os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY_GROWTH", "2"))
    except ValueError:
        growth = 2.0
    if not growth > 1:
        return value
    switch = _unsloth_seq_packing_rope_switch(model)
    if switch is None:
        return int(growth * value)
    return min(int(growth * value), switch) if value <= switch else value


def _unsloth_grpo_packing_leaks(self, unwrapped):
    """True if a packed doc sees an earlier one (self-verify misses it); None = no answer, see check_error attribute."""
    if os.environ.get("UNSLOTH_GRPO_PACKING_LEAK_PROBE", "1").lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective

        # Rank-local forwards hang a sharded collective.
        if grpo_forwards_are_collective(unwrapped):
            return None
    except Exception:
        pass
    was_training = None
    try:
        embed = unwrapped.get_input_embeddings()
        vocab = int(embed.weight.shape[0])
        if vocab < 8:
            return None
        from unsloth.models._compute_device import compute_device

        # An embedding offloaded to RAM is not where the model runs: with inputs on the CPU this check failed.
        device = compute_device(embed, unwrapped)
        if device.type == "meta":
            raise RuntimeError("its weights are not in this process's memory")
        n1, n2 = 8, 8
        gen = torch.Generator(device = "cpu").manual_seed(3407)
        lo = min(100, vocab // 2)
        doc_a = torch.randint(lo, vocab, (n1,), generator = gen)
        doc_b = torch.randint(lo, vocab, (n1,), generator = gen)
        doc_2 = torch.randint(lo, vocab, (n2,), generator = gen)
        pos = torch.cat([torch.arange(n1), torch.arange(n2)]).unsqueeze(0).to(device)
        lengths = torch.tensor([n1, n2], dtype = torch.int32, device = device)
        enabled = bool(getattr(self, "_autocast_enabled", False))
        dtype = getattr(self, "_autocast_dtype", torch.bfloat16)
        # Save every submodule's flag: a recursive .train() would flip children kept in eval on purpose.
        was_training = [(m, m.training) for m in unwrapped.modules()]
        unwrapped.eval()
        outs = []
        with torch.no_grad():
            with torch.amp.autocast(device_type = device.type, dtype = dtype, enabled = enabled):
                for first in (doc_a, doc_b):
                    ids = torch.cat([first, doc_2]).unsqueeze(0).to(device)
                    out = unwrapped(
                        input_ids = ids,
                        position_ids = pos,
                        packed_seq_lengths = lengths,
                        use_cache = False,
                    ).logits
                    outs.append(out[0, n1:].float())
        diff = float((outs[0] - outs[1]).abs().max())
        scale = float(outs[0].abs().max())
        leaks = not (diff <= 1e-3 * max(scale, 1.0))
        if UNSLOTH_ENABLE_LOGGING or leaks:
            print(
                f"Unsloth: GRPO sequence packing leak probe on {type(unwrapped).__name__}: "
                f"second document moved by {diff:.3g} (scale {scale:.3g}) when only the first changed"
                + (", so packed GRPO forwards are off for this model." if leaks else "."),
                flush = True,
            )
        return leaks
    except Exception as e:
        unwrapped._unsloth_packing_check_error = e
        return None
    finally:
        # Restore through train(), since modules may sync state there (Int4PackedLinear).
        for module, training in was_training or ():
            module.train(training)
        # A later parent's recursive train() can flip a shared child again, so set every saved flag directly.
        for module, training in was_training or ():
            module.training = training


def _unsloth_grpo_enable_packed_varlen(self, unwrapped):
    """Dense [T, T] block-mask SDPA is slower than padded, so install the varlen attention wrapper."""
    if os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() in ("0", "false", "no", "off"):
        return
    try:
        from unsloth.utils.packing import (
            _enable_hf_packed_attention,
            pack_rows_past_window,
            set_relayout_min_rows,
        )

        # Packed scorer bins honour a token cap: a per-document relayout must not widen past it.
        set_relayout_min_rows(unwrapped, True)
        _enable_hf_packed_attention(unwrapped, self)
        pack_rows_past_window(unwrapped, self)
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: GRPO packed varlen attention not enabled: {e!r}", flush = True)


def _unsloth_grpo_refuse_boundary_blind_packing(self, model):
    try:
        unwrapped = self.accelerator.unwrap_model(model, keep_fp32_wrapper = False)
        if getattr(unwrapped, "_unsloth_packing_boundary_checked", False):
            return
    except Exception:
        return
    packing_on = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    blocker = leaks = error = None
    mixers = ()
    try:
        import contextlib

        from unsloth.utils.packing import (
            _hybrid_varlen_dispatched,
            _iter_stateful_mixers,
            packing_boundary_blocker,
            patch_hybrid_linear_attention_varlen,
            uncompiled,
        )

        config = getattr(unwrapped, "config", None)
        blocker = packing_boundary_blocker(unwrapped, (getattr(config, "model_type", None),))
        mixers = _iter_stateful_mixers(unwrapped) if blocker is None else ()
        wrapped = getattr(unwrapped, "_unsloth_varlen_forward_wrapped", False)
        if mixers and not wrapped and packing_on:
            # Without this shim a stateful mixer carries conv / recurrent state across a packed reset.
            try:
                wrapped = bool(patch_hybrid_linear_attention_varlen(unwrapped))
            except Exception:
                wrapped = False
        if mixers and not (
            wrapped and all(getattr(m, "_unsloth_varlen_wrapped", False) for m, _ in mixers)
        ):
            blocker = "missing_mixer_boundaries"
        if blocker is None:
            if packing_on:
                # Probe with the mask packed forwards use (OPT / AFMoE / XGLM / BioGPT need the position_ids hook).
                try:
                    from unsloth.utils.packing import _install_packed_mask_position_ids
                    _install_packed_mask_position_ids(unwrapped)
                except Exception:
                    pass
            # Hybrid mixers stay compiled: the probe must show that their compiled code keeps documents apart.
            with contextlib.nullcontext() if mixers else uncompiled():
                leaks = _unsloth_grpo_packing_leaks(self, unwrapped)
            error = unwrapped.__dict__.pop("_unsloth_packing_check_error", None)
        mixes = (
            blocker is not None
            or leaks is True
            or bool(mixers)
            and not (leaks is False and all(_hybrid_varlen_dispatched(m) for m, _ in mixers))
        )
    except Exception as e:
        error = e
        mixes = blocker is not None or leaks is True or bool(mixers)
    unwrapped._unsloth_packing_boundary_checked = True
    from unsloth._packed_rows import _check_failed, _on_any_rank, _unchecked_packed_rows

    # Every rank gets here, whatever its own check said: a vote that one rank skips would hang the others.
    failed, mixes = _on_any_rank(error is not None, mixes)
    reason = None
    if failed:
        reason = (
            "the check for mixed rows failed on another rank"
            if error is None
            else _check_failed(error)
        )
        if packing_on:
            if not mixes:
                reason = _unchecked_packed_rows(unwrapped, reason)
            if reason is not None:
                name = type(unwrapped).__name__
                print(f"Unsloth: GRPO does not pack rows for {name}: {reason}.", flush = True)
    if not mixes and reason is None:
        _unsloth_grpo_enable_packed_varlen(self, unwrapped)
        return
    unwrapped._unsloth_seq_packing_nograd_ok = False
    unwrapped._unsloth_seq_packing_grad_ok = False
    unwrapped._unsloth_prefix_grouper_nograd_disabled = True


def _unsloth_grpo_collective_notice(model, layout = None):
    import sys

    owner = sys.modules.get("unsloth.models.rl_replacements") or sys.modules.get(__name__)
    if getattr(owner, "_UNSLOTH_GRPO_COLLECTIVE_NOTICE_SHOWN", False):
        return False
    setattr(owner, "_UNSLOTH_GRPO_COLLECTIVE_NOTICE_SHOWN", True)
    off = ("0", "false", "no", "off")
    disabled = []
    if os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in off:
        disabled.append("sequence packing")
        if os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in off:
            disabled.append("PrefixGrouper")
    if not disabled:
        return False
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return False
    except Exception:
        pass
    if layout is None:
        layout = "FSDP / DeepSpeed ZeRO-3"
        attrs = getattr(model, "__dict__", {})
        if attrs.get("_unsloth_ep", None) is not None:
            layout = "expert parallel"
        elif attrs.get("_unsloth_tp", None) is not None:
            layout = "tensor parallel"
    print(
        f"Unsloth: GRPO {' and '.join(disabled)} turned off under {layout}: every rank must run the "
        "same forwards there, and their layout and self-verify forwards are rank-local. GRPO uses the "
        "padded path (DDP and single-GPU runs keep them).",
        flush = True,
    )
    return True


def _unsloth_grpo_refuse_rank_local_forwards(self, model):
    """Under sharded FSDP2 the rank-local verify forwards would hang the collective."""
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective
        unwrapped = self.accelerator.unwrap_model(model, keep_fp32_wrapper = False)
        if not grpo_forwards_are_collective(unwrapped):
            return False
    except Exception:
        return False
    unwrapped._unsloth_seq_packing_nograd_ok = False
    unwrapped._unsloth_seq_packing_grad_ok = False
    unwrapped._unsloth_prefix_grouper_nograd_disabled = True
    try:
        _unsloth_grpo_collective_notice(unwrapped)
    except Exception:
        pass
    return True


def _unsloth_grpo_autocast(self):
    """Latched per trainer: ACCELERATE_MIXED_PRECISION is process wide and a later trainer may change it."""
    if not hasattr(self, "_autocast_enabled"):
        args = getattr(self, "args", None)
        precision = getattr(args, "mixed_precision", None)
        use_bf16 = getattr(args, "bf16", None)
        use_fp16 = getattr(args, "fp16", None)
        if not isinstance(precision, str):
            # transformers < 5 has no args.mixed_precision; rl.py sets fp16 / bf16 on these args.
            if isinstance(use_bf16, bool) and isinstance(use_fp16, bool):
                precision = "bf16" if use_bf16 else ("fp16" if use_fp16 else "no")
            else:
                precision = os.environ.get("ACCELERATE_MIXED_PRECISION", "fp16")
        self._autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        # "no" is a real value (full finetuning, float32 load); reading it as bfloat16 raises on a T4 or V100.
        self._autocast_enabled = precision != "no"
        self._autocast_force_float32 = False
        forced = _unsloth_grpo_autocast_forced_float32(self)
        if forced and precision != "bf16":
            # Gemma3 / gpt-oss set "no" but still need float16 autocast; a trainer on bf16 keeps it.
            self._autocast_dtype = torch.float16
            self._autocast_enabled = True
            self._autocast_force_float32 = True

    return self._autocast_enabled, self._autocast_dtype


def _unsloth_grpo_training_stance():
    """Reset the eager_on_recompile stance inference leaves on, or the ref forward runs eagerly and logps differ."""
    if torch.compiler.is_compiling():
        return
    try:
        import torch._dynamo.eval_frame as _eval_frame
        from unsloth_zoo.temporary_patches.utils import (
            UNSLOTH_INFERENCE_RUNS,
            unsloth_owns_stance,
            unsloth_release_stance,
        )
    except Exception:
        return
    current = getattr(_eval_frame, "_stance", None)
    if getattr(current, "stance", None) != "eager_on_recompile" or not unsloth_owns_stance(current):
        return
    UNSLOTH_INFERENCE_RUNS[0] = 0
    previous = unsloth_release_stance(current)
    if previous is not None and hasattr(_eval_frame, "_set_stance"):
        _eval_frame._set_stance(previous)
    else:
        torch.compiler.set_stance(stance = "default", skip_guard_eval_unsafe = False)


def _unsloth_grpo_autocast_unscored(self):
    """Without vLLM, a forced float32 model not on bf16 that ran no scoring forward must record no loss autocast."""
    fresh = not hasattr(self, "_autocast_enabled")
    latched = _unsloth_grpo_autocast(self)
    if (
        fresh
        and not getattr(self, "use_vllm", False)
        and getattr(self, "_autocast_force_float32", False)
    ):
        self._autocast_dtype = torch.float16
        self._autocast_enabled = False
        latched = (self._autocast_enabled, self._autocast_dtype)
    return latched


def _unsloth_grpo_autocast_kwargs(self, device_type = DEVICE_TYPE_TORCH):
    enabled, dtype = _unsloth_grpo_autocast(self)
    if not getattr(self, "_autocast_force_float32", False) and torch.is_autocast_enabled(
        device_type
    ):
        # Omit dtype to inherit the outer autocast's: autocast passes whatever it gets to set_autocast_dtype.
        return {"enabled": enabled}
    return {"enabled": enabled, "dtype": dtype}


def _unsloth_grpo_refuse_unscored_support(self):
    """With compute_efficient no logps are scored here, so the usual support check never runs."""
    if getattr(self, "_unsloth_truncated_support_refused", False) or getattr(
        self, "_unsloth_grpo_sampling_mask", False
    ):
        return
    try:
        from unsloth_zoo.rl_replacements import grpo_truncated_support_kwargs
        if not grpo_truncated_support_kwargs(self):
            return
    except Exception:
        return
    mismatch = _unsloth_grpo_support_mismatch(self)
    if mismatch:
        import warnings
        warnings.warn(
            "Unsloth: not scoring over the rollouts' top_k / top_p / min_p kept set "
            "(UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, or automatic when truncated vLLM rollouts feed the IS "
            "correction) because "
            f"{', '.join(mismatch)}: the scored policy is not the sampler, so its top_k / top_p / "
            "min_p kept set differs from vLLM's and the PPO ratio would be unnormalised. "
            "Scoring over the full vocabulary instead.",
            stacklevel = 2,
        )
        self._unsloth_truncated_support_refused = True


def _unsloth_grpo_support_mismatch(self):
    """[] means kept-set scoring can run: it is valid only while the scored weights are the rollout's."""
    reasons = []
    # Body-local: this source is copied out without this module's imports.
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(self) is not None:
        # Its scorer normalises over the full vocabulary or over vLLM's recorded candidates.
        reasons.append(f"{type(self).__name__} overrides _compute_loss, which scores TRL's way")
    if getattr(self, "_unsloth_vllm_sync_skip", False):
        reasons.append("vLLM weight sync is skipped, so rollouts use the initial weights")
    beta = getattr(self, "beta", 0.0)
    if beta is not None and float(beta) != 0.0:
        reasons.append(f"beta={beta} scores a reference model")
    args = getattr(self, "args", None)
    accumulation = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
    steps_per_generation = int(getattr(args, "steps_per_generation", None) or accumulation)
    num_iterations = getattr(self, "num_iterations", None)
    if num_iterations is None:
        num_iterations = getattr(args, "num_iterations", 1)
    num_iterations = int(num_iterations or 1)
    if accumulation % (steps_per_generation * num_iterations) != 0:
        reasons.append(
            f"num_iterations={num_iterations} / steps_per_generation={steps_per_generation} "
            f"reuse rollouts across optimizer steps"
        )
    return reasons


def _unsloth_grpo_accumulation_steps(trainer):
    """Return 1 in eval: Trainer never clears current_gradient_accumulation_steps, which would shrink eval_loss."""
    model = getattr(trainer, "model", None)
    if model is not None and not getattr(model, "training", True):
        return 1
    return getattr(trainer, "current_gradient_accumulation_steps", 1)


def _unsloth_grpo_vision_inputs(source):
    """The fallback key tuple below must match GRPO_VISION_KEYS in unsloth_zoo."""
    try:
        from unsloth_zoo.rl_replacements import grpo_get_vision_inputs
        return grpo_get_vision_inputs(source)
    except Exception:
        pass
    if source is None:
        return {}
    get = getattr(source, "get", None)
    if get is None:
        return {}
    return {
        key: get(key, None)
        for key in (
            "pixel_values",
            "image_grid_thw",
            "pixel_attention_mask",
            "image_sizes",
            "spatial_shapes",
            "num_tiles",
            # both Gemma 4 spellings: image_position_ids is TRL >= 1.1.0
            "image_position_ids",
            "pixel_position_ids",
            "num_images",
            "token_type_ids",
            "mm_token_type_ids",
            "pixel_values_videos",
            "video_grid_thw",
            "second_per_grid_ts",
            "num_videos",
        )
    }


def _unsloth_grpo_process_images(trainer, source, input_ids):
    images = source.get("images", None)
    if images is None or source.get("pixel_values", None) is not None:
        return source
    num_images = [len(row) if row else 0 for row in images]
    if not any(num_images):
        # Its old and reference logprobs come from the picture path, whose window the text path misreads.
        empty = torch.zeros(0, device = input_ids.device)
        return {**source, "pixel_values": empty, "num_images": num_images}
    process = getattr(trainer, "_get_image_inputs", None)
    made = dict(process(images, input_ids)) if process is not None else {}
    pixel_values = made.get("pixel_values", None)
    if pixel_values is None:
        raise RuntimeError(
            "Unsloth: this TRL version passes pictures to GRPO in a new way, so the model would train without them. "
            "Use the TRL version that Unsloth installs."
        )
    rows = [index for index, count in enumerate(num_images) if count]
    mask = made.get("pixel_attention_mask", None)
    if made.get("image_grid_thw", None) is not None:
        pass
    elif mask is not None and made.get("spatial_shapes", None) is None and len(mask) == len(rows):
        # Idefics, SmolVLM: one padded entry per row with pictures, but the chunker counts every row.
        if len(rows) != len(images):
            for key in ("pixel_values", "pixel_attention_mask"):
                padded = made[key].new_zeros(len(images), *made[key].shape[1:])
                padded[rows] = made[key]
                made[key] = padded
    elif len(pixel_values) != sum(num_images):
        made["num_tiles"] = [
            len(process([row], input_ids[index : index + 1])["pixel_values"]) if row else 0
            for index, row in enumerate(images)
        ]
    return {**source, **made, "num_images": num_images}


def _unsloth_grpo_split_vision_by_sample(batch):
    """TRL before 1.1.0 splits only the image_grid_thw layout, so shuffling separates tiles from their samples."""

    def _counts(value):
        if value is None:
            return None
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            return [int(count) for count in value]
        except TypeError:
            return None

    batch = _unsloth_grpo_split_videos_by_sample(batch)
    pixel_values = batch.get("pixel_values", None)
    if pixel_values is None:
        return batch
    image_grid_thw = batch.get("image_grid_thw", None)
    num_images = _counts(batch.get("num_images", None))

    if isinstance(pixel_values, list):
        # TRL 0.22.x-0.23.x splits by grid row, leaving image_grid_thw flat: regroup even if lengths match.
        _prompt_ids = batch.get("prompt_ids", None)
        if (
            image_grid_thw is None
            or isinstance(image_grid_thw, list)
            or not num_images
            or not pixel_values
            or len(pixel_values) != sum(num_images)
            or all(_count == 1 for _count in num_images)
            or (_prompt_ids is not None and len(num_images) != _prompt_ids.shape[0])
        ):
            return batch
        split = dict(batch)
        _empty = pixel_values[0][:0]
        _grouped = []
        _offset = 0
        for _count in num_images:
            _group = pixel_values[_offset : _offset + _count]
            _offset += _count
            _grouped.append(torch.cat(_group, dim = 0) if _group else _empty)
        split["pixel_values"] = _grouped
        split["image_grid_thw"] = list(torch.split(image_grid_thw, num_images, dim = 0))
        for _image_key in ("pixel_attention_mask", "image_sizes"):
            _per_image = batch.get(_image_key, None)
            if (
                _per_image is not None
                and not isinstance(_per_image, list)
                and _per_image.shape[0] == sum(num_images)
                and _per_image.shape[0] != len(num_images)
            ):
                split[_image_key] = list(torch.split(_per_image, num_images, dim = 0))
        return split

    if image_grid_thw is not None:
        # TRL owns the unsplit grid layout in every version that persists it.
        return batch
    if not num_images:
        return batch
    rows = pixel_values.shape[0]
    num_tiles = _counts(batch.get("num_tiles", None))
    split = dict(batch)
    for _position_key in ("image_position_ids", "pixel_position_ids"):
        _position_ids = batch.get(_position_key, None)
        if _position_ids is None or isinstance(_position_ids, list):
            continue
        if rows != sum(num_images) or _position_ids.shape[0] != sum(num_images):
            continue
        split["pixel_values"] = list(torch.split(pixel_values, num_images, dim = 0))
        split[_position_key] = list(torch.split(_position_ids, num_images, dim = 0))
        return split
    if num_tiles and rows == sum(num_tiles):
        split["pixel_values"] = list(torch.split(pixel_values, num_tiles, dim = 0))
        for _tile_key in ("pixel_attention_mask", "spatial_shapes"):
            _tiled = batch.get(_tile_key, None)
            if (
                _tiled is not None
                and not isinstance(_tiled, list)
                and _tiled.shape[0] == sum(num_tiles)
            ):
                split[_tile_key] = list(torch.split(_tiled, num_tiles, dim = 0))
        return split
    if rows != sum(num_images):
        # One padded row per sample already (Idefics, SmolVLM): TRL leaves this alone.
        return batch
    if rows == len(num_images) and any(_count != 1 for _count in num_images):
        # Padded-sample and flat-image axes are ambiguous: keep TRL layout, else [2, 0] misassigns images
        return batch
    split["pixel_values"] = list(torch.split(pixel_values, num_images, dim = 0))
    _image_sizes = batch.get("image_sizes", None)
    if (
        _image_sizes is not None
        and not isinstance(_image_sizes, list)
        and _image_sizes.shape[0] == sum(num_images)
    ):
        split["image_sizes"] = list(torch.split(_image_sizes, num_images, dim = 0))
    return split


def _unsloth_grpo_split_videos_by_sample(batch):
    """The _prepare_inputs shuffle must keep videos with their sample; _unsloth_grpo_unsplit_vision merges back."""
    pixel_values_videos = batch.get("pixel_values_videos", None)
    video_grid_thw = batch.get("video_grid_thw", None)
    num_videos = batch.get("num_videos", None)
    if (
        pixel_values_videos is None
        or video_grid_thw is None
        or num_videos is None
        or isinstance(pixel_values_videos, list)
    ):
        return batch
    num_videos = [int(n) for n in num_videos]
    if sum(num_videos) != video_grid_thw.shape[0]:
        return batch
    split = dict(batch)
    video_bank_rows = split.pop("video_bank_rows", None)
    if video_bank_rows is not None and not isinstance(video_bank_rows, list):
        # Contiguous rows stay views, so the shuffled buffer still references the one bank copy.
        video_bank_rows = torch.as_tensor(video_bank_rows).long().reshape(-1, 2)
        per_sample, per_rows, offset = [], [], 0
        for count in num_videos:
            rows = video_bank_rows[offset : offset + count]
            offset += count
            ranges = rows.tolist()
            if not ranges:
                per_sample.append(pixel_values_videos[:0])
            elif all(ranges[i][1] == ranges[i + 1][0] for i in range(len(ranges) - 1)):
                per_sample.append(pixel_values_videos[ranges[0][0] : ranges[-1][1]])
            else:
                per_sample.append(torch.cat([pixel_values_videos[a:b] for a, b in ranges], dim = 0))
            per_rows.append(rows)
        split["pixel_values_videos"] = per_sample
        split["video_bank_rows"] = per_rows
    else:
        rows_per_sample = [
            int(group.prod(dim = -1).sum()) for group in torch.split(video_grid_thw, num_videos)
        ]
        split["pixel_values_videos"] = list(torch.split(pixel_values_videos, rows_per_sample))
    split["video_grid_thw"] = list(torch.split(video_grid_thw, num_videos))
    second_per_grid_ts = batch.get("second_per_grid_ts", None)
    if second_per_grid_ts is not None:
        second_per_grid_ts = torch.as_tensor(second_per_grid_ts)
        split["second_per_grid_ts"] = list(torch.split(second_per_grid_ts, num_videos))
    return split


def _unsloth_grpo_prompt_videos(prompt, kind = "video"):
    if not isinstance(prompt, list):
        return 0
    count = 0
    for message in prompt:
        content = message.get("content", None) if isinstance(message, dict) else None
        if isinstance(content, list):
            count += sum(
                1 for part in content if isinstance(part, dict) and part.get("type") == kind
            )
    return count


def _unsloth_grpo_has_video_key(prompt):
    if not isinstance(prompt, list):
        return False
    for message in prompt:
        content = message.get("content", None) if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and "video" in part for part in content
        ):
            return True
    return False


def _unsloth_grpo_clean_video_prompts(prompts, trainer = None):
    """In a column with videos Arrow adds `video: None` to every part; Qwen2-VL templates render each as a video."""
    if not any(_unsloth_grpo_has_video_key(prompt) for prompt in prompts):
        return prompts
    if getattr(trainer, "use_vllm", False) and any(
        _unsloth_grpo_prompt_videos(prompt) for prompt in prompts
    ):
        # vLLM would otherwise generate without the videos.
        raise NotImplementedError(
            "Unsloth: video GRPO runs on the transformers generation path only. "
            "Load the model with fast_inference = False (use_vllm = False)."
        )
    cleaned = []
    for prompt in prompts:
        if not _unsloth_grpo_has_video_key(prompt):
            cleaned.append(prompt)
            continue
        messages = []
        for message in prompt:
            content = message.get("content", None)
            if isinstance(content, list):
                message = dict(message)
                message["content"] = [
                    {k: v for k, v in part.items() if v is not None}
                    if isinstance(part, dict)
                    else part
                    for part in content
                ]
            messages.append(message)
        cleaned.append(messages)
    return cleaned


def _unsloth_grpo_prompt_key(value):
    """Dedup key for prompts: repr() truncates arrays, so in-memory frames are keyed by identity."""
    if isinstance(value, dict):
        return tuple((k, _unsloth_grpo_prompt_key(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_unsloth_grpo_prompt_key(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return ("id", id(value))


def _unsloth_grpo_video_inputs(
    trainer,
    prompts,
    images = None,
):
    """Video tensors for logprob forwards, rendered with generation's chat template call; None without video."""
    num_videos = [_unsloth_grpo_prompt_videos(prompt) for prompt in prompts]
    if not any(num_videos):
        return None
    if getattr(trainer, "use_vllm", False):
        raise NotImplementedError(
            "Unsloth: video GRPO runs on the transformers generation path only. "
            "Load the model with fast_inference = False (use_vllm = False)."
        )
    if (images is not None and any(images)) or any(
        _unsloth_grpo_prompt_videos(prompt, "image") for prompt in prompts
    ):
        raise NotImplementedError(
            "Unsloth: GRPO does not support image and video inputs in the same batch yet."
        )
    try:
        from unsloth_zoo.rl_replacements import GRPO_VISION_KEYS
    except Exception:
        GRPO_VISION_KEYS = ()
    if "pixel_values_videos" not in GRPO_VISION_KEYS:
        raise RuntimeError(
            "Unsloth: video GRPO needs a newer unsloth_zoo that forwards video inputs to "
            "both GRPO logprob passes. Please upgrade: pip install -U unsloth_zoo"
        )
    unique, order = {}, []
    for prompt in prompts:
        order.append(unique.setdefault(_unsloth_grpo_prompt_key(prompt), len(unique)))
    first = {}
    for i, u in enumerate(order):
        first.setdefault(u, i)
    unique_prompts = [prompts[first[u]] for u in range(len(unique))]
    template_kwargs = dict(getattr(trainer, "chat_template_kwargs", None) or {})
    if getattr(trainer, "chat_template", None) is not None:
        # GRPOConfig.chat_template, which generation renders with too
        template_kwargs["chat_template"] = trainer.chat_template
    processed = trainer.processing_class.apply_chat_template(
        conversation = unique_prompts,
        add_generation_prompt = True,
        tokenize = True,
        return_dict = True,
        padding = True,
        return_tensors = "pt",
        **template_kwargs,
    )
    pixel_values_videos = processed.get("pixel_values_videos", None)
    video_grid_thw = processed.get("video_grid_thw", None)
    if pixel_values_videos is None or video_grid_thw is None:
        raise NotImplementedError(
            f"Unsloth: video GRPO supports processors that return pixel_values_videos and "
            f"video_grid_thw (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5); "
            f"{type(trainer.processing_class).__name__} does not."
        )
    second_per_grid_ts = processed.get("second_per_grid_ts", None)
    if second_per_grid_ts is not None:
        second_per_grid_ts = torch.as_tensor(second_per_grid_ts)
    unique_counts = [num_videos[first[u]] for u in range(len(unique))]
    video_index = torch.split(torch.arange(video_grid_thw.shape[0]), unique_counts)
    row_ends = video_grid_thw.prod(dim = -1).cumsum(0)
    row_starts = row_ends - video_grid_thw.prod(dim = -1)
    videos = [v for u in order for v in video_index[u].tolist()]
    device = trainer.accelerator.device
    # Keep one copy per distinct prompt; a zoo that cannot read video_bank_rows gets the flat layout.
    use_bank = len(unique) < len(prompts) and os.environ.get("UNSLOTH_GRPO_VIDEO_BANK", "1") != "0"
    if use_bank:
        try:
            from unsloth_zoo.rl_replacements import grpo_video_bank_supported
            use_bank = bool(grpo_video_bank_supported())
        except Exception:
            use_bank = False
    if use_bank:
        out = {
            "pixel_values_videos": pixel_values_videos.to(device),
            "video_bank_rows": torch.stack([row_starts[videos], row_ends[videos]], dim = -1).long(),
        }
    else:
        out = {
            "pixel_values_videos": torch.cat(
                [pixel_values_videos[int(row_starts[v]) : int(row_ends[v])] for v in videos], dim = 0
            ).to(device),
        }
    out["video_grid_thw"] = video_grid_thw[videos].to(device)
    out["num_videos"] = num_videos
    if second_per_grid_ts is not None:
        out["second_per_grid_ts"] = second_per_grid_ts[videos].to(device)
    return out


def _unsloth_grpo_video_batch(
    trainer,
    prompts,
    images = None,
):
    made = trainer.__dict__.pop("_unsloth_video_rollout", (None, None))[1]
    if made is not None and not any(images or ()):
        return made
    return _unsloth_grpo_video_inputs(trainer, prompts, images)


def _unsloth_grpo_generate_videos(trainer, input_ids):
    rollout = getattr(trainer, "_unsloth_video_rollout", None)
    if rollout is None:
        return {}
    prompts = rollout[0]
    videos = _unsloth_grpo_video_inputs(trainer, prompts)
    if videos is None:
        return {}
    if len(prompts) != input_ids.shape[0]:
        raise NotImplementedError("Unsloth: GRPO does not support videos together with tools yet.")
    rollout[1] = videos
    made = {k: v for k, v in videos.items() if k not in ("num_videos", "video_bank_rows")}
    rows = videos.get("video_bank_rows", None)
    if rows is not None:
        bank = videos["pixel_values_videos"]
        made["pixel_values_videos"] = torch.cat([bank[a:b] for a, b in rows.tolist()], dim = 0)
    import transformers

    if int(transformers.__version__.split(".")[0]) >= 5:  # Transformers 4 has no such model input.
        types = _unsloth_fix_mm_token_type_ids(trainer.processing_class, input_ids, None)
        if types is not None:
            made["mm_token_type_ids"] = types
    return made


def _unsloth_grpo_unsplit_vision(batch):
    """TRL's own unsplit merges only pixel_values before 1.1.0."""
    merged = None
    bank_rows = batch.get("video_bank_rows", None)
    videos = batch.get("pixel_values_videos", None)
    if isinstance(bank_rows, list) and isinstance(videos, list) and len(videos) == len(bank_rows):
        # Pass the shared bank and its rows, not a copy per sample.
        bank = videos[0]._base if len(videos) else None
        ok = (
            bank is not None
            and bank.dim() == 2
            and bank.is_contiguous()
            and all(
                v._base is bank
                and v.dim() == 2
                and v.stride() == bank.stride()
                and (v.storage_offset() - bank.storage_offset()) % bank.stride(0) == 0
                for v in videos
            )
        )
        merged = dict(batch)
        if ok:
            rows = []
            for v, r in zip(videos, bank_rows):
                start = (v.storage_offset() - bank.storage_offset()) // bank.stride(0)
                sizes = (r[:, 1] - r[:, 0]).tolist()
                if sum(sizes) != v.shape[0]:
                    ok = False
                    break
                ends = torch.tensor(sizes, dtype = torch.long).cumsum(0) + start
                rows.append(
                    torch.stack([ends - torch.tensor(sizes, dtype = torch.long), ends], dim = -1)
                )
        if ok:
            merged["pixel_values_videos"] = bank
            merged["video_bank_rows"] = (
                torch.cat(rows, dim = 0) if rows else torch.zeros(0, 2, dtype = torch.long)
            )
        else:
            merged["pixel_values_videos"] = torch.cat(videos, dim = 0)
            merged.pop("video_bank_rows", None)
        batch = merged
        merged = None
    for key in (
        "pixel_values",
        "image_grid_thw",
        "pixel_attention_mask",
        "spatial_shapes",
        "image_sizes",
        "image_position_ids",
        "pixel_position_ids",
        "pixel_values_videos",
        "video_grid_thw",
        "second_per_grid_ts",
    ):
        value = batch.get(key, None)
        if not isinstance(value, list) or len(value) == 0:
            continue
        if not hasattr(value[0], "shape"):
            # num_images and num_tiles are plain counts, not tensors to merge.
            continue
        if merged is None:
            merged = dict(batch)
        merged[key] = torch.cat(value, dim = 0)
    return batch if merged is None else merged


# A list cell reaches the processor as [[[img, img]]], which it rejects. unsloth#3605.
def _unsloth_grpo_image_cell(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _unsloth_reject_grpo_image_list(inputs, trainer = None):
    """The legacy TRL vLLM server path cannot carry multi-image rows; colocate and no-vLLM modes can."""
    if trainer is not None:
        if not getattr(trainer, "use_vllm", False):
            return
        if getattr(trainer, "vllm_mode", None) != "server":
            return
    # Every row: one list cell anywhere desyncs the images and the placeholders.
    try:
        rows = list(inputs)
    except Exception:
        return
    for _row_index, _row in enumerate(rows):
        value = _row.get("image", None) if isinstance(_row, dict) else None
        if isinstance(value, (list, tuple)) and len(value) > 1:
            raise ValueError(
                f"Unsloth: GRPO received a singular `image` column holding {len(value)} "
                f"images in row {_row_index}, and this TRL version cannot carry more than "
                "one image per row through to the model. "
                "Rename the column to `images`, which TRL reads as the per example list of "
                "images, or keep one image per row. "
                "See https://github.com/unslothai/unsloth/issues/3605"
            )


def _warn_grpo_video_patch(where):
    _warn_once(
        "grpo_video_" + where,
        f"Unsloth: {where} of this TRL version changed shape, so GRPO with videos would train on wrong inputs. "
        "Use the TRL version that Unsloth installs.",
    )


def grpo_trainer__prepare_inputs(function_name, function):
    if function_name != "_prepare_inputs":
        return function

    # Latched on the trainer, so a second trainer's __init__ cannot change this trainer's autocast mid run.
    function = function.replace(
        "with torch.inference_mode():",
        "with torch.inference_mode(), "
        "torch.amp.autocast(device_type = DEVICE_TYPE_TORCH, "
        "**_unsloth_grpo_autocast_kwargs(self)):",
    )
    function = function.replace(
        "self.accelerator.unwrap_model(self.model)",
        "self.accelerator.unwrap_model(self.model, keep_fp32_wrapper = False)",
    )

    # Keep every tile with its own sample across the shuffle and the slice. unsloth#6960.
    _split_anchor = re.search(
        r"\n([ \t]+)generation_batch = split_pixel_values_by_grid\(generation_batch\)\n",
        function,
    )
    _unsplit_anchor = "unsplit_pixel_values_by_grid(batch) for batch in generation_batches"
    if _split_anchor is not None and _unsplit_anchor in function:
        _spacing = _split_anchor.group(1)
        function = function.replace(
            _split_anchor.group(0),
            _split_anchor.group(0)
            + f"{_spacing}generation_batch = _unsloth_grpo_split_vision_by_sample(generation_batch)\n",
        )
        function = function.replace(
            _unsplit_anchor,
            "_unsloth_grpo_unsplit_vision(unsplit_pixel_values_by_grid(batch)) "
            "for batch in generation_batches",
        )
    elif "split_pixel_values_by_grid" in function:
        _warn_once(
            "grpo_split_vision_by_sample",
            "Unsloth: the GRPO batch splitting changed shape, so a multi tile vision "
            "batch is being shuffled by sample index without its tiles.",
        )
    elif trl_version >= Version("1.21.0"):
        # 1.21 videos are whole-batch tensors: split them at the shuffle line, which later patches match.
        _shuffle = re.compile(
            r"^([ \t]+)(?=generation_batch = shuffle_sequence_dict\(generation_batch\)\n)",
            re.MULTILINE,
        )
        _chunks = "self._buffered_inputs = split_tensor_dict(generation_batch, self.args.steps_per_generation)"
        if len(_shuffle.findall(function)) == 1 and function.count(_chunks) == 1:
            function = _shuffle.sub(
                r"\1generation_batch = _unsloth_grpo_split_vision_by_sample(generation_batch)\n\1",
                function,
            )
            function = function.replace(
                _chunks,
                "self._buffered_inputs = [\n"
                "                    _unsloth_grpo_unsplit_vision(batch)\n"
                "                    for batch in split_tensor_dict(generation_batch, self.args.steps_per_generation)\n"
                "                ]",
            )
        else:
            _warn_grpo_video_patch("the batch splitting")
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__prepare_inputs)


_IMAGE_ROWS_ANCHOR = re.compile(
    r"^([ \t]*)(?:if images is not None and all\(img_list == \[\] for img_list in images\):"
    r"|num_images = \[len\(img_list\)(?: if img_list else 0)? for img_list in images\] if images is not None else None)$",
    re.MULTILINE,
)


def rl_trainer_text_rows_in_image_batch(function_name, function):
    """TRL's None becomes [] for the processor only at the anchors; vLLM in between still gets None."""
    if function_name != "_generate_and_score_completions":
        return function
    return _IMAGE_ROWS_ANCHOR.sub(
        lambda m: (
            f"{m.group(1)}images = [img_list or [] for img_list in images] if images is not None else None\n{m.group(0)}"
        ),
        function,
    )


RL_FUNCTIONS["rloo_trainer"].append(rl_trainer_text_rows_in_image_batch)
RL_FUNCTIONS["distillation_trainer"].append(rl_trainer_text_rows_in_image_batch)


_LENGTH_SORTED_GENERATION_ANCHOR = re.compile(
    r"\n([ \t]+)generation_batch = self\._generate_and_score_completions\(generation_batch\)\n"
)


def grpo_trainer__prepare_inputs_length_sorted(function_name, function):
    """TRL >= 1.20 trims padding columns; old / ref logps also span max_left_pad, so cut as many off the right."""
    if function_name != "_prepare_inputs":
        return function
    trim = "batch[key] = batch[key][:, :length]"
    if "keys.argsort(stable=True)" not in function or function.count(trim) != 1:
        return function
    match = _LENGTH_SORTED_GENERATION_ANCHOR.search(function)
    if match is None:
        return function
    function = function.replace(trim, "batch[key] = batch[key][:, : batch[key].size(1) - excess]")
    # On-policy distillation's per-token advantages are completion-width too.
    function = re.sub(
        r'(for key in \()(\s*"completion_ids",)',
        r'\1"unsloth_distillation_advantages",\2',
        function,
        count = 1,
    )
    return function.replace(
        match.group(0),
        f"\n{match.group(1)}self._unsloth_grpo_length_sorted = True" + match.group(0),
        1,
    )


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__prepare_inputs_length_sorted)


_RESUME_GENERATION_STEP_ANCHOR = re.compile(
    r"\n([ \t]+)generate_every = self\.args\.steps_per_generation \* self\.num_iterations\n"
)


def grpo_trainer__prepare_inputs_resume_step(function_name, function):
    """Resume restarts self._step at 0 while the Trainer skips trained batches, so realign it."""
    if function_name != "_prepare_inputs":
        return function
    if "self._buffered_inputs is None" not in function:
        return function
    if "self._step = self.state.global_step" in function:
        return function
    match = _RESUME_GENERATION_STEP_ANCHOR.search(function)
    if match is None:
        return function
    spacing = match.group(1)
    return function.replace(
        match.group(0),
        match.group(0)
        + f"{spacing}if self._buffered_inputs is None and not self.args.ignore_data_skip:\n"
        + f"{spacing}    self._step = self.state.global_step * self.args.gradient_accumulation_steps\n",
        1,
    )


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__prepare_inputs_resume_step)
RL_FUNCTIONS["rloo_trainer"].append(grpo_trainer__prepare_inputs_resume_step)


# Skip the sync when fast inference LoRA shares weights with vLLM (huggingface/trl commit 7856d3b).
def _guard_vllm_sync_reload_for_shared_weights(function):
    reload_weights_pattern = re.compile(
        r"^(?P<indent>[ \t]*)self\.llm\.collective_rpc\(\s*(['\"])reload_weights\2\s*\)\s*$",
        re.MULTILINE,
    )

    def replace_reload_weights_line(match):
        indent = match.group("indent")
        return (
            f"{indent}if not getattr(self.llm, 'shared_weights', False):\n"
            f'{indent}    self.llm.collective_rpc("reload_weights")\n'
        )

    function = reload_weights_pattern.sub(replace_reload_weights_line, function)

    sync_weights_block = re.compile(
        r"(?P<indent>[ \t]*)with profiling_context\(self,\s*(['\"])sync_weights\2\s*\):\n"
        r"(?P=indent)[ \t]+self\.vllm_generation\.sync_weights\(\)\n",
        re.MULTILINE,
    )

    def guard_sync_weights_block(match):
        indent = match.group("indent")
        return (
            f"{indent}if not getattr(getattr(self.vllm_generation, 'llm', None), 'shared_weights', False):\n"
            f"{indent}    with profiling_context(self, 'sync_weights'):\n"
            f"{indent}        self.vllm_generation.sync_weights()\n"
        )

    function = sync_weights_block.sub(guard_sync_weights_block, function)
    return function


def _unsloth_generate_takes_mm_types(trainer):
    """Transformers 4 has no mm_token_type_ids, and generate() of a model Unsloth did not load refuses it."""
    from unsloth.models.vision import _unsloth_generate_accepts_kwarg

    model = trainer.accelerator.unwrap_model(trainer.model)
    get_base_model = getattr(model, "get_base_model", None)
    model = get_base_model() if callable(get_base_model) else model
    # torch.compile's wrapper hides the names of forward's inputs, but generate() runs on the model inside.
    model = getattr(model, "_orig_mod", model)
    return _unsloth_generate_accepts_kwarg(model, "mm_token_type_ids")


def grpo_trainer__generate_single_turn(function_name, function):
    if function_name != "_generate_single_turn":
        return function

    function = _guard_vllm_sync_reload_for_shared_weights(function)

    # Without add_special_tokens = False, taken out below, a rendered prompt would get a second BOS.
    function = re.sub(
        r"self\.processing_class\((\s*)text=(prompts_text(?=,\s*return_tensors=)|prompts(?=, \*\*processor_kwargs\)))",
        r"_unsloth_tokenize_prompts(\1self.processing_class, \2",
        function,
    )
    # TRL 0.24.0-0.25.1 passes these to the tokenizer, whose truncation does not protect vision tokens.
    for pattern in [
        r'["\']?max_length["\']?\s*[:=]\s*self\.max_prompt_length\s*,\s*\n?',
        r'["\']?truncation["\']?\s*[:=]\s*True\s*,\s*\n?',
        r'["\']?add_special_tokens["\']?\s*[:=]\s*False\s*,\s*\n?',
    ]:
        function = re.sub(pattern, "", function)

    string_to_find = "            generate_inputs = super()._prepare_inputs(generate_inputs)"
    replacement_string = (
        string_to_find
        + """
            if (
                "mm_token_type_ids" in generate_inputs or "image_grid_thw" in generate_inputs
            ) and _unsloth_generate_takes_mm_types(self):
                mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
                    self.processing_class,
                    generate_inputs["input_ids"],
                    generate_inputs.get("mm_token_type_ids", None),
                )
                if mm_token_type_ids is not None:
                    generate_inputs["mm_token_type_ids"] = mm_token_type_ids"""
    )
    function = function.replace(string_to_find, replacement_string)
    if trl_version < Version("1.21.0"):
        return function
    function, _added = re.subn(
        r"(\n[ \t]+)(if images is not None:\s+generate_inputs\.update\("
        r"self\._get_image_inputs\(images, generate_inputs\[\"input_ids\"\]\)\)\n)",
        r"\1\2\1generate_inputs.update(_unsloth_grpo_generate_videos(self, generate_inputs['input_ids']))\n",
        function,
    )
    if _added != 1:
        _warn_grpo_video_patch("the generation call")
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__generate_single_turn)
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_generate_takes_mm_types))


def _unsloth_prompt_no_padding_kwargs(
    processing_class,
    chat_template_kwargs = None,
    needs_padding_workaround = False,
):
    """TRL 1.1 to 1.20: keep processor pad tokens (Gemma 4) out of prompt_mask; a user's padding wins."""
    import inspect as _inspect

    kwargs = dict(chat_template_kwargs or {})
    if needs_padding_workaround:
        return {"padding": True, **kwargs}
    processor_kwargs = kwargs.get("processor_kwargs")
    if "padding" in kwargs or (
        isinstance(processor_kwargs, dict) and "padding" in processor_kwargs
    ):
        return kwargs
    try:
        from transformers import ProcessorMixin as _ProcessorMixin
    except Exception:
        _ProcessorMixin = ()
    if isinstance(processing_class, _ProcessorMixin):
        try:
            if (
                "processor_kwargs"
                in _inspect.signature(type(processing_class).apply_chat_template).parameters
            ):
                kwargs["processor_kwargs"] = {**(processor_kwargs or {}), "padding": False}
                return kwargs
        except (TypeError, ValueError):
            pass
    kwargs["padding"] = False
    return kwargs


def grpo_trainer__tokenize_prompts(function_name, function):
    """TRL 1.0 to 1.20 only; a no-op on TRL versions without these exact lines."""
    if function_name != "_tokenize_prompts":
        return function
    function = re.sub(
        r'\*\*\(\{"padding": True\} if needs_padding_workaround else \{\}\),\s*\*\*self\.chat_template_kwargs,',
        r"**_unsloth_prompt_no_padding_kwargs(self.processing_class, self.chat_template_kwargs, needs_padding_workaround),",
        function,
    )
    function = function.replace(
        'self.processing_class(text=prompts, return_tensors=None)["input_ids"]',
        'self.processing_class(text=prompts, return_tensors=None, padding=False)["input_ids"]',
    )
    function = function.replace(
        'self.processing_class(text=prompts)["input_ids"]',
        'self.processing_class(text=prompts, return_tensors=None, padding=False)["input_ids"]',
    )
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__tokenize_prompts)
RL_FUNCTIONS["rloo_trainer"].append(grpo_trainer__tokenize_prompts)


def rl_trainer_row_tools_prompts(function_name, function):
    if function_name == "_generate_and_score_completions":
        batch = 'prompts = [x["prompt"] for x in inputs]'
        function = function.replace(
            batch,
            f"{batch}\n        self._unsloth_batch_tools = _unsloth_grpo_batch_tools(inputs)",
        )
        # The text behind the picture token types must be the text the rollout answered.
        return re.sub(
            r'^( *)prompts_text = \[(\s*)apply_chat_template\((\s*)\{"prompt": prompt\}',
            r"\1_unsloth_prompt_text = _unsloth_row_prompt_text(self, prompts)\n"
            r'\1prompts_text = [\2_unsloth_prompt_text(\3{"prompt": prompt}',
            function,
            flags = re.MULTILINE,
        )
    if function_name == "_tool_call_loop":
        # TRL 0.26 to 0.29 renders the unfinished rows again: to measure and cut overlong ones, then to answer.
        rows = "_unsloth_tool_loop_rows(prompt_completion_tools, idxs_with_tool)"
        function = re.sub(
            r"self\.processing_class\.apply_chat_template\((\s*)prompt_completion_tools,",
            rf"_unsloth_grpo_chat_template(self, {rows})(\1prompt_completion_tools,",
            function,
        )
        function = re.sub(
            r"(self\._generate_single_turn\(\s*)prompt_completion_tools\b",
            rf"\1{rows}",
            function,
        )
        return function.replace(
            "self._get_tool_suffix_ids(tool_messages)",
            "_unsloth_row_tool_suffix_ids(self, tool_messages, idx_with_tool)",
        )
    if function_name not in ("_tokenize_prompts", "_generate_single_turn"):
        return function
    if ".chat(" in function or re.search(
        r"vllm_generation\.generate\(\s*prompts=prompts,", function
    ):
        function = re.sub(
            r"^( *)if self\.use_vllm:\n",
            r"\g<0>\1    _unsloth_drop_row_settings(self)\n",
            function,
            count = 1,
            flags = re.MULTILINE,
        )
    # TRL with environments renders the batch prompt by prompt.
    function = re.sub(
        r"self\.processing_class\.apply_chat_template\((\s*)conversation=\[prompt\],",
        r"_unsloth_grpo_chat_template(self, prompts, len(prompt_ids))(\1conversation=[prompt],",
        function,
    )
    function = re.sub(
        r"self\.processing_class\.apply_chat_template\((\s*)conversation=prompts,",
        r"_unsloth_grpo_chat_template(self, prompts)(\1conversation=prompts,",
        function,
    )
    # TRL 1.21: one group of all prompts, or one prompt per group.
    return re.sub(
        r"self\.processing_class\.apply_chat_template\((\s*)conversation=prompt_group,",
        r"_unsloth_grpo_chat_template("
        r"self, prompts, len(prompt_ids) if len(prompt_group) < len(prompts) else None"
        r")(\1conversation=prompt_group,",
        function,
    )


_ROW_TOOLS_IMPORT = (
    "from unsloth._row_tools import (\n"
    "    drop_row_settings as _unsloth_drop_row_settings,\n"
    "    grpo_batch_tools as _unsloth_grpo_batch_tools,\n"
    "    grpo_chat_template as _unsloth_grpo_chat_template,\n"
    "    prompts_with_tools as _unsloth_prompts_with_tools,\n"
    "    row_prompt_text as _unsloth_row_prompt_text,\n"
    "    row_template_options as _unsloth_row_template_options,\n"
    "    row_tool_suffix_ids as _unsloth_row_tool_suffix_ids,\n"
    "    row_tools as _unsloth_row_tools,\n"
    "    tool_loop_rows as _unsloth_tool_loop_rows,\n"
    ")\n"
)

for _row_tools_trainer in ("grpo_trainer", "rloo_trainer", "distillation_trainer"):
    RL_FUNCTIONS[_row_tools_trainer].append(rl_trainer_row_tools_prompts)
    RL_PRE_ITEMS[_row_tools_trainer].append(_ROW_TOOLS_IMPORT)


def sdft_trainer_row_options(function_name, function):
    if function_name == "sample_rollouts":
        batch = 'prompts = [example["prompt"] for example in inputs]'
        return function.replace(
            batch,
            f"{batch}\n        self._unsloth_batch_tools = _unsloth_grpo_batch_tools(inputs)",
        )
    return rl_trainer_row_tools_prompts(function_name, function)


RL_FUNCTIONS["sdft_trainer"].append(sdft_trainer_row_options)
RL_PRE_ITEMS["sdft_trainer"].append(_ROW_TOOLS_IMPORT)


def online_dpo_trainer_row_options(function_name, function):
    """OnlineDPO reads only the prompt column, so a row's tools and template options never reached the template."""
    if function_name == "training_step":
        return re.sub(
            r'^( *)prompts = inputs\["prompt"\]\n(?= *batch_size = len\(prompts\)\n)',
            r"\g<0>\1self._unsloth_batch_tools = _unsloth_grpo_batch_tools(inputs)\n",
            function,
            flags = re.MULTILINE,
        )
    if function_name in ("_generate_vllm_server", "_generate_vllm_colocate"):
        return function.replace(
            'apply_chat_template({"prompt": p}, self.processing_class)["prompt"] for p in prompts]',
            'maybe_apply_chat_template(row, self.processing_class)["prompt"] for row in _unsloth_prompts_with_tools(self, prompts)]',
        )
    if function_name == "_generate":
        return function.replace(
            'inputs = [{"prompt": prompt} for prompt in prompts]',
            "inputs = _unsloth_prompts_with_tools(self, prompts)",
        )
    return function


RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer_row_options)
RL_PRE_ITEMS["online_dpo_trainer"].append(_ROW_TOOLS_IMPORT)


def rloo_trainer_row_tools_text_prompts(function_name, function):
    if function_name == "_generate_and_score_completions":
        return function.replace(
            'maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs',
            'maybe_apply_chat_template(row, self.processing_class)["prompt"] for row in _unsloth_prompts_with_tools(self, prompts)',
        )
    if function_name != "_generate_single_turn":
        return function
    return function.replace(
        'maybe_apply_chat_template({"prompt": prompt}, self.processing_class)["prompt"] for prompt in prompts',
        'maybe_apply_chat_template(row, self.processing_class)["prompt"] for row in _unsloth_prompts_with_tools(self, prompts)',
    )


RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer_row_tools_text_prompts)
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_prompt_no_padding_kwargs))
RL_PRE_ITEMS["rloo_trainer"].append(inspect.getsource(_unsloth_prompt_no_padding_kwargs))
RL_FUNCTIONS["distillation_trainer"].append(grpo_trainer__tokenize_prompts)
RL_PRE_ITEMS["distillation_trainer"].append(inspect.getsource(_unsloth_prompt_no_padding_kwargs))


def _unsloth_vision_prompt_kwargs(processing_class, prompts_text):
    """Match the prompt_ids layout: left padded, and a BOS only where apply_chat_template adds one."""
    bos = getattr(getattr(processing_class, "tokenizer", processing_class), "bos_token", None)
    return {
        "padding_side": "left",
        "add_special_tokens": not (bos is not None and prompts_text[0].startswith(bos)),
    }


def rl_trainer_align_vision_prompts(function_name, function):
    """TRL >= 0.24 takes token type ids from a second processor call that may pad on the wrong side."""
    if function_name == "_generate_single_turn":
        # TRL 0.24 only: its own generate call sets the BOS rule; vLLM and paged use the tokenizer's default.
        layout = 'padding_side="left", '
        if "add_special_tokens=False" in function:
            layout += "add_special_tokens=self.use_vllm or self.use_transformers_paged, "
        elif "_unsloth_tokenize_prompts(" in function:
            function = function.replace(
                "prompt_inputs = self.processing_class(text=prompts_text, padding=True, ",
                "prompt_inputs = _unsloth_tokenize_prompts(self.processing_class, prompts_text, padding=True, "
                'padding_side="left", add_special_tokens=self.use_vllm or self.use_transformers_paged or None, ',
            )
    elif function_name == "_generate_and_score_completions":
        layout = "**_unsloth_vision_prompt_kwargs(self.processing_class, prompts_text), "
    else:
        return function
    # TRL after 1.20 spreads the call over lines and passes its own add_special_tokens.
    return re.sub(
        r"(prompt_inputs = self\.processing_class\(\s*(?:images=images,\s*)?text=prompts_text,\s*padding=True,\s*)"
        r"(return_tensors=\"pt\")(?:,\s*add_special_tokens=add_special_tokens)?",
        rf"\1{layout}\2",
        function,
    )


for _vision_prompt_trainer in ("grpo_trainer", "rloo_trainer", "distillation_trainer"):
    RL_FUNCTIONS[_vision_prompt_trainer].append(rl_trainer_align_vision_prompts)
    RL_PRE_ITEMS[_vision_prompt_trainer].append(inspect.getsource(_unsloth_vision_prompt_kwargs))


def _unsloth_grpo_completion_limit(trainer):
    args = getattr(trainer, "args", None)
    limit = getattr(trainer, "max_completion_length", getattr(args, "max_completion_length", None))
    # Tools have a separate total budget and custom rollouts may not use generation_config.
    if getattr(trainer, "rollout_func", None) is not None or getattr(trainer, "tools", None):
        return "max_completion_length", limit
    generation_kwargs = getattr(args, "generation_kwargs", None) or {}
    if getattr(trainer, "use_vllm", False):
        # TRL's vLLM routes apply generation_kwargs over max_tokens = max_completion_length.
        key = "max_tokens"
        cap = generation_kwargs.get(key, None)
    else:
        key = "max_new_tokens"
        cap = getattr(getattr(trainer, "generation_config", None), "max_new_tokens", None)
    if key in generation_kwargs and isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
        return f"generation_kwargs['{key}']", cap
    return "max_completion_length", limit


def _unsloth_grpo_is_truncated(trainer, completion_ids, prompt_ids, eos_and_pad):
    """Stop-string endings lack EOS but are not truncated; vLLM also caps prompt + completion at max_model_len."""
    _, limit = _unsloth_grpo_completion_limit(trainer)
    # Without stop strings, a short native result that lacks EOS can only have run out of max_time.
    generation = getattr(trainer, "generation_config", None)
    timed = (
        getattr(generation, "max_time", None) is not None
        and not getattr(generation, "stop_strings", None)
        and not getattr(trainer, "use_vllm", False)
        and not getattr(trainer, "use_transformers_continuous_batching", False)
        and not getattr(trainer, "use_transformers_paged", False)
        and getattr(trainer, "rollout_func", None) is None
        and not getattr(trainer, "tools", None)
    )
    if timed:
        # eos_token_id in generation_kwargs also stops generate, but TRL 1.20 leaves it out of eos_and_pad.
        stops = getattr(generation, "eos_token_id", None)
        eos_and_pad = [*eos_and_pad, *(stops if isinstance(stops, (list, tuple)) else [stops])]
    max_model_len = None
    if getattr(trainer, "use_vllm", False):
        llm = getattr(trainer, "llm", None)
        if llm is None:
            llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
        engine = getattr(llm, "llm_engine", None)
        model_config = getattr(engine, "model_config", None)
        if model_config is None:
            model_config = getattr(getattr(engine, "vllm_config", None), "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        if model_config is None:
            # Server mode: only rank 0 holds a client, so use the args URL; older TRL servers lack /v1/models.
            args = getattr(trainer, "args", None)
            max_model_len = getattr(trainer, "_unsloth_server_max_model_len", False)
            if max_model_len is False:
                max_model_len = None
                try:
                    import requests

                    url = getattr(args, "vllm_server_base_url", None) or (
                        f"http://{args.vllm_server_host}:{args.vllm_server_port}"
                    )
                    response = requests.get(f"{url.rstrip('/')}/v1/models", timeout = 10)
                    if response.status_code == 200:
                        max_model_len = response.json()["data"][0]["max_model_len"]
                except Exception:
                    pass
                trainer._unsloth_server_max_model_len = max_model_len
            if not isinstance(max_model_len, int) or max_model_len <= 0:
                max_model_len = getattr(args, "vllm_max_model_length", None)
            # vLLM reads -1 as "auto"; the resolved server value is unknown here.
            if not isinstance(max_model_len, int) or max_model_len <= 0:
                config = getattr(getattr(trainer, "model", None), "config", None)
                get_text_config = getattr(config, "get_text_config", None)
                if callable(get_text_config):
                    config = get_text_config()
                elif getattr(config, "text_config", None) is not None:
                    config = config.text_config
                max_model_len = getattr(config, "max_position_embeddings", None)
        if not isinstance(max_model_len, int) or isinstance(max_model_len, bool):
            max_model_len = None
    if (
        max_model_len is not None
        and isinstance(prompt_ids, (list, tuple))
        and len(prompt_ids) == len(completion_ids)
    ):
        prompt_lengths = [len(ids) for ids in prompt_ids]
    else:
        prompt_lengths = None
    tail_cut = None
    if getattr(trainer, "_unsloth_tail_cut_rows", None):
        from unsloth.models._rollout_tail_cut import cut_row_flags
        tail_cut = cut_row_flags(trainer, completion_ids)
    is_truncated = []
    for i, ids in enumerate(completion_ids):
        if tail_cut is not None and tail_cut[i]:
            is_truncated.append(True)
        elif len(ids) == 0:
            # Without this branch, ids[-1] raises on one rank and desyncs.
            is_truncated.append(False)
        elif ids[-1] in eos_and_pad:
            is_truncated.append(False)
        elif timed or limit is None or len(ids) >= limit:
            is_truncated.append(True)
        else:
            is_truncated.append(
                prompt_lengths is not None and prompt_lengths[i] + len(ids) >= max_model_len
            )
    return is_truncated


def _unsloth_patch_grpo_truncation_check(function):
    # TRL 0.24+ marks any ending without EOS / pad as truncated, even a stop string.
    def _replace(match):
        completions = match.group(1)
        prompts = "prompt_ids_list" if completions.endswith("_list") else "prompt_ids"
        return f"_unsloth_grpo_is_truncated(self, {completions}, {prompts}, eos_and_pad)"

    return re.sub(
        r"\[ids\[-1\] not in eos_and_pad for ids in (completion_ids(?:_list)?)\]",
        _replace,
        function,
    )


def _unsloth_rollout_scope(trainer):
    """Fold the adapter once per tool-calling rollout, since weights do not change between turns."""
    import contextlib
    import os

    if os.environ.get("UNSLOTH_VLLM_ROLLOUT_SCOPE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return contextlib.nullcontext()
    # A custom rollout_func may run the training model, which must not see the fold.
    if not getattr(trainer, "use_vllm", False) or not getattr(trainer, "tools", None):
        return contextlib.nullcontext()
    if getattr(trainer, "rollout_func", None) is not None:
        return contextlib.nullcontext()
    # The held fold keeps the merged-rollout lock, so an async tool calling vLLM would deadlock.
    import inspect

    async_tools = any(bool(d) for d in (getattr(trainer, "_async_tool_dicts", None) or ())) or any(
        inspect.iscoroutinefunction(t) for t in (getattr(trainer, "tools", None) or ())
    )
    if async_tools:
        return contextlib.nullcontext()
    llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    if llm is None:
        llm = getattr(trainer, "llm", None)
    if llm is None or not getattr(llm, "shared_weights", False):
        return contextlib.nullcontext()
    try:
        from unsloth_zoo.vllm_utils import vllm_rollout_scope
    except ImportError:
        return contextlib.nullcontext()
    return vllm_rollout_scope(llm)


def _unsloth_rollout_sleep_scope(trainer):
    """TRL <= 1.20 sleeps a standby engine after every tool turn: sleep once per rollout."""
    from unsloth.models._grpo_tool_loop import rollout_sleep_scope
    return rollout_sleep_scope(trainer)


def _unsloth_tail_cut_scope(trainer):
    import contextlib
    import os

    if os.environ.get("UNSLOTH_ROLLOUT_TAIL_CUT", "").strip().lower() in (
        "",
        "0",
        "false",
        "no",
        "off",
    ):
        trainer._unsloth_tail_cut_rows = None
        return contextlib.nullcontext()
    from unsloth.models._rollout_tail_cut import rollout_tail_cut_scope

    return rollout_tail_cut_scope(trainer)


def _unsloth_wrap_generate_in_rollout_scope(function):
    if "_unsloth_generate_in_scope" in function:
        return function
    match = re.search(r"^(?P<indent>[ \t]*)def _generate\(", function, re.MULTILINE)
    if match is None:
        return function
    indent = match.group("indent")
    wrapper = (
        f"{indent}def _generate(self, *args, **kwargs):\n"
        f"{indent}    with _unsloth_rollout_sleep_scope(self), _unsloth_rollout_scope(self), _unsloth_tail_cut_scope(self):\n"
        f"{indent}        return self._unsloth_generate_in_scope(*args, **kwargs)\n\n"
    )
    start = match.start()
    renamed = function[start:].replace("def _generate(", "def _unsloth_generate_in_scope(", 1)
    return function[:start] + wrapper + renamed


def grpo_trainer__generate(function_name, function):
    if function_name != "_generate":
        return function

    function = _unsloth_patch_grpo_truncation_check(function)
    function = _guard_vllm_sync_reload_for_shared_weights(function)
    return _unsloth_wrap_generate_in_rollout_scope(function)


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__generate)


def grpo_trainer_rollout_func_lora(function_name, function):
    if function_name == "__init__":
        return function
    return re.sub(r"\bself\.rollout_func\(", "_unsloth_call_rollout_func(self, ", function)


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer_rollout_func_lora)
RL_PRE_ITEMS["grpo_trainer"].append(
    "from unsloth.models._rollout_lora import call_rollout_func as _unsloth_call_rollout_func\n"
)


def rloo_trainer_truncation_check(function_name, function):
    # Stock check marks stop-string endings truncated: mask_truncated_completions drops their gradient.
    if function_name not in ("_generate", "_generate_and_score_completions"):
        return function
    return _unsloth_patch_grpo_truncation_check(function)


RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer_truncation_check)


def _unsloth_wrap_vllm_generate_with_sleep(function):
    pattern = re.compile(r".*self\.llm\.generate\(.*\).*", re.MULTILINE)
    patched = function
    for match in reversed(list(pattern.finditer(function))):
        line = match.group(0)
        indent_match = re.match(r"(\s*)", line)
        indent = indent_match.group(1) if indent_match else ""

        # Check the sleep level before wake_up, so a bad VLLM_SLEEP_MODE fails before the rollout.
        wrapped = (
            f"{indent}_unsloth_sleep_level = None\n"
            f"{indent}if hasattr(self, 'llm'):\n"
            f"{indent}    if getattr(self.llm.llm_engine.vllm_config.model_config, 'enable_sleep_mode', False):\n"
            f"{indent}        _unsloth_sleep_level = (os.environ.get('VLLM_SLEEP_MODE') or '').strip() or '1'\n"
            f"{indent}        if _unsloth_sleep_level not in ('0', '1', '2'):\n"
            f"{indent}            raise ValueError(f'Unsloth: VLLM_SLEEP_MODE must be 0, 1 or 2, got {{_unsloth_sleep_level!r}}.')\n"
            f"{indent}        _unsloth_sleep_level = int(_unsloth_sleep_level)\n"
            f"{indent}        self.llm.wake_up()\n"
            f"{line}\n\n"
            f"{indent}if _unsloth_sleep_level is not None:\n"
            f"{indent}    self.llm.sleep(_unsloth_sleep_level)\n"
        )
        patched = patched[: match.start()] + wrapped + patched[match.end() :]
    return patched


def _unsloth_patch_grpo_constant_objectives(function):
    """GDPO: zero objectives constant within a group, so a float32 mean residue cannot become an advantage."""
    anchor = "reward_k = (grouped - mean_k) / (std_k + 1e-4)\n"
    match = re.search(r"\n([ \t]*)" + re.escape(anchor), function)
    if match is None or function.count(anchor) != 1:
        return function
    return function.replace(
        anchor,
        anchor
        + match.group(1)
        + "reward_k = _unsloth_grpo_zero_constant_objectives(grouped, reward_k)\n",
    )


def _unsloth_clipped_prompts(processing_class, texts, pictures, prompt_ids, prompt_mask, lengths):
    """The texts with every cut row shortened like its ids, and vLLM's inputs if a text batch was cut."""
    import re
    import warnings

    rows = [
        [token for token, keep in zip(*row) if keep]
        for row in zip(prompt_ids.tolist(), prompt_mask.tolist())
    ]
    if all(len(row) >= length for row, length in zip(rows, lengths)):
        return texts, None
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    soft, start, end = (
        getattr(tokenizer, name, None) or getattr(processing_class, name, None)
        for name in ("image_token", "boi_token", "eoi_token")
    )
    texts = list(texts)
    for i, (row, length) in enumerate(zip(rows, lengths)):
        if len(row) >= length:
            continue
        text = tokenizer.decode(row, skip_special_tokens = False, clean_up_tokenization_spaces = False)
        count = len(pictures[i] or ()) if pictures else 0
        if count:
            # Undo what the processor made of each picture: it runs again on this text.
            marker = next((x for x in (soft, start) if x and x in texts[i]), None)
            before = after = ""
            if start and (marker == start or start not in texts[i]):
                before, after = f"(?:{re.escape(start)})?", f"(?:{re.escape(end or '')})?"
                if (getattr(processing_class, "full_image_sequence", None) or "").startswith(
                    "\n\n"
                ):
                    before, after = f"(?:(?:\n\n)?{re.escape(start)})?", after + "(?:\n\n)?"
            if marker is not None and soft:
                run = f"{before}(?:{re.escape(soft)})+{after}"
                text = re.sub(run, lambda _: marker, text)
                if text.startswith(marker):
                    # With the words between them cut, pictures run together at the start.
                    text = marker * (count - text.count(marker)) + text
            if marker is None or text.count(marker) != count:
                warnings.warn(
                    "Unsloth: a prompt with a picture is over `max_prompt_length` and cannot be shortened for "
                    "generation, which reads all of it. Set `max_prompt_length = None` in GRPOConfig."
                )
                continue
        texts[i] = text
    # Ids, not text: vLLM would put a BOS before a cut text, and a cut can split a character.
    return texts, None if pictures else [{"prompt_token_ids": row} for row in rows]


RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_clipped_prompts))


# TRL 0.19.0 passed skip_special_tokens = True where it should be False.
def grpo_trainer__generate_and_score_completions(function_name, function):
    if function_name != "_generate_and_score_completions":
        return function

    function = _unsloth_patch_grpo_truncation_check(function)
    function = function.replace(
        "prompt_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False",
        "prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False",
    )

    line_to_replace = 'batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size'

    replacement_lines_head = """
        max_left_pad = None
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size
        # Which name carries "this batch has images" moved twice, and at the bottom of the
        # declared window neither name exists: 0.20.0 through 0.23.1 bind has_images, 0.24.0
        # and up bind images, and 0.18.2 / 0.19.1 have no vision path at all, so every batch
        # there is text only. Probing has_images and falling back to images without a third
        # branch made the floor raise NameError out of the except handler and killed training.
        try:
            _unsloth_text_only = not has_images
        except NameError:
            try:
                _unsloth_text_only = images is None
            except NameError:
                _unsloth_text_only = True
        try:
            _unsloth_video_images = images
        except NameError:
            _unsloth_video_images = None
        try:
            _unsloth_video_prompts = prompts
        except NameError:
            _unsloth_video_prompts = []
        _unsloth_video_kwargs = _unsloth_grpo_video_inputs(
            self, _unsloth_video_prompts, _unsloth_video_images
        )
        if _unsloth_video_kwargs is not None:
            _unsloth_text_only = False
        if _unsloth_text_only:
            # Left pad prompt before calculation old and ref hidden states
            left_pad_tokens_per_prompt = calculate_pad_tokens_in_prompt(prompt_completion_ids, logits_to_keep, self.processing_class.pad_token_id)
            max_left_pad = torch.max(left_pad_tokens_per_prompt).item()
        # A plain transformers / PEFT model (not loaded through FastLanguageModel) has no for_training.
        if hasattr(self.model, 'for_training'):
            _use_gc = self.model._unsloth_gradient_checkpointing if hasattr(self.model, '_unsloth_gradient_checkpointing') else getattr(self.args, 'gradient_checkpointing', True)
            # Set up without checkpointing: it is still True here only when the config asked for it by name.
            if _use_gc is False: _use_gc = getattr(self.args, 'gradient_checkpointing', False)
            self.model.for_training(use_gradient_checkpointing=_use_gc)
            # Score held-out completions in the same mode as the loss, without disabling checkpointing.
            if mode == "eval":
                self.model.eval()"""

    # TRL 0.22.x-0.23.x has no forward_kwargs / num_images, so a multi-image row is sliced as several rows.
    _legacy_vision_prologue = """
        _unsloth_legacy_vision = {}
        try:
            # Gated the way TRL 0.24.0 gates forward_kwargs ("if images is not None"): a text only
            # batch must forward nothing. Gemma 3's processor returns token_type_ids even with no
            # images, and both PrefixGrouper and sequence packing are keyed on that name being
            # absent, so copying it across would quietly cost a text run both fast paths.
            if has_images and images is not None:
                _unsloth_legacy_vision = _unsloth_grpo_vision_inputs(prompt_inputs)
                _unsloth_legacy_vision["num_images"] = [
                    len(_unsloth_cell) if _unsloth_cell else 0
                    for _unsloth_cell in (
                        _unsloth_grpo_image_cell(_unsloth_image) for _unsloth_image in images
                    )
                ]
                _unsloth_legacy_vision = {
                    _unsloth_key: _unsloth_value
                    for _unsloth_key, _unsloth_value in _unsloth_legacy_vision.items()
                    if _unsloth_value is not None
                }
            if _unsloth_legacy_vision.get("pixel_values", None) is None:
                # An image column whose cells are all empty: a text batch wearing one.
                _unsloth_legacy_vision.pop("token_type_ids", None)
                _unsloth_legacy_vision.pop("mm_token_type_ids", None)
            # TRL 0.24.0 extends these with zeros over the completion before the very same call
            # (grpo_trainer.py, "If token_type_ids are used, extend them with zeros"); 0.22.x-0.23.x
            # never forwarded them at all, so the processor's prompt length tensor would not fit a
            # prompt+completion forward. Only the prompt width is widened; every other width is
            # dropped rather than sent, including one that happens to equal prompt+completion, which
            # on these versions can only be an untruncated prompt whose tokens sit at the wrong
            # offsets after max_prompt_length moved them.
            for _unsloth_key in ("token_type_ids", "mm_token_type_ids"):
                _unsloth_ids = _unsloth_legacy_vision.get(_unsloth_key, None)
                if _unsloth_ids is None:
                    continue
                if (
                    getattr(_unsloth_ids, "ndim", 0) == 2
                    and _unsloth_ids.shape[0] == prompt_completion_ids.shape[0]
                    and _unsloth_ids.shape[1] == prompt_ids.shape[1]
                ):
                    _unsloth_legacy_vision[_unsloth_key] = torch.cat(
                        [_unsloth_ids, _unsloth_ids.new_zeros(completion_ids.shape)], dim = 1
                    )
                else:
                    _unsloth_legacy_vision.pop(_unsloth_key, None)
        except NameError:
            _unsloth_legacy_vision = {}"""

    _legacy_vision_trl = 'pixel_values=prompt_inputs.get("pixel_values")' in function
    replacement_lines = replacement_lines_head + (
        _legacy_vision_prologue if _legacy_vision_trl else ""
    )

    function = function.replace(line_to_replace, replacement_lines)

    # TRL 0.22.x-0.23.x passes no image counts, so the chunker cannot split images per sample.
    _legacy_vision_call = re.compile(
        r"(^[ \t]+)pixel_values=prompt_inputs\.get\(\"pixel_values\"\),\n"
        r"[ \t]+image_grid_thw=prompt_inputs\.get\(\"image_grid_thw\"\),\n"
        r"[ \t]+pixel_attention_mask=prompt_inputs\.get\(\"pixel_attention_mask\"\),\n"
        r"[ \t]+image_sizes=prompt_inputs\.get\(\"image_sizes\"\),\n",
        re.MULTILINE,
    )
    function, _legacy_vision_calls = _legacy_vision_call.subn(
        r"\1**_unsloth_legacy_vision,\n",
        function,
    )
    # TRL 0.22.2-0.23.1 needs these rewrites, 0.24.0+ needs none.
    _legacy_vision_unplumbed = (
        _legacy_vision_calls == 0 and 'prompt_inputs.get("pixel_values")' in function
    )
    if _legacy_vision_unplumbed:
        _warn_once(
            "grpo_legacy_vision_calls",
            "Unsloth: the GRPO reference logprob call sites changed shape, so a multi "
            "image batch is being sliced there without its image counts.",
        )

    # Keep TRL's old logprob gate: forcing it on for vLLM is a wasted forward.

    pattern_to_find = re.compile(
        r"(^\s*)all_logprobs = \[.*?for output in outputs\.outputs\s*\]",
        re.DOTALL | re.MULTILINE,
    )

    # The RLTrainer_replacement template in rl.py injects sanitize_logprob at module level.
    replacement_text = (
        r"\1all_logprobs = [\n"
        r"\1    [sanitize_logprob(next(iter(logprob.values()))) for logprob in output.logprobs]\n"
        r"\1    for outputs in all_outputs\n"
        r"\1    for output in outputs.outputs\n"
        r"\1]"
    )

    function, num_replacements = pattern_to_find.subn(replacement_text, function)

    found = re.findall(
        r"\n(([ ]{8,})if self\.max_prompt_length is not None:.*?\2if self\.use_vllm:)",
        function,
        flags = re.DOTALL | re.MULTILINE,
    )
    if len(found) != 0:
        replace_part, spacing = found[0]
        removed_comments = re.sub(r"\#[^\n]{1,}", "", replace_part)
        splits = removed_comments.split("\n")
        if (
            sum(re.match(rf"{spacing}[^\s]", x) is not None for x in splits) == 2
            and len(spacing) >= 8
            # The regex also matches TRL 0.18.2 / 0.19.1, which lack the emitted symbols.
            and "truncate_with_protected_tokens" in replace_part
        ):
            # getattr: an unset id means nothing to protect, not AttributeError in generated code.
            new_replacement = f"""\n{spacing}_unsloth_clipped_ids = None
{spacing}if self.max_prompt_length is not None:
            # If max_prompt_length is set, we trim the prompt to keep only the last `max_prompt_length` tokens.
            # Then we decode those tokens back into text. We manually remove leading pad tokens from the decoded text,
            # because we can't use `skip_special_tokens=True` (some special tokens are still needed for generation).
            protected = [
                getattr(self, "image_token_id", None),
                getattr(self, "vision_start_token_id", None),
                getattr(self, "vision_end_token_id", None),
            ]
            # Transformers 5 calls Gemma 3's start marker image_token; the picture's own tokens must stay too.
            protected.append(
                getattr(getattr(self.processing_class, "tokenizer", None), "image_token_id", None)
            )
            protected = [token for token in protected if token is not None]
            _unsloth_lengths = prompt_mask.sum(1).tolist()
            prompt_ids, prompt_mask = truncate_with_protected_tokens(
                prompt_ids, prompt_mask, self.max_prompt_length, protected
            )

            prompts_text = [re.sub(rf"^({{re.escape(self.pad_token)}})+", "", text) for text in prompts_text]

            # The chat template inserts a single image token into the prompt text. However, when this text is later
            # tokenized, the single image token string is expanded into multiple image token IDs, depending on the
            # image size. Since we're detokenizing here, we may see repeated image tokens in the decoded text. We
            # collapse them back into a single token string to match the original template.
            if self.image_token is not None:
                prompts_text = [
                    re.sub(rf"({{re.escape(self.image_token)}})+", self.image_token, text) for text in prompts_text
                ]
            # The loss scores the clipped prompt, so the answers must be written for it too.
            prompts_text, _unsloth_clipped_ids = _unsloth_clipped_prompts(
                self.processing_class, prompts_text, kwargs.get("images"), prompt_ids, prompt_mask, _unsloth_lengths
            )
        # Generate completions using either vLLM or regular generation
        if self.use_vllm:"""
            function = function.replace(replace_part, new_replacement)
            function = function.replace(
                "all_gather_object(gathered_prompts, prompts_text,",
                "all_gather_object(gathered_prompts, _unsloth_clipped_ids or prompts_text,",
            )
            function = function.replace(
                "all_prompts_text = prompts_text\n",
                "all_prompts_text = _unsloth_clipped_ids or prompts_text\n",
            )

    # The LLM path moves left padding to the right, so Unsloth adjusts the vLLM sampling logprobs itself.
    string_to_find = "if self.use_vllm and self.vllm_importance_sampling_correction:"

    # A subclass objective reads TRL's old_per_token_logps and ratio, so TRL's own path stays live for it.
    replacement_string = (
        "if _unsloth_grpo_subclass_owner(self) is not None and self.use_vllm "
        "and self.vllm_importance_sampling_correction:"
    )

    function = function.replace(string_to_find, replacement_string)

    string_to_find = """        if "image_sizes" in prompt_inputs:
            output["image_sizes"] = prompt_inputs["image_sizes"]"""

    # 0.22.x-0.23.x saves only four processor keys; copy the rest so both policies see one batch.
    replacement_string = """        if "image_sizes" in prompt_inputs:
            output["image_sizes"] = prompt_inputs["image_sizes"]
        try:
            for _vision_key, _vision_value in _unsloth_legacy_vision.items():
                if _vision_value is not None and _vision_key not in output:
                    output[_vision_key] = _vision_value
        except NameError:
            pass
        if max_left_pad is not None:
            output["max_left_pad"] = torch.tensor(prompt_ids.shape[0] * [max_left_pad]).unsqueeze(-1)
        try:
            if self.use_vllm and getattr(self, "vllm_importance_sampling_correction", False):
                output["sampling_per_token_logps"] = sampling_per_token_logps
        except NameError:
            output["sampling_per_token_logps"] = None"""

    function = function.replace(string_to_find, replacement_string)

    # TRL 0.24.0+ keeps only x["prompt"], so store per-sample chat_template_kwargs on self first.
    _metadata_extraction = (
        "\n"
        "        # Unsloth: Extract per-sample chat_template_kwargs before metadata is lost\n"
        "        _ct_ = getattr(self.processing_class, 'chat_template', None) or ''\n"
        "        _sk_ = {'prompt', 'chosen', 'rejected', 'completion', 'messages', 'label',\n"
        "                'images', 'image', 'videos', 'video', 'audios', 'audio'}\n"
        "        self._unsloth_batch_chat_kwargs = []\n"
        "        for _inp_ in inputs:\n"
        "            _kw_ = {}\n"
        "            if isinstance(_inp_, dict):\n"
        "                for _k_ in _inp_.keys() - _sk_:\n"
        "                    if _k_ in _ct_ and _k_ != 'tools' and isinstance(_inp_[_k_], str):\n"
        "                        _kw_[_k_] = _inp_[_k_]\n"
        "                if 'tools' in _ct_ and _unsloth_row_tools(_inp_.get('tools')):\n"
        "                    _kw_['tools'] = _unsloth_row_tools(_inp_['tools'])\n"
        "                _kw_.update(_unsloth_row_template_options(_inp_, _ct_))\n"
        "            self._unsloth_batch_chat_kwargs.append(_kw_)\n"
    )
    _target_line = 'prompts = [x["prompt"] for x in inputs]'
    if _target_line in function:
        function = function.replace(
            _target_line,
            _target_line
            + _metadata_extraction
            + "        prompts = _unsloth_grpo_clean_video_prompts(prompts, self)\n",
        )

    # TRL builds the logprob forward kwargs from images only; add the batch's videos.
    _video_merge_anchor = "\n        else:\n            forward_kwargs = {}\n"
    if _video_merge_anchor in function:
        function = function.replace(
            _video_merge_anchor,
            _video_merge_anchor
            + "        if _unsloth_video_kwargs is not None:\n"
            + "            forward_kwargs = {**forward_kwargs, **_unsloth_video_kwargs}\n",
            1,
        )
    elif "images=images," in function and 'output["images"] = images' in function:
        _cleaned = "        prompts = _unsloth_grpo_clean_video_prompts(prompts, self)\n"
        function = function.replace(
            _cleaned,
            _cleaned + "        self._unsloth_video_rollout = [prompts, None]\n",
        )
        function = function.replace(
            "_unsloth_video_kwargs = _unsloth_grpo_video_inputs(",
            "_unsloth_video_kwargs = _unsloth_grpo_video_batch(",
        )
        function = function.replace(
            "        if _unsloth_video_kwargs is not None:\n            _unsloth_text_only = False\n",
            "        forward_kwargs = dict(_unsloth_video_kwargs or {})\n"
            "        if _unsloth_video_kwargs is not None:\n            _unsloth_text_only = False\n",
        )
        function, _scored = re.subn(
            r"\n([ \t]+)images=images,\n([ \t]+sampling_mask=)",
            r"\n\1images=images,\n\1**forward_kwargs,\n\2",
            function,
        )
        if (
            _scored != function.count("self._get_per_token_logps_and_entropies(")
            or "self._unsloth_video_rollout = [prompts, None]\n" not in function
            or "forward_kwargs = dict(_unsloth_video_kwargs or {})" not in function
        ):
            _warn_grpo_video_patch("the scoring call")
    elif "_unsloth_grpo_video_inputs(" in function:
        function = function.replace(
            "        if _unsloth_video_kwargs is not None:\n            _unsloth_text_only = False\n",
            "        if _unsloth_video_kwargs is not None:\n"
            "            raise NotImplementedError(\n"
            "                'Unsloth: video GRPO needs TRL 1.0 or newer: pip install trl==1.20.0'\n"
            "            )\n",
        )

    _output_extras = """
        try:
            _unsloth_vision_output = _unsloth_grpo_vision_inputs(forward_kwargs)
        except NameError:
            _unsloth_vision_output = {}
        for _vision_key, _vision_value in _unsloth_vision_output.items():
            if _vision_value is not None and _vision_key not in output:
                output[_vision_key] = _vision_value
        if max_left_pad is not None:
            output["max_left_pad"] = torch.tensor(prompt_ids.shape[0] * [max_left_pad]).unsqueeze(-1)
        try:
            if self.use_vllm and getattr(self, "vllm_importance_sampling_correction", False):
                output["sampling_per_token_logps"] = sampling_per_token_logps
        except NameError:
            output["sampling_per_token_logps"] = None"""

    # Longest first: the short anchor strands TRL 1.7.0's num_tiles line. unsloth#6960.
    _num_images_anchors = (
        """        if images is not None:
            output["num_images"] = num_images
            if num_tiles is not None:
                output["num_tiles"] = num_tiles""",
        """        if images is not None:
            output["num_images"] = num_images""",
        """        if images is not None:
            output["images"] = images""",
    )
    for _anchor in _num_images_anchors:
        if _anchor in function:
            function = function.replace(_anchor, _anchor + _output_extras)
            break
    else:
        if 'output["num_images"]' in function or 'output["images"]' in function:
            _warn_once(
                "grpo_output_num_images",
                "Unsloth: the GRPO num_images output block changed shape, so "
                "max_left_pad and the vLLM sampling logprobs are not being saved.",
            )

    if trl_version >= Version("0.24.0"):
        string_to_find = "        rewards_per_func = self._calculate_rewards(inputs, prompts, completions, completion_ids_list)"
        # With tools the rewards read the turns. TRL 1.15 dropped completions_text, 1.21 prompts_text.
        replacement_string = (
            "        _unsloth_reward_locals = locals()\n"
            "        prompts_text = _unsloth_reward_locals.get('prompts_text')\n"
            "        if images is not None and not getattr(self, 'tools', None):\n"
            "            if prompts_text is None:\n"
            "                prompts_text = self.processing_class.batch_decode(prompt_ids, skip_special_tokens=True)\n"
            "            completions_text = _unsloth_reward_locals.get('completions_text')\n"
            "            if completions_text is None:\n"
            "                completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)\n"
            "            self._unsloth_reward_messages = (prompts, completions)\n"
            "            try:\n"
            "                rewards_per_func = self._calculate_rewards(inputs, prompts_text, completions_text, completion_ids_list)\n"
            "            finally:\n"
            "                self._unsloth_reward_messages = None\n"
            "        else:\n"
            "            rewards_per_func = self._calculate_rewards(inputs, prompts, completions, completion_ids_list)\n"
            # On CPython <= 3.12 a later locals() call would make a cycle that keeps rollout tensors alive.
            "        del _unsloth_reward_locals"
        )
        function = function.replace(string_to_find, replacement_string)

    _generate_return = """        ) = self._generate(prompts)"""
    if _generate_return in function and "_unsloth_clear_stateful_mrope" not in function:
        function = function.replace(
            _generate_return,
            _generate_return
            + """

        _unsloth_clear_stateful_mrope(
            self.accelerator.unwrap_model(self.model, keep_fp32_wrapper = False)
        )""",
        )

    if "wake_up()" not in function:
        # TRL v0.23.0 added its own sleep handling (commit edbe823), so do not redo it.
        function = _unsloth_wrap_vllm_generate_with_sleep(function)

    _mm_alignment = """
        if (
            "mm_token_type_ids" in forward_kwargs
            or "image_grid_thw" in forward_kwargs
            or "video_grid_thw" in forward_kwargs
        ):
            _mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
                self.processing_class,
                prompt_completion_ids,
                forward_kwargs.get("mm_token_type_ids", None),
                completion_ids = completion_ids,
            )
            if _mm_token_type_ids is not None:
                forward_kwargs["mm_token_type_ids"] = _mm_token_type_ids
"""
    _tool_image_marker = (
        "        # For VLM tool images: build token type IDs from the full prompt_completion_ids."
    )
    if _tool_image_marker in function:
        function = function.replace(_tool_image_marker, _mm_alignment + "\n" + _tool_image_marker)
    else:
        _tt_search = (
            'if "token_type_ids" in forward_kwargs:\n'
            '            token_type_ids = forward_kwargs["token_type_ids"]\n'
            '            forward_kwargs["token_type_ids"] = torch.cat(\n'
            "                [token_type_ids, token_type_ids.new_zeros(completion_ids.shape)], dim=1\n"
            "            )"
        )
        function = function.replace(_tt_search, _tt_search + "\n" + _mm_alignment.rstrip())

    _save_search = (
        'if "token_type_ids" in forward_kwargs:\n'
        '            output["token_type_ids"] = forward_kwargs["token_type_ids"]'
    )
    if 'output["mm_token_type_ids"]' not in function:
        _save_replace = (
            _save_search + "\n"
            '        if "mm_token_type_ids" in forward_kwargs:\n'
            '            output["mm_token_type_ids"] = forward_kwargs["mm_token_type_ids"]'
        )
        function = function.replace(_save_search, _save_replace)

    if re.search(r"\btool_mask\b", function) and 'output["tool_mask"]' not in function:
        function = function.replace(
            "        return output",
            "        if tool_mask is not None:\n"
            '            output["tool_mask"] = tool_mask\n'
            "        return output",
        )

    # Anchors for TRL >= 1.0.0, then 0.22.x-0.23.x.
    _image_cell_anchors = (
        (
            'images = [[example.get("image")] if example.get("image") is not None else None for example in inputs]',
            'images = [_unsloth_grpo_image_cell(example.get("image")) for example in inputs]',
        ),
        (
            'kwargs = {"images": [[img] for img in images]}',
            'kwargs = {"images": [_unsloth_grpo_image_cell(img) or [] for img in images]}',
        ),
    )
    _image_cell_normalised = False
    _legacy_image_cell = False
    for _index, (_old_cell, _new_cell) in enumerate(_image_cell_anchors):
        if _old_cell in function:
            function = function.replace(_old_cell, _new_cell)
            _image_cell_normalised = True
            # The legacy spelling is the only one whose placeholders are sized elsewhere.
            _legacy_image_cell = _index == 1

    # TRL 0.22.x-0.23.x hardcodes one image placeholder per example.
    _placeholder_old = (
        "            for prompt in prompts:\n"
        "                if isinstance(prompt, list):  # i.e., when using conversational data\n"
        "                    prepare_multimodal_messages(prompt, num_images=1)"
    )
    # Empty cells take zero placeholders; on TRL 0.24.0+ an all-empty column becomes text, else IndexError.
    _placeholder_new = (
        '            if kwargs.get("images") and all(\n'
        '                _unsloth_cell == [] for _unsloth_cell in kwargs["images"]\n'
        "            ):\n"
        "                kwargs = {}\n"
        "                has_images = False\n"
        '            for prompt, _unsloth_cell in zip(prompts, kwargs.get("images", [])):\n'
        "                if isinstance(prompt, list):  # i.e., when using conversational data\n"
        "                    prepare_multimodal_messages(\n"
        "                        prompt, num_images=len(_unsloth_cell) if _unsloth_cell else 0\n"
        "                    )"
    )
    # TRL 0.24.0+ sizes placeholders itself.
    _placeholder_sized = not _legacy_image_cell
    if _placeholder_old in function:
        function = function.replace(_placeholder_old, _placeholder_new)
        _placeholder_sized = True

    # Legacy TRL logprob calls lack image counts: refuse multi-image rows (with `self`, only in vLLM server mode).
    _guard_argument = ""
    if not _image_cell_normalised or _legacy_vision_unplumbed or not _placeholder_sized:
        pass
    elif _legacy_image_cell:
        _guard_argument = ", self"
    if (
        _guard_argument
        or not _image_cell_normalised
        or _legacy_vision_unplumbed
        or (not _placeholder_sized)
    ):
        _signature = re.search(
            r"([ \t]*)def _generate_and_score_completions\((?:[^()]|\([^()]*\))*\)[^\n]*:\n",
            function,
        )
        if _signature is None:
            _warn_once(
                "grpo_image_column",
                "Unsloth: could not install the GRPO singular `image` column "
                "normalisation; a column holding a list of images may fail inside the "
                "processor. See https://github.com/unslothai/unsloth/issues/3605",
            )
        else:
            _indent = _signature.group(1) + "    "
            function = (
                function[: _signature.end()]
                + f"{_indent}_unsloth_reject_grpo_image_list(inputs{_guard_argument})\n"
                + function[_signature.end() :]
            )

    function = _unsloth_patch_grpo_constant_objectives(function)

    # ScaleRL weights need the group layout, which only exists here: the loss sees shuffled micro-batches.
    _zero_std_anchor = (
        'self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())'
    )
    _return_anchor = "\n        return output"
    if function.count(_zero_std_anchor) == 1 and function.count(_return_anchor) == 1:
        function = function.replace(
            _zero_std_anchor,
            _zero_std_anchor + "\n"
            "        _unsloth_sample_weight = _unsloth_grpo_sample_weight(\n"
            "            self, mode, rewards_per_func, completion_mask, locals().get('tool_mask'), process_slice,\n"
            "        )",
        )
        function = function.replace(
            _return_anchor,
            "\n        if _unsloth_sample_weight is not None:\n"
            '            output["unsloth_sample_weight"] = _unsloth_sample_weight' + _return_anchor,
        )
    elif _unsloth_grpo_sample_weight_mode() is not None:
        _warn_once(
            "grpo_sample_weight",
            "Unsloth: UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION could "
            "not be installed for this TRL version and are ignored.",
        )

    # TRL >= 1.20 skips pi_old under vLLM IS if generation is aligned; our loss needs it unless flags below opt out.
    function = re.sub(
        r"(\n[ \t]*if self\.args\.gradient_accumulation_steps % generate_every != 0):[ \t]*\n",
        r"\1 or (self.use_vllm and getattr(self, 'vllm_importance_sampling_correction', False)):\n",
        function,
        count = 1,
    )
    _old_logps_if = re.search(
        r"\n([ \t]*)if self\.args\.gradient_accumulation_steps % generate_every != 0",
        function,
    )
    _old_logps_output = (
        "        if old_per_token_logps is not None:\n"
        '            output["old_per_token_logps"] = old_per_token_logps\n'
    )
    if (
        _old_logps_if is not None
        and function.count(_old_logps_output) == 1
        and "sampling_per_token_logps" in function
    ):
        _indent = _old_logps_if.group(1)
        function = (
            function[: _old_logps_if.start()]
            + f"\n{_indent}_unsloth_rollout_logps = locals().get('sampling_per_token_logps')\n"
            + f"{_indent}_unsloth_rollout_old = _unsloth_grpo_rollout_logps_as_old(\n"
            + f"{_indent}    self, _unsloth_rollout_logps, completion_mask, locals().get('tool_mask'),\n"
            + f"{_indent})\n"
            # Aligned generation under vLLM IS: pi_old is the policy the loss scores, so skip that forward.
            + f"{_indent}_unsloth_old_from_new = (not _unsloth_rollout_old) and _unsloth_grpo_old_logps_from_new(self)\n"
            # num_iterations > 1, aligned: the first loss pass scores pi_old and keeps it for the later ones.
            + f"{_indent}_unsloth_old_store = (not _unsloth_rollout_old) and (not _unsloth_old_from_new) and _unsloth_grpo_old_logps_store(self)\n"
            + f"{_indent}if _unsloth_rollout_old or _unsloth_old_from_new or _unsloth_old_store:\n"
            + f"{_indent}    old_per_token_logps = None\n"
            + f"{_indent}el"
            + function[_old_logps_if.start() + 1 + len(_indent) :]
        )
        function = function.replace(
            _old_logps_output,
            _old_logps_output + "        if _unsloth_rollout_old:\n"
            '            output["unsloth_rollout_logps_as_old"] = torch.ones(\n'
            "                completion_ids.size(0), dtype = torch.bool, device = completion_ids.device\n"
            "            )\n"
            # Older TRL (0.23.x) keeps the rollout logprobs only with the IS correction on.
            '            output["sampling_per_token_logps"] = _unsloth_rollout_logps\n'
            "        if _unsloth_old_from_new:\n"
            '            output["unsloth_old_logps_from_new"] = torch.ones(\n'
            "                completion_ids.size(0), dtype = torch.bool, device = completion_ids.device\n"
            "            )\n"
            "        if _unsloth_old_store:\n"
            '            output["unsloth_old_logps_store"] = torch.ones(\n'
            "                completion_ids.size(0), dtype = torch.bool, device = completion_ids.device\n"
            "            )\n",
        )
    elif os.environ.get("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "0") == "1":
        _warn_once(
            "grpo_rollout_logps_as_old",
            "Unsloth: UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD could not be installed for this TRL "
            "version and is ignored.",
        )

    # Colocated vLLM IS: request untruncated logprobs, set first so the flag describes this call's rollouts.
    _untruncated_header = re.search(
        r"\n?([ \t]*)def _generate_and_score_completions\([^)]*\)[^:\n]*:[ \t]*\n", function
    )
    if _untruncated_header is not None and "set_vllm_untruncated_logprobs" not in function:
        _body = re.match(r"([ \t]+)", function[_untruncated_header.end() :])
        _indent = _body.group(1) if _body else _untruncated_header.group(1) + "    "
        _setter = (
            "try:\n"
            "    from unsloth_zoo.vllm_utils import set_vllm_untruncated_logprobs as _unsloth_untruncated\n"
            "    import unsloth_zoo.rl_replacements as _unsloth_zoo_rl\n"
            "    _unsloth_needs_mask = getattr(_unsloth_zoo_rl, 'grpo_rollouts_need_sampling_mask', None)\n"
            "    _unsloth_llm = getattr(self, 'llm', None) or getattr(getattr(self, 'vllm_generation', None), 'llm', None)\n"
            "    self._unsloth_vllm_untruncated_logprobs = bool(_unsloth_untruncated(\n"
            "        bool(getattr(self, 'use_vllm', False))\n"
            "        and bool(getattr(self, 'vllm_importance_sampling_correction', False))\n"
            "        and _unsloth_llm is not None\n"
            "        and not (_unsloth_needs_mask is not None and _unsloth_needs_mask(self)),\n"
            "        _unsloth_llm,\n"
            "    ))\n"
            "except Exception:\n"
            "    self._unsloth_vllm_untruncated_logprobs = False\n"
        )
        function = (
            function[: _untruncated_header.end()]
            + textwrap.indent(_setter, _indent)
            + function[_untruncated_header.end() :]
        )

    function = _unsloth_rank_consistent_image_log(function)
    return function


# TRL gathers images only on ranks with images, so a mixed batch hangs: gate on rank-uniform logging flags.
_UNSLOTH_IMAGE_LOG = re.compile(
    r"^(?P<indent>[ \t]*)if (?P<pred>has_images|images is not None)(?P<extra> and self\.log_multimodal)?:\n"
    r"[ \t]+self\._logs\[\"(?P<key>images?)\"\]\.extend\(gather_object\(images\)\)\n",
    re.MULTILINE,
)


def _unsloth_rank_consistent_image_log(function):
    match = _UNSLOTH_IMAGE_LOG.search(function)
    if match is None or len(_UNSLOTH_IMAGE_LOG.findall(function)) != 1:
        return function
    i = match.group("indent")
    # TRL 0.20 - 0.23 log one image per row ("image", None when absent); 0.24+ a list per row ("images").
    empty = "None" if match.group("key") == "image" else "[]"
    replacement = (
        f"{i}if self.log_completions{match.group('extra') or ''}:\n"
        f"{i}    _unsloth_logged_images = gather_object(\n"
        f"{i}        images if {match.group('pred')} else [{empty} for _ in range(len(prompts))]\n"
        f"{i}    )\n"
        f"{i}    if any(\n"
        f"{i}        _x is not None and not (isinstance(_x, (list, tuple)) and len(_x) == 0)\n"
        f"{i}        for _x in _unsloth_logged_images\n"
        f"{i}    ):\n"
        f"{i}        self._logs[\"{match.group('key')}\"].extend(_unsloth_logged_images)\n"
    )
    return function[: match.start()] + replacement + function[match.end() :]


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__generate_and_score_completions)


def _unsloth_reward_completions(trainer, reward_func, completions):
    """With pictures the rewards get text, as user functions expect, but TRL's own ones index the messages."""
    messages = getattr(trainer, "_unsloth_reward_messages", None)
    while isinstance(reward_func, functools.partial):  # one of TRL's with options of its own
        reward_func = reward_func.func
    module = f"{getattr(reward_func, '__module__', '')}."
    return completions if messages is None or not module.startswith("trl.rewards.") else messages[1]


_JUDGE_BRANCH = re.compile(
    r"^([ \t]+)if is_conversational\((?:inputs\[0\]|\{\"prompt\": prompts\[0\]\})\):"
    r"(\n[ \t]+messages = \[.*?\bzip\()prompts, completions(.*?\bzip\()prompts, completions",
    re.MULTILINE | re.DOTALL,
)


def grpo_trainer_trl_rewards_read_messages(function_name, function):
    if function_name != "_calculate_rewards" or trl_version < Version("0.24.0"):
        return function
    # A reward model renders the messages with its own chat template, so it must not get the policy's text.
    function, found = _JUDGE_BRANCH.subn(
        r"\1_judge_prompts, _judge_answers = getattr(self, '_unsloth_reward_messages', None) or (prompts, completions)\n"
        r"\1if is_conversational({'prompt': _judge_prompts[0]}):"
        r"\2_judge_prompts, _judge_answers\3_judge_prompts, _judge_answers",
        function,
    )
    if found != 1:
        _warn_once(
            "grpo_judge_messages",
            "Unsloth: the GRPO reward model code changed shape, so with pictures a reward model scores the "
            "policy's prompt text instead of the messages.",
        )
    return re.sub(
        r"(\w+)(\(\s*prompts\s*=\s*prompts,\s*completions\s*=\s*)completions,",
        r"\1\2_unsloth_reward_completions(self, \1, completions),",
        function,
    )


RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_reward_completions))
RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer_trl_rewards_read_messages)
RL_FUNCTIONS["grpo_trainer"].append(rl_trainer_text_rows_in_image_batch)


def rl_trainer_single_bos_prompts(function_name, function):
    """Keeps one BOS on rendered text prompts; TRL 0.26 (RLOO: 0.27) and newer add another."""
    if function_name not in ("_tokenize_prompts", "_generate_single_turn"):
        return function
    return re.sub(
        r"self\.processing_class\((\s*)text=prompts(?=\)|, (?:padding|return_tensors)=)",
        r"_unsloth_tokenize_prompts(\1self.processing_class, prompts",
        function,
    )


for _single_bos_trainer in ("grpo_trainer", "rloo_trainer", "distillation_trainer"):
    RL_FUNCTIONS[_single_bos_trainer].append(rl_trainer_single_bos_prompts)
    RL_PRE_ITEMS[_single_bos_trainer].append(
        "from unsloth.utils.single_bos import tokenize_prompts as _unsloth_tokenize_prompts\n"
    )


def _unsloth_own_rollouts(self):
    rollout = getattr(self, "rollout_func", None)
    if rollout is not None:
        return not getattr(rollout, "_unsloth_tp_shared", False)
    return getattr(self, "use_vllm", False) and not getattr(self, "_unsloth_tp_shared_vllm", False)


def _unsloth_rollout_copies(self):
    if _unsloth_own_rollouts(self):
        return 1
    return getattr(self.accelerator, "_unsloth_tp_rollout_copies", 1)


def _unsloth_pipeline_peers(self):
    """The tensor parallel peers of a pipeline stage: its gathers leave them out."""
    if _unsloth_own_rollouts(self):
        return None
    return getattr(self.accelerator, "_unsloth_tp_reward_group", None)


def _unsloth_rollout_copy(self, rows):
    """One copy of world-gathered rows: tensor parallel peers gather duplicates, which shrink batch std."""
    copies = _unsloth_rollout_copies(self)
    world = self.accelerator.num_processes
    if copies == 1 or rows.dim() != 1 or rows.size(0) % world:
        return rows
    return rows.reshape(world // copies, copies, -1)[:, 0].reshape(-1)


def _unsloth_rollout_share(self, rows):
    """Peers take their replica's first-rank rewards, so stochastic rewards cannot split advantages."""
    peers = _unsloth_pipeline_peers(self)
    if peers is not None:
        rows = rows.contiguous()
        torch.distributed.broadcast(
            rows, src = torch.distributed.get_global_rank(peers, 0), group = peers
        )
        return rows
    copies = _unsloth_rollout_copies(self)
    world = self.accelerator.num_processes
    if copies == 1 or rows.dim() == 0 or rows.size(0) % world:
        return rows
    one = rows.reshape(world // copies, copies, -1, *rows.shape[1:])[:, :1]
    return one.expand(-1, copies, *one.shape[2:]).reshape(rows.shape)


def _unsloth_extend_rollout_log(self, columns, key, rows):
    """The completion table takes one copy of world-gathered rows; equal answers of one rank all stay."""
    copies = _unsloth_rollout_copies(self)
    world = self.accelerator.num_processes
    if copies > 1 and rows and len(rows) % world == 0:
        local = len(rows) // world
        rows = [row for i, row in enumerate(rows) if i // local % copies == 0]
        # TRL sizes the window for every rank, so the previous step's rows would stay in it.
        replicas = 1 if self.accelerator.split_batches else world // copies
        size = self.args.per_device_train_batch_size * self.args.steps_per_generation * replicas
        if columns[key].maxlen is not None and size < columns[key].maxlen:
            columns[key] = type(columns[key])(columns[key], maxlen = size)
    columns[key].extend(rows)


def _unsloth_keep_shared_rng(self):
    """Called before the rewards. Context parallel broadcasts its shuffled batch, so it needs no state."""
    if (
        self.model.training
        and getattr(self, "_context_parallel_manager", None) is None
        and (_unsloth_rollout_copies(self) > 1 or _unsloth_pipeline_peers(self) is not None)
    ):
        self._unsloth_shared_rng = torch.get_rng_state()


def _unsloth_shuffle_like_peers(self):
    """A reward can draw more random numbers on one peer: go back to the shared state, return the own one for afterwards."""
    shared = self.__dict__.pop("_unsloth_shared_rng", None)
    if shared is None:
        return None
    own = torch.get_rng_state()
    if torch.equal(own, shared):
        return None
    torch.set_rng_state(shared)
    return own


def _unsloth_same_tool_results(
    self,
    results,
    failures,
    blocks = True,
):
    """Tensor parallel peers build one conversation: they all read the answers the first one got from its tools."""
    if not getattr(self, "_unsloth_tensor_parallel", False) or _unsloth_own_rollouts(self):
        return results, failures
    from types import SimpleNamespace

    from unsloth.context_parallel import _broadcast_from_group_root
    from unsloth.models.tp_native import _tp_meshes

    mesh = _tp_meshes(self.model)[0]
    if mesh is None or mesh.size() == 1:
        return results, failures

    def as_text(value):  # what TRL writes into the message; content blocks (images) stay lists
        return value if blocks and isinstance(value, list) else str(value)

    if mesh.get_local_rank() == 0:
        results = [
            (row[0], as_text(row[1]))
            if isinstance(row, tuple)
            else [(name, as_text(value)) for name, value in row]
            for row in results
        ]
    return _broadcast_from_group_root(
        (results, failures), SimpleNamespace(group = mesh.get_group()), self.accelerator.device
    )


_TOOL_ANSWER_LOOPS = (
    # Grouped (GRPO of TRL 1.20+): the answers of all rows are there before the first message.
    (
        r"^([ \t]*)for idx in range\(len\(idxs_with_tool\)\):\n(?:\1[ \t]+\S.*\n|[ \t]*\n)*?"
        r"\1[ \t]+for name, result in tool_call_results\[idx\]:",
        "tool_call_results",
        "tool_call_results",
    ),
    # Row by row (TRL 0.28+).
    (
        r"^([ \t]*)for name, result in tool_call_results:",
        "tool_call_results",
        "tool_call_results",
    ),
    # Call by call (TRL 0.26 and 0.27).
    (
        r'^([ \t]*)tool_message = \{"role": "tool", "name": name, "content": str\(result\)\}',
        "((name, result),)",
        "[(name, result)]",
    ),
)


def grpo_trainer_tp_tool_results(function_name, function):
    """A loop of another shape stays as TRL wrote it."""
    if (
        function_name != "_tool_call_loop"
        or "_unsloth_same_tool_results(" in function
        or "tool_failure_count = 0" not in function
    ):
        return function
    blocks = "" if "isinstance(result, list)" in function else ", blocks = False"
    for loop, target, answers in _TOOL_ANSWER_LOOPS:
        found = list(re.finditer(loop, function, re.MULTILINE))
        if len(found) == 1:
            start = found[0].start()
            return (
                f"{function[:start]}{found[0].group(1)}{target}, tool_failure_count = "
                f"_unsloth_same_tool_results(self, {answers}, tool_failure_count{blocks})\n"
                f"{function[start:]}"
            )
    return function


def grpo_trainer_tp_rollout_statistics(function_name, function):
    if function_name == "_prepare_inputs":
        return re.sub(
            r"^([ \t]+)generation_batch = shuffle_sequence_dict\(generation_batch\)\n",
            r"\1_unsloth_own_rng = _unsloth_shuffle_like_peers(self)\n\g<0>"
            r"\1if _unsloth_own_rng is not None: torch.set_rng_state(_unsloth_own_rng)\n",
            function,
            flags = re.MULTILINE,
        )
    if function_name == "_generate_and_score_completions":
        function = re.sub(
            r"^([ \t]+)rewards_per_func = self\._calculate_rewards\(",
            r"\1_unsloth_keep_shared_rng(self)\n\g<0>",
            function,
            flags = re.MULTILINE,
        )
    if function_name not in ("_generate", "_generate_and_score_completions", "_calculate_rewards"):
        return function
    # The reward gather lives in _calculate_rewards on newer TRL, inline on older TRL.
    function = function.replace(
        "rewards_per_func = gather(rewards_per_func)",
        "rewards_per_func = _unsloth_rollout_share(self, gather(rewards_per_func))",
    )
    # Logged token counter only: the loss normalizer divides the gathered token sum by the world on purpose.
    function = re.sub(
        r"^([ \t]*self\.state\.num_input_tokens_seen \+= [^\n]*\.item\(\))[ \t]*$",
        r"\1 // _unsloth_rollout_copies(self)",
        function,
        flags = re.MULTILINE,
    )
    if function_name != "_generate_and_score_completions":
        return function
    table, found = re.subn(
        r"^([ \t]+)(self\._logs(?:\[\"(?:rewards|extra)\"\])?)\[([^\]\n]+)\]\.extend\((.+)\)$",
        r"\1_unsloth_extend_rollout_log(self, \2, \3, \4)",
        function,
        flags = re.MULTILINE,
    )
    # Every column or none: log() fails on columns of unequal length.
    if found == len(re.findall(r"self\._logs\b[^\n]*\.extend\(", function)):
        function = table
    for rows in ("rewards", "advantages", "rewards_per_func[:, i]"):
        one = f"_unsloth_rollout_copy(self, {rows})"
        function = function.replace(f"nanstd({rows})", f"nanstd({one})")
        function = re.sub(rf"(?<![\w.]){re.escape(rows)}\.std\(\)", f"{one}.std()", function)
    return function.replace(
        "if rewards.numel() > 1", "if _unsloth_rollout_copy(self, rewards).numel() > 1"
    )


for _trainer in ("grpo_trainer", "rloo_trainer"):
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_own_rollouts))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_rollout_copies))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_pipeline_peers))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_rollout_copy))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_rollout_share))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_extend_rollout_log))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_keep_shared_rng))
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_shuffle_like_peers))
    RL_FUNCTIONS[_trainer].append(grpo_trainer_tp_rollout_statistics)


def grpo_trainer_fix_maybe_apply_chat_template(function_name, function):
    spaces = function.find("def ")
    if spaces % 4 != 0:
        return function
    spaces += 4
    replacement = """
        _chat_template_ = getattr(self.processing_class, "chat_template", None)
        if _chat_template_ is None: _chat_template_ = ""
        _supported_keys_ = set(("prompt", "chosen", "rejected", "completion", "messages", "label"))
        _batch_chat_kwargs_ = getattr(self, "_unsloth_batch_chat_kwargs", None)

        prompts_text = []
        for _idx_, _example_ in enumerate(__INPUTS__REPLACEMENT__):
            _tokenizer_kwargs_ = {}
            if type(_example_) is not dict:
                _example_ = {"prompt": _example_}
            _left_keys_ = _example_.keys() - _supported_keys_
            for k in _left_keys_:
                if k in _chat_template_:
                    v = _unsloth_row_tools(_example_[k]) if k == "tools" else _example_[k]
                    if type(v) is str or (k == "tools" and v):
                        _tokenizer_kwargs_[k] = v
            if _batch_chat_kwargs_ is not None and _idx_ < len(_batch_chat_kwargs_):
                _tokenizer_kwargs_.update(_batch_chat_kwargs_[_idx_])
            # TRL before 0.26 refuses a prompt that ends on a tool result; later TRL answers it like a user turn.
            if is_conversational(_example_) and _example_["prompt"][-1]["role"] == "tool":
                _x_ = self.processing_class.apply_chat_template(
                    _example_["prompt"], tokenize=False, add_generation_prompt=True, **_tokenizer_kwargs_
                )
            else:
                _x_ = maybe_apply_chat_template(_example_, self.processing_class, **_tokenizer_kwargs_)["prompt"]
            prompts_text.append(_x_)
    """
    replacement = textwrap.dedent(replacement).strip()
    replacement = textwrap.indent(replacement, spaces * " ")
    replacement = f"\n{replacement}\n"
    what = 'prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]'
    function = function.replace(what, replacement.replace("__INPUTS__REPLACEMENT__", "inputs"))

    """prompts_text = [
        maybe_apply_chat_template({"prompt": prompt}, self.processing_class)["prompt"] for prompt in prompts
    ]"""
    function = re.sub(
        r"prompts_text = \["
        r"[\s]{0,}"
        r"maybe_apply_chat_template\(\{[\"\']prompt[\"\'][\s]{0,}\:[\s]{0,}prompt[\s]{0,}\}[\s]{0,}\,[\s]{0,}self\.processing_class\)"
        r"\[[\"\']prompt[\"\']\] for prompt in prompts"
        r"[\s]{0,}"
        r"\]",
        replacement.replace("__INPUTS__REPLACEMENT__", "prompts"),
        function,
    )
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer_fix_maybe_apply_chat_template)


_TOOL_SUFFIX_EOS_TRIM = re.compile(
    r"\n(?P<indent>[ \t]+)if eos_positions:\n"
    r"(?P<body>[ \t]+prefix_ids = prefix_ids\[: ?eos_positions\[-1\] \+ 1\])"
)


def trainer__get_tool_suffix_ids(function_name, function):
    """Trim the tool prefix at its last EOS only if just whitespace follows: Gemma 4's last EOS ends the user turn."""
    if function_name != "_get_tool_suffix_ids":
        return function
    return _TOOL_SUFFIX_EOS_TRIM.sub(
        lambda m: (
            f"\n{m.group('indent')}if eos_positions and not self._tokenizer.decode("
            f"prefix_ids[eos_positions[-1] + 1 :]).strip():\n{m.group('body')}"
        ),
        function,
        count = 1,
    )


RL_FUNCTIONS["grpo_trainer"].append(trainer__get_tool_suffix_ids)
RL_FUNCTIONS["distillation_trainer"].append(trainer__get_tool_suffix_ids)


# In server mode or when a vLLM engine spans ranks, a rank leaving the tool loop early hangs or misroutes rows.
_TOOL_LOOP_WHILE = re.compile(
    r"^(?P<indent>[ \t]*)while idxs_with_tool(?P<rest> and [^\n]*)?:\n", re.MULTILINE
)
_TOOL_LOOP_EMPTY_BREAK = re.compile(
    r"^(?P<indent>[ \t]*)if not idxs_with_tool:(?P<tail>[^\n]*)\n", re.MULTILINE
)
_TOOL_LOOP_MULTIMODAL = re.compile(
    r"^(?P<indent>[ \t]*)(?P<kw>elif|if) multimodal_fields:", re.MULTILINE
)
_SERVER_PROCESS_SLICE = re.compile(
    r"^(?P<indent>[ \t]*)process_slice = slice\(\s*(?P<acc>(?:self\.)?accelerator)\.process_index \* len\(prompts\),"
    r"\s*\((?P=acc)\.process_index \+ 1\) \* len\(prompts\),?\s*\)",
    re.MULTILINE,
)


def _unsloth_sync_server_tool_loop(source):
    """All-or-nothing: a loop kept open without the gathered exit would spin to max_tool_calling_iterations."""

    def spans_ranks(indent):
        return (
            f"{indent}_unsloth_tool_llm = getattr(getattr(self, 'vllm_generation', None), 'llm', None)\n"
            f"{indent}if _unsloth_tool_llm is None:\n"
            f"{indent}    _unsloth_tool_llm = getattr(self, 'llm', None)\n"
            f"{indent}_unsloth_tool_engine_spans_ranks = self.use_vllm and self.vllm_mode == 'colocate' and max(\n"
            f"{indent}    getattr(_unsloth_tool_llm, '_unsloth_expert_parallel', None) or 1,\n"
            f"{indent}    getattr(_unsloth_tool_llm, '_unsloth_tensor_parallel', None) or 1,\n"
            f"{indent}) > 1\n"
        )

    if "_unsloth_tool_engine_spans_ranks" in source:
        return source
    if "Unsupported mode detected" in source:
        return source
    if "sync_processes" in source:
        # TRL's own sync covers server mode and its tensor parallel arg, not Unsloth's engines.
        import ast
        import textwrap

        syncs = list(re.finditer(r"^(?P<indent>[ \t]*)sync_processes = ", source, re.MULTILINE))
        if len(syncs) != 1:
            return source
        m = syncs[0]
        # The statement's last line from the parsed source: TRL may wrap it or end it with a comment.
        try:
            tree = ast.parse(textwrap.dedent(source))
        except SyntaxError:
            return source
        spans = [
            (n.lineno, n.end_lineno)
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "sync_processes" for t in n.targets)
        ]
        if len(spans) != 1 or spans[0][0] != source.count("\n", 0, m.start()) + 1:
            return source
        lines = source.splitlines(keepends = True)
        end = spans[0][1]
        if end == len(lines) and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        indent = m.group("indent")
        return (
            "".join(lines[:end])
            + spans_ranks(indent)
            + f"{indent}sync_processes = sync_processes or _unsloth_tool_engine_spans_ranks\n"
            + "".join(lines[end:])
        )
    whiles = list(_TOOL_LOOP_WHILE.finditer(source))
    breaks = list(_TOOL_LOOP_EMPTY_BREAK.finditer(source))
    if len(whiles) != 1 or len(breaks) != 1 or breaks[0].start() < whiles[0].end():
        return source
    w, b = whiles[0], breaks[0]
    indent = w.group("indent")
    new = (
        source[: w.start()]
        + spans_ranks(indent)
        + f"{indent}_unsloth_sync_tool_ranks = self.use_vllm and self.accelerator.num_processes > 1 and (\n"
        f"{indent}    self.vllm_mode == 'server' or _unsloth_tool_engine_spans_ranks\n"
        f"{indent})\n"
        + f"{indent}while (idxs_with_tool or _unsloth_sync_tool_ranks){w.group('rest') or ''}:\n"
        + source[w.end() : b.start()]
        + f"{b.group('indent')}if (\n"
        f"{b.group('indent')}    not any(gather_object([bool(idxs_with_tool)]))\n"
        f"{b.group('indent')}    if _unsloth_sync_tool_ranks else not idxs_with_tool\n"
        f"{b.group('indent')}):{b.group('tail')}\n" + source[b.end() :]
    )
    # A rank with nothing left must not index its empty multimodal subset.
    return _TOOL_LOOP_MULTIMODAL.sub(
        lambda m: f"{m.group('indent')}{m.group('kw')} multimodal_fields and idxs_with_tool:", new
    )


def _unsloth_rank_count_process_slice(source):
    return _SERVER_PROCESS_SLICE.sub(
        lambda m: (
            f"{m.group('indent')}_unsloth_rank_counts = gather_object([len(prompts)])\n"
            f"{m.group('indent')}_unsloth_rank_start = sum(_unsloth_rank_counts[: {m.group('acc')}.process_index])\n"
            f"{m.group('indent')}process_slice = slice(_unsloth_rank_start, _unsloth_rank_start + len(prompts))"
        ),
        source,
        count = 1,
    )


_TP_OUTPUT_ROWS = re.compile(
    r"^(?P<indent>[ \t]*)all_prompt_ids = \[output\.prompt_token_ids for output in all_outputs\]\n",
    re.MULTILINE,
)
_TP_OUTPUT_BOUNDS = re.compile(
    r"^(?P<indent>[ \t]*)local_rank_in_group = torch\.distributed\.get_rank\(group=self\.tp_group\)\n"
    r"(?:(?P=indent)[^\n]*\n)*?"
    r"(?P=indent)tp_slice = slice\([^\n]*\)\n",
    re.MULTILINE,
)


def _unsloth_tp_rows_local_ok(all_outputs, gathered_prompts):
    """Slice early only with one completion per request and logprobs on every row, else TRL nulls all logprobs."""
    if os.environ.get("UNSLOTH_VLLM_TP_LOCAL_OUTPUTS", "1") == "0":
        return False
    try:
        if len(all_outputs) != sum(len(x) for x in gathered_prompts):
            return False
        for request in all_outputs:
            if len(request.outputs) != 1:
                return False
            if request.outputs[0].logprobs is None:
                return False
        return True
    except Exception:
        return False


def _unsloth_tp_local_outputs(source):
    rows = list(_TP_OUTPUT_ROWS.finditer(source))
    bounds = list(_TP_OUTPUT_BOUNDS.finditer(source))
    convert = source.find("extract_logprobs(all_outputs)")
    if len(rows) != 1 or len(bounds) != 1 or convert == -1:
        raise ValueError("unknown TRL tensor parallel output layout")
    rows, bounds = rows[0], bounds[0]
    if (
        not (rows.start() < convert < bounds.start())
        or "gathered_prompts" not in source[: rows.start()]
    ):
        raise ValueError("unexpected TRL tensor parallel output order")
    indent, inner = rows.group("indent"), bounds.group("indent")
    copied = textwrap.indent(textwrap.dedent(bounds.group(0)), indent + "    ")
    early = (
        f"{indent}_unsloth_local_tp_outputs = self.tensor_parallel_size > 1 and "
        "_unsloth_tp_rows_local_ok(all_outputs, gathered_prompts)\n"
        f"{indent}if _unsloth_local_tp_outputs:\n"
        + copied
        + f"{indent}    all_outputs = all_outputs[tp_slice]\n"
    )
    late = f"{inner}if _unsloth_local_tp_outputs:\n{inner}    tp_slice = slice(None)\n"
    return (
        source[: rows.start()]
        + early
        + source[rows.start() : bounds.end()]
        + late
        + source[bounds.end() :]
    )


_TOOL_ROW_LOOP = re.compile(
    r"^(?P<indent>[ \t]*)for idx in range\(len\(idxs_with_tool\)\):\n", re.MULTILINE
)
_TOOL_ROW_ASYNC_RESULT = re.compile(
    r"asyncio\.run_coroutine_threadsafe\(\s*_run_async_tools\(async_coros\),\s*self\.async_loop\s*\)\.result\(\)"
)
_TOOL_ROW_CARRIED = (
    "idx",
    "idx_with_tool",
    "prompt_completion_tool",
    "async_coros",
    "tool_call_results",
)


def _unsloth_block_names(text, store):
    import ast
    import textwrap

    ctx = ast.Store if store else ast.Load
    tree = ast.parse(textwrap.dedent(text))
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx)}


def _unsloth_concurrent_tool_rows(source):
    """One gather for all rows: later rows' sync tools run before earlier rows' async tools finish."""
    if "_unsloth_tool_rows" in source:
        return source
    lines = source.split("\n")
    for match in _TOOL_ROW_LOOP.finditer(source):
        start = source.count("\n", 0, match.start())
        indent = match.group("indent")
        body_indent = None
        end = start + 1
        while end < len(lines):
            line = lines[end]
            if line.strip():
                width = len(line) - len(line.lstrip())
                if width <= len(indent):
                    break
                if body_indent is None:
                    body_indent = line[:width]
            end += 1
        body = lines[start + 1 : end]
        if body_indent is None or not _TOOL_ROW_ASYNC_RESULT.search("\n".join(body)):
            continue
        splits = [i for i, line in enumerate(body) if line == f"{body_indent}if async_coros:"]
        if len(splits) != 1:
            return source
        head, tail = body[: splits[0]], body[splits[0] :]
        while tail and not tail[-1].strip():
            tail.pop()
        trailing = body[splits[0] + len(tail) :]
        head_text, tail_text = "\n".join(head), "\n".join(tail)
        new_tail_text, count = _TOOL_ROW_ASYNC_RESULT.subn(
            "_unsloth_tool_row_results[idx]", tail_text
        )
        if count != 1:
            return source
        try:
            head_stores = _unsloth_block_names(head_text, True)
            tail_loads = _unsloth_block_names(new_tail_text, False)
            tail_stores = _unsloth_block_names(new_tail_text, True)
        except SyntaxError:
            return source
        if not set(_TOOL_ROW_CARRIED[1:]) <= head_stores:
            return source
        # Pass 2 only sees the carried names; refuse if TRL's tail reads any other name pass 1 sets.
        if (tail_loads & head_stores) - set(_TOOL_ROW_CARRIED) - tail_stores:
            return source
        carried = ", ".join(_TOOL_ROW_CARRIED)
        new_lines = (
            [
                f"{indent}from unsloth.models._grpo_tool_loop import run_tool_rows as _unsloth_run_tool_rows",
                f"{indent}_unsloth_tool_rows = []",
                lines[start],
            ]
            + head
            + [
                f"{body_indent}_unsloth_tool_rows.append(({carried}))",
                f"{indent}_unsloth_tool_row_results = (",
                f"{indent}    _unsloth_run_tool_rows(self.async_loop, [_row[3] for _row in _unsloth_tool_rows])",
                f"{indent}    if any(_row[3] for _row in _unsloth_tool_rows)",
                f"{indent}    else None",
                f"{indent})",
                f"{indent}for {carried} in _unsloth_tool_rows:",
            ]
            + new_tail_text.split("\n")
            + trailing
        )
        return "\n".join(lines[:start] + new_lines + lines[end:])
    return source


_POST_TOOL_GENERATE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<lhs>[A-Za-z_][\w, ]*) = self\._generate_single_turn\(\s*prompt_completion_tool_ids\s*,",
    re.MULTILINE,
)


def _unsloth_post_tool_budget(source):
    """Only TRL >= 1.0 passes the token ids into the post-tool generate call, so older TRL is skipped."""
    if "_unsloth_post_tool_budget_scope" in source:
        return source
    matches = list(_POST_TOOL_GENERATE.finditer(source))
    if len(matches) != 1:
        return source
    match = matches[0]
    open_paren = source.index("(", source.index("self._generate_single_turn", match.start()))
    depth = 0
    close = None
    for i in range(open_paren, len(source)):
        ch = source[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close = i
                break
    if close is None:
        return source
    line_end = source.find("\n", close)
    if line_end == -1:
        line_end = len(source)
    if source[close + 1 : line_end].strip():
        return source
    statement = source[match.start() : line_end]
    indent = match.group("indent")
    wrapped = "\n".join("    " + line if line.strip() else line for line in statement.split("\n"))
    new = (
        f"{indent}from unsloth.models._grpo_tool_loop import post_tool_budget_scope as _unsloth_post_tool_budget_scope\n"
        f"{indent}with _unsloth_post_tool_budget_scope(\n"
        f"{indent}    self,\n"
        f"{indent}    [len(_pct) - len(prompt_ids[_i]) for _i, _pct in zip(idxs_with_tool, prompt_completion_tool_ids)],\n"
        f"{indent}):\n" + wrapped
    )
    return source[: match.start()] + new + source[line_end:]


def trainer__tool_call_loop(function_name, function):
    if function_name != "_tool_call_loop":
        return function
    if os.environ.get("UNSLOTH_GRPO_CONCURRENT_TOOLS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        function = _unsloth_concurrent_tool_rows(function)
    if os.environ.get("UNSLOTH_GRPO_POST_TOOL_BUDGET", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        function = _unsloth_post_tool_budget(function)
    if os.environ.get("UNSLOTH_GRPO_SYNC_TOOL_LOOP", "1") == "0":
        return function
    return _unsloth_sync_server_tool_loop(function)


RL_FUNCTIONS["grpo_trainer"].append(trainer__tool_call_loop)
RL_FUNCTIONS["distillation_trainer"].append(trainer__tool_call_loop)
# After the rewrite that runs the async tools of all rows together, which must see TRL's own loop.
RL_PRE_ITEMS["distillation_trainer"].append(inspect.getsource(_unsloth_own_rollouts))
for _trainer in ("grpo_trainer", "distillation_trainer"):
    RL_PRE_ITEMS[_trainer].append(inspect.getsource(_unsloth_same_tool_results))
    RL_FUNCTIONS[_trainer].append(grpo_trainer_tp_tool_results)


# TRL 0.26-1.14.0 vLLM server keeps only prompts[::num_generations], so tool regen needs num_generations=1.
_TOOL_REGEN_CALL = re.compile(
    r"^(?P<call>(?P<indent>[ \t]*)(?:prompt_completion_tool_ids, )?post_tool_ids, post_tool_logprobs(?:, _)? = "
    r"self\._generate_single_turn\(\n)"
    r"(?P<args>.*?)(?P=indent)\)",
    re.MULTILINE | re.DOTALL,
)
_TOOL_REGEN_SIGNATURE = re.compile(
    r"^(?P<signature>[ \t]*def _generate_single_turn\(self, "
    r"(?:prompts: list|prompt_ids, images, multimodal_fields(?:, has_tool_images=False)?))\):",
    re.MULTILINE,
)
_TOOL_REGEN_DEFAULT = 'self.num_generations if mode == "train" else self.num_generations_eval'


def grpo_trainer__tool_regen_one_per_sample(function_name, function):
    if function_name == "_tool_call_loop" and "num_generations=1" not in function:
        return _TOOL_REGEN_CALL.sub(
            lambda m: (
                f"{m.group('call')}{m.group('args').rstrip().removesuffix(',')},\n"
                f"{m.group('indent')}    num_generations=1,\n{m.group('indent')})"
            ),
            function,
            count = 1,
        )
    if function_name == "_generate_single_turn" and _TOOL_REGEN_DEFAULT in function:
        function, changed = _TOOL_REGEN_SIGNATURE.subn(
            r"\g<signature>, *, num_generations=None):", function, count = 1
        )
        if changed:
            function = function.replace(
                f"num_generations = {_TOOL_REGEN_DEFAULT}",
                f"num_generations = ({_TOOL_REGEN_DEFAULT}) if num_generations is None else num_generations",
                1,
            )
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__tool_regen_one_per_sample)


# Model walks shared within one _unsloth_vllm_sync_peft_merged call, None outside it: each visits every module.
_unsloth_vllm_sync_walks = None


def _unsloth_vllm_once_per_sync(walk):
    @functools.wraps(walk)
    def shared(model):
        walks = _unsloth_vllm_sync_walks
        if walks is None:
            return walk(model)
        key = (walk, id(model))
        if key not in walks:
            walks[key] = walk(model)
        return walks[key]

    return shared


def _unsloth_vllm_shares_walks(sync):
    @functools.wraps(sync)
    def shared(trainer):
        global _unsloth_vllm_sync_walks
        _unsloth_vllm_sync_walks = {}
        try:
            return sync(trainer)
        finally:
            _unsloth_vllm_sync_walks = None

    return shared


def _unsloth_vllm_gguf_packed(module):
    return getattr(module, "_unsloth_gguf_packed_linear", False) and isinstance(
        getattr(module, "_parameters", {}).get("weight_packed"), torch.Tensor
    )


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_gguf_modules(model):
    """Keyed by id(weight_packed), since a packed GGUF base's `weight` is a new tensor on every read."""
    return {
        id(module._parameters["weight_packed"]): module
        for module in model.modules()
        if _unsloth_vllm_gguf_packed(module)
    }


@torch.no_grad()
def _unsloth_vllm_gguf_weight(module, lora = None):
    if module._parameters["weight_packed"].dim() != 2:
        raise RuntimeError(_UNSLOTH_VLLM_GGUF_EVICTED)
    weight = module.dequantize_weight()
    return weight if lora is None else _unsloth_vllm_merged_weight(lora, weight)


_UNSLOTH_VLLM_GGUF_EVICTED = (
    "Unsloth: a packed GGUF layer is evicted to the host (offload_layers), so it cannot be synced "
    "into vLLM. Keep every layer on the GPU, or serve the adapter with a LoRA-enabled vLLM server."
)


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_gguf_experts(model):
    return {
        id(param): param
        for param in model.parameters()
        if getattr(param, "packed_format", None) == "gguf"
    }


@torch.no_grad()
def _unsloth_vllm_gguf_expert_weight(stack, chunk_bytes = 256 * 2**20):
    """Decodes a few experts at a time, so the transient is one chunk, not a float32 copy of the stack."""
    if getattr(stack, "_unsloth_ep", None) is not None:
        raise RuntimeError(
            "Unsloth: a packed GGUF expert stack sharded by expert parallel holds only this rank's "
            "experts, so it cannot be synced into vLLM. Train without expert parallel, or serve the "
            "adapter with a LoRA-enabled vLLM server."
        )
    if stack.data.dim() != 3 or stack.data.numel() == 0:
        raise RuntimeError(_UNSLOTH_VLLM_GGUF_EVICTED)
    E, N, K = stack.packed_dims()
    dtype = stack.packed_dtype
    out = torch.empty(stack._original_shape, dtype = dtype, device = stack.device)
    step = max(1, chunk_bytes // max(1, N * K * 4))
    for start in range(0, E, step):
        end = min(E, start + step)
        out[start:end] = stack.dequantize_experts(start, end, dtype = dtype)
    return out


def _unsloth_vllm_quantized(model):
    # FSDP2 turns Params4bit into a DTensor, so also read the load flags the model keeps.
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return True
    # transformers marks every quantizer it loads; a dequantize = True load removes the marks.
    method = getattr(model, "quantization_method", None)
    # A packed GGUF load keeps quantization_method = "gguf", but its blocks are sent dequantized.
    if str(getattr(method, "value", method)).lower() == "gguf" and _unsloth_vllm_gguf_modules(
        model
    ):
        method = None
    if getattr(model, "is_quantized", False) is True or method:
        return True
    if getattr(model, "hf_quantizer", None) is not None:
        return True
    quantization_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if quantization_config:
        dequantize = (
            quantization_config.get("dequantize", False)
            if isinstance(quantization_config, dict)
            else getattr(quantization_config, "dequantize", False)
        )
        if not dequantize:
            return True
    for module in model.modules():
        # Packed integer weights (GPTQ / AWQ qweight, HQQ W_q) are not vLLM's layout.
        if isinstance(getattr(module, "qweight", None), torch.Tensor) or isinstance(
            getattr(module, "W_q", None), torch.Tensor
        ):
            return True
    for module in model.modules():
        # A packed GGUF Linear is sent dequantized, so it does not count as quantized for vLLM.
        packed = getattr(module, "_parameters", {}).get("weight_packed")
        if (
            isinstance(packed, torch.Tensor)
            and not packed.is_floating_point()
            and not _unsloth_vllm_gguf_packed(module)
        ):
            return True
    for param in model.parameters():
        if type(param).__name__ in ("Params4bit", "Int8Params"):
            return True
        if param.is_floating_point() and param.element_size() == 1:
            return True
        if getattr(param, "packed_format", None) is not None:
            return True
    return False


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_lora_layers(model):
    return [
        module
        for module in model.modules()
        if hasattr(module, "lora_A") and getattr(module, "base_layer", None) is not None
    ]


def _unsloth_vllm_sync_unsafe(model):
    if _unsloth_vllm_quantized(model):
        return True
    # TRL's own walk would send the uint8 blocks as `*.weight_packed`.
    if _unsloth_vllm_gguf_modules(model):
        return True
    if getattr(model, "peft_config", None):
        return True
    return len(_unsloth_vllm_lora_layers(model)) != 0


# LoRA layer classes with one dense base weight, which _unsloth_vllm_merged_weight can merge.
_UNSLOTH_VLLM_PLAIN_LORA = ("Linear", "Embedding", "Conv1d", "Conv2d", "Conv3d")
# LoRA variants PEFT itself cannot merge into the base weight (they condition on the input).
_UNSLOTH_VLLM_UNMERGEABLE_VARIANTS = ("ALora", "Arrow", "QALora")


def _unsloth_vllm_peft_type(config):
    peft_type = getattr(config, "peft_type", None)
    return str(getattr(peft_type, "value", peft_type))


# PEFT types whose merge writes into the base tensors (no module swap, no per-input routing).
_UNSLOTH_VLLM_MERGEABLE_TYPES = ("LORA", "LOHA", "LOKR", "IA3", "VERA")


def _unsloth_vllm_active_adapters(model):
    configs = getattr(model, "peft_config", None) or {}
    active = getattr(model, "active_adapters", None)
    if callable(active):
        try:
            active = active()
        except ValueError:
            # transformers' PeftAdapterMixin raises on a model with no adapter (full finetuning).
            active = None
    if isinstance(active, str):
        active = [active]
    return set(active) if active else set(configs)


def _unsloth_vllm_shared_targets(model):
    """vLLM gets one tensor for tied, adapted base parameters, so some call site would get the wrong delta."""
    names = {}
    for name, param in model.named_parameters(remove_duplicate = False):
        names.setdefault(id(param), []).append(name)
    shared = {}
    for module in model.modules():
        if getattr(module, "base_layer", None) is None or not hasattr(module, "get_base_layer"):
            continue
        for param in module.get_base_layer().parameters(recurse = False):
            if len(names.get(id(param), ())) > 1:
                shared[id(param)] = " and ".join(names[id(param)])
    return list(shared.values())


def _unsloth_vllm_offloaded(model, meta = True):
    """How weights are kept off the device, or None: a sync would read the empty or meta placeholders."""
    for module in model.modules():
        if getattr(module, "_unsloth_block_swap", None) is not None:
            return "block-swapped decoder layers (offload_layers)"
        hook = getattr(module, "_hf_hook", None)
        hooks = getattr(hook, "hooks", None) or ([hook] if hook is not None else [])
        if any(getattr(h, "offload", False) for h in hooks):
            return "CPU / disk offloaded layers (Accelerate device_map)"
    if meta and any(param.device.type == "meta" for param in model.parameters()):
        return "meta (offloaded) parameters"
    return None


def _unsloth_vllm_peft_unsupported(model):
    """Names PEFT setups that neither TRL's PEFT branch nor the out-of-place merge can sync."""
    problems = []
    active = _unsloth_vllm_active_adapters(model)
    if type(model).__name__ == "PeftMixedModel":
        # Adapter parameters carry per-type prefixes (lora_, hada_, lokr_, ...) the sync cannot filter.
        problems.append("a mixed PEFT model (get_peft_model(..., mixed = True))")
    for name, config in (getattr(model, "peft_config", None) or {}).items():
        # Replicas share one base tensor but train separate adapters, so there is no per-replica weight to send.
        if getattr(config, "layer_replication", None):
            problems.append(f"layer_replication on adapter '{name}'")
        if name not in active:
            continue
        peft_type = _unsloth_vllm_peft_type(config)
        if getattr(config, "is_prompt_learning", False) or getattr(
            config, "is_adaption_prompt", False
        ):
            problems.append(f"prompt learning adapter '{name}' ({_unsloth_vllm_peft_type(config)})")
        if getattr(config, "trainable_token_indices", None):
            problems.append(f"trainable_token_indices on adapter '{name}'")
        if getattr(config, "alora_invocation_tokens", None):
            problems.append(f"aLoRA adapter '{name}'")
        if getattr(config, "arrow_config", None) is not None:
            problems.append(f"Arrow adapter '{name}'")
        elif not getattr(config, "is_prompt_learning", False) and (
            peft_type not in _UNSLOTH_VLLM_MERGEABLE_TYPES
        ):
            # LN tuning swaps modules, POLY / X-LoRA route per input: no single merged weight.
            problems.append(f"{peft_type} adapter '{name}' (no static merge into the base weights)")
    for module_name, module in model.named_modules():
        # Even on an inactive adapter, token_adapter.* parameters are pushed, and vLLM has no such names.
        if type(module).__name__ in ("TrainableTokensWrapper", "TrainableTokensLayer"):
            problems.append(f"trainable tokens at {module_name}")
            break
    for module_name, module in model.named_modules():
        # PEFT's MultiheadAttention merge replaces its weights, so a copy merge would alter the live module.
        if type(module).__name__ == "MultiheadAttention" and hasattr(module, "lora_A"):
            problems.append(f"LoRA on MultiheadAttention at {module_name}")
            break
    for module_name, module in model.named_modules():
        # Custom tuner on a composite base: weights sit in child modules the merge never sees.
        if getattr(module, "base_layer", None) is None or not hasattr(module, "get_base_layer"):
            continue
        base = module.get_base_layer()
        if any(any(True for _ in child.parameters()) for child in base.children()):
            problems.append(f"adapter on the composite module {module_name}")
            break
    if _unsloth_vllm_gguf_modules(model) and not _unsloth_vllm_plain_lora(model):
        # PEFT's own merge writes into `weight`, which a packed GGUF base recomputes on every read.
        problems.append("an adapter other than plain LoRA on a packed GGUF base")
    for module in _unsloth_vllm_lora_layers(model):
        for adapter, variant in (getattr(module, "lora_variant", None) or {}).items():
            if adapter not in active:
                continue
            variant_name = type(variant).__name__
            if any(variant_name.startswith(x) for x in _UNSLOTH_VLLM_UNMERGEABLE_VARIANTS):
                problems.append(f"LoRA variant {variant_name}")
    return list(dict.fromkeys(problems))


def _unsloth_vllm_modules_to_save(model):
    """(wrapper name, adapter it serves or None for original_module, all its adapter names)."""
    wrappers = []
    for module_name, module in model.named_modules():
        if type(module).__name__ != "ModulesToSaveWrapper":
            continue
        copies = getattr(module, "modules_to_save", None) or {}
        served = None
        if not getattr(module, "disable_adapters", False):
            for adapter in getattr(module, "active_adapters", None) or []:
                if adapter in copies:
                    served = adapter
                    break
        wrappers.append((module_name, served, list(copies.keys())))
    return wrappers


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_plain_lora(model):
    """True when every PEFT piece is plain LoRA that _unsloth_vllm_sync_peft_merged fully syncs."""
    configs = getattr(model, "peft_config", None) or {}
    active = _unsloth_vllm_active_adapters(model)
    if any(
        _unsloth_vllm_peft_type(config) != "LORA"
        for name, config in configs.items()
        if name in active
    ):
        return False
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
    except Exception:
        BaseTunerLayer = ()
    lora_layers = {id(module) for module in _unsloth_vllm_lora_layers(model)}
    for module in model.modules():
        is_tuner = (BaseTunerLayer != () and isinstance(module, BaseTunerLayer)) or (
            id(module) in lora_layers
        )
        if not is_tuner:
            continue
        # ParamWrapper (target_parameters), TrainableTokensLayer, ...: not a single dense weight.
        if id(module) not in lora_layers or type(module).__name__ not in _UNSLOTH_VLLM_PLAIN_LORA:
            return False
        base_layer = module.base_layer
        if not _unsloth_vllm_gguf_packed(base_layer) and not isinstance(
            getattr(base_layer, "weight", None), torch.Tensor
        ):
            return False
        if getattr(module, "lora_A", None) is not None and hasattr(base_layer, "base_layer"):
            return False
        for flags in ("lora_variant", "use_dora", "lora_bias"):
            if any(v for a, v in (getattr(module, flags, None) or {}).items() if a in active):
                return False
    return True


def _unsloth_vllm_sync_kind(trainer):
    """ "trl" = TRL's own sync, "peft_merged" = merged out of place, "skip" = no sync (explicit opt-in only)."""
    model = trainer.model
    allow_stale = os.environ.get("UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS", "0") == "1"
    if _unsloth_vllm_quantized(model):
        if allow_stale:
            print(
                "Unsloth: UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1, so vLLM weight sync is skipped for this "
                "quantized model and every rollout uses the initial weights."
            )
            return "skip"
        raise RuntimeError(
            "Unsloth: GRPO with use_vllm = True but fast_inference = False cannot sync a quantized "
            "(bitsandbytes, GPTQ, AWQ, HQQ, torchao, FP8, ...) model into TRL's own vLLM engine, so every "
            "rollout would come from the initial weights while the policy trains.\n"
            "Load the model with fast_inference = True, or load a 16-bit base (load_in_4bit = False, "
            "load_in_8bit = False). Set UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1 to train anyway."
        )
    offloaded = _unsloth_vllm_offloaded(model)
    if offloaded is not None:
        if allow_stale:
            print(
                "Unsloth: UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1, so vLLM weight sync is skipped for this "
                f"model with {offloaded} and every rollout uses the initial weights."
            )
            return "skip"
        raise RuntimeError(
            "Unsloth: GRPO with use_vllm = True but fast_inference = False cannot sync a model with "
            f"{offloaded}: those weights are empty or on the meta device between forwards.\n"
            "Keep every layer on the GPU (no offload_layers, no CPU / disk device_map), or load the "
            "model with fast_inference = True. Set UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1 to train anyway."
        )
    if not _unsloth_vllm_sync_unsafe(model):
        return "trl"
    state = getattr(getattr(trainer, "accelerator", None), "state", None)
    deepspeed_plugin = getattr(state, "deepspeed_plugin", None)
    sharded = getattr(trainer, "is_fsdp_enabled", False) or (
        deepspeed_plugin is not None and getattr(deepspeed_plugin, "zero_stage", 0) == 3
    )
    problems = _unsloth_vllm_peft_unsupported(model)
    problems.extend(
        f"one base weight shared by {names}" for names in _unsloth_vllm_shared_targets(model)
    )
    # Unsharded merges out of place so the base never moves; ZeRO-3's GatheredParameters drops in-place edits.
    kind = "peft_merged" if not sharded else "trl"
    if sharded and _unsloth_vllm_gguf_modules(model):
        problems.append("a packed GGUF base under FSDP or DeepSpeed ZeRO-3")
    if getattr(trainer, "is_fsdp_enabled", False):
        problems.append(
            "FSDP (TRL merges the adapters before it gathers the sharded weights; use DeepSpeed "
            "ZeRO-3 or a single process)"
        )
    if kind == "trl":
        # TRL strips only "modules_to_save.default.", so other adapter names reach vLLM as is.
        for wrapper, _, adapters in _unsloth_vllm_modules_to_save(model):
            if any(adapter != "default" for adapter in adapters):
                problems.append(f"modules_to_save at {wrapper} for adapters {adapters}")
    if problems:
        if allow_stale:
            print(
                "Unsloth: UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1, so vLLM weight sync is skipped for this "
                f"PEFT model ({'; '.join(problems)}) and every rollout uses the initial weights."
            )
            return "skip"
        raise RuntimeError(
            "Unsloth: GRPO with use_vllm = True but fast_inference = False cannot sync this PEFT model "
            "into TRL's own vLLM engine: "
            + "; ".join(problems)
            + ". These cannot be merged into the "
            "base weights under vLLM's parameter names, so every rollout would come from the initial "
            "weights while the policy trains.\n"
            "Use a plain LoRA adapter, or set UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1 to train anyway."
        )
    return kind


def _unsloth_vllm_sync_kind_cached(trainer):
    """Caches _unsloth_vllm_sync_kind, decided again whenever the active adapters change (set_adapter)."""
    key = tuple(sorted(_unsloth_vllm_active_adapters(trainer.model)))
    if getattr(trainer, "_unsloth_vllm_sync_kind", None) is None or (
        getattr(trainer, "_unsloth_vllm_sync_key", None) != key
    ):
        trainer._unsloth_vllm_sync_kind = _unsloth_vllm_sync_kind(trainer)
        trainer._unsloth_vllm_sync_skip = trainer._unsloth_vllm_sync_kind == "skip"
        trainer._unsloth_vllm_sync_key = key
    return trainer._unsloth_vllm_sync_kind


def _unsloth_vllm_full_tensor(tensor):
    """Gathers a native FSDP2 DTensor; a collective, so every rank must call it in the same order."""
    dtensor = _unsloth_dtensor_type()
    if dtensor is None or not isinstance(tensor, dtensor):
        return tensor
    device_type = tensor.device_mesh.device_type
    if tensor.device.type != device_type:
        # FSDP2 CPU offload: the shard is on the host.
        tensor = tensor.to(device_type)
    return tensor.full_tensor()


def _unsloth_vllm_has_dtensors(model):
    dtensor = _unsloth_dtensor_type()
    return dtensor is not None and any(
        isinstance(p, dtensor) for p in getattr(model, "parameters", tuple)()
    )


def _unsloth_vllm_merged_weight(module, weight):
    # Merge out of place in fp32, rounding once: merge_adapter + unmerge_adapter would drift the frozen base.
    weight = _unsloth_vllm_full_tensor(weight)
    merged = None
    owned = False
    if not getattr(module, "disable_adapters", False) and not getattr(module, "merged", False):
        for adapter in module.active_adapters:
            lora_A = module.lora_A[adapter] if adapter in module.lora_A else None
            fresh = False
            if isinstance(lora_A, torch.nn.Linear) and adapter in module.lora_B:
                lora_B = _unsloth_vllm_full_tensor(module.lora_B[adapter].weight)
                delta = lora_B.float() @ _unsloth_vllm_full_tensor(lora_A.weight).float()
                scale = module.scaling[adapter]
                # In place is safe: matmul saves only its inputs for backward, not the product.
                fresh = isinstance(scale, (int, float)) and delta.dtype == torch.float32
                delta = delta.mul_(scale) if fresh else delta * scale
                if getattr(module, "fan_in_fan_out", False):
                    delta = delta.T
                    fresh = False
            elif adapter in module.lora_A or adapter in getattr(module, "lora_embedding_A", {}):
                delta = _unsloth_vllm_full_tensor(module.get_delta_weight(adapter)).float()
            else:
                continue
            device = weight.device if weight.device.type != "cpu" else delta.device
            moved = delta.to(device).reshape(weight.shape)
            fresh = fresh and moved.data_ptr() == delta.data_ptr()
            delta = moved
            if merged is None:
                merged, owned = delta, fresh
            else:
                merged = merged + delta.to(merged.device)
                owned = merged.dtype == torch.float32
    if merged is None:
        base = getattr(module, "base_layer", None)
        state = base.__dict__.get("_unsloth_fp8_lora") if base is not None else None
        if state is not None and weight.device != state.device:
            return weight.data.to(state.device)
        return weight.data
    weight = weight.to(merged.device)
    if (
        owned
        and weight.shape == merged.shape
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return merged.add_(weight).to(weight.dtype)
    return (weight.float() + merged).to(weight.dtype)


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_tuner_groups(model):
    """{id(base param): (real base module, [tuner layers wrapping it])} for PEFT's own merge."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    groups = {}
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            base = module.get_base_layer()
            groups.setdefault(id(base), (base, []))[1].append(module)
    return {
        id(param): group
        for group in groups.values()
        for param in group[0].parameters(recurse = False)
    }


def _unsloth_vllm_peft_merge_out_of_place(base, layers):
    """Runs PEFT's own merge on copies of the base tensors; the live parameters keep their exact bytes."""
    from unsloth.models.lora_merge import onloaded_tensors
    with onloaded_tensors(base):  # else the merge writes into a layer in RAM or on disk
        return _unsloth_vllm_peft_merge_of_copies(base, layers)


def _unsloth_vllm_peft_merge_of_copies(base, layers):
    params = list(base.parameters(recurse = False))
    originals = [param.data for param in params]
    fp8 = base.__dict__.get("_unsloth_fp8_lora")
    fp8_saved = dict(fp8.__dict__) if fp8 is not None else None
    states = [
        (layer, list(getattr(layer, "merged_adapters", [])), dict(getattr(layer, "_caches", {})))
        for layer in layers
    ]
    # Eval mode while merging: LoHa / LoKr rank dropout would otherwise thin the delta at random.
    modes = [(module, module.training) for layer in layers for module in layer.modules()]
    try:
        for param, data in zip(params, originals):
            param.data = data.clone()
        for layer in layers:
            layer.train(False)
        # Merge in model.modules() order like PEFT, but skip disabled layers: PEFT's merge ignores disable_adapters.
        for layer in layers:
            if not getattr(layer, "disable_adapters", False):
                layer.merge()
        return {id(param): param.data for param in params}
    finally:
        # Restore through train(), not only the flag: Int4PackedLinear syncs its quant_state there.
        for module, training in modes:
            module.train(training)
        for module, training in modes:
            module.training = training
        for param, data in zip(params, originals):
            param.data = data
        if fp8 is not None:
            fp8.__dict__.clear()
            fp8.__dict__.update(fp8_saved)
        for layer, merged_adapters, caches in states:
            if hasattr(layer, "merged_adapters"):
                layer.merged_adapters[:] = merged_adapters
            if isinstance(getattr(layer, "_caches", None), dict):
                layer._caches.clear()
                layer._caches.update(caches)


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_adapter_param_ids(model):
    """Adapter tensors: every parameter under a tuner layer except its base layer's own."""
    ids = set()
    for module in model.modules():
        if getattr(module, "base_layer", None) is None or not hasattr(module, "get_base_layer"):
            continue
        base_ids = {id(param) for param in module.get_base_layer().parameters()}
        ids.update(id(param) for param in module.parameters() if id(param) not in base_ids)
    return ids


_UNSLOTH_VLLM_MODULES_TO_SAVE = re.compile(r"\.(?:modules_to_save\.[^.]+|original_module)\.")


def _unsloth_vllm_bump_weights_epoch(engine):
    engine._unsloth_vllm_weights_epoch = getattr(engine, "_unsloth_vllm_weights_epoch", 0) + 1


def _unsloth_vllm_watch_weight_resets(engine):
    """Count weight drops: sleep(level >= 2) and collective_rpc("reload_weights")."""
    if engine is None or getattr(engine, "_unsloth_vllm_weights_epoch", None) is not None:
        return
    engine._unsloth_vllm_weights_epoch = 0
    sleep = getattr(engine, "sleep", None)
    if callable(sleep):

        def _unsloth_sleep(*args, **kwargs):
            level = kwargs.get("level", args[0] if args else 1)
            if not isinstance(level, int) or level >= 2:
                _unsloth_vllm_bump_weights_epoch(engine)
            return sleep(*args, **kwargs)

        engine.sleep = _unsloth_sleep
    collective_rpc = getattr(engine, "collective_rpc", None)
    if callable(collective_rpc):

        def _unsloth_collective_rpc(method, *args, **kwargs):
            if method == "reload_weights":
                _unsloth_vllm_bump_weights_epoch(engine)
            return collective_rpc(method, *args, **kwargs)

        engine.collective_rpc = _unsloth_collective_rpc


def _unsloth_vllm_moe_relaid_out(module):
    """True when this vLLM FusedMoE layer keeps its experts in a kernel layout, not the checkpoint's."""
    quant_method = getattr(module, "quant_method", None)
    backend = getattr(quant_method, "unquantized_backend", None)
    if backend is not None:
        # vLLM >= 0.2x picks one backend per layer; only the Triton ones keep checkpoint layout.
        return str(getattr(backend, "name", backend)).upper() not in ("TRITON", "BATCHED_TRITON")
    if type(quant_method).__name__ != "UnquantizedFusedMoEMethod":
        # Quantized experts are repacked after load.
        return True
    # vLLM 0.11: AITER shuffles, VLLM_USE_FLASHINFER_MOE_FP16 swaps w1 / w3.
    return bool(
        getattr(quant_method, "rocm_aiter_moe_enabled", False)
        or getattr(quant_method, "flashinfer_cutlass_moe_enabled", False)
    )


def _unsloth_vllm_reload_takes_iterator(reload, depth = 0):
    try:
        parameters = inspect.signature(reload).parameters
    except (TypeError, ValueError):
        return False
    if "weights_iterator" in parameters and "is_checkpoint_format" in parameters:
        return True
    if depth or not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return False
    # vLLM 0.29's v2 GPUModelRunner.reload_weights(*args, **kwargs) forwards to the v1 runner's.
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception:
        return False
    return _unsloth_vllm_reload_takes_iterator(getattr(GPUModelRunner, "reload_weights", None), 1)


def _unsloth_vllm_reload_runner(llm, vllm_model):
    """vLLM runner to reload in place (UNSLOTH_VLLM_SYNC_RELOAD=1, or MoE experts load_weights would corrupt)."""
    choice = os.environ.get("UNSLOTH_VLLM_SYNC_RELOAD", "auto").strip().lower()
    if choice in ("0", "false", "off", "no") or vllm_model is None:
        return None
    executor = getattr(getattr(llm, "llm_engine", None), "model_executor", None)
    runner = getattr(getattr(executor, "driver_worker", None), "model_runner", None)
    # vLLM 0.11 reloads from disk only; its CUDA MoE default there (Triton) keeps checkpoint layout.
    if not _unsloth_vllm_reload_takes_iterator(getattr(runner, "reload_weights", None)):
        return None
    if getattr(runner, "model", vllm_model) is not vllm_model:
        return None
    if choice in ("1", "true", "on", "yes"):
        return runner
    relaid_out = getattr(vllm_model, "_unsloth_vllm_relaid_out", None)
    if relaid_out is None:
        modules = getattr(vllm_model, "modules", None)
        relaid_out = callable(modules) and any(
            hasattr(m, "w13_weight") and _unsloth_vllm_moe_relaid_out(m) for m in modules()
        )
        try:
            vllm_model._unsloth_vllm_relaid_out = relaid_out
        except Exception:
            pass
    return runner if relaid_out else None


def _unsloth_vllm_reload(runner, weights):
    runner.reload_weights(weights_iterator = weights, is_checkpoint_format = True)


class _UnslothVllmFrozenSync:
    """Sends frozen weights once until a weight drop or receiver change; UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS=1 disables."""

    def __init__(
        self,
        owner,
        model,
        target,
        engine = None,
        adapted_ids = (),
    ):
        self.state = None
        self.frozen = {}
        # Matched by parameter: keep_packed() gets the name after weight_packed is renamed to weight.
        self.packed = {}
        self.decided = set()
        if os.environ.get("UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS", "0") == "1":
            return
        _unsloth_vllm_watch_weight_resets(engine)
        epoch = getattr(engine, "_unsloth_vllm_weights_epoch", 0) if engine is not None else 0
        state = owner.__dict__.get("_unsloth_vllm_frozen_sync")
        if state is None or state["target"] is not target or state["epoch"] != epoch:
            state = {
                "target": target,
                "epoch": epoch,
                "sent": {},
                "syncs": 0,
                "skipped": 0,
                "skipped_bytes": 0,
                "sent_bytes": 0,
            }
            owner._unsloth_vllm_frozen_sync = state
        state["syncs"] += 1
        self.state = state
        adapted = set(adapted_ids) | _unsloth_vllm_adapter_param_ids(model)
        # Also by identity: split per-expert tensors arrive with their fused parameter.
        self.frozen_params = {}
        for param in model.parameters():
            if param.requires_grad or id(param) in adapted:
                continue
            self.frozen[(param.data_ptr(), tuple(param.shape), param.dtype)] = param
            self.frozen_params[id(param)] = param
        for _, buffer in _unsloth_vllm_persistent_buffers(model):
            if not buffer.requires_grad:
                self.frozen.setdefault(
                    (buffer.data_ptr(), tuple(buffer.shape), buffer.dtype), buffer
                )
        for module_param_id, module in _unsloth_vllm_gguf_modules(model).items():
            param = module._parameters["weight_packed"]
            if not param.requires_grad and module_param_id not in adapted:
                self.packed[module_param_id] = param
        for stack_id, stack in _unsloth_vllm_gguf_experts(model).items():
            if not stack.requires_grad and stack_id not in adapted:
                self.packed[stack_id] = stack

    def keep_packed(self, name, param, nbytes):
        """Decide a packed GGUF block before it is decoded: False skips a frozen one already sent."""
        if self.state is None or self.packed.get(id(param)) is not param:
            return True
        key = (id(param), param.data_ptr(), param._version)
        if self.state["sent"].get(name) == key:
            self.state["skipped"] += 1
            self.state["skipped_bytes"] += nbytes
            return False
        self.state["sent"][name] = key
        self.state["sent_bytes"] += nbytes
        self.decided.add(name)
        return True

    def keep(
        self,
        name,
        tensor,
        param = None,
    ):
        if self.state is None:
            return True
        if name in self.decided:
            self.decided.discard(name)
            return True
        nbytes = tensor.numel() * tensor.element_size()
        frozen = self.frozen.get((tensor.data_ptr(), tuple(tensor.shape), tensor.dtype))
        if frozen is None and param is not None:
            frozen = self.packed.get(id(param))
            if frozen is None:
                frozen = self.frozen_params.get(id(param))
        if frozen is None or (param is not None and frozen is not param):
            self.state["sent"].pop(name, None)
            self.state["sent_bytes"] += nbytes
            return True
        key = (id(frozen), frozen.data_ptr(), frozen._version)
        if self.state["sent"].get(name) == key:
            self.state["skipped"] += 1
            self.state["skipped_bytes"] += nbytes
            return False
        self.state["sent"][name] = key
        self.state["sent_bytes"] += nbytes
        return True


_UNSLOTH_VLLM_LAYER_GROUP = re.compile(r"^(.*?\.(?:layers|blocks|h)\.\d+\.)")
# Only these model types' vLLM loaders (>= 0.26) take fused experts; others fail or silently skip them.
_UNSLOTH_VLLM_FUSED_EXPERT_LOADERS = frozenset(
    (
        "glm4_moe",
        "olmoe",
        "qwen2_moe",
        "qwen3_moe",
    )
)


_unsloth_vllm_fused_experts_ok = None


def _unsloth_vllm_loads_fused_experts():
    # vLLM MoE loaders take fused experts from 0.26; older or unknown: per-expert names, which all load.
    global _unsloth_vllm_fused_experts_ok
    if _unsloth_vllm_fused_experts_ok is None:
        try:
            _unsloth_vllm_fused_experts_ok = Version(importlib_version("vllm")).release >= (0, 26)
        except Exception:
            _unsloth_vllm_fused_experts_ok = False
    return _unsloth_vllm_fused_experts_ok


def _unsloth_vllm_per_expert_loader(model):
    if not _unsloth_vllm_loads_fused_experts():
        return True
    config = getattr(model, "config", None)
    types = {getattr(config, "model_type", None)}
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            types.add(getattr(get_text_config(), "model_type", None))
        except Exception:
            pass
    return _UNSLOTH_VLLM_FUSED_EXPERT_LOADERS.isdisjoint(types)


def _unsloth_vllm_checkpoint_reverter(model):
    base = model
    get_base_model = getattr(base, "get_base_model", None)
    if callable(get_base_model):
        base = get_base_model()
    base = getattr(base, "_orig_mod", base)
    if not isinstance(base, torch.nn.Module):
        return None
    cached = base.__dict__.get("_unsloth_vllm_checkpoint_reverter")
    conversions = base.__dict__.get("_weight_conversions")
    if cached is not None and cached[0] is conversions:
        return cached[1]
    reverter = None
    try:
        from transformers.core_model_loading import WeightConverter, WeightRenaming

        if conversions is None:
            # Not built by from_pretrained: use the mapping transformers' save path uses.
            from transformers.conversion_mapping import get_model_conversion_mapping
            conversions = get_model_conversion_mapping(base, add_legacy = False)
            conversions = [c for c in conversions if type(c).__name__ != "PrefixChange"]
        reverse = []
        for conversion in list(conversions or ())[::-1]:
            try:
                reverse.append(conversion.reverse_transform())
            except Exception:
                continue
        renamings = [c for c in reverse if isinstance(c, WeightRenaming)]
        converters = [c for c in reverse if isinstance(c, WeightConverter)]
        # Fused experts keep their checkpoint name stem, so no renaming flags them here.
        split = bool(converters) and _unsloth_vllm_per_expert_loader(base)
        if renamings or split:
            reverter = (base, renamings, converters, split)
            if all(
                _unsloth_vllm_checkpoint_name(reverter, name) == name
                and not (split and _unsloth_vllm_converter_of(reverter, name, name))
                for name, _ in base.named_parameters()
            ):
                reverter = None
    except Exception:
        reverter = None
    base.__dict__["_unsloth_vllm_checkpoint_reverter"] = (
        base.__dict__.get("_weight_conversions"),
        reverter,
    )
    return reverter


def _unsloth_vllm_checkpoint_name(reverter, name):
    for renaming in reverter[1]:
        name = renaming.rename_source_key(name)[0]
    return name


def _unsloth_vllm_converter_of(reverter, name, checkpoint_name):
    if checkpoint_name == name and not reverter[3]:
        return None
    return next(
        (
            c
            for c in reverter[2]
            for key in (name, checkpoint_name)
            if c.rename_source_key(key)[1] is not None
        ),
        None,
    )


def _unsloth_vllm_checkpoint_names(
    model,
    items,
    hold_copies = False,
):
    """hold_copies: clone held tensors; uncloned ones are valid only until the next item."""
    reverter = _unsloth_vllm_checkpoint_reverter(model)
    if reverter is None:
        yield from items
        return
    base = reverter[0]
    from transformers.core_model_loading import revert_weight_conversion

    def revert(group):
        try:
            with torch.no_grad():
                reverted = revert_weight_conversion(base, {k: v[0] for k, v in group.items()})
        except Exception:
            for name, (tensor, param) in group.items():
                yield name, tensor, param
            return
        source = next(iter(group.values()))[1] if len(group) == 1 else None
        for name, tensor in reverted.items():
            yield name, tensor, source

    pending, pending_group = {}, None
    for name, tensor, param in items:
        group = _UNSLOTH_VLLM_LAYER_GROUP.match(name)
        group = group.group(1) if group is not None else name.rpartition(".")[0]
        if pending and group != pending_group:
            yield from revert(pending)
            pending = {}
        checkpoint_name = _unsloth_vllm_checkpoint_name(reverter, name)
        converter = _unsloth_vllm_converter_of(reverter, name, checkpoint_name)
        if converter is None:
            yield checkpoint_name, tensor, param
        elif len(converter.source_patterns) == 1:
            yield from revert({name: (tensor, param)})
        else:
            pending[name] = (tensor.detach().clone() if hold_copies else tensor, param)
            pending_group = group
    if pending:
        yield from revert(pending)


def _unsloth_vllm_iter_peft_merged(
    model,
    fix_name = None,
    keep_packed = None,
):
    yield from _unsloth_vllm_checkpoint_names(
        model, _unsloth_vllm_iter_runtime(model, fix_name, keep_packed)
    )


def _unsloth_vllm_persistent_buffers(model):
    return iter(_unsloth_vllm_persistent_buffer_list(model))


@_unsloth_vllm_once_per_sync
def _unsloth_vllm_persistent_buffer_list(model):
    """Persistent buffers (Gemma 4 layer_scalar, e_score_correction_bias): vLLM loads them as weights."""
    adapter = set()
    # Adapter state (VeRA's shared projections) is not a base weight; a tuner layer's base keeps its own.
    for module in model.modules():
        if getattr(module, "base_layer", None) is not None and hasattr(module, "get_base_layer"):
            base_ids = {id(buffer) for buffer in module.get_base_layer().buffers()}
            adapter.update(id(b) for b in module.buffers() if id(b) not in base_ids)
    # Not deduplicated across modules: a buffer two modules share is a weight under each name.
    found = []
    for module_name, module in model.named_modules():
        skip = getattr(module, "_non_persistent_buffers_set", ())
        for name, buffer in module._buffers.items():
            if buffer is None or name in skip or id(buffer) in adapter:
                continue
            found.append((f"{module_name}.{name}" if module_name else name, buffer))
    return found


@torch.no_grad()
def _unsloth_vllm_iter_runtime(
    model,
    fix_name = None,
    keep_packed = None,
):
    # Plain LoRA: W + sum of deltas in fp32, rounded once. Anything else: PEFT's merge on a copy.
    plain = _unsloth_vllm_plain_lora(model)
    lora_of = {}
    groups = {}
    gguf_of = _unsloth_vllm_gguf_modules(model)
    experts_of = _unsloth_vllm_gguf_experts(model)
    if (gguf_of or experts_of) and not plain:
        raise RuntimeError(
            "Unsloth: vLLM weight sync of a packed GGUF base supports plain LoRA adapters only."
        )
    if plain:
        for module in _unsloth_vllm_lora_layers(model):
            base = module.base_layer
            if _unsloth_vllm_gguf_packed(base):
                lora_of[id(base._parameters["weight_packed"])] = module
                continue
            weight = getattr(base, "weight", None)
            if weight is not None:
                lora_of[id(weight)] = module
    else:
        groups = _unsloth_vllm_tuner_groups(model)
    merged_cache = {}
    # modules_to_save: push the copy the active adapter trains (any adapter name), never the rest.
    unserved = []
    for wrapper, served, adapters in _unsloth_vllm_modules_to_save(model):
        unserved.extend(f"{wrapper}.modules_to_save.{a}." for a in adapters if a != served)
        if served is not None:
            unserved.append(f"{wrapper}.original_module.")
    unserved = tuple(unserved)
    # Structural, not a name match: a base module named q_lora_proj is still a base weight.
    adapter_ids = _unsloth_vllm_adapter_param_ids(model)
    # TRL < 0.20 sends the names as they are and has no fixer.
    fix_name = fix_name or (lambda name, **_: name)
    for full_name, param in model.named_parameters():
        if unserved and full_name.startswith(unserved):
            continue
        if id(param) in adapter_ids:
            continue
        name = full_name.removeprefix("base_model.model.").replace(".base_layer", "")
        name = fix_name(_UNSLOTH_VLLM_MODULES_TO_SAVE.sub(".", name))
        if id(param) in gguf_of:
            if name.endswith(".weight_packed"):
                name = name[: -len("_packed")]
            module = gguf_of[id(param)]
            if keep_packed is not None:
                nbytes = torch.Size(module.shape).numel() * module.compute_dtype.itemsize
                if not keep_packed(name, param, nbytes):
                    continue
            yield name, _unsloth_vllm_gguf_weight(module, lora_of.get(id(param))), param
            continue
        if id(param) in experts_of:
            if keep_packed is not None:
                nbytes = torch.Size(param._original_shape).numel() * param.packed_dtype.itemsize
                if not keep_packed(name, param, nbytes):
                    continue
            yield name, _unsloth_vllm_gguf_expert_weight(param), param
            continue
        if plain:
            module = lora_of.get(id(param))
            tensor = param.data if module is None else _unsloth_vllm_merged_weight(module, param)
        elif id(param) in groups:
            # One module at a time: relies on weight and bias being adjacent in named_parameters.
            if id(param) not in merged_cache:
                merged_cache.clear()
                merged_cache.update(_unsloth_vllm_peft_merge_out_of_place(*groups[id(param)]))
            tensor = merged_cache.pop(id(param))
        else:
            tensor = param.data
        yield name, _unsloth_vllm_full_tensor(tensor), param
    for full_name, buffer in _unsloth_vllm_persistent_buffers(model):
        if unserved and full_name.startswith(unserved):
            continue
        name = full_name.removeprefix("base_model.model.").replace(".base_layer", "")
        name = fix_name(_UNSLOTH_VLLM_MODULES_TO_SAVE.sub(".", name))
        yield name, _unsloth_vllm_full_tensor(buffer), None


@_unsloth_vllm_shares_walks
@torch.no_grad()
def _unsloth_vllm_sync_peft_merged(trainer):
    """TRL's PEFT sync (merged weights under the base-layer names), without mutating the model."""
    model = trainer.model
    # VLLMGeneration calls it `mode`. TRL 0.18 has neither: its in-process engine is the colocated one.
    mode = getattr(trainer, "vllm_mode", None) or getattr(trainer, "mode", None)
    if mode not in ("server", "colocate"):
        mode = "server" if getattr(trainer, "vllm_client", None) is not None else "colocate"
    is_main = getattr(trainer.accelerator, "is_main_process", True)
    # TRL creates vllm_client on the main process only; under native FSDP2 the others still join each gather.
    if mode == "server" and not is_main:
        if _unsloth_vllm_has_dtensors(model):
            for _ in _unsloth_vllm_iter_peft_merged(
                model, getattr(trainer, "_fix_param_name_to_vllm", None)
            ):
                pass
        return None
    llm_model = None
    if mode == "colocate":
        llm_model = trainer.llm.llm_engine.model_executor.driver_worker.model_runner.model
    adapted_ids = set()
    if _unsloth_vllm_plain_lora(model):
        for module in _unsloth_vllm_lora_layers(model):
            if _unsloth_vllm_gguf_packed(module.base_layer):
                # `weight` would be a full decode; keyed by weight_packed below.
                continue
            weight = getattr(module.base_layer, "weight", None)
            if weight is not None:
                adapted_ids.add(id(weight))
    else:
        adapted_ids = set(_unsloth_vllm_tuner_groups(model))
    for module in _unsloth_vllm_lora_layers(model):
        if _unsloth_vllm_gguf_packed(module.base_layer):
            adapted_ids.add(id(module.base_layer._parameters["weight_packed"]))
    fix_name = getattr(trainer, "_fix_param_name_to_vllm", None)
    runner = _unsloth_vllm_reload_runner(trainer.llm, llm_model) if mode == "colocate" else None
    if runner is not None:
        # A reload re-lays out whole modules, so it is sent everything, frozen weights included.
        _unsloth_vllm_reload(
            runner,
            ((name, tensor) for name, tensor, _ in _unsloth_vllm_iter_peft_merged(model, fix_name)),
        )
        trainer.llm.reset_prefix_cache()
        return None
    # Layerwise reload (TRL >= 1.11) rebuilds a fused module's missing shards from an empty buffer: send all.
    layerwise_server = mode == "server" and callable(
        getattr(trainer.vllm_client, "_start_weight_update", None)
    )
    frozen_sync = None
    if not layerwise_server:
        frozen_sync = _UnslothVllmFrozenSync(
            trainer,
            model,
            llm_model if mode == "colocate" else trainer.vllm_client,
            engine = trainer.llm if mode == "colocate" else None,
            adapted_ids = adapted_ids,
        )
    keep_packed = frozen_sync.keep_packed if frozen_sync is not None else None
    for name, tensor, param in _unsloth_vllm_iter_peft_merged(model, fix_name, keep_packed):
        if frozen_sync is not None and not frozen_sync.keep(name, tensor, param):
            continue
        if mode == "server":
            trainer.vllm_client.update_named_param(name, tensor)
        elif mode == "colocate":
            llm_model.load_weights([(name, tensor)])
    if mode == "server":
        trainer.vllm_client.reset_prefix_cache()
    elif mode == "colocate":
        trainer.llm.reset_prefix_cache()
    return None


def _unsloth_vllm_generation_merges_out_of_place(generation):
    """Anything sharded, quantized, offloaded or unmergeable keeps TRL's own path."""
    if os.environ.get("UNSLOTH_VLLM_INPLACE_MERGE", "0") == "1":
        return False
    model = getattr(generation, "model", None)
    if not getattr(model, "peft_config", None):
        return False
    state = getattr(getattr(generation, "accelerator", None), "state", None)
    if state is None or getattr(state, "fsdp_plugin", None) is not None:
        return False
    deepspeed_plugin = getattr(state, "deepspeed_plugin", None)
    if deepspeed_plugin is not None and getattr(deepspeed_plugin, "zero_stage", 0) == 3:
        return False
    if getattr(getattr(generation, "_dist", None), "is_fsdp", False):
        return False
    key = tuple(sorted(_unsloth_vllm_active_adapters(model)))
    cached = generation.__dict__.get("_unsloth_vllm_out_of_place")
    if cached is not None and cached[0] == key:
        return cached[1]
    ok = (
        not _unsloth_vllm_quantized(model)
        and _unsloth_vllm_offloaded(model) is None
        and not _unsloth_vllm_peft_unsupported(model)
        and not _unsloth_vllm_shared_targets(model)
    )
    generation._unsloth_vllm_out_of_place = (key, ok)
    return ok


def _unsloth_vllm_trl_merge_unpacks(generation):
    """True when TRL's in-place merge sends only 16-bit weights: Unsloth's merge unpacks these layers, its unmerge restores them."""
    model = getattr(generation, "model", None)
    if (
        not getattr(model, "peft_config", None)
        or generation.__dict__.get("_unsloth_vllm_engine_quantization") is not None
    ):
        return False
    from peft.tuners.lora.layer import Linear as LoraLinear

    from .lora_merge import _fp8_classes, _fp8_scale_name

    state = getattr(getattr(generation, "accelerator", None), "state", None)
    if (
        getattr(state, "fsdp_plugin", None) is not None
        or getattr(getattr(state, "deepspeed_plugin", None), "zero_stage", 0) == 3
        or _unsloth_vllm_offloaded(model) is not None
    ):
        return False
    fp8_classes, unpacked = _fp8_classes(), set()
    for layer in model.modules():
        if not isinstance(layer, LoraLinear) or type(layer).merge is not LoraLinear.merge:
            continue
        base = layer.get_base_layer()
        if any(adapter in layer.lora_A for adapter in layer.active_adapters) and (
            getattr(base, "_unsloth_int4_packed_linear", False)
            or getattr(base, "_unsloth_mxfp4_packed_linear", False)
            or (_unsloth_vllm_gguf_packed(base) and base._parameters["weight_packed"].dim() == 2)
            or (isinstance(base, fp8_classes) and _fp8_scale_name(base) is not None)
        ):
            unpacked.add(id(base))
    return bool(unpacked) and not any(
        not param.is_floating_point()
        or param.element_size() == 1
        or type(param).__name__ in ("Params4bit", "Int8Params")
        or getattr(param, "packed_format", None) is not None
        for module in model.modules()
        if id(module) not in unpacked
        for param in module._parameters.values()
        if param is not None
    )


def _unsloth_vllm_generation_sync_merged(generation):
    """TRL 0.28 - 1.10 has no `_iter_named_params` to patch: True when TRL's own sync must not run."""
    if not _unsloth_vllm_generation_merges_out_of_place(generation):
        if _unsloth_vllm_trl_merge_unpacks(generation):
            return False
        # Before TRL merges: a bitsandbytes merge rounds most of the LoRA away and changes the base for good.
        return _unsloth_vllm_generation_refuses_quantized(generation, None)
    _unsloth_vllm_sync_peft_merged(generation)
    generation._unsloth_vllm_out_of_place_syncs = (
        getattr(generation, "_unsloth_vllm_out_of_place_syncs", 0) + 1
    )
    return True


def _unsloth_vllm_trl_dequantizes(original):
    """True when TRL's own _iter_named_params sends bitsandbytes 4-bit weights dequantized (TRL #8269, 1.19)."""
    try:
        return "dequantize_4bit" in inspect.getsource(original)
    except (OSError, TypeError):
        return Version(trl_version_raw) >= Version("1.19.0")


def _unsloth_vllm_engine_quantization(llm):
    for owner in (llm, getattr(llm, "llm_engine", None)):
        model_config = getattr(owner, "model_config", None)
        if model_config is None:
            model_config = getattr(getattr(owner, "vllm_config", None), "model_config", None)
        if model_config is not None:
            return getattr(model_config, "quantization", None) or None
    return None


def _unsloth_trl_vllm_init_error(error):
    """vLLM >= 0.28 has no built-in bitsandbytes; returns a clearer error, or None to re-raise vLLM's."""
    text = str(error)
    if "bitsandbytes" not in text or "nknown quantization" not in text:
        return None
    return RuntimeError(
        "Unsloth: this vLLM has no bitsandbytes support (vLLM >= 0.28 moved it into vllm-bnb-plugin), so TRL "
        "cannot build its own vLLM engine for this 4-bit model (use_vllm = True, fast_inference = False). "
        "`pip install vllm-bnb-plugin` and load the model with fast_inference = True, so Unsloth builds the "
        "vLLM engine itself and shares the 4-bit weights. Or load a 16-bit base (load_in_4bit = False)."
    )


def _unsloth_bind_adapter_request(model):
    if getattr(model, "peft_config", None) and not hasattr(model, "load_lora"):
        from ._utils import patch_peft_fast_inference
        patch_peft_fast_inference(model)


def _unsloth_vllm_keeps_expanded_prompts():
    """TRL-built engines need this too: TRL's token ids already hold every picture token."""
    try:
        from unsloth_zoo.vllm_utils import patch_vllm_expanded_prompts
    except Exception:
        return False  # older or broken unsloth_zoo: the engine must still start
    return patch_vllm_expanded_prompts()


def _unsloth_trl_vllm_engine_check(generation, model):
    """TRL >= 1.19 sends dequantized weights, which a pre-quantized bitsandbytes engine cannot load: record it."""
    llm = getattr(generation, "llm", None)
    generation._unsloth_vllm_engine_quantization = _unsloth_vllm_engine_quantization(llm)
    if model is None or not getattr(model, "is_loaded_in_4bit", False):
        return
    if getattr(model, "is_loaded_in_8bit", False):
        return
    original = getattr(type(generation), "_iter_named_params", None)
    original = getattr(original, "__wrapped__", original)
    if original is None or not _unsloth_vllm_trl_dequantizes(original):
        return
    if generation._unsloth_vllm_engine_quantization is not None:
        return
    print(
        f"Unsloth: TRL {trl_version_raw} builds its own vLLM engine unquantized for this 4-bit model "
        "(use_vllm = True, fast_inference = False). vLLM holds a 16-bit copy of the weights, about 4x "
        "the 4-bit model's weight memory, on top of the training model. Load the model with "
        "fast_inference = True so vLLM shares the 4-bit weights instead, or lower "
        "vllm_gpu_memory_utilization if this runs out of memory."
    )


def _unsloth_vllm_generation_refuses_quantized(generation, original):
    """TRL 0.28-1.18 sends a quantized base's packed bytes; from 1.19 a quantized colocated engine can't take 4-bit."""
    model = getattr(generation, "model", None)
    if model is None:
        return False
    if _unsloth_vllm_gguf_modules(model):
        raise RuntimeError(
            "Unsloth: this packed GGUF model cannot be synced into vLLM here (sharded "
            "training, offloaded layers, or an adapter other than plain LoRA). Train it on "
            "one process with a plain LoRA adapter, or load a 16-bit base."
        )
    if not _unsloth_vllm_quantized(model):
        return False
    engine_quantization = generation.__dict__.get("_unsloth_vllm_engine_quantization")
    if (
        getattr(model, "is_loaded_in_4bit", False)
        and not getattr(model, "is_loaded_in_8bit", False)
        and _unsloth_vllm_trl_dequantizes(original)
        and engine_quantization is None
    ):
        return False
    if os.environ.get("UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS", "0") == "1":
        if not generation.__dict__.get("_unsloth_vllm_stale_rollouts_warned", False):
            generation._unsloth_vllm_stale_rollouts_warned = True
            print(
                "Unsloth: UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1, so vLLM weight sync is skipped for this "
                "quantized model and every rollout uses the initial weights."
            )
        return True
    if engine_quantization is not None and _unsloth_vllm_trl_dequantizes(original):
        reason = (
            f"TRL {trl_version_raw} sends dequantized 16-bit weights, but its vLLM engine was built "
            f"{engine_quantization}-quantized from the checkpoint's own quantization config, so vLLM "
            "cannot load them."
        )
    else:
        reason = (
            f"TRL {trl_version_raw} merges the LoRA into the packed quantized storage and sends that, so "
            "vLLM gets little of the LoRA or cannot load it, and the base model changes."
        )
    raise RuntimeError(
        "Unsloth: GRPO with use_vllm = True but fast_inference = False cannot sync a quantized "
        "(bitsandbytes, GPTQ, AWQ, HQQ, torchao, FP8, ...) model into TRL's vLLM engine: "
        f"{reason}\n"
        "Load the model with fast_inference = True, or load a 16-bit base (load_in_4bit = False, "
        "load_in_8bit = False). Set UNSLOTH_VLLM_ALLOW_STALE_ROLLOUTS=1 to train anyway with every "
        "rollout from the initial weights."
    )


def _unsloth_vllm_patch_trl_merge_lora(trl_module):
    """TRL's `_merge_lora` adds sharded native FSDP2 LoRA deltas to a replicated base: mixed Tensor / DTensor."""
    original = getattr(trl_module, "_merge_lora", None)
    if original is None or getattr(original, "_unsloth_dtensor_safe", False):
        return False
    import functools

    @functools.wraps(original)
    def _merge_lora(module, weight):
        dtensor = _unsloth_dtensor_type()
        variants = getattr(module, "lora_variant", None) or {}
        if (
            dtensor is None
            or any(adapter in variants for adapter in module.active_adapters)
            or not any(isinstance(t, dtensor) for t in (weight, *module.parameters()))
        ):
            return original(module, weight)
        return _unsloth_vllm_merged_weight(module, weight)

    _merge_lora._unsloth_dtensor_safe = True
    trl_module._merge_lora = _merge_lora
    return True


def _unsloth_vllm_patch_iter_named_params(generation_cls):
    _unsloth_vllm_patch_trl_merge_lora(sys.modules.get(generation_cls.__module__))
    original = getattr(generation_cls, "_iter_named_params", None)
    if original is None or getattr(original, "_unsloth_out_of_place", False):
        return False

    def _unsloth_iter_named_params_sources(self):
        """Yields (name, tensor, source parameter or None)."""
        if not _unsloth_vllm_generation_merges_out_of_place(self):
            if _unsloth_vllm_generation_refuses_quantized(self, original):
                return
            # Native FSDP2 is not TRL's FSDP (`_dist.is_fsdp` is False): TRL yields DTensors.
            pairs = (
                (
                    name,
                    _unsloth_vllm_full_tensor(tensor),
                    tensor if isinstance(tensor, torch.nn.Parameter) else None,
                )
                for name, tensor in original(self)
            )
            model = getattr(self, "model", None)
            yield from _unsloth_vllm_checkpoint_names(model, pairs, hold_copies = True)
            return
        self._unsloth_vllm_out_of_place_syncs = (
            getattr(self, "_unsloth_vllm_out_of_place_syncs", 0) + 1
        )
        fix_name = getattr(self, "_fix_param_name_to_vllm", None)
        keep_packed = self.__dict__.pop("_unsloth_vllm_keep_packed", None)
        yield from _unsloth_vllm_iter_peft_merged(self.model, fix_name, keep_packed)

    def _iter_named_params(self):
        for name, tensor, _ in _unsloth_iter_named_params_sources(self):
            yield name, tensor

    _iter_named_params._unsloth_out_of_place = True
    _iter_named_params.__wrapped__ = original
    generation_cls._iter_named_params = _iter_named_params
    generation_cls._unsloth_iter_named_params_sources = _unsloth_iter_named_params_sources
    return True


def grpo_trainer__move_model_to_vllm(function_name, function):
    if function_name != "_move_model_to_vllm":
        return function

    # Only fast_inference shares weights with vLLM; TRL's own vLLM must receive the trainer weights every step.
    match = re.search(
        r"^[ \t]*def _move_model_to_vllm\(.*?\).*?:[ \t]*\n",
        function,
        re.MULTILINE | re.DOTALL,
    )
    body_indent = (
        re.search(r"^([ \t]+)\S", function[match.end() :], re.MULTILINE) if match else None
    )
    if match is None or body_indent is None:

        def _move_model_to_vllm(self, *args, **kwargs):
            return None

        return inspect.getsource(_move_model_to_vllm)
    indent = body_indent.group(1)
    # LoRA sends merged weights computed out of place: in-place merge + unmerge drifts a fp16 / bf16 base.
    guard = (
        f"{indent}if getattr(getattr(self, 'llm', None), 'shared_weights', False):\n"
        f"{indent}    return None\n"
        f"{indent}from unsloth.models.rl_replacements import _unsloth_vllm_sync_kind_cached\n"
        f"{indent}_unsloth_vllm_sync_kind_cached(self)\n"
        f"{indent}if self._unsloth_vllm_sync_kind == 'skip':\n"
        f"{indent}    return None\n"
        f"{indent}if self._unsloth_vllm_sync_kind == 'peft_merged':\n"
        f"{indent}    from unsloth.models.rl_replacements import _unsloth_vllm_sync_peft_merged\n"
        f"{indent}    return _unsloth_vllm_sync_peft_merged(self)\n"
    )
    return function[: match.end()] + guard + function[match.end() :]


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__move_model_to_vllm)


def online_dpo_trainer__move_model_to_vllm(function_name, function):
    if function_name != "_move_model_to_vllm":
        return function
    function = grpo_trainer__move_model_to_vllm(function_name, function)
    return re.sub(
        r"^([ \t]+)return _unsloth_vllm_sync_peft_merged\(self\)\n",
        r"\1if self.vllm_mode == 'server' and self.accelerator.is_main_process and hasattr(self.vllm_client, 'weight_update'):\n"
        r"\1    with self.vllm_client.weight_update():\n"
        r"\1        return _unsloth_vllm_sync_peft_merged(self)\n"
        r"\1return _unsloth_vllm_sync_peft_merged(self)\n",
        function,
        count = 1,
        flags = re.MULTILINE,
    )


RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer__move_model_to_vllm)


def rloo_trainer__move_model_to_vllm(function_name, function):
    # TRL 0.22 to 0.27 RLOO has GRPO's _move_model_to_vllm; TRL 0.28+ syncs via VLLMGeneration.
    return grpo_trainer__move_model_to_vllm(function_name, function)


RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer__move_model_to_vllm)


def _unsloth_vllm_load_state_dict(trainer, model):
    deepspeed_plugin = getattr(trainer.accelerator.state, "deepspeed_plugin", None)
    if getattr(trainer, "is_fsdp_enabled", False) or (
        deepspeed_plugin is not None and getattr(deepspeed_plugin, "zero_stage", 0) == 3
    ):
        raise RuntimeError(
            "Unsloth: Online DPO with use_vllm = True on TRL < 0.23 cannot sync sharded "
            "(FSDP / DeepSpeed ZeRO-3) weights into vLLM. Upgrade TRL to 0.23 or later."
        )
    model = trainer.accelerator.unwrap_model(model)
    model = getattr(model, "_orig_mod", model)
    llm_model = trainer.llm.llm_engine.model_executor.driver_worker.model_runner.model
    runner = _unsloth_vllm_reload_runner(trainer.llm, llm_model)
    if runner is not None:
        _unsloth_vllm_reload(runner, iter(model.state_dict().items()))
    else:
        llm_model.load_weights(model.state_dict().items())
    trainer.llm.reset_prefix_cache()


def online_dpo_trainer__generate_vllm(function_name, function):
    # TRL < 0.23 syncs inline here, which _strip_vllm_weight_loads would turn into pass.
    if function_name != "_generate_vllm":
        return function
    match = re.search(
        r"^(?P<indent>[ \t]+)llm_model = self\.llm\.llm_engine\.model_executor\.driver_worker\.model_runner\.model\n"
        r"(?P=indent)llm_model\.load_weights\(model\.state_dict\(\)\.items\(\)\)\n",
        function,
        re.MULTILINE,
    )
    if match is None:
        return function
    i = match.group("indent")
    sync = (
        f"{i}if not getattr(self.llm, 'shared_weights', False):\n"
        f"{i}    from unsloth.models.rl_replacements import _unsloth_vllm_sync_kind_cached, _unsloth_vllm_sync_peft_merged, _unsloth_vllm_load_state_dict\n"
        f"{i}    _unsloth_sync_kind = _unsloth_vllm_sync_kind_cached(self)\n"
        f"{i}    if _unsloth_sync_kind == 'peft_merged':\n"
        f"{i}        _unsloth_vllm_sync_peft_merged(self)\n"
        f"{i}    elif _unsloth_sync_kind == 'trl':\n"
        f"{i}        _unsloth_vllm_load_state_dict(self, model)\n"
    )
    return function[: match.start()] + sync + function[match.end() :]


RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer__generate_vllm)


def online_dpo_trainer__generate_vllm_colocate(function_name, function):
    # Level-2 sleep discards the weights, but the next microbatch of the same step skips the sync.
    if function_name != "_generate_vllm_colocate":
        return function
    if "self.llm.sleep(" not in function:
        # TRL < 0.29 OnlineDPO never sleeps the engine, which would hold its VRAM during training.
        return _unsloth_wrap_vllm_generate_with_sleep(function)
    # A tagged wake_up on the shared engine leaves vLLM's executor asleep, and the KV cache is then mapped twice.
    function = re.sub(
        r"^([ \t]+)self\.llm\.wake_up\(tags=(\[[^\]\n]*\])\)\n",
        r"\1if getattr(self.llm, 'shared_weights', False): self.llm.wake_up()\n"
        r"\1else: self.llm.wake_up(tags=\2)\n",
        function,
        flags = re.MULTILINE,
    )
    return re.sub(
        r"^([ \t]+)self\.llm\.sleep\(level=2\)\n",
        r"\1self.llm.sleep(level=2)\n\1self._last_loaded_step = -1\n",
        function,
        flags = re.MULTILINE,
    )


RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer__generate_vllm_colocate)


def grpo_trainer__get_per_token_logps(function_name, function):
    if function_name != "_get_per_token_logps":
        return function

    def _get_per_token_logps(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size = None,
        *args,
        compute_efficient = False,
        **kwargs,
    ):
        if not compute_efficient:
            # A subclass objective (and the rollout scoring for it) gets real, completion-width logps.
            from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss
            if grpo_subclass_compute_loss(self) is not None:
                from unsloth.models._grpo_subclass_loss import grpo_subclass_logps_and_entropies
                return grpo_subclass_logps_and_entropies(
                    self,
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    False,
                    *args,
                    **kwargs,
                )[0]
        if True:
            # Older TRL calls this instead of _get_per_token_logps_and_entropies: latch here too (see below).
            _unsloth_grpo_autocast_unscored(self)
            return None
        _unsloth_grpo_autocast(self)

        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
        with torch.amp.autocast(
            device_type = DEVICE_TYPE_TORCH,
            dtype = self._autocast_dtype,
            enabled = getattr(self, "_autocast_enabled", True),
        ):
            # logits_to_keep gets 1 added because the last logit of the sequence is excluded later.
            logits = model(
                input_ids = input_ids,
                attention_mask = attention_mask,
                logits_to_keep = logits_to_keep + 1,
            ).logits
            return logits

    function = inspect.getsource(_get_per_token_logps)
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__get_per_token_logps)


def grpo_trainer__get_per_token_logps_and_entropies(function_name, function):
    if function_name != "_get_per_token_logps_and_entropies":
        return function

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size = None,
        compute_entropy = False,
        compute_efficient = False,
        *args,
        **kwargs,
    ):
        # All Unsloth code in this function is licensed under AGPL3.
        if compute_efficient:
            # No scoring forward may run (vLLM, beta = 0): latch precision here, not from the shared env.
            _unsloth_grpo_autocast_unscored(self)
            # The current policy is then scored only in the zoo loss: refuse the kept set there too.
            _unsloth_grpo_refuse_unscored_support(self)
            return None, None
        else:
            # Imports are body-local: this source is copied out without this module's imports.
            from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

            if grpo_subclass_compute_loss(self) is not None:
                from unsloth.models._grpo_subclass_loss import grpo_subclass_logps_and_entropies
                return grpo_subclass_logps_and_entropies(
                    self,
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    *args,
                    **kwargs,
                )
            _policy_rows = _unsloth_grpo_policy_micro_batches(
                self, input_ids, args, kwargs, attention_mask, logits_to_keep
            )
            _batch_input_ids, _batch_attention_mask = input_ids, attention_mask
            _unsloth_grpo_autocast(self)

            compute_aux_loss = kwargs.get("compute_aux_loss", None)

            # Body-local: this source is copied out without this module's imports. #6960.
            _grpo_vision_chunks = None
            try:
                from unsloth_zoo.rl_replacements import grpo_vision_chunks as _grpo_vision_chunks
            except Exception:
                pass
            # Collected even without the zoo: an older one must cost only image slicing.
            vision_inputs = _unsloth_grpo_vision_inputs(kwargs)
            if _grpo_vision_chunks is None and vision_inputs.get("pixel_values", None) is not None:
                raise RuntimeError(
                    "Unsloth: vision GRPO needs an unsloth_zoo build that exports "
                    "grpo_vision_chunks, the shared multimodal key tuple and chunker "
                    "used by both GRPO logprob paths. Please upgrade unsloth_zoo to "
                    "2026.9.5 or newer: pip install -U unsloth_zoo"
                )
            pixel_values = vision_inputs.get("pixel_values", None)
            image_grid_thw = vision_inputs.get("image_grid_thw", None)
            video_grid_thw = vision_inputs.get("video_grid_thw", None)
            if pixel_values is None:
                # Only a sentinel: video rows need the vision path, since packing moves M-RoPE video positions.
                pixel_values = vision_inputs.get("pixel_values_videos", None)
            num_images = vision_inputs.get("num_images", None)
            # Transformers 5.x needs token_type_ids/mm_token_type_ids for some vision models.
            token_type_ids = vision_inputs.get("token_type_ids", None)
            mm_token_type_ids = vision_inputs.get("mm_token_type_ids", None)
            if (
                mm_token_type_ids is not None
                or image_grid_thw is not None
                or video_grid_thw is not None
            ):
                mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
                    self.processing_class, input_ids, mm_token_type_ids
                )
                vision_inputs["mm_token_type_ids"] = mm_token_type_ids

            unwrapped_model = self.accelerator.unwrap_model(model, keep_fp32_wrapper = False)
            # A hooked output head must run as a module: score the real logits its own call returns.
            _unsloth_head_hooked = _unsloth_grpo_head_hooked(unwrapped_model)
            _unsloth_grpo_refuse_boundary_blind_packing(self, model)
            # Must stay after the leak probe: its eval forwards leave eager_on_recompile on.
            _unsloth_grpo_training_stance()
            _grpo_collective_forwards = _unsloth_grpo_refuse_rank_local_forwards(self, model)

            from unsloth_zoo.rl_replacements import (
                chunked_hidden_states_selective_log_softmax,
                chunked_selective_log_softmax,
            )

            # Old/ref logps need the policy pass's scorer (else biased KL) and no_grad: inference_mode isn't bit-equal.
            try:
                if os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1":
                    from unsloth_zoo.rl_replacements import grpo_truncated_support_kwargs
                    if not grpo_truncated_support_kwargs(self):
                        from unsloth_zoo.rl_replacements import (
                            chunked_hidden_states_selective_log_softmax_recompute as chunked_hidden_states_selective_log_softmax,
                        )
                    else:
                        # Kept set: the zoo loss's own dispatcher, so the ratio starts at exactly 1.
                        from unsloth_zoo.rl_replacements import (
                            grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
                        )
                else:
                    from unsloth_zoo.rl_replacements import (
                        grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
                    )
            except ImportError:
                pass

            output_embeddings = unwrapped_model.get_output_embeddings()
            _head_weight = getattr(
                output_embeddings, "unsloth_scoring_weight", lambda: output_embeddings.weight
            )
            lm_head = _head_weight()
            lm_head_bias = getattr(output_embeddings, "bias", None)
            if lm_head_bias is not None and not UNSLOTH_ZOO_HAS_HEAD_BIAS:
                import warnings
                warnings.warn(
                    "Unsloth: this model's output head has a bias, which GRPO scoring needs "
                    "a newer unsloth_zoo to include. Please upgrade: pip install -U unsloth_zoo",
                    stacklevel = 2,
                )
                lm_head_bias = None
            _head_log_softmax = chunked_hidden_states_selective_log_softmax
            # ZeRO-3 released the head after the forward: score with one gathered read-only copy.
            _zero3_head = None
            try:
                from unsloth_zoo.fused_losses.cross_entropy_loss import (
                    unsloth_zero3_gathered,
                    unsloth_zero3_partitioned,
                )
            except (ImportError, NotImplementedError):
                # Older zoo, or zoo refusing to import without an accelerator (CPU gloo workers).
                pass
            else:
                if unsloth_zero3_partitioned(lm_head) or unsloth_zero3_partitioned(
                    getattr(output_embeddings, "bias", None)
                ):
                    _zero3_head = (
                        unsloth_zero3_gathered(lm_head),
                        unsloth_zero3_gathered(getattr(output_embeddings, "bias", None)),
                    )
                    lm_head = _zero3_head[0]
                    if lm_head_bias is not None:
                        lm_head_bias = _zero3_head[1]

            def chunked_hidden_states_selective_log_softmax(
                hidden_states, _lm_head, *args, **kwargs
            ):
                # FSDP2 replaces Parameters; read the head at projection, not a saved shard.
                if _zero3_head is not None:
                    head_weight, head_bias = _zero3_head
                else:
                    head_weight = _head_weight()
                    head_bias = getattr(output_embeddings, "bias", None)
                if UNSLOTH_ZOO_HAS_HEAD_BIAS:
                    kwargs["lm_head_bias"] = head_bias
                return _head_log_softmax(
                    hidden_states,
                    head_weight,
                    *args,
                    **kwargs,
                )

            # With UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, zoo's auto mode or a sampling_mask, score over the sampler's kept set.
            _sampling_support = None
            if kwargs.get("sampling_mask", None) is not None:
                try:
                    from unsloth_zoo.rl_replacements import grpo_sampling_mask_support
                    _sampling_support = grpo_sampling_mask_support(self, kwargs["sampling_mask"])
                except ImportError:
                    pass
            if _sampling_support is not None:
                _head_log_softmax = _sampling_support.hidden_logps
                chunked_selective_log_softmax = _sampling_support.raw_logps
            try:
                from unsloth_zoo.rl_replacements import grpo_truncated_support_kwargs
                _support_kwargs = (
                    grpo_truncated_support_kwargs(self) if _sampling_support is None else {}
                )
            except Exception:
                _support_kwargs = {}
            _support_mismatch = _unsloth_grpo_support_mismatch(self) if _support_kwargs else []
            if _support_mismatch:
                # Left unmarked, the zoo loss drops the kept set for the current policy as well.
                if not getattr(self, "_unsloth_truncated_support_refused", False):
                    import warnings
                    warnings.warn(
                        "Unsloth: not scoring over the rollouts' top_k / top_p / min_p kept set "
                        "(UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, or automatic when truncated vLLM rollouts feed the IS "
                        "correction) because "
                        f"{', '.join(_support_mismatch)}: those logprobs come from weights other "
                        "than the rollout's, whose top_k / top_p / min_p kept set differs from the "
                        "sampler's, so per-policy kept sets give unnormalised PPO ratios and KL. "
                        "Scoring over the full vocabulary instead.",
                        stacklevel = 2,
                    )
                    # Also silences the zoo's refusal, which would blame the unsloth version.
                    self._unsloth_truncated_support_refused = True
                _support_kwargs = {}
            if _support_kwargs:
                from functools import partial

                chunked_hidden_states_selective_log_softmax = partial(
                    chunked_hidden_states_selective_log_softmax,
                    **_support_kwargs,
                )
                chunked_selective_log_softmax = partial(
                    chunked_selective_log_softmax,
                    **_support_kwargs,
                )
                self._unsloth_truncated_support_scored = True

            # With autocast off, the forward runs in the model's own dtype.
            forward_dtype = (
                self._autocast_dtype if getattr(self, "_autocast_enabled", True) else lm_head.dtype
            )
            dtype_bytes = 16 if forward_dtype in [torch.float16, torch.bfloat16] else 32
            total_rows = input_ids.shape[0]
            seq_len = input_ids.shape[1]
            hidden_dim = lm_head.shape[1]
            vocab_dim = lm_head.shape[0]

            if self.args.unsloth_grpo_mini_batch is None:
                B, multiplier = autotune_batch_and_chunks(
                    total_rows,
                    seq_len,
                    hidden_dim,
                    vocab_dim,
                    dtype_bytes,
                    self.args.unsloth_logit_chunk_multiplier,
                )
                # Rows per forward -> split count; floor division would put more rows in one forward than fit.
                B = max(1, -(-total_rows // B))
                if _grpo_collective_forwards:
                    # Sized from this rank's sequence length: agree, or the forward counts differ.
                    from unsloth_zoo.rl_replacements import grpo_agree_mini_batch
                    B = grpo_agree_mini_batch(B, input_ids.device)
            else:
                B = self.args.unsloth_grpo_mini_batch

                if self.args.unsloth_logit_chunk_multiplier is None:
                    multiplier = max(4, seq_len // 4096)
                else:
                    multiplier = self.args.unsloth_logit_chunk_multiplier

            all_logprobs_list = []
            # pad == eos: rows whose completion EOS shares the pad id (None otherwise, or with an older zoo).
            _eos_rows = None
            _eos_cmask = create_completion_attention_mask
            # pad == eos and pad-id tokens TRL marks real (turn ends, EOS): the zoo loss's real-token mask.
            _real = None
            if pixel_values is None:
                left_pad_tokens_per_prompt = calculate_pad_tokens_in_prompt(
                    input_ids, logits_to_keep, self.processing_class.pad_token_id
                )
                # Body-local: this source is copied out without this module's imports.
                try:
                    from unsloth_zoo.rl_replacements import (
                        create_completion_attention_mask as _real_cmask,
                        grpo_real_token_mask as _grpo_real_token_mask,
                        grpo_trainer_eos_token_ids as _grpo_eos_token_ids,
                    )
                except ImportError:
                    _grpo_real_token_mask = None
                if _grpo_real_token_mask is not None and torch.is_tensor(attention_mask):
                    _real = _grpo_real_token_mask(
                        input_ids,
                        attention_mask,
                        logits_to_keep,
                        self.processing_class.pad_token_id,
                        eos_token_ids = _grpo_eos_token_ids(self),
                    )
                    # The zoo loss lays rows out by the same mask with these old / ref logps.
                    self._unsloth_grpo_logps_prompt_from_mask = True
                if _real is not None:
                    left_pad_tokens_per_prompt = (~_real[:, :-logits_to_keep]).sum(dim = 1)
                try:
                    from unsloth_zoo.rl_replacements import (
                        create_completion_attention_mask as _eos_cmask_live,
                        grpo_pad_is_eos_rows as _grpo_pad_is_eos_rows,
                    )
                    import inspect as _eos_inspect

                    # Padding after a stop without EOS has the pad id too: only TRL's completion_mask tells them apart.
                    if (
                        "completion_mask"
                        not in _eos_inspect.signature(_grpo_pad_is_eos_rows).parameters
                    ):
                        _grpo_pad_is_eos_rows = None
                except (ImportError, TypeError, ValueError):
                    _grpo_pad_is_eos_rows = None
                if _grpo_pad_is_eos_rows is not None and torch.is_tensor(attention_mask):
                    if _real is None:
                        _eos_rows = _grpo_pad_is_eos_rows(
                            self,
                            input_ids[:, -logits_to_keep:],
                            completion_mask = attention_mask[:, -logits_to_keep:],
                        )
                    # The zoo loss keeps the EOS slot with old / ref logps only once this path scores it.
                    self._unsloth_grpo_logps_cover_eos = True
                    # The installed zoo's mask helper: a cached trainer copy may predate eos_rows.
                    _eos_cmask = _eos_cmask_live
                if _eos_rows is not None:
                    # One host sync for both; no row ending on the pad id leaves PrefixGrouper on.
                    max_left_pad, _eos_any = torch.stack(
                        [
                            torch.max(left_pad_tokens_per_prompt),
                            _eos_rows.any().to(left_pad_tokens_per_prompt.dtype),
                        ]
                    ).tolist()
                    if not _eos_any:
                        _eos_rows = None
                else:
                    max_left_pad = torch.max(left_pad_tokens_per_prompt).item()
                _batch_left_pad = getattr(self, "_unsloth_grpo_micro_batch_left_pad", None)
                if _batch_left_pad is not None:
                    max_left_pad = max(int(max_left_pad), int(_batch_left_pad))
                if _sampling_support is not None:
                    _sampling_support.starts = max_left_pad - left_pad_tokens_per_prompt
                if _real is None:
                    input_ids = left_pack_padding(input_ids, self.processing_class.pad_token_id)
                    attention_mask = input_ids != self.processing_class.pad_token_id
                else:
                    # left_pack_padding keyed on the real-token mask, as the zoo loss packs.
                    _real_order = torch.argsort(_real, dim = 1, descending = True, stable = True)
                    input_ids = torch.gather(input_ids, 1, _real_order)
                    attention_mask = torch.gather(_real, 1, _real_order)
                if _eos_rows is not None:
                    # Same slot as the zoo loss mask: the first pad-id token after the completion start.
                    _eos_w = logits_to_keep + max_left_pad
                    attention_mask[:, -_eos_w:] |= _eos_cmask(
                        input_ids[:, -_eos_w:],
                        left_pad_tokens_per_prompt,
                        max_left_pad,
                        self.processing_class.pad_token_id,
                        eos_rows = _eos_rows,
                    )
                attention_mask = attention_mask.to(attention_mask.dtype)
            else:
                max_left_pad = 0

            if _policy_rows is not None and pixel_values is None and not _grpo_collective_forwards:
                # Same rows, order and window as each loss micro-batch, so both forwards round alike.
                return _unsloth_grpo_score_micro_batches(
                    self,
                    model,
                    _batch_input_ids,
                    _batch_attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    _policy_rows,
                    kwargs,
                    max_left_pad,
                )

            import math

            total_samples = input_ids.shape[0]
            batch_size = math.ceil(total_samples / B)

            input_ids_chunks = []
            attention_mask_chunks = []
            for start in range(0, total_samples, batch_size):
                end = min(start + batch_size, total_samples)
                input_ids_chunks.append(input_ids[start:end])
                attention_mask_chunks.append(attention_mask[start:end])

            # One chunker shared with the gradient pass, so the two cannot disagree.
            if _grpo_vision_chunks is None:
                # Image-indexed keys already raised above, so only per-sample ones are left.
                vision_chunks = []
                for _start in range(0, total_samples, batch_size):
                    _end = min(_start + batch_size, total_samples)
                    vision_chunks.append(
                        {
                            _key: vision_inputs[_key][_start:_end]
                            for _key in ("token_type_ids", "mm_token_type_ids")
                            if vision_inputs.get(_key, None) is not None
                        }
                    )
            else:
                vision_chunks = _grpo_vision_chunks(vision_inputs, total_samples, batch_size)

            temperature = self.temperature
            model_config = _unsloth_get_model_config(model)
            if detect_logit_transforms is not None:
                # model_config, not model: a DDP/Accelerate wrapper does not forward .config, so the helper reports zeros.
                _transforms = detect_logit_transforms(model_config)
                logit_softcapping = _transforms["logit_softcapping"]
                logit_scale_multiply = _transforms["logit_scale_multiply"]
                logit_scale_divide = _transforms["logit_scale_divide"]
            else:
                logit_softcapping = _unsloth_get_final_logit_softcapping(model)
                logit_scale_multiply, logit_scale_divide = _unsloth_resolve_logit_scales(
                    model_config
                )

            zipped_inputs = zip(
                input_ids_chunks,
                attention_mask_chunks,
                vision_chunks,
            )
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0" if _unsloth_head_hooked else "1"

            # Sequence packing (UNSLOTH_GRPO_SEQ_PACKING=0 disables): one [1, sum L] forward, verified against per-row.
            logprobs = None

            # PrefixGrouper: G completions share one stored prompt, cutting the trunk from G*(P+R) to P+G*R tokens.
            _pg_result = None
            _pg_use = False
            _pg_skip_pk = False  # once a shape is PG-verified, skip the full-row forward
            _pg_forward_fn = None  # deferred PG forward (runs at the verify site below)
            _pg_num_gen = getattr(self, "num_generations", None)
            # vLLM still runs the old-policy logprob forward, so PrefixGrouper helps there too.
            _pg_engage = (
                UNSLOTH_GRPO_PREFIX_GROUPER_ON
                and (UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON or not getattr(self, "use_vllm", False))
                # Its extract_logps always projects with lm_head.weight.
                and not _unsloth_head_hooked
                and not getattr(unwrapped_model, "_unsloth_prefix_grouper_nograd_disabled", False)
                # Its layout finds tokens by pad id, so it would drop a kept EOS that shares it.
                and _eos_rows is None
                and _real is None
            )
            if _pg_engage:
                try:
                    # The flex kernel ignores attn_logit_softcapping, and SSM / MoE layers may leak suffixes across completions.
                    _pg_cfg = getattr(unwrapped_model, "config", None)
                    _pg_engage = (
                        # Given the model, also requires prefix_seg_info_applied(model).
                        _pg_enabled_fn(unwrapped_model)
                        and UNSLOTH_ZOO_HAS_MASKED_COL_GUARD
                        and pixel_values is None
                        and token_type_ids is None
                        and mm_token_type_ids is None
                        and _pg_num_gen is not None
                        and _pg_num_gen >= 2
                        and not getattr(_pg_cfg, "attn_logit_softcapping", None)
                        # The flex path is deterministic, so skip PrefixGrouper when attention_dropout is set.
                        and not getattr(_pg_cfg, "attention_dropout", 0)
                        and not any(
                            getattr(_pg_cfg, _pg_a, None) is not None
                            for _pg_a in ("mamba_d_ssm", "mamba_d_state", "mamba_expand")
                        )
                        # MoE only where prefix_grouper_hf verified every layer (opt-in, set by the check above).
                        and (
                            getattr(unwrapped_model, "_unsloth_prefix_grouper_moe_ok", False)
                            or not any(
                                getattr(_pg_cfg, _pg_a, None) is not None
                                for _pg_a in (
                                    "num_experts",
                                    "num_local_experts",
                                    "n_routed_experts",
                                    "moe_intermediate_size",
                                )
                            )
                        )
                    )
                except Exception:
                    _pg_engage = False
            if _pg_engage:
                try:
                    _pg_pad = self.processing_class.pad_token_id
                    # Cap the PG span (P+max(R)) at the sliding window, like the packed _pk_sw guard.
                    _pg_sw = getattr(
                        getattr(unwrapped_model, "config", None), "sliding_window", None
                    )
                    if not (isinstance(_pg_sw, int) and _pg_sw > 0):
                        _pg_sw = None
                    _pg_layout = _pg_build_layout(
                        input_ids,
                        logits_to_keep,
                        _pg_pad,
                        _pg_num_gen,
                        left_pad_tokens_per_prompt,
                        max_segment_cap = _pg_sw,
                    )
                    _pg_unsafe = getattr(
                        unwrapped_model, "_unsloth_prefix_grouper_nograd_unsafe", None
                    )
                    if _pg_unsafe is None:
                        _pg_unsafe = set()
                    if (
                        _pg_layout is not None
                        and _pg_layout.flat_ids.shape[1] > batch_size * seq_len
                    ):
                        # Over one padded mini-batch's tokens: the chunked loop keeps the mini-batch cap.
                        _pg_layout = None
                    if _pg_layout is not None and _pg_layout.signature not in _pg_unsafe:
                        _pg_sig = _pg_layout.signature
                        _pg_verified = getattr(
                            unwrapped_model, "_unsloth_prefix_grouper_nograd_verified", None
                        )
                        if _pg_verified is None:
                            _pg_verified = set()
                        _pg_chunks = max(1, total_rows * multiplier)

                        def _pg_run_forward(_pg_layout = _pg_layout, _pg_chunks = _pg_chunks):
                            with torch.no_grad():
                                with torch.amp.autocast(
                                    device_type = DEVICE_TYPE_TORCH,
                                    dtype = self._autocast_dtype,
                                    enabled = getattr(self, "_autocast_enabled", True),
                                ):
                                    _pg_hidden = unwrapped_model(
                                        input_ids = _pg_layout.flat_ids,
                                        position_ids = _pg_layout.position_ids,
                                        prefix_seg_info = _pg_layout.prefix_seg_info,
                                        use_cache = False,
                                    ).logits
                                    if _sampling_support is not None:
                                        _sampling_support.at(
                                            _pg_layout.tgt_rows,
                                            _pg_layout.tgt_cols
                                            - (_pg_layout.L - logits_to_keep - max_left_pad),
                                        )
                                    _pg_r = _pg_layout.extract_logps(
                                        _pg_hidden,
                                        lm_head,
                                        chunked_hidden_states_selective_log_softmax,
                                        _pg_chunks,
                                        logit_scale_multiply,
                                        logit_scale_divide,
                                        logit_softcapping,
                                        temperature,
                                    )
                                    _pg_hidden = None  # release before any verify forward
                            device_synchronize()
                            # Clip to the loss window [B, logits_to_keep+max_left_pad].
                            _pg_w = logits_to_keep + max_left_pad
                            if _pg_r.shape[1] > _pg_w:
                                _pg_r = _pg_r[:, -_pg_w:]
                            elif _pg_r.shape[1] < _pg_w:
                                # Rows were sized from the micro-batch's own pad; the extra left columns are prompt slots.
                                _pg_r = torch.nn.functional.pad(_pg_r, (_pg_w - _pg_r.shape[1], 0))
                            return _pg_r

                        # Trust only within the verified envelope: re-verify when T or the longest segment grows.
                        _pg_T = int(_pg_layout.flat_ids.shape[1])
                        _pg_maxseg = int(_pg_layout.position_ids.max()) + 1
                        _pg_env = (
                            _pg_verified.get(_pg_sig) if isinstance(_pg_verified, dict) else None
                        )
                        if (not _pg_verify_on()) or (
                            _pg_env is not None and _pg_T <= _pg_env[0] and _pg_maxseg <= _pg_env[1]
                        ):
                            _pg_result = _pg_run_forward()
                            _pg_use = True
                            _pg_skip_pk = True
                        else:
                            # Unverified shape: defer until the packed reference exists, so a declined packed path wastes no PG forward.
                            _pg_forward_fn = _pg_run_forward
                except Exception as _pg_err:
                    from unsloth.out_of_memory import is_out_of_memory

                    _pg_result = None
                    _pg_use = False
                    _pg_skip_pk = False
                    _pg_forward_fn = None
                    # Compile failures recur every step, so disable PG persistently; an OOM is transient and skips one batch.
                    if is_out_of_memory(_pg_err) or is_out_of_memory(
                        getattr(_pg_err, "inner_exception", None)
                    ):
                        torch.cuda.empty_cache()
                    else:
                        unwrapped_model._unsloth_prefix_grouper_nograd_disabled = True
                    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = (
                        "0" if _unsloth_head_hooked else "1"
                    )
                    if UNSLOTH_ENABLE_LOGGING:
                        print(
                            f"[Unsloth] GRPO PrefixGrouper (no-grad) disabled (fell back to packed): {_pg_err!r}",
                            flush = True,
                        )

            # Sequence packing: self-verified, since a backend may ignore packed_seq_lengths and mix samples.
            _pk_result = None
            _pk_use = False
            _pk_T = None
            # True only while the packed forward and scatter run, so an OOM elsewhere is not read as a length limit.
            _pk_in_packed = False
            _pk_enabled = UNSLOTH_GRPO_SEQ_PACKING_ON
            # Without zoo#840's masked-column guard, zeroed prompt/pad columns turn NaN in exp().
            _pk_enabled = _pk_enabled and UNSLOTH_ZOO_HAS_MASKED_COL_GUARD
            _pk_ok = getattr(unwrapped_model, "_unsloth_seq_packing_nograd_ok", None)
            if (
                _pk_enabled
                and not _pg_skip_pk
                and pixel_values is None
                and token_type_ids is None
                and mm_token_type_ids is None
                and _pk_ok is not False
            ):
                try:
                    _pk_pad = self.processing_class.pad_token_id
                    _pk_keep = input_ids != _pk_pad
                    if _eos_rows is not None or _real is not None:
                        # Same tokens as attention_mask: keep the real tokens that share the pad id.
                        _pk_keep = attention_mask.to(torch.bool)
                    _pk_len = _pk_keep.sum(dim = 1)
                    _pk_len_cpu = _pk_len.tolist()
                    _pk_nz_cpu = [_n for _n in _pk_len_cpu if _n > 0]
                    _pk_T = sum(_pk_nz_cpu)
                    _pk_L = input_ids.shape[1]
                    _pk_W = logits_to_keep + max_left_pad
                    _pk_maxseg = max(_pk_nz_cpu) if _pk_nz_cpu else 0
                    # Rows longer than a sliding window pack only if the packed row keeps it or the model splits rows per document.
                    _pk_sw = getattr(
                        getattr(unwrapped_model, "config", None), "sliding_window", None
                    )
                    _pk_sw_ok = (
                        getattr(unwrapped_model, "_unsloth_packed_rows_per_document", False) is True
                        or getattr(unwrapped_model, "_unsloth_packed_rows_keep_window", False)
                        == getattr(
                            getattr(unwrapped_model, "config", None), "_attn_implementation", None
                        )
                        or not (isinstance(_pk_sw, int) and _pk_sw > 0 and _pk_maxseg > _pk_sw)
                    )
                    # Skip the packed forward entirely at known-unsafe lengths, avoiding a wasted pass or OOM.
                    _pk_unsafe = getattr(
                        unwrapped_model, "_unsloth_seq_packing_nograd_unsafe_T", None
                    )
                    _pk_cap = batch_size * seq_len
                    try:
                        from unsloth_zoo.rl_replacements import (
                            grpo_packing_bins as _pk_bin_plan,
                            grpo_packing_multirow_counts as _pk_multirow,
                        )
                    except Exception:
                        _pk_bin_plan = _pk_multirow = None
                    if _pk_bin_plan is not None:
                        _pk_bins = _pk_bin_plan(_pk_len_cpu, _pk_cap)
                    else:
                        _pk_bins = [(0, total_rows)] if _pk_T <= _pk_cap else None
                    if _pk_bins is not None and len(_pk_bins) > 1:
                        _pk_T = max(sum(_pk_len_cpu[_pk_lo:_pk_hi]) for _pk_lo, _pk_hi in _pk_bins)
                    _pk_fits = (
                        _pk_bins is not None
                        and _pk_T >= 2
                        and len(_pk_nz_cpu) > 0
                        and _pk_sw_ok
                        and not (_pk_unsafe is not None and _pk_T >= _pk_unsafe)
                    )
                    if _pk_fits:
                        # Must match the loss mask; prompt-only rows count as inactive.
                        if _real is not None:
                            _pk_cmask = _real_cmask(
                                input_ids[:, -_pk_W:],
                                left_pad_tokens_per_prompt,
                                max_left_pad,
                                _pk_pad,
                                real_mask = _pk_keep[:, -_pk_W:],
                            )
                        else:
                            _pk_cmask = (
                                create_completion_attention_mask
                                if _eos_rows is None
                                else _eos_cmask
                            )(
                                input_ids[:, -_pk_W:],
                                left_pad_tokens_per_prompt,
                                max_left_pad,
                                _pk_pad,
                                **({} if _eos_rows is None else {"eos_rows": _eos_rows}),
                            )
                        # Per-row completion start after left-packing, matching create_completion_attention_mask.
                        _pk_cstart = (_pk_L - logits_to_keep) - left_pad_tokens_per_prompt  # [rows]
                        _pk_csum = _pk_keep.cumsum(dim = 1)
                        # Scored targets per row: real, in the completion, and not the row's first real token.
                        _pk_target = (_pk_keep & (_pk_csum > 1)) & (
                            torch.arange(_pk_L, device = input_ids.device) >= _pk_cstart.unsqueeze(1)
                        )
                        # One host read for both counts avoids extra GPU syncs.
                        _pk_ccount_cpu, _pk_ntgt_cpu = torch.stack(
                            (_pk_cmask.sum(dim = 1).long(), _pk_target.sum(dim = 1))
                        ).tolist()
                        _pk_target = None
                        # With several bins, re-verify picks rows only from multi-row bins: a one-row bin shares no forward.
                        _pk_vcount_cpu = (
                            _pk_ccount_cpu
                            if len(_pk_bins) == 1
                            else _pk_multirow(_pk_ccount_cpu, _pk_bins)
                        )
                        _pk_active = max(
                            sum(1 for _pk_c in _pk_ccount_cpu[_pk_lo:_pk_hi] if _pk_c > 0)
                            for _pk_lo, _pk_hi in _pk_bins
                        )
                    if _pk_fits and (_pk_ok is True or _pk_active >= 2):
                        try:
                            from unsloth_zoo.rl_replacements import (
                                grpo_nonzero_static as _pk_nonzero,
                            )
                        except Exception:
                            _pk_nonzero = lambda _m, _n: _m.nonzero(as_tuple = False)
                        # [sum(lengths), 2] = (row, col), row-major.
                        _pk_nz_idx = _pk_nonzero(_pk_keep, sum(_pk_len_cpu))
                        _pk_flat = input_ids[_pk_nz_idx[:, 0], _pk_nz_idx[:, 1]].unsqueeze(0)
                        _pk_pos = (_pk_csum[_pk_nz_idx[:, 0], _pk_nz_idx[:, 1]] - 1).unsqueeze(0)
                        _pk_csum = None
                        _pk_within = _pk_nz_idx[1:, 0] == _pk_nz_idx[:-1, 0]  # [T-1]
                        _pk_ctgt = (_pk_nz_idx[1:, 1] >= _pk_cstart[_pk_nz_idx[1:, 0]]) & _pk_within
                        _pk_offs = [0]
                        for _pk_n in _pk_len_cpu:
                            _pk_offs.append(_pk_offs[-1] + _pk_n)
                        _pk_sels, _pk_tgts = [], []
                        _pk_in_packed = True
                        for _pk_lo, _pk_hi in _pk_bins:
                            _pk_s, _pk_e = _pk_offs[_pk_lo], _pk_offs[_pk_hi]
                            if _pk_e - _pk_s < 2:
                                continue
                            # Bin-internal targets: the pair across a bin edge is excluded.
                            _pk_bctgt = _pk_nonzero(
                                _pk_ctgt[_pk_s : _pk_e - 1], sum(_pk_ntgt_cpu[_pk_lo:_pk_hi])
                            ).squeeze(1)
                            _pk_bflat = _pk_flat[:, _pk_s:_pk_e]
                            with torch.no_grad():
                                with torch.amp.autocast(
                                    device_type = DEVICE_TYPE_TORCH,
                                    dtype = self._autocast_dtype,
                                    enabled = getattr(self, "_autocast_enabled", True),
                                ):
                                    # use_cache=False: a KV cache silently disables varlen packing.
                                    _pk_hidden = unwrapped_model(
                                        input_ids = _pk_bflat,
                                        position_ids = _pk_pos[:, _pk_s:_pk_e],
                                        packed_seq_lengths = torch.tensor(
                                            [
                                                _pk_n
                                                for _pk_n in _pk_len_cpu[_pk_lo:_pk_hi]
                                                if _pk_n > 0
                                            ],
                                            dtype = torch.int32,
                                            device = input_ids.device,
                                        ),
                                        use_cache = False,
                                    ).logits
                                    _pk_out = _pk_hidden[0, :-1, :][_pk_bctgt].unsqueeze(0)
                                    _pk_ids = _pk_bflat[0, 1:][_pk_bctgt].unsqueeze(0)
                                    _pk_chunks = max(1, (_pk_hi - _pk_lo) * multiplier)
                                    if _sampling_support is not None:
                                        _sampling_support.at(
                                            _pk_nz_idx[_pk_s + 1 : _pk_e, 0][_pk_bctgt],
                                            _pk_nz_idx[_pk_s + 1 : _pk_e, 1][_pk_bctgt]
                                            - (_pk_L - _pk_W),
                                        )
                                    # Logits mean the model forward already applied scaling/softcapping.
                                    if _unsloth_grpo_returns_hidden_states(
                                        unwrapped_model, _pk_out, lm_head
                                    ):
                                        _pk_sel = chunked_hidden_states_selective_log_softmax(
                                            _pk_out,
                                            lm_head,
                                            _pk_ids,
                                            _pk_chunks,
                                            logit_scale_multiply,
                                            logit_scale_divide,
                                            logit_softcapping,
                                            temperature,
                                        )[0]
                                    else:
                                        _pk_sel = chunked_selective_log_softmax(
                                            _pk_out,
                                            _pk_ids,
                                            temperature,
                                            _pk_chunks,
                                        )[0]
                            # Guards against the GPT-OSS offload race.
                            device_synchronize()
                            _pk_tgts.append(
                                (
                                    _pk_nz_idx[_pk_s + 1 : _pk_e, 0] * _pk_L
                                    + _pk_nz_idx[_pk_s + 1 : _pk_e, 1]
                                )[_pk_bctgt]
                            )
                            _pk_sels.append(_pk_sel.to(torch.float32))
                            _pk_hidden = _pk_out = None
                        # Scatter each logprob back to its (row, col) so [:, -_pk_W:] matches the padded path.
                        _pk_result = (
                            torch.zeros(
                                total_rows * _pk_L,
                                dtype = torch.float32,
                                device = input_ids.device,
                            )
                            .index_put(
                                (torch.cat(_pk_tgts),),
                                torch.cat(_pk_sels),
                            )
                            .view(total_rows, _pk_L)[:, -_pk_W:]
                        )
                        _pk_sels = _pk_tgts = None
                        _pk_in_packed = False
                        # Re-verify past the verified T or segment length: a LongRoPE cache switch can change the result.
                        _pk_vT = int(
                            getattr(unwrapped_model, "_unsloth_seq_packing_nograd_verified_T", 0)
                        )
                        _pk_vS = int(
                            getattr(unwrapped_model, "_unsloth_seq_packing_nograd_verified_seg", 0)
                        )
                        if _pk_ok is True and _pk_T <= _pk_vT and _pk_maxseg <= _pk_vS:
                            _pk_use = True
                        else:
                            # verify against the per-row forward (ground truth); a re-verify of trusted packing scores at most 3 rows
                            _pk_vrows = _unsloth_seq_packing_verify_rows(
                                _pk_len_cpu,
                                _pk_vcount_cpu,
                                _pk_ok is True and _pk_vT > 0,
                                model = unwrapped_model,
                            )
                            _pk_ref = torch.zeros_like(_pk_result)
                            from unsloth.utils.packing import (
                                packing_reference_forward as _pk_reference,
                            )

                            with torch.no_grad():
                                with torch.amp.autocast(
                                    device_type = DEVICE_TYPE_TORCH,
                                    dtype = self._autocast_dtype,
                                    enabled = getattr(self, "_autocast_enabled", True),
                                ):
                                    for _pk_i in _pk_vrows:
                                        _pk_ni = _pk_len_cpu[_pk_i]
                                        if _pk_ni < 2:
                                            continue
                                        _pk_rmask = _pk_keep[_pk_i]
                                        _pk_real = input_ids[_pk_i][_pk_rmask].unsqueeze(0)
                                        _pk_rpos = torch.arange(
                                            _pk_ni, device = input_ids.device
                                        ).unsqueeze(0)
                                        _pk_rh = _pk_reference(
                                            unwrapped_model,
                                            input_ids = _pk_real,
                                            position_ids = _pk_rpos,
                                            use_cache = False,
                                        ).logits
                                        _pk_rout = _pk_rh[:, :-1, :]
                                        _pk_rcols = _pk_rmask.nonzero(as_tuple = False).squeeze(1)[
                                            1:
                                        ] - (_pk_L - _pk_W)
                                        if _sampling_support is not None:
                                            _sampling_support.at(_pk_i, _pk_rcols)
                                        # Logits mean the model forward already applied scaling/softcapping.
                                        if _unsloth_grpo_returns_hidden_states(
                                            unwrapped_model, _pk_rout, lm_head
                                        ):
                                            _pk_rsel = chunked_hidden_states_selective_log_softmax(
                                                _pk_rout,
                                                lm_head,
                                                _pk_real[:, 1:],
                                                1,
                                                logit_scale_multiply,
                                                logit_scale_divide,
                                                logit_softcapping,
                                                temperature,
                                            )[0]
                                        else:
                                            _pk_rsel = chunked_selective_log_softmax(
                                                _pk_rout,
                                                _pk_real[:, 1:],
                                                temperature,
                                                1,
                                            )[0]
                                        _pk_rkeep = _pk_rcols >= 0
                                        _pk_ref[_pk_i, _pk_rcols[_pk_rkeep]] = _pk_rsel[
                                            _pk_rkeep
                                        ].to(torch.float32)
                            device_synchronize()
                            _pk_cm = _pk_cmask.float()
                            if len(_pk_vrows) < total_rows:
                                # Rows not scored alone have no reference: leave them out of the compare.
                                _pk_vsel = torch.zeros(
                                    total_rows, 1, dtype = _pk_cm.dtype, device = _pk_cm.device
                                )
                                _pk_vsel[_pk_vrows] = 1
                                _pk_cm = _pk_cm * _pk_vsel
                            _pk_diff = float(((_pk_result - _pk_ref).abs() * _pk_cm).max())
                            if UNSLOTH_ENABLE_LOGGING:
                                print(
                                    f"[Unsloth] GRPO seq-packing (no-grad) verify: T={_pk_T} maxseg={_pk_maxseg} rows={len(_pk_vrows)}/{total_rows} packed-vs-perrow max|d|={_pk_diff:.4f}",
                                    flush = True,
                                )
                            # bf16 kernel and shape noise reaches about 0.7; cross-sample contamination is >= 2.4.
                            if (
                                _pk_diff < 7e-1
                                or _unsloth_seq_packing_moe_noise(
                                    unwrapped_model, _pk_result, _pk_ref, _pk_cm
                                )
                                or _unsloth_seq_packing_shape_noise(
                                    unwrapped_model, _pk_result, _pk_ref, _pk_cm
                                )
                                or _unsloth_seq_packing_rounding(
                                    unwrapped_model,
                                    input_ids,
                                    _pk_keep,
                                    _pk_len_cpu,
                                    _pk_bins,
                                    _pk_result,
                                    _pk_ref,
                                    _pk_cm,
                                    torch.amp.autocast(
                                        device_type = DEVICE_TYPE_TORCH,
                                        dtype = self._autocast_dtype,
                                        enabled = getattr(self, "_autocast_enabled", True),
                                    ),
                                )
                            ):
                                unwrapped_model._unsloth_seq_packing_nograd_ok = True
                                unwrapped_model._unsloth_seq_packing_nograd_strikes = 0
                                # Widen the trusted shape only with at least 2 completion rows: a single row cannot show contamination.
                                if _pk_active >= 2:
                                    unwrapped_model._unsloth_seq_packing_nograd_verified_T = max(
                                        _pk_vT,
                                        _unsloth_seq_packing_trusted_bound(unwrapped_model, _pk_T),
                                    )
                                    unwrapped_model._unsloth_seq_packing_nograd_verified_seg = max(
                                        _pk_vS,
                                        _unsloth_seq_packing_trusted_bound(
                                            unwrapped_model, _pk_maxseg
                                        ),
                                    )
                                _pk_ok = True
                                _pk_use = True
                            else:
                                _pk_use = False
                                # A verified layout survives one narrow bf16 outlier; this batch still falls back.
                                _pk_vd = _unsloth_seq_packing_verify_verdict(
                                    unwrapped_model, "nograd", _pk_diff, _pk_result, _pk_ref, _pk_cm
                                )
                                if _pk_vd == "skip":
                                    pass
                                elif _pk_vd == "kill":
                                    # Contamination (attention ignores the packed mask): disable packing.
                                    unwrapped_model._unsloth_seq_packing_nograd_ok = False
                                else:
                                    # Likely a length boundary (LongRoPE): mark unsafe, keep smaller shapes.
                                    unwrapped_model._unsloth_seq_packing_nograd_unsafe_T = (
                                        _pk_T if _pk_unsafe is None else min(_pk_unsafe, _pk_T)
                                    )
                                if UNSLOTH_ENABLE_LOGGING:
                                    print(
                                        f"[Unsloth] GRPO seq-packing (no-grad) fell back at T={_pk_T} (diff={_pk_diff:.3f})",
                                        flush = True,
                                    )
                except Exception as _pk_err:
                    from unsloth.out_of_memory import is_out_of_memory

                    _pk_hidden = None
                    _pk_sel = None
                    _pk_result = None
                    _pk_use = False
                    if is_out_of_memory(_pk_err):
                        torch.cuda.empty_cache()
                    if is_out_of_memory(_pk_err) and _pk_in_packed and _pk_T is not None:
                        # An OOM here means this flattened length does not fit, not that packing is wrong: still pack smaller batches.
                        _pk_unsafe = getattr(
                            unwrapped_model, "_unsloth_seq_packing_nograd_unsafe_T", None
                        )
                        _pk_unsafe = _pk_T if _pk_unsafe is None else min(_pk_unsafe, _pk_T)
                        unwrapped_model._unsloth_seq_packing_nograd_unsafe_T = _pk_unsafe
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO sequence-packing (no-grad) OOM at T={_pk_T}: packing capped below T={_pk_unsafe}, this batch uses the padded loop: {_pk_err!r}",
                                flush = True,
                            )
                    else:
                        unwrapped_model._unsloth_seq_packing_nograd_ok = False
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO sequence-packing (no-grad) disabled (fell back to padded): {_pk_err!r}",
                                flush = True,
                            )
            # Verify the untrusted PG result against the packed result over the completion mask before trusting it.
            if _pg_forward_fn is not None and not _pg_use:
                if _pk_use and _pk_result is not None:
                    try:
                        # Deferred PG forward, run only now that the packed reference exists.
                        _pg_result = _pg_forward_fn()
                        _pg_W2 = logits_to_keep + max_left_pad
                        _pg_cm = create_completion_attention_mask(
                            input_ids[:, -_pg_W2:],
                            left_pad_tokens_per_prompt,
                            max_left_pad,
                            self.processing_class.pad_token_id,
                        ).float()
                        _pg_a = _pg_result[:, -_pg_W2:].float()
                        _pg_b = _pk_result[:, -_pg_W2:].float()
                        _pg_diff = float(((_pg_a - _pg_b).abs() * _pg_cm).max())
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO PrefixGrouper (no-grad) verify: sig={_pg_layout.signature} "
                                f"shared-prefix vs full-row-packed max|d|={_pg_diff:.4f}",
                                flush = True,
                            )
                        if _pg_diff < _pg_tol_ok() or _unsloth_seq_packing_moe_noise(
                            unwrapped_model, _pg_a, _pg_b, _pg_cm
                        ):
                            _pg_v = getattr(
                                unwrapped_model, "_unsloth_prefix_grouper_nograd_verified", None
                            )
                            if not isinstance(_pg_v, dict):
                                _pg_v = {}
                            # Power-of-two envelope: an exact max of sampled lengths would re-verify nearly every step.
                            _pg_vT = 1 << (int(_pg_layout.flat_ids.shape[1]) - 1).bit_length()
                            _pg_vS = 1 << int(_pg_layout.position_ids.max()).bit_length()
                            _pg_old = _pg_v.get(_pg_layout.signature, (0, 0))
                            _pg_v[_pg_layout.signature] = (
                                max(_pg_vT, _pg_old[0]),
                                max(_pg_vS, _pg_old[1]),
                            )
                            unwrapped_model._unsloth_prefix_grouper_nograd_verified = _pg_v
                            _pg_use = True
                        else:
                            _pg_u = getattr(
                                unwrapped_model, "_unsloth_prefix_grouper_nograd_unsafe", None
                            )
                            if _pg_u is None:
                                _pg_u = set()
                            # Kill only never-verified signatures; later mismatches are bf16 tail (1-4 nats at T ~ 20k), so fall back per batch.
                            _pg_v = getattr(
                                unwrapped_model, "_unsloth_prefix_grouper_nograd_verified", None
                            )
                            if _pg_diff >= _PG_TOL_KILL and _pg_layout.signature not in (
                                _pg_v if isinstance(_pg_v, dict) else {}
                            ):
                                _pg_u.add(_pg_layout.signature)
                                unwrapped_model._unsloth_prefix_grouper_nograd_unsafe = _pg_u
                            _pg_use = False
                    except Exception as _pg_err3:
                        from unsloth.out_of_memory import is_out_of_memory

                        _pg_result = None
                        _pg_use = False
                        if is_out_of_memory(_pg_err3):
                            torch.cuda.empty_cache()
                        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = (
                            "0" if _unsloth_head_hooked else "1"
                        )
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO PrefixGrouper (no-grad) verify failed (fell back to packed): {_pg_err3!r}",
                                flush = True,
                            )
                # Without a packed reference PrefixGrouper cannot be verified, so fall back.

            if _pg_use and _pg_result is not None:
                logprobs = _pg_result
                zipped_inputs = []
            elif _pk_use and _pk_result is not None:
                logprobs = _pk_result
                zipped_inputs = []
            else:
                _pk_hidden = _pk_sel = _pk_result = _pk_ref = None
                # Also frees the deferred forward bound to a declined PrefixGrouper layout.
                _pg_layout = _pg_forward_fn = None
                # Index buffers of a declined packed batch would otherwise live through the padded loop.
                _pk_keep = _pk_len = _pk_flat = _pk_pos = _pk_cmask = None
                _pk_csum = _pk_target = _pk_bctgt = None
                _pk_nz_idx = _pk_within = _pk_cstart = _pk_ctgt = _pk_tgt = _pk_ids = _pk_cm = None

            with torch.no_grad():
                for (
                    input_ids_chunk,
                    attention_mask_chunk,
                    vision_chunk,
                ) in zipped_inputs:
                    with torch.amp.autocast(
                        device_type = DEVICE_TYPE_TORCH,
                        dtype = self._autocast_dtype,
                        enabled = getattr(self, "_autocast_enabled", True),
                    ):
                        if pixel_values is None:
                            outputs = unwrapped_model(
                                input_ids = input_ids_chunk,
                                attention_mask = attention_mask_chunk,
                                **vision_chunk,
                            )

                            logits_chunk = outputs.logits
                            del outputs

                            completion_input_ids_chunk = input_ids_chunk[
                                :, -(logits_to_keep + max_left_pad) :
                            ]
                            logits_chunk = logits_chunk[
                                :, -(logits_to_keep + max_left_pad + 1) :, :
                            ]
                            logits_chunk = logits_chunk[:, :-1, :]
                            if _sampling_support is not None:
                                _sampling_support.grid(
                                    sum(_x.shape[0] for _x in all_logprobs_list),
                                    completion_input_ids_chunk.shape,
                                )
                            # Logits mean the model forward already applied scaling/softcapping.
                            if _unsloth_grpo_returns_hidden_states(
                                unwrapped_model, logits_chunk, lm_head
                            ):
                                logprobs_chunk = chunked_hidden_states_selective_log_softmax(
                                    logits_chunk,
                                    lm_head,
                                    completion_input_ids_chunk,
                                    chunks = input_ids_chunk.shape[0] * multiplier,
                                    logit_scale_multiply = logit_scale_multiply,
                                    logit_scale_divide = logit_scale_divide,
                                    logit_softcapping = logit_softcapping,
                                    temperature = temperature,
                                )
                            else:
                                logprobs_chunk = chunked_selective_log_softmax(
                                    logits_chunk,
                                    completion_input_ids_chunk,
                                    temperature,
                                    input_ids_chunk.shape[0] * multiplier,
                                )
                        else:
                            # VLMs skip the optimized path in models/, so they never hit the Flash Attn left-padding issue.
                            outputs = unwrapped_model(
                                input_ids = input_ids_chunk,
                                attention_mask = attention_mask_chunk,
                                logits_to_keep = logits_to_keep + 1,
                                **vision_chunk,
                            )

                            logits_chunk = outputs.logits
                            del outputs

                            logits_chunk = logits_chunk[:, :-1, :]
                            completion_input_ids_chunk = input_ids_chunk[:, -logits_to_keep:]
                            if _sampling_support is not None:
                                _sampling_support.grid(
                                    sum(_x.shape[0] for _x in all_logprobs_list),
                                    completion_input_ids_chunk.shape,
                                )
                            # Logits mean the model forward already applied scaling/softcapping.
                            if _unsloth_grpo_returns_hidden_states(
                                unwrapped_model, logits_chunk, lm_head
                            ):
                                logprobs_chunk = chunked_hidden_states_selective_log_softmax(
                                    logits_chunk,
                                    lm_head,
                                    completion_input_ids_chunk,
                                    chunks = input_ids_chunk.shape[0] * multiplier,
                                    logit_scale_multiply = logit_scale_multiply,
                                    logit_scale_divide = logit_scale_divide,
                                    logit_softcapping = logit_softcapping,
                                    temperature = temperature,
                                )
                            else:
                                logprobs_chunk = chunked_selective_log_softmax(
                                    logits_chunk,
                                    completion_input_ids_chunk,
                                    temperature,
                                )
                    # This chunk's logits or hidden states must not live through the next chunk's forward.
                    del logits_chunk, completion_input_ids_chunk
                    # Avoids a race with GPT OSS offload_embbed=True.
                    device_synchronize()
                    all_logprobs_list.append(logprobs_chunk)
                if logprobs is None:
                    logprobs = torch.cat(all_logprobs_list, dim = 0)

                entropies = None

            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"
            # Always None: router aux loss opt-in is rejected at trainer init. Kept for the 3-tuple of TRL >= 1.7.0.
            aux_loss = None
            return logprobs.detach(), entropies, aux_loss
            # transformers <= 4.48 does not support logits_to_keep; see huggingface/trl#2770.

    function = _unsloth_wrap_hidden_states_section(
        inspect.getsource(_get_per_token_logps_and_entropies)
    )
    if trl_version < Version("1.7.0"):
        # TRL < 1.7.0 unpacks (logps, entropies), so drop aux_loss; fail loudly if the return line changed.
        new_function, n = re.subn(
            r"return (logprobs\.detach\(\), entropies), aux_loss[^\n]*",
            r"return \1  # logps, entropies",
            function,
        )
        if n != 1:
            raise RuntimeError(
                "Unsloth GRPO: could not downgrade the per-token-logps return to a "
                f"2-tuple for TRL {trl_version} (matched {n} times, expected 1). The "
                "return line changed; update the arity gate in rl_replacements.py."
            )
        function = new_function
    return function


_SCORER_HIDDEN_STATES_REQUEST = (
    'os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0" if _unsloth_head_hooked else "1"'
)
_SCORER_HIDDEN_STATES_RESET = 'os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"'


def _unsloth_wrap_hidden_states_section(source):
    """Add try / finally so a caught error cannot leave UNSLOTH_RETURN_HIDDEN_STATES at "1" for later forwards."""
    lines = source.split("\n")
    starts = [i for i, line in enumerate(lines) if line.strip() == _SCORER_HIDDEN_STATES_REQUEST]
    if len(starts) != 1:
        raise RuntimeError(
            "Unsloth GRPO: expected one hidden-states request in _get_per_token_logps_and_entropies, "
            f"found {len(starts)}; update _unsloth_wrap_hidden_states_section."
        )
    start = starts[0]
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            if lines[i] == indent + _SCORER_HIDDEN_STATES_RESET
        ),
        None,
    )
    if end is None:
        raise RuntimeError(
            "Unsloth GRPO: the hidden-states reset after the scorer section moved; "
            "update _unsloth_wrap_hidden_states_section."
        )
    body = [("    " + line) if line.strip() else line for line in lines[start + 1 : end]]
    wrapped = (
        [indent + "_unsloth_prior_hidden_states = os.environ.get('UNSLOTH_RETURN_HIDDEN_STATES')"]
        + [lines[start], indent + "try:"]
        + (body if any(line.strip() for line in body) else [indent + "    pass"])
        + [
            indent + "finally:",
            indent + "    if _unsloth_prior_hidden_states is None:",
            indent + "        os.environ.pop('UNSLOTH_RETURN_HIDDEN_STATES', None)",
            indent + "    else:",
            indent
            + "        os.environ['UNSLOTH_RETURN_HIDDEN_STATES'] = _unsloth_prior_hidden_states",
        ]
    )
    return "\n".join(lines[:start] + wrapped + lines[end:])


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer__get_per_token_logps_and_entropies)


def _unsloth_get_model_config(model):
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "module"):
        config = getattr(model.module, "config", None)
    return config


def _unsloth_text_configs(config):
    """Transforms live on config or its text sub-config; T5Gemma only exposes that via get_text_config()."""
    if config is None:
        return []
    holders = [config]
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is None:
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                text_cfg = get_text_config()
            except (TypeError, ValueError):
                text_cfg = None
    if text_cfg is not None and text_cfg is not config:
        holders.append(text_cfg)
    return holders


def _unsloth_get_final_logit_softcapping(model):
    """The final logit soft cap under any of its three config spellings; 0 if unset."""
    config = _unsloth_get_model_config(model)
    if config is None:
        return 0
    for holder in _unsloth_text_configs(config):
        for name in ("final_logit_softcapping", "logits_soft_cap", "output_logit_soft_cap"):
            softcap = getattr(holder, name, None)
            if softcap:
                return softcap
    return 0


def _unsloth_resolve_logit_scales(model_config):
    """(multiply, divide) for logits if unsloth_zoo is too old; match resolve_logit_transforms in models/llama.py."""
    # Granite divides, HyperCLOVA X multiplies, MiniCPM3 scales hidden states (not a logit transform).
    overrides = {
        ("logits_scaling", "hyperclovax"): "multiply",
        ("logits_scaling", "minicpm3"): None,
    }
    found = {"multiply": 0, "divide": 0}
    for holder in _unsloth_text_configs(model_config):
        model_type = getattr(holder, "model_type", "") or ""
        for bucket, names in (
            ("multiply", ("logit_scale", "lm_head_multiplier", "output_multiplier")),
            ("divide", ("logits_scaling",)),
        ):
            for name in names:
                target = overrides.get((name, model_type), bucket)
                if target is None or found[target]:
                    continue
                value = getattr(holder, name, 0) or 0
                if value:
                    found[target] = value
                    break
    return found["multiply"], found["divide"]


def _unsloth_grpo_returns_hidden_states(model, tensor, lm_head):
    """Whether a forward's .logits holds hidden states; for a square head only the forward's marker can tell."""
    if tensor.shape[-1] != lm_head.shape[1]:
        return False  # vocab-wide: real logits, whatever any signal claims
    if lm_head.shape[0] != lm_head.shape[1]:
        return True
    return _unsloth_grpo_hidden_states_signal(model) is not False


def _unsloth_head_vocab_padded(model, weight):
    """Head padded past unpadded_vocab_size: a scorer reading weight would normalize over the padding rows."""
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        return False
    for config in _unsloth_text_configs(_unsloth_get_model_config(model)):
        unpadded = getattr(config, "unpadded_vocab_size", None)
        if type(unpadded) is int and 0 < unpadded < weight.shape[0]:
            return True
    return False


def _unsloth_grpo_head_hooked(model):
    """True when GRPO must score logits from the head's own call: reading lm_head.weight bypasses hooks and LoRA."""
    try:
        head = model.get_output_embeddings()
    except Exception:
        return False
    if not isinstance(head, torch.nn.Module):
        return False
    if isinstance(getattr(head, "token_adapter", None), torch.nn.Module):
        # Its `.weight` writes the trained rows into a copy of the table, which fails on an FSDP2 shard.
        for _unit in (model, head):  # accelerate shards the head outside the root's unit
            if callable(getattr(_unit, "unshard", None)):
                _unit.unshard()
    weight = getattr(head, "unsloth_scoring_weight", lambda: getattr(head, "weight", None))()
    # accelerate keeps it in RAM or on disk and loads it for the head's own call only.
    if isinstance(weight, torch.Tensor) and weight.device.type == "meta":
        return True
    if (
        isinstance(weight, torch.Tensor)
        and weight.dim() == 2
        and weight.shape[0] == weight.shape[1]
    ):
        return False
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        # Inlined, not a helper call: generated trainers embed this source and may lack the helper.
        _config = getattr(model, "config", None)
        for _holder in (_config, getattr(_config, "text_config", None)):
            _unpadded = getattr(_holder, "unpadded_vocab_size", None)
            if type(_unpadded) is int and 0 < _unpadded < weight.shape[0]:
                return True
    # Quantization runs in forward(), which hidden-states scorers skip. Never import torchao here.
    if not (type(head) is torch.nn.Linear and type(weight) in (torch.Tensor, torch.nn.Parameter)):
        _sys = __import__("sys")
        _quant_classes = []
        for _mod_name, _attr_names in (
            ("torchao.float8.float8_linear", ("Float8Linear",)),
            ("torchao.prototype.qat", ("NVFP4FakeQuantizedLinear", "MXFakeQuantizedLinear")),
            ("unsloth.kernels.int8_training", ("Int8TrainingLinear",)),
        ):
            _qmod = _sys.modules.get(_mod_name)
            for _attr in _attr_names if _qmod is not None else ():
                _cls = getattr(_qmod, _attr, None)
                if isinstance(_cls, type):
                    _quant_classes.append(_cls)
        _quant_targets = tuple(_quant_classes)
        _ao_base = getattr(_sys.modules.get("torchao.utils"), "TorchAOBaseTensor", None)
        if not isinstance(_ao_base, type):
            _ao_base = None
        for _sub in head.modules():
            if (
                getattr(_sub, "activation_fake_quantizer", None) is not None
                or getattr(_sub, "weight_fake_quantizer", None) is not None
                or (_quant_targets and isinstance(_sub, _quant_targets))
                or (
                    _ao_base is not None
                    and isinstance(_sub._parameters.get("weight", None), _ao_base)
                )
            ):
                return True
    from torch.nn.modules import module as _module

    if (
        getattr(_module, "_global_forward_hooks", None)
        or getattr(_module, "_global_forward_pre_hooks", None)
        or getattr(_module, "_global_backward_hooks", None)
        or getattr(_module, "_global_backward_pre_hooks", None)
    ):
        return True
    if (
        head.__dict__.get("_unsloth_vocab_parallel")
        and type(weight).__name__ == "DTensor"
        and not (
            head._forward_hooks
            or head._forward_pre_hooks
            or head._backward_hooks
            or getattr(head, "_backward_pre_hooks", None)
        )
        # Head LoRA dropout cannot be merged into the gathered weight the sampler-option scorers read.
        and not (
            head.training
            and any(getattr(_d, "p", 0) > 0 for _d in getattr(head, "lora_dropout", {}).values())
        )
    ):
        # tp_native's head.forward is not a hook, unless FSDP2 reshards it or the offloaded scorer drops LoRA grads.
        _sys = __import__("sys")
        _enabled = getattr(
            _sys.modules.get("unsloth.models.tp_native"), "_vocab_logprobs_enabled", None
        )
        if not (callable(_enabled) and _enabled()):
            return True
        _fsdp2 = getattr(_sys.modules.get("unsloth.models.fsdp2_native"), "is_native_fsdp2", None)
        if callable(_fsdp2) and _fsdp2(model):
            return True
        if __import__("os").environ.get("UNSLOTH_GRPO_KEPT_SET_RECOMPUTE", "1") == "0" and (
            "lora_A" in head._modules and not getattr(head, "disable_adapters", False)
        ):
            return True
        return False
    if "forward" in vars(head) and not hasattr(head, "_hf_hook"):
        return True
    # generate() samples with an unmerged head adapter; under fast inference vLLM samples without it.
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer as _TunerLayer
    except Exception:
        _TunerLayer = None
    if _TunerLayer is not None and getattr(model, "vllm_engine", None) is None:
        for _module in head.modules():
            if not isinstance(_module, _TunerLayer) or getattr(_module, "disable_adapters", False):
                continue
            _merged = set(getattr(_module, "merged_adapters", None) or ())
            _held = set()
            for _layer_name in getattr(_module, "adapter_layer_names", None) or ():
                _held.update(getattr(_module, _layer_name, None) or ())
            for _adapter in getattr(_module, "active_adapters", None) or ():
                if _adapter in _held and _adapter not in _merged:
                    return True
    for _name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
        for _hook in (getattr(head, _name, None) or {}).values():
            _fn = getattr(_hook, "func", _hook)  # functools.partial
            _owner = getattr(_fn, "__module__", None) or ""
            if not _owner.startswith(
                ("unsloth.", "unsloth_zoo.", "deepspeed.", "torch.distributed.")
            ):
                return True
    return False


def _unsloth_pref_returns_hidden_states(model, tensor, lm_head):
    """Unlike the GRPO check, a square head with no signal means the forward ignored the flag: real logits."""
    if tensor.shape[-1] != lm_head.shape[1]:
        return False
    if lm_head.shape[0] != lm_head.shape[1]:
        return True
    return _unsloth_grpo_hidden_states_signal(model) is True


def _unsloth_forward_returns_hidden_states(model):
    """Whether the forward honours UNSLOTH_RETURN_HIDDEN_STATES itself; GRPO's fallback wrapper must not wrap it."""
    import functools
    import sys

    import torch

    def _made_by(function, factory):
        code = getattr(function, "__code__", None)
        outer = getattr(getattr(factory, "__func__", factory), "__code__", None)
        return code is not None and outer is not None and any(code is c for c in outer.co_consts)

    def _closure(function, name):
        try:
            return function.__closure__[function.__code__.co_freevars.index(name)].cell_contents
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    parallel = [torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel]
    for module_name, class_name in (
        ("torch.distributed.fsdp.fully_sharded_data_parallel", "FullyShardedDataParallel"),
        ("deepspeed.runtime.engine", "DeepSpeedEngine"),
    ):
        cls = getattr(sys.modules.get(module_name), class_name, None)
        if isinstance(cls, type):
            parallel.append(cls)
    target = model
    for _ in range(8):
        if not isinstance(target, tuple(parallel)) or "forward" in vars(target):
            break
        target = getattr(target, "module", None)
    if target is None:
        return False
    # Must pick the head owner as _grpo_hidden_states_wrap_target does.
    get_base_model = getattr(target, "get_base_model", None)
    base_model = None
    if callable(get_base_model):
        try:
            base_model = get_base_model()
        except Exception:
            base_model = None
    if base_model is not None and base_model is not target:
        target = base_model
    else:
        for attr in ("base_model", "model"):
            child = getattr(target, attr, None)
            if child is None or child is target or not hasattr(child, "forward"):
                continue
            try:
                owns_head = child.get_output_embeddings() is not None
            except Exception:
                owns_head = False
            if owns_head:
                target = child
                break

    marker = "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__"
    gate = getattr(sys.modules.get("unsloth.models.llama"), "_gated_method", None)
    hooks = sys.modules.get("accelerate.hooks")
    operations = sys.modules.get("accelerate.utils.operations")
    autocast = sys.modules.get("torch.amp.autocast_mode")
    owner = target
    forward = getattr(target, "forward", None)
    for _ in range(8):
        if hasattr(forward, "__func__") and getattr(forward, "__self__", None) is not None:
            owner = forward.__self__
            forward = forward.__func__
        if forward is None or getattr(
            forward, "_unsloth_grpo_hidden_states_forward_wrapped", False
        ):
            return False
        if getattr(forward, marker, None) is forward:
            return True
        # An Unsloth wrapper names the forward it calls unchanged, keyed on itself so a copy does not count.
        delegate = getattr(forward, "_unsloth_forward_delegate", None)
        code = getattr(forward, "__code__", None)
        if isinstance(delegate, tuple) and len(delegate) == 2 and delegate[0] is forward:
            forward = delegate[1]
        elif (
            code is not None
            and code.co_name == "_fused_forward"
            and "original_forward" in code.co_freevars
            and code.co_filename.replace("\\", "/").endswith("trl/trainer/utils.py")
        ):
            # TRL >= 1.15 add_fused_lm_head: without fused_lm_head = True it calls the forward it replaced.
            forward = _closure(forward, "original_forward")
        elif gate is not None and _made_by(forward, gate):
            if not getattr(owner, "_unsloth_fast_path", False):
                return False
            forward = _closure(forward, "fast")
        elif (
            isinstance(forward, functools.partial)
            and forward.args
            and _made_by(forward.func, getattr(hooks, "add_hook_to_module", None))
        ):
            owner = forward.args[0]
            forward = getattr(owner, "_old_forward", None)
        elif _made_by(forward, getattr(operations, "convert_outputs_to_fp32", None)):
            converter = _closure(forward, "model_forward")
            if type(converter) is not getattr(operations, "ConvertOutputsToFp32", None):
                return False
            forward = converter.model_forward
        elif _made_by(forward, getattr(autocast, "autocast_decorator", None)):
            forward = _closure(forward, "func")
        else:
            return False
    return False


def _unsloth_grpo_hidden_states_signal(model):
    """Whether the forward honours UNSLOTH_RETURN_HIDDEN_STATES; None when no marker is present."""
    candidates = []
    pending = [model]
    while pending and len(candidates) < 8:
        candidate = pending.pop(0)
        if candidate is None or any(candidate is seen for seen in candidates):
            continue
        candidates.append(candidate)
        get_base_model = getattr(candidate, "get_base_model", None)
        if callable(get_base_model):
            try:
                pending.append(get_base_model())
            except Exception:
                pass
        for _attr in ("module", "base_model", "model"):
            child = getattr(candidate, _attr, None)
            if child is not None and hasattr(child, "forward"):
                pending.append(child)
    for candidate in candidates:
        if getattr(candidate, "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__", False):
            return True
        if getattr(type(candidate), "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__", False):
            return True
    if any(
        getattr(candidate, "_unsloth_grpo_hidden_states_forward_wrapped", False)
        for candidate in candidates
    ):
        # The wrapper honours the flag unless it recorded that this call could not.
        if any(
            hasattr(candidate, "_unsloth_grpo_hidden_states_degraded") for candidate in candidates
        ):
            return not any(
                getattr(candidate, "_unsloth_grpo_hidden_states_degraded", False)
                for candidate in candidates
            )
        # An older unsloth/models/rl.py sets only this warn-once flag, not the per-call attribute.
        return not any(
            getattr(candidate, "_unsloth_grpo_hidden_states_warning_issued", False)
            for candidate in candidates
        )
    # Must follow the wrapper's per-call status, which describes the forward that just ran.
    if _unsloth_forward_returns_hidden_states(model):
        return True
    return None


_GRPO_HIDDEN_STATES_WIDTH_DISPATCH = re.compile(
    r"^(?P<indent>[ \t]*)if[ \t]+"
    r"(?P<tensor>[_A-Za-z][_A-Za-z0-9]*)\.shape\[-1\][ \t]*"
    r"(?P<operator>==|!=)[ \t]*lm_head\.shape\[1\][ \t]*:$",
    flags = re.MULTILINE,
)

# Deliberately loose: counts the branches the strict pattern should rewrite, to reject partial patches.
_GRPO_HIDDEN_STATES_WIDTH_DISPATCH_CANDIDATE = re.compile(
    r"^[ \t]*(?:el)?if[ \t]+[^\n]*\blm_head\.shape\[[^\]\n]+\][^\n]*:[ \t]*$",
    flags = re.MULTILINE,
)


def _patch_grpo_accumulated_loss_hidden_states_dispatch(function):
    """Make zoo's gradient path use the model-aware dispatch: comparing widths is ambiguous for a square head."""
    source = function if isinstance(function, str) else inspect.getsource(function)
    candidates = len(_GRPO_HIDDEN_STATES_WIDTH_DISPATCH_CANDIDATE.findall(source))
    replacements = 0

    def replace_width_dispatch(match):
        nonlocal replacements
        replacements += 1
        decision = (
            "_unsloth_grpo_returns_hidden_states("
            f"unwrapped_model, {match.group('tensor')}, lm_head)"
        )
        if match.group("operator") == "!=":
            decision = f"not {decision}"
        return f"{match.group('indent')}if {decision}:"

    source = _GRPO_HIDDEN_STATES_WIDTH_DISPATCH.sub(replace_width_dispatch, source)
    if replacements == 0:
        raise RuntimeError(
            "Unsloth: could not find the GRPO gradient hidden-state dispatches in "
            "this unsloth_zoo version. Please upgrade unsloth_zoo."
        )
    unpatched = _GRPO_HIDDEN_STATES_WIDTH_DISPATCH_CANDIDATE.findall(source)
    if len(unpatched) != 0:
        raise RuntimeError(
            f"Unsloth: patched only {replacements} of {candidates} GRPO gradient "
            "hidden-state dispatches in this unsloth_zoo version; "
            f"{len(unpatched)} still decide on width alone "
            f"({', '.join(line.strip() for line in unpatched)}). "
            "Please upgrade unsloth_zoo."
        )
    return source


_GRPO_PREFIX_GROUPER_GATE = re.compile(r"\b_pg_enabled_fn\(\s*\)")


def _patch_grpo_accumulated_loss_prefix_grouper_gate(source):
    """Pass the model so the gate rejects forwards ignoring prefix_seg_info: they leak yet pass the self-verify."""
    if "prefix_seg_info" not in source:
        return source
    source, replacements = _GRPO_PREFIX_GROUPER_GATE.subn("_pg_enabled_fn(unwrapped_model)", source)
    if replacements == 0 and "_pg_enabled_fn(unwrapped_model)" not in source:
        raise RuntimeError(
            "Unsloth: could not find the GRPO gradient PrefixGrouper gate in this "
            "unsloth_zoo version. Please upgrade unsloth_zoo."
        )
    return source


_GRPO_PREFIX_GROUPER_VLLM_GATE = re.compile(
    r"""(_pg_engage\s*=\s*bool\(_pg_funcs\)\s*and\s*)not\s+getattr\(\s*trainer\s*,\s*(["'])use_vllm\2\s*,\s*False\s*\)"""
)


_GRPO_PREFIX_GROUPER_GRAD_KILL = re.compile(r"\bif\s+_pg_diff\s*>=\s*_PG_TOL_KILL\s*:")


def _patch_grpo_accumulated_loss_prefix_grouper_kill(source):
    """Zoo grad self-verify: kill only never-verified signatures; bf16 outliers on verified ones fall back per batch."""
    if "prefix_seg_info" not in source:
        return source
    return _GRPO_PREFIX_GROUPER_GRAD_KILL.sub(
        "if _pg_diff >= _PG_TOL_KILL and _pg_layout.signature not in "
        '(getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None) or {}):',
        source,
        count = 1,
    )


_GRPO_SEQ_PACKING_GRAD_KILL = re.compile(r"(\n[ \t]*)if\s+_pack_diff\s*>=\s*1\.5\s*:")
_GRPO_SEQ_PACKING_GRAD_PASS = re.compile(
    r"(\n([ \t]*)unwrapped_model\._unsloth_seq_packing_grad_ok\s*=\s*True[ \t]*)(?=\n)"
)


def _patch_grpo_accumulated_loss_seq_packing_kill(source):
    if (
        "_unsloth_seq_packing_grad_ok" not in source
        or "_unsloth_seq_packing_verify_verdict" in source
    ):
        return source
    if not _GRPO_SEQ_PACKING_GRAD_KILL.search(source) or not _GRPO_SEQ_PACKING_GRAD_PASS.search(
        source
    ):
        return source
    source = _GRPO_SEQ_PACKING_GRAD_PASS.sub(
        r"\1\n\2unwrapped_model._unsloth_seq_packing_grad_strikes = 0", source, count = 1
    )
    return _GRPO_SEQ_PACKING_GRAD_KILL.sub(
        r'\1_pack_vd = _unsloth_seq_packing_verify_verdict(unwrapped_model, "grad", _pack_diff, '
        r"_pack_result, _pack_ref, _pack_cm)"
        r'\1if _pack_vd == "skip":\1    pass'
        r'\1elif _pack_vd == "kill":',
        source,
        count = 1,
    )


_GRPO_SEQ_PACKING_GRAD_TOL = re.compile(r"\bif\s+_pack_diff\s*<\s*7e-1\s*:")
_GRPO_PREFIX_GROUPER_GRAD_TOL = re.compile(r"\bif\s+_pg_diff\s*<\s*_pg_tol_ok\(\s*\)\s*:")


def _patch_grpo_accumulated_loss_moe_noise(source):
    """Zoo grad self-verifies (packing, PrefixGrouper) also pass MoE routing noise."""
    if "_unsloth_seq_packing_moe_noise" in source:
        return source
    if "_pack_ref" in source and "_pack_cm" in source:
        source = _GRPO_SEQ_PACKING_GRAD_TOL.sub(
            "if _pack_diff < 7e-1 or _unsloth_seq_packing_moe_noise("
            "unwrapped_model, _pack_result, _pack_ref, _pack_cm) or _unsloth_seq_packing_shape_noise("
            "unwrapped_model, _pack_result, _pack_ref, _pack_cm) or _unsloth_seq_packing_rounding("
            "unwrapped_model, input_ids, _pack_keep, _pack_lengths_cpu, _pack_bins, "
            "_pack_result, _pack_ref, _pack_cm, autocaster):",
            source,
            count = 1,
        )
    if "_pg_a = " in source and "_pg_cm = " in source:
        source = _GRPO_PREFIX_GROUPER_GRAD_TOL.sub(
            "if _pg_diff < _pg_tol_ok() or _unsloth_seq_packing_moe_noise("
            "unwrapped_model, _pg_a, _pg_b, _pg_cm):",
            source,
            count = 1,
        )
    return source


def _patch_grpo_accumulated_loss_prefix_grouper_vllm_gate(source):
    """Drop zoo's vLLM skip for gradient PrefixGrouper unless UNSLOTH_GRPO_PREFIX_GROUPER_VLLM=0."""
    if "prefix_seg_info" not in source:
        return source
    return _GRPO_PREFIX_GROUPER_VLLM_GATE.sub(
        r'\1(UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON or not getattr(trainer, "use_vllm", False))',
        source,
        count = 1,
    )


_GRPO_HIDDEN_STATES_REQUEST = re.compile(
    r"""os\.environ\[\s*(["'])UNSLOTH_RETURN_HIDDEN_STATES\1\s*\]\s*=\s*(["'])1\2"""
)


def _patch_grpo_accumulated_loss_head_hooks(source):
    """Request real logits instead of hidden states while _unsloth_grpo_head_hooked."""
    if re.search(r"def grpo_accumulated_loss\(\s*trainer\s*,", source) is None:
        raise RuntimeError(
            "Unsloth: grpo_accumulated_loss in this unsloth_zoo version does not take "
            "`trainer` first. Please upgrade unsloth_zoo."
        )
    source, requests = _GRPO_HIDDEN_STATES_REQUEST.subn(
        'os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = '
        '"0" if _unsloth_grpo_head_hooked(trainer.model) else "1"',
        source,
    )
    if requests == 0:
        raise RuntimeError(
            "Unsloth: could not find where grpo_accumulated_loss requests hidden states "
            "in this unsloth_zoo version. Please upgrade unsloth_zoo."
        )
    return source


def _unsloth_chat_template_end_of_turn_id(processing_class):
    """The added token ending a final assistant turn, or None; same rule as TRL's get_chat_template_end_of_turn_token_id."""
    try:
        from transformers import ProcessorMixin
    except ImportError:
        ProcessorMixin = ()
    messages = [
        {"role": "user", "content": "dummy"},
        {"role": "assistant", "content": "dummy reply"},
    ]
    is_vlm = isinstance(processing_class, ProcessorMixin)
    if is_vlm:
        for message in messages:
            message["content"] = [{"type": "text", "text": message["content"]}]
    tokenizer = getattr(processing_class, "tokenizer", None) if is_vlm else processing_class
    if tokenizer is None:
        return None
    try:
        text = processing_class.apply_chat_template(messages, tokenize = False)
        if not isinstance(text, str):
            return None
        index = text.rfind("dummy reply")
        suffix = text[index + len("dummy reply") :] if index != -1 else ""
        suffix_ids = tokenizer(suffix, add_special_tokens = False)["input_ids"]
        token_id = next(
            (t for t in reversed(suffix_ids) if tokenizer.decode([t]).strip() != ""), None
        )
        added = set(tokenizer.get_added_vocab().values())
    except Exception:
        # No chat template, or a template that needs more than a plain user / assistant turn.
        return None
    return token_id if token_id in added else None


def _paged_generation_takes_id_lists():
    try:
        from transformers.generation.continuous_batching import RequestState
    except ImportError:
        return False
    return "_eos_token_ids" in getattr(RequestState, "__dataclass_fields__", {})


def rollout_stop_ids(
    trainer,
    tokenizer,
    model = None,
):
    import os

    ids = getattr(getattr(trainer, "generation_config", None), "eos_token_id", None)
    if ids is None:
        ids = [tokenizer.eos_token_id]
        if os.environ.get("UNSLOTH_RL_MODEL_STOPS", "1") != "0":
            config = getattr(trainer.model if model is None else model, "generation_config", None)
            own = getattr(config, "eos_token_id", None)
            ids += own if isinstance(own, (list, tuple)) else [own]
    ids = ids if isinstance(ids, (list, tuple)) else [ids]
    ids = list(dict.fromkeys(i for i in ids if i is not None))
    if model is None:
        # The loss masks read this on every route, vLLM included.
        trainer.eos_token_ids = ids
        return ids
    if len(ids) < 2:
        return ids[0] if ids else None
    if getattr(trainer, "use_transformers_paged", False) and not _paged_generation_takes_id_lists():
        return tokenizer.eos_token_id
    return ids


def _unsloth_rl_end_of_turn_stop(trainer_file, model, processing_class, train_dataset, args):
    """Add the chat template's end-of-turn id as a stop, since TRL <= 1.19 stops only on EOS ids."""
    import os
    import sys
    import inspect

    if os.environ.get("UNSLOTH_RL_END_OF_TURN_STOP", "1") == "0":
        return None
    if model is None or processing_class is None or train_dataset is None:
        return None
    class_name = {"grpo_trainer": "GRPOTrainer", "rloo_trainer": "RLOOTrainer"}.get(trainer_file)
    if class_name is None:
        return None
    try:
        # sys.modules, as import_module returns, rather than the package attribute.
        if trainer_file == "grpo_trainer":
            import trl.trainer.grpo_trainer
            trl_module = sys.modules["trl.trainer.grpo_trainer"]
        else:
            import trl.trainer.rloo_trainer
            trl_module = sys.modules["trl.trainer.rloo_trainer"]
        if hasattr(trl_module, "get_chat_template_end_of_turn_token_id"):
            return None
        # The module's own text: Unsloth rebinds trl_module.GRPOTrainer to its subclass.
        if "self.eos_token_ids = " not in inspect.getsource(trl_module):
            return None
        from trl.data_utils import is_conversational

        if not is_conversational(next(iter(train_dataset))):
            return None
    except Exception:
        return None
    # ignore_eos opts out of every EOS-like stop.
    user_generation_kwargs = (
        (getattr(args, "generation_kwargs", None) or {}) if args is not None else {}
    )
    vllm_sampling_params = getattr(args, "vllm_sampling_params", None) if args is not None else None
    if user_generation_kwargs.get("ignore_eos", False) or getattr(
        vllm_sampling_params, "ignore_eos", False
    ):
        return None
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return None
    end_of_turn_id = _unsloth_chat_template_end_of_turn_id(processing_class)
    if end_of_turn_id is None:
        return None
    eos_token_ids = generation_config.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = []
    elif isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    else:
        eos_token_ids = list(eos_token_ids)
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    # TRL already stops (HF) and masks on the tokenizer EOS and the in-memory generation_config EOS ids.
    trl_stops = end_of_turn_id in eos_token_ids or end_of_turn_id == getattr(
        tokenizer, "eos_token_id", None
    )
    if not trl_stops:
        generation_config.eos_token_id = [*eos_token_ids, end_of_turn_id]
    vllm_stops = False
    if args is not None and (
        getattr(args, "use_vllm", False) or getattr(model, "vllm_engine", None) is not None
    ):
        # vLLM reads the checkpoint's generation_config.json, which can lack the id, so always pass it explicitly.
        generation_kwargs = dict(user_generation_kwargs)
        user_stops = list(generation_kwargs.get("stop_token_ids", None) or [])
        if end_of_turn_id not in user_stops:
            generation_kwargs["stop_token_ids"] = [*user_stops, end_of_turn_id]
            args.generation_kwargs = generation_kwargs
            vllm_stops = True
    if trl_stops and not vllm_stops:
        return None
    print(
        f"Unsloth: {class_name} also stops rollouts on the chat template's end-of-turn token "
        f"{tokenizer.decode([end_of_turn_id])!r} (id {end_of_turn_id})."
    )
    return end_of_turn_id


def rl_trainer_end_of_turn_stop(trainer_file):
    def process(call_args, extra_args):
        if not all(
            name in call_args for name in ("model", "processing_class", "train_dataset", "args")
        ):
            return ""
        return (
            "_unsloth_eot_processing_class = locals().get('tokenizer', None)\n"
            "if _unsloth_eot_processing_class is None: _unsloth_eot_processing_class = processing_class\n"
            f"_unsloth_rl_end_of_turn_stop('{trainer_file}', model, _unsloth_eot_processing_class, train_dataset, args)\n"
        )

    return process


def grpo_update_SamplingParams(
    SamplingParams,
    generation_kwargs,
    vllm_sampling_params = None,
):
    good_sampling_params_keys = inspect.signature(SamplingParams).parameters.keys()

    new_generation_kwargs = {}
    for key in generation_kwargs.keys():
        if key in good_sampling_params_keys:
            new_generation_kwargs[key] = generation_kwargs[key]
    generation_kwargs = new_generation_kwargs

    if vllm_sampling_params is not None:
        overwrites = getattr(vllm_sampling_params, "_set_kwargs", None)
        if overwrites is None:
            default_sampling_params = SamplingParams()
            overwrites = {}
            for key in good_sampling_params_keys:
                if key.startswith("_") or not hasattr(vllm_sampling_params, key):
                    continue
                overwrited_key = getattr(vllm_sampling_params, key)
                if overwrited_key != getattr(default_sampling_params, key, None):
                    overwrites[key] = overwrited_key
        for key, overwrited_key in overwrites.items():
            if key in good_sampling_params_keys and key not in (
                "seed",
                "n",
                "temperature",
                "max_tokens",
                "logprobs",
            ):
                if key == "stop_token_ids" and generation_kwargs.get(key):
                    # Keep the trainer's EOS / end-of-turn stops next to the user's own.
                    stops = list(overwrited_key or [])
                    overwrited_key = stops + [t for t in generation_kwargs[key] if t not in stops]
                generation_kwargs[key] = overwrited_key
    elif (
        "detokenize" in good_sampling_params_keys
        and "detokenize" not in generation_kwargs
        and not generation_kwargs.get("stop")
    ):
        # Colocated consumers read only token ids and logprobs; stop strings need text, so they keep detokenize.
        generation_kwargs["detokenize"] = False
    return generation_kwargs


def _unsloth_grpo_rollout_logps_as_old(
    trainer,
    sampling_per_token_logps,
    completion_mask,
    tool_mask = None,
):
    """Opt-in: rollout logprobs as pi_old; the PPO clip is the correction, so no vLLM IS weight (verl bypass_mode)."""
    import os

    if os.environ.get("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "0") != "1":
        return False

    def _skip(reason):
        trainer._unsloth_rollout_logps_as_old_fallbacks = (
            getattr(trainer, "_unsloth_rollout_logps_as_old_fallbacks", 0) + 1
        )
        warned = getattr(trainer, "_unsloth_rollout_logps_as_old_warned", None)
        if not isinstance(warned, set):
            warned = set()
            trainer._unsloth_rollout_logps_as_old_warned = warned
        if reason not in warned:
            warned.add(reason)
            import warnings
            warnings.warn(
                f"Unsloth: UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1 is not applied to this batch: "
                f"{reason}. The trainer scores pi_old itself instead.",
                stacklevel = 2,
            )
        return False

    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    reason = None
    if sampling_per_token_logps is None:
        reason = "there are no rollout logprobs (needs use_vllm=True or a rollout_func)"
    elif grpo_subclass_compute_loss(trainer) is not None:
        reason = f"{type(trainer).__name__} overrides _compute_loss, which reads TRL's old_per_token_logps"
    elif getattr(trainer, "loss_type", getattr(trainer.args, "loss_type", None)) == "vespo":
        reason = "loss_type='vespo' weights by the vLLM importance ratio itself"
    elif not hasattr(trainer.args, "loss_type"):
        reason = "this TRL version predates loss_type"
    else:
        try:
            from unsloth_zoo.rl_replacements import grpo_rollout_logps_as_old  # noqa: F401
        except Exception:
            reason = "it needs a newer unsloth_zoo: pip install -U unsloth_zoo"
    if reason is None:
        loss_mask = completion_mask.to(torch.bool)
        if tool_mask is not None:
            loss_mask = loss_mask & tool_mask.to(device = loss_mask.device, dtype = torch.bool)
        if not bool(torch.isfinite(sampling_per_token_logps[loss_mask]).all()):
            reason = "some rollout logprobs on loss tokens are not finite"
    accelerator = getattr(trainer, "accelerator", None)
    if getattr(accelerator, "num_processes", 1) > 1:
        # Reduce on every rank before any returns: under FSDP / ZeRO-3 the fallback forward is collective.
        eligible = torch.tensor(
            [int(reason is None)], dtype = torch.int32, device = completion_mask.device
        )
        if not bool(accelerator.gather(eligible).min()) and reason is None:
            reason = "another process cannot use its rollout logprobs for this batch"
    if reason is not None:
        return _skip(reason)
    trainer._unsloth_rollout_logps_as_old_batches = (
        getattr(trainer, "_unsloth_rollout_logps_as_old_batches", 0) + 1
    )
    return True


def _unsloth_grpo_old_logps_from_new(trainer):
    """Skip TRL's old-policy forward under vLLM IS when generation is aligned to the optimizer step:
    pi_old is then the policy the loss scores (TRL uses per_token_logps.detach() too). Not with a
    stochastic forward (dropout, NEFTune), where two passes score different policies."""
    import os
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(trainer) is not None:
        # A subclass _compute_loss reads TRL's old_per_token_logps, not Unsloth's markers: let TRL score pi_old.
        return False

    if os.environ.get("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", "1") == "0":
        return False
    if not (
        getattr(trainer, "use_vllm", False)
        and getattr(trainer, "vllm_importance_sampling_correction", False)
    ):
        return False
    try:
        generate_every = int(trainer.args.steps_per_generation) * int(trainer.num_iterations)
        if (
            generate_every <= 0
            or int(trainer.args.gradient_accumulation_steps) % generate_every != 0
        ):
            return False
    except Exception:
        return False
    supported = getattr(trainer, "_unsloth_old_logps_from_new_ok", None)
    if supported is None:
        try:
            from unsloth_zoo.rl_replacements import grpo_old_logps_from_new  # noqa: F401
            from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic
            supported = not (
                grpo_policy_is_stochastic(getattr(trainer, "model", None))
                or getattr(trainer.args, "neftune_noise_alpha", None)
            )
        except Exception:
            supported = False
        trainer._unsloth_old_logps_from_new_ok = supported
    if supported:
        trainer._unsloth_old_logps_from_new_batches = (
            getattr(trainer, "_unsloth_old_logps_from_new_batches", 0) + 1
        )
    return supported


def _unsloth_grpo_policy_micro_batches(
    trainer,
    input_ids,
    args,
    kwargs,
    attention_mask = None,
    logits_to_keep = None,
):
    """The loss's micro-batch rows, or None; row order matters: Gemma 3's packed flex attention rounds by row offset."""
    import os
    import torch

    if os.environ.get("UNSLOTH_GRPO_MICRO_BATCH_SCORING", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return None
    if (
        args
        or torch.is_grad_enabled()
        or getattr(trainer, "_unsloth_grpo_micro_batch_scoring", False)
    ):
        return None
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        return None
    model = getattr(trainer, "model", None)
    if model is None or not getattr(model, "training", False):
        return None
    try:
        rows = int(trainer.args.per_device_train_batch_size)
        steps = int(trainer.args.steps_per_generation)
    except Exception:
        return None
    total = int(input_ids.shape[0])
    if rows < 1 or steps < 1 or total != rows * steps:
        return None
    # Image / per-sample extras would need slicing by sample: those batches are scored whole.
    for value in kwargs.values():
        if value is not None and not isinstance(value, (bool, int, float, str)):
            return None
    # The permutation shuffle_sequence_dict draws next, read without advancing the CPU generator.
    state = torch.get_rng_state()
    try:
        order = torch.randperm(total)
    finally:
        torch.set_rng_state(state)
    order = order.to(input_ids.device)
    if getattr(trainer, "_unsloth_grpo_length_sorted", False):
        # TRL >= 1.20 then stably sorts each optimizer step's rows by completion length (_prepare_inputs).
        if attention_mask is None or not isinstance(logits_to_keep, int):
            return None
        try:
            accumulation = int(trainer.args.gradient_accumulation_steps)
            iterations = int(trainer.num_iterations)
            step = int(trainer._step)
        except Exception:
            return None
        lengths = attention_mask[:, -logits_to_keep:].sum(dim = 1)[order]
        batch_index = torch.arange(total, device = lengths.device) // rows
        start = step - step % (steps * iterations)
        optimizer_steps = sum(
            (start + i * steps + batch_index) // accumulation for i in range(iterations)
        )
        keys = optimizer_steps * (logits_to_keep + 1) + lengths
        order = order[keys.argsort(stable = True).to(order.device)]
    return [order[start : start + rows] for start in range(0, total, rows)]


def _unsloth_grpo_score_micro_batches(
    trainer,
    model,
    input_ids,
    attention_mask,
    logits_to_keep,
    batch_size,
    compute_entropy,
    row_groups,
    kwargs,
    max_left_pad,
):
    outputs = []
    excesses = []
    # TRL >= 1.20 drops each micro-batch's trailing all-padding completion columns before the loss.
    trims = getattr(trainer, "_unsloth_grpo_length_sorted", False)
    multiple = getattr(trainer, "pad_to_multiple_of", None) if trims else None
    trainer._unsloth_grpo_micro_batch_scoring = True
    trainer._unsloth_grpo_micro_batch_left_pad = int(max_left_pad)
    try:
        for rows in row_groups:
            ids, mask, keep = input_ids[rows], attention_mask[rows], logits_to_keep
            if trims:
                used = mask[:, -logits_to_keep:].any(dim = 0).nonzero()
                keep = int(used[-1]) + 1 if len(used) else 1
                if isinstance(multiple, int) and multiple > 0:
                    keep = -(-keep // multiple) * multiple
                keep = min(keep, logits_to_keep)
                if keep < logits_to_keep:
                    ids = ids[:, : ids.shape[1] - (logits_to_keep - keep)]
                    mask = mask[:, : mask.shape[1] - (logits_to_keep - keep)]
            excesses.append(logits_to_keep - keep)
            outputs.append(
                trainer._get_per_token_logps_and_entropies(
                    model,
                    ids,
                    mask,
                    keep,
                    batch_size,
                    compute_entropy,
                    False,
                    **kwargs,
                )
            )
    finally:
        trainer._unsloth_grpo_micro_batch_scoring = False
        trainer._unsloth_grpo_micro_batch_left_pad = None

    def _merge(parts):
        if any(part is None for part in parts):
            return None
        merged = parts[0].new_zeros(
            (input_ids.shape[0], parts[0].shape[1] + excesses[0]) + tuple(parts[0].shape[2:])
        )
        for rows, part in zip(row_groups, parts):
            # A trimmed micro-batch's window ends `excess` padding columns early; TRL drops those before the loss.
            merged[rows, : part.shape[1]] = part
        return merged

    trainer._unsloth_grpo_micro_batch_scored = (
        getattr(trainer, "_unsloth_grpo_micro_batch_scored", 0) + 1
    )
    merged = [_merge([out[0] for out in outputs]), _merge([out[1] for out in outputs])]
    return tuple(merged + list(outputs[0][2:]))


def _unsloth_grpo_old_logps_store(trainer):
    """num_iterations > 1, generation aligned to an optimizer step: the first loss pass of each micro-batch
    scores the rollout policy (pi_old), so reuse it."""
    import os
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(trainer) is not None:
        # A subclass _compute_loss reads TRL's old_per_token_logps, not Unsloth's markers: let TRL score pi_old.
        return False

    if os.environ.get("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", "1") == "0":
        return False
    try:
        accumulation = int(trainer.args.gradient_accumulation_steps)
        steps_per_generation = int(trainer.args.steps_per_generation)
        generate_every = steps_per_generation * int(trainer.num_iterations)
        if (
            int(trainer.num_iterations) <= 1
            or accumulation <= 0
            or steps_per_generation > accumulation
            or generate_every % accumulation != 0
            or accumulation % generate_every == 0
        ):
            return False
    except Exception:
        return False
    supported = getattr(trainer, "_unsloth_old_logps_store_ok", None)
    if supported is None:
        try:
            from unsloth_zoo.rl_replacements import grpo_old_logps_store  # noqa: F401
            from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic
            supported = not (
                grpo_policy_is_stochastic(getattr(trainer, "model", None))
                or getattr(trainer.args, "neftune_noise_alpha", None)
            )
        except Exception:
            supported = False
        trainer._unsloth_old_logps_store_ok = supported
    if supported:
        trainer._unsloth_old_logps_store_batches = (
            getattr(trainer, "_unsloth_old_logps_store_batches", 0) + 1
        )
    return supported


def _unsloth_grpo_sample_weight_mode():
    import os

    exclude = os.environ.get("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "0") == "1"
    aggregation = os.environ.get("UNSLOTH_GRPO_LOSS_AGGREGATION", "").strip().lower()
    if aggregation not in ("", "prompt"):
        raise ValueError(
            f"Unsloth: UNSLOTH_GRPO_LOSS_AGGREGATION must be 'prompt' or unset, got {aggregation}."
        )
    if not exclude and aggregation != "prompt":
        return None
    return exclude, aggregation == "prompt"


def _unsloth_trl_masks_unscorable():
    try:
        import trl
        from packaging.version import Version
        return Version(trl.__version__) >= Version("1.6.0")
    except Exception:
        return True


def _unsloth_grpo_zero_constant_objectives(grouped, reward_k):
    """Zero objectives equal within a group (NaN stays): float32 mean residue over a tiny std becomes an advantage."""
    missing = torch.isnan(grouped)
    largest = grouped.masked_fill(missing, -float("inf")).amax(dim = 1, keepdim = True)
    smallest = grouped.masked_fill(missing, float("inf")).amin(dim = 1, keepdim = True)
    constant = (largest == smallest) & ~missing
    return reward_k.masked_fill(constant.view_as(reward_k), 0.0)


def _unsloth_grpo_sample_weight(
    trainer, mode, rewards_per_func, completion_mask, tool_mask, process_slice
):
    """Per-completion loss weights normalised over all processes, None when off. ScaleRL (arXiv 2510.13786)."""
    settings = _unsloth_grpo_sample_weight_mode()
    if settings is None or mode != "train":
        return None
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(trainer) is not None:
        # The weights feed only the fused GRPO loss: do not log exclusions a subclass objective never applies.
        if not getattr(trainer, "_unsloth_sample_weight_warned", False):
            import warnings
            warnings.warn(
                "Unsloth: UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION need the fused GRPO "
                f"loss; {type(trainer).__name__} supplies its own _compute_loss, so they are ignored.",
                stacklevel = 2,
            )
            trainer._unsloth_sample_weight_warned = True
        return None
    exclude, prompt_level = settings
    loss_type = getattr(trainer, "loss_type", getattr(trainer.args, "loss_type", None))
    if (prompt_level and loss_type == "luspo") or (
        not prompt_level and loss_type not in ("bnpo", "dapo", "cispo", "vespo")
    ):
        if not getattr(trainer, "_unsloth_sample_weight_warned", False):
            import warnings
            warnings.warn(
                f"Unsloth: zero-variance exclusion alone needs a token-normalised loss_type "
                f"(bnpo, dapo, cispo, vespo) and prompt-level aggregation does not support "
                f"luspo; ignored for loss_type={loss_type}.",
                stacklevel = 2,
            )
            trainer._unsloth_sample_weight_warned = True
        return None
    num_generations = trainer.num_generations
    loss_mask = completion_mask if tool_mask is None else completion_mask * tool_mask
    lengths = trainer.accelerator.gather(loss_mask.sum(dim = 1).to(torch.float32))

    def nan_variance(x, dim):
        # TRL's nanstd squared: Bessel corrected, nan (never "zero") with fewer than two values.
        centred = x - torch.nanmean(x, dim = dim, keepdim = True)
        count = (~torch.isnan(x)).sum(dim = dim, keepdim = True)
        variance = torch.nansum(centred * centred, dim = dim, keepdim = True) / (count - 1).clamp(min = 1)
        return torch.where(count > 1, variance, torch.full_like(variance, torch.nan))

    weights = trainer.reward_weights.to(rewards_per_func.device).unsqueeze(0)
    if getattr(trainer, "multi_objective_aggregation", None) == "normalize_then_sum":
        # TRL normalises each reward function within its group before the weighted sum.
        grouped = rewards_per_func.view(-1, num_generations, rewards_per_func.shape[1])
        per_func = (grouped - torch.nanmean(grouped, dim = 1, keepdim = True)) / (
            nan_variance(grouped, 1).sqrt() + 1e-4
        )
        per_func = _unsloth_grpo_zero_constant_objectives(grouped, per_func)
        rewards = (per_func.view_as(rewards_per_func) * weights).nansum(dim = 1)
    else:
        rewards = (rewards_per_func * weights).nansum(dim = 1)
    if _unsloth_trl_masks_unscorable():
        # TRL >= 1.6 leaves a completion no reward function scored out of its group's statistics; older TRL scores it 0.
        rewards[torch.isnan(rewards_per_func).all(dim = 1)] = torch.nan
    grouped = rewards.view(-1, num_generations)
    if exclude:
        grouped = _unsloth_grpo_zero_constant_objectives(grouped, grouped)
        variance = nan_variance(grouped, 1).squeeze(1)
        # nan, fewer than two scored completions, is dropped: TRL gives such a group no advantage.
        group_keep = variance.sqrt() > 1e-8
    else:
        group_keep = torch.ones(grouped.shape[0], dtype = torch.bool, device = grouped.device)
    keep = group_keep.repeat_interleave(num_generations).to(torch.float32).to(lengths.device)
    if prompt_level:
        group_tokens = (lengths * keep).view(-1, num_generations).sum(dim = 1)
        # Counting all-masked groups would shrink every active group's gradient.
        active = group_tokens > 0
        groups = active.sum().to(torch.float32).clamp(min = 1.0)
        keep = keep * active.repeat_interleave(num_generations).to(keep.dtype)
        weight = keep / (group_tokens.clamp(min = 1.0).repeat_interleave(num_generations) * groups)
    else:
        weight = keep / (lengths * keep).sum().clamp(min = 1.0)
    trainer._metrics[mode]["frac_reward_zero_std_excluded"].append(
        float(1.0 - group_keep.float().mean()) if exclude else 0.0
    )
    return weight[process_slice].to(completion_mask.device)


def _unsloth_grpo_npr_settings():
    """ScaleRL No-Positive-Resampling (arXiv 2510.13786), opt-in: (pass_reward, pass_rate), or None when off."""
    import os

    if os.environ.get("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "0").strip().lower() not in (
        "1",
        "true",
        "on",
        "yes",
    ):
        return None
    pass_reward = float(os.environ.get("UNSLOTH_GRPO_NPR_PASS_REWARD", "1.0"))
    pass_rate = float(os.environ.get("UNSLOTH_GRPO_NPR_PASS_RATE", "0.9"))
    if not 0.0 < pass_rate <= 1.0:
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_NPR_PASS_RATE must be in (0, 1], got {pass_rate}.")
    return pass_reward, pass_rate


def _unsloth_grpo_npr_key(row):
    import hashlib

    if not isinstance(row, dict):
        return hashlib.sha1(repr(row).encode("utf-8", "surrogatepass")).hexdigest()
    media = set()

    def visit(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif hasattr(value, "tobytes") and (hasattr(value, "size") or hasattr(value, "shape")):
            # PIL images, numpy arrays, tensors: hash the content, never the repr (it holds an address).
            if hasattr(value, "detach"):
                value = value.detach().cpu().contiguous().numpy()
            digest = hashlib.sha1(value.tobytes())
            digest.update(
                repr(
                    (
                        getattr(value, "mode", None),
                        getattr(value, "size", None),
                        getattr(value, "shape", None),
                    )
                ).encode()
            )
            media.add(digest.hexdigest())

    scalars = []
    for name in sorted(row):
        value = row[name]
        if name != "prompt" and isinstance(value, (str, int, float, bool)):
            scalars.append((name, value))
        elif name not in ("prompt", "image", "images") and isinstance(value, (dict, list, tuple)):
            import json
            try:
                encoded = json.dumps(value, sort_keys = True, separators = (",", ":"))
            except (TypeError, ValueError):
                pass  # Opaque objects have no stable repr; visit below still hashes their media.
            else:
                # The "json" tag keeps this apart from a string column holding the same text.
                scalars.append((name, "json", encoded))
        visit(value)
    prompt = row.get("prompt", None)
    text = repr((_unsloth_grpo_npr_text(prompt), scalars, sorted(media)))
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


def _unsloth_grpo_npr_text(value):
    # The prompt without its media, which is hashed separately.
    if isinstance(value, (list, tuple)):
        return [_unsloth_grpo_npr_text(item) for item in value]
    if isinstance(value, dict):
        return {name: _unsloth_grpo_npr_text(item) for name, item in sorted(value.items())}
    if hasattr(value, "tobytes") and (hasattr(value, "size") or hasattr(value, "shape")):
        return "<media>"
    return value


def _unsloth_grpo_npr_row_keys(inputs):
    """Take the keys on entry: TRL edits prompts in place before scoring, but the sampler hashes untouched rows."""
    if _unsloth_grpo_npr_settings() is None:
        return None
    return [_unsloth_grpo_npr_key(x) for x in inputs]


def _unsloth_grpo_npr_record(trainer, mode, keys, rewards_per_func):
    """Accumulate each prompt's (passes, attempts), gathered over processes so all ranks drop the same prompts."""
    settings = _unsloth_grpo_npr_settings()
    if settings is None or mode != "train" or keys is None:
        return
    pass_reward, pass_rate = settings
    num_generations = int(trainer.num_generations)
    if getattr(trainer.accelerator, "num_processes", 1) > 1:
        from accelerate.utils import gather_object
        keys = gather_object(keys)
    weights = trainer.reward_weights.to(rewards_per_func.device).unsqueeze(0)
    rewards = (rewards_per_func * weights).nansum(dim = 1)
    # A completion no reward function scored is not an attempt.
    scored = ~torch.isnan(rewards_per_func).all(dim = 1)
    passed = ((rewards >= pass_reward) & scored).float().cpu()
    scored = scored.float().cpu()
    if len(keys) != passed.numel() or passed.numel() % num_generations != 0:
        return
    stats = trainer.__dict__.setdefault("_unsloth_npr_stats", {})
    solved = trainer.__dict__.setdefault("_unsloth_npr_solved", set())
    passed = passed.view(-1, num_generations).sum(dim = 1).tolist()
    scored = scored.view(-1, num_generations).sum(dim = 1).tolist()
    for group, (p, n) in enumerate(zip(passed, scored)):
        key = keys[group * num_generations]
        passes, attempts = stats.get(key, (0.0, 0.0))
        passes, attempts = passes + p, attempts + n
        stats[key] = (passes, attempts)
        if attempts > 0 and passes / attempts >= pass_rate:
            solved.add(key)
    trainer._metrics[mode]["npr/solved_prompts"].append(float(len(solved)))
    trainer._metrics[mode]["npr/batch_pass_rate"].append(sum(passed) / max(sum(scored), 1.0))


def _unsloth_grpo_npr_sampler(trainer, sampler):
    """Skip solved prompts, keeping TRL's random stream and chunk / repeat layout so groups and ranks stay aligned."""
    if _unsloth_grpo_npr_settings() is None:
        return sampler
    needed = (
        "data_source",
        "mini_repeat_count",
        "batch_size",
        "repeat_count",
        "shuffle",
        "num_samples",
    )
    # TRL creates the generator only when it shuffles.
    if not all(hasattr(sampler, name) for name in needed) or (
        getattr(sampler, "shuffle", False) and not hasattr(sampler, "generator")
    ):
        import warnings
        warnings.warn(
            "Unsloth: UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING needs TRL's RepeatSampler; it is ignored here.",
            stacklevel = 2,
        )
        return sampler
    from unsloth.utils.repeat_sampler import install_npr_checkpointing

    install_npr_checkpointing(trainer)
    base = type(sampler)

    class _UnslothNPRSampler(base):
        def _unsloth_npr_indexes(self):
            previous, rng = trainer.__dict__.pop("_unsloth_npr_replay", (None, None))
            # Prompts solved during this epoch affect only the NEXT permutation.
            solved = (
                trainer.__dict__.get("_unsloth_npr_solved", ()) if previous is None else previous
            )
            solved = frozenset(solved)
            generator = self.generator if self.shuffle else None
            if generator is not None and rng is not None:
                generator.set_state(torch.tensor(rng, dtype = torch.uint8, device = "cpu"))
            start_rng = generator.get_state() if self.shuffle else None
            trainer._unsloth_npr_epoch = (solved, generator, start_rng)
            if self.shuffle:
                indexes = torch.randperm(self.num_samples, generator = self.generator).tolist()
            else:
                indexes = list(range(self.num_samples))
            if not solved:
                return indexes
            keys = self.__dict__.setdefault("_unsloth_npr_keys", {})

            def unsolved(order):
                kept = []
                for index in order:
                    key = keys.get(index, None)
                    if key is None:
                        key = _unsloth_grpo_npr_key(self.data_source[index])
                        keys[index] = key
                    if key not in solved:
                        kept.append(index)
                return kept

            kept = unsolved(indexes)
            trainer.__dict__["_unsloth_npr_dropped"] = len(indexes) - len(kept)
            if not kept:
                if not trainer.__dict__.get("_unsloth_npr_all_solved_warned", False):
                    import warnings
                    warnings.warn(
                        "Unsloth: No-Positive-Resampling marked every prompt solved; sampling all of them again.",
                        stacklevel = 2,
                    )
                    trainer._unsloth_npr_all_solved_warned = True
                return indexes
            # The trainer fixed its epoch count from this length: a shorter epoch would end training before max_steps.
            target = len(indexes)
            if len(kept) < target:
                pool = sorted(kept)
                while len(kept) < target:
                    if self.shuffle:
                        order = torch.randperm(len(pool), generator = self.generator).tolist()
                        kept.extend(pool[j] for j in order)
                    else:
                        kept.extend(pool)
            return kept[:target]

        def __iter__(self):
            indexes = self._unsloth_npr_indexes()
            chunks = [
                indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)
            ]
            chunks = [chunk for chunk in chunks if len(chunk) == self.batch_size]
            for chunk in chunks:
                for _ in range(self.repeat_count):
                    for index in chunk:
                        for _ in range(self.mini_repeat_count):
                            yield index

    sampler.__class__ = _UnslothNPRSampler
    return sampler


def _unsloth_grpo_truncation_warn(trainer, mode):
    """Warn above UNSLOTH_GRPO_TRUNCATION_WARN: ScaleRL (arXiv 2510.13786) finds 10-15% truncation destabilises RL."""
    import os

    try:
        threshold = float(os.environ.get("UNSLOTH_GRPO_TRUNCATION_WARN", "0.10"))
    except ValueError:
        threshold = 0.10
    if threshold <= 0 or mode != "train":
        return
    values = trainer._metrics[mode].get("completions/clipped_ratio", None)
    if not values:
        return
    rate = float(values[-1])
    if rate <= threshold:
        return
    step = int(getattr(trainer.state, "global_step", 0))
    limit_name, max_length = _unsloth_grpo_completion_limit(trainer)
    max_time = getattr(getattr(trainer, "generation_config", None), "max_time", None)
    raise_name = limit_name
    if max_time is not None:
        raise_name = f"{limit_name} or generation_kwargs['max_time']"
        max_length = f"{max_length} or generation_kwargs['max_time'] = {max_time}"
    masked = getattr(trainer, "mask_truncated_completions", None)
    if masked is None:
        masked = getattr(trainer.args, "mask_truncated_completions", False)
    from unsloth_zoo.log import logger as _unsloth_logger

    if masked and rate >= 1.0:
        if not trainer.__dict__.get("_unsloth_truncation_all_masked_warned", False):
            trainer._unsloth_truncation_all_masked_warned = True
            _unsloth_logger.warning(
                f"Unsloth: every completion hit {limit_name} = {max_length} at step {step} and "
                "mask_truncated_completions = True masks every row, so this step learns nothing (loss and "
                f"gradients are 0). Raise {raise_name} or set mask_truncated_completions = False. "
                "UNSLOTH_GRPO_TRUNCATION_WARN=0 turns this warning off."
            )
        return
    last = trainer.__dict__.get("_unsloth_truncation_warned_step", None)
    if last is not None and step - last < 50:
        return
    trainer._unsloth_truncation_warned_step = step
    advice = (
        f"raise {raise_name} (mask_truncated_completions = True already drops these rows from the loss)"
        if masked
        else f"raise {raise_name} or set mask_truncated_completions = True"
    )
    _unsloth_logger.warning(
        f"Unsloth: {rate:.0%} of completions hit {limit_name} = "
        f"{max_length} at step {step} "
        f"(warning above {threshold:.0%}). Truncation rates of 10-15% destabilise RL training (ScaleRL, "
        f"arXiv 2510.13786): {advice}. "
        "UNSLOTH_GRPO_TRUNCATION_WARN=0 turns this warning off."
    )


def grpo_trainer_scalerl_hooks(function_name, function):
    if function_name == "_get_train_sampler":
        start = function.find("return RepeatSampler(")
        if start == -1 or function.count("return RepeatSampler(") != 1:
            _warn_once(
                "grpo_npr_sampler",
                "Unsloth: could not install UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING for this TRL version.",
            )
            return function
        open_at = start + len("return RepeatSampler")
        depth, end = 0, None
        for i in range(open_at, len(function)):
            if function[i] == "(":
                depth += 1
            elif function[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return function
        return (
            function[:start]
            + "return _unsloth_grpo_npr_sampler(self, RepeatSampler"
            + function[open_at : end + 1]
            + ")"
            + function[end + 1 :]
        )
    clipped = re.search(
        r'\n([ \t]*)self\._metrics\[mode\]\["completions/clipped_ratio"\]\.append\([^\n]*\)\n',
        function,
    )
    if clipped is not None:
        function = (
            function[: clipped.end()]
            + f"{clipped.group(1)}_unsloth_grpo_truncation_warn(self, mode)\n"
            + function[clipped.end() :]
        )
    zero_std = re.search(
        r'\n([ \t]*)self\._metrics\[mode\]\["frac_reward_zero_std"\]\.append\([^\n]*\)\n',
        function,
    )
    if (
        zero_std is not None
        and function_name == "_generate_and_score_completions"
        and "rewards_per_func" in function
    ):
        function = (
            function[: zero_std.end()]
            + f"{zero_std.group(1)}_unsloth_grpo_npr_record(self, mode, _unsloth_npr_keys, rewards_per_func)\n"
            + function[zero_std.end() :]
        )
        signature = re.search(
            r"([ \t]*)def _generate_and_score_completions\((?:[^()]|\([^()]*\))*\)[^\n]*:\n",
            function,
        )
        if signature is None:
            return function.replace(
                "_unsloth_grpo_npr_record(self, mode, _unsloth_npr_keys, rewards_per_func)\n",
                "pass\n",
            )
        function = (
            function[: signature.end()]
            + f"{signature.group(1)}    _unsloth_npr_keys = _unsloth_grpo_npr_row_keys(inputs)\n"
            + function[signature.end() :]
        )
    elif (
        function_name == "_generate_and_score_completions"
        and _unsloth_grpo_npr_settings() is not None
    ):
        _warn_once(
            "grpo_npr_record",
            "Unsloth: could not install UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING for this TRL version.",
        )
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer_scalerl_hooks)


def rl_trainer_resumable_repeat_sampler(function_name, function):
    if function_name == "get_train_dataloader":
        signature = re.search(r"^([ \t]*)def get_train_dataloader\(self\b", function, re.MULTILINE)
        if signature is None or "_unsloth_trl_get_train_dataloader" in function:
            return function
        spacing = signature.group(1)
        return (
            function.replace(
                "def get_train_dataloader(self", "def _unsloth_trl_get_train_dataloader(self", 1
            ).rstrip("\n")
            + f"\n\n{spacing}def get_train_dataloader(self, *args, **kwargs):\n"
            + f"{spacing}    return _unsloth_forward_repeat_sampler_set_epoch(\n"
            + f"{spacing}        self._unsloth_trl_get_train_dataloader(*args, **kwargs)\n"
            + f"{spacing}    )\n"
        )
    if (
        function_name != "_get_train_sampler"
        or "_unsloth_make_repeat_sampler_resumable(" in function
    ):
        return function
    pieces, cursor = [], 0
    for match in re.finditer(r"\bRepeatSampler\(", function):
        if match.start() < cursor:
            continue
        depth, end = 0, None
        for i in range(match.end() - 1, len(function)):
            if function[i] == "(":
                depth += 1
            elif function[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return function
        pieces.append(function[cursor : match.start()])
        pieces.append(
            "_unsloth_make_repeat_sampler_resumable(" + function[match.start() : end + 1] + ")"
        )
        cursor = end + 1
    if not pieces:
        return function
    return "".join(pieces) + function[cursor:]


_RESUMABLE_REPEAT_SAMPLER_IMPORT = (
    "from unsloth.utils.repeat_sampler import (\n"
    "    make_repeat_sampler_resumable as _unsloth_make_repeat_sampler_resumable,\n"
    "    forward_repeat_sampler_set_epoch as _unsloth_forward_repeat_sampler_set_epoch,\n"
    ")"
)
for _sampler_trainer in ("grpo_trainer", "rloo_trainer", "distillation_trainer"):
    RL_FUNCTIONS[_sampler_trainer].append(rl_trainer_resumable_repeat_sampler)
    RL_PRE_ITEMS[_sampler_trainer].append(_RESUMABLE_REPEAT_SAMPLER_IMPORT)


def _unsloth_grpo_is_metric_values(delta, flat_is_ratio, mask, sequence_level):
    # Inputs are zero-filled outside the mask; TRL reduces over masked tokens only, else min ratio reads 0.
    if mask is None or delta.shape != mask.shape or flat_is_ratio.shape != mask.shape:
        return delta.reshape(-1), flat_is_ratio.reshape(-1)
    keep = mask.to(torch.bool)
    # nan = token not scored (skipped zero-advantage row); left out, as TRL does.
    scored = ~torch.isnan(delta)
    if not sequence_level:
        keep = keep & scored
        return delta[keep], flat_is_ratio[keep]
    # A row with no kept tokens is exp(0) = 1, as in TRL.
    counts = keep.sum(dim = -1)
    per_row = torch.where(
        counts > 0,
        (flat_is_ratio * keep).sum(dim = -1) / counts.clamp(min = 1),
        torch.ones_like(counts, dtype = flat_is_ratio.dtype),
    )
    return delta[keep & scored], per_row[scored.all(dim = -1)]


def _unsloth_grpo_nanmin(tensor):
    # Sync-free trl nanmin: all-NaN still returns NaN.
    is_nan = torch.isnan(tensor)
    smallest = torch.where(is_nan, float("inf"), tensor).min()
    return torch.where(is_nan.all(), float("nan"), smallest)


def _unsloth_grpo_nanmax(tensor):
    is_nan = torch.isnan(tensor)
    largest = torch.where(is_nan, float("-inf"), tensor).max()
    return torch.where(is_nan.all(), float("nan"), largest)


def _unsloth_grpo_flush_metrics(trainer):
    # float32 holds fp16 / bf16 / fp32 exactly and avoids float64 on FP64-less XPUs.
    pending = trainer.__dict__.get("_unsloth_pending_metrics")
    if not pending:
        return
    trainer._unsloth_pending_metrics = []
    by_key = {}
    for i, (_, value) in enumerate(pending):
        if value.dtype == torch.float64 or not value.is_floating_point():
            dtype = value.dtype if value.dtype == torch.float64 else torch.int64
        else:
            dtype = torch.float32
        by_key.setdefault((value.device, dtype), []).append(i)
    values = [None] * len(pending)
    for (_, dtype), idx in by_key.items():
        host = torch.stack([pending[i][1].reshape(()).to(dtype) for i in idx]).tolist()
        for i, v in zip(idx, host):
            values[i] = v
    for (target, _), v in zip(pending, values):
        target.append(v)


def _unsloth_grpo_defer_metric(trainer, target, value):
    # Values are read once per log to avoid one device sync per metric.
    if not torch.is_tensor(value):
        target.append(value)
        return
    pending = trainer.__dict__.get("_unsloth_pending_metrics")
    if pending is None:
        pending = trainer._unsloth_pending_metrics = []
        _instance_log = trainer.__dict__.get("log")
        # A strong ref from trainer.__dict__ would be a reference cycle keeping the trainer alive.
        import weakref

        try:
            _trainer_ref = weakref.ref(trainer)
        except TypeError:
            _trainer_ref = lambda: trainer  # noqa: E731  objects without weakref support

        def log(*args, **kwargs):
            owner = _trainer_ref()
            _unsloth_grpo_flush_metrics(owner)
            if _instance_log is not None:
                return _instance_log(*args, **kwargs)
            return type(owner).log(owner, *args, **kwargs)

        trainer.log = log
    pending.append((target, value.detach()))
    if len(pending) >= 4096:
        _unsloth_grpo_flush_metrics(trainer)


def _unsloth_grpo_is_sequence_level(args_mode):
    # True if the mode uses one IS ratio per sequence; env override as in unsloth_zoo's grpo_accumulated_loss.
    import os as _os
    mode = _os.environ.get("UNSLOTH_GRPO_VLLM_IS_MODE", "") or args_mode or "token_truncate"
    return str(mode).startswith(("sequence_", "geometric_"))


grpo_compute_loss = RL_REPLACEMENTS["grpo_compute_loss"]
grpo_compute_loss_slow = RL_REPLACEMENTS["grpo_compute_loss_slow"]
UnslothEfficientGRPO = RL_REPLACEMENTS["UnslothEfficientGRPO"]
grpo_accumulated_loss = RL_REPLACEMENTS["grpo_accumulated_loss"]
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_autocast_forced_float32))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_autocast))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_training_stance))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_packing_leaks))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_enable_packed_varlen))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_refuse_boundary_blind_packing))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_collective_notice))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_refuse_rank_local_forwards))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_autocast_unscored))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_autocast_kwargs))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_support_mismatch))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_refuse_unscored_support))
# The generated rollout reads this name in TRL's vLLM importance-sampling conditions.
RL_PRE_ITEMS["grpo_trainer"].append(
    "try:\n"
    "    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss as _unsloth_grpo_subclass_owner\n"
    "except Exception:\n"
    "    def _unsloth_grpo_subclass_owner(trainer):\n"
    "        return None\n"
)
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_get_model_config))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_text_configs))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_get_final_logit_softcapping))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_resolve_logit_scales))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_returns_hidden_states))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_head_hooked))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_forward_returns_hidden_states))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_hidden_states_signal))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_get_mm_token_id))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_fix_mm_token_type_ids))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_completion_limit))
RL_PRE_ITEMS["rloo_trainer"].append(inspect.getsource(_unsloth_grpo_completion_limit))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_is_truncated))
RL_PRE_ITEMS["rloo_trainer"].append(inspect.getsource(_unsloth_grpo_is_truncated))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_rollout_scope))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_tail_cut_scope))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_rollout_sleep_scope))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_accumulation_steps))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_is_metric_values))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_is_sequence_level))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_nanmin))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_nanmax))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_flush_metrics))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_defer_metric))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_sample_weight_mode))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_rollout_logps_as_old))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_old_logps_from_new))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_old_logps_store))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_policy_micro_batches))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_score_micro_batches))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_trl_masks_unscorable))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_zero_constant_objectives))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_sample_weight))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_npr_settings))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_npr_key))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_npr_text))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_npr_row_keys))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_npr_record))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_npr_sampler))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_truncation_warn))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_vision_inputs))
if trl_version >= Version("1.21.0"):
    RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_process_images))
    RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_video_batch))
    RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_generate_videos))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_split_vision_by_sample))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_unsplit_vision))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_split_videos_by_sample))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_prompt_videos))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_has_video_key))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_clean_video_prompts))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_prompt_key))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_video_inputs))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_image_cell))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_reject_grpo_image_list))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_clear_stateful_mrope))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(grpo_compute_loss))
RL_PRE_ITEMS["grpo_trainer"].append(_class_source(UnslothEfficientGRPO))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_verify_verdict))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_moe_noise))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_shape_noise))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_rounding))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_rope_switch))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_verify_rows))
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_seq_packing_trusted_bound))
RL_PRE_ITEMS["grpo_trainer"].append(
    _patch_grpo_accumulated_loss_moe_noise(
        _patch_grpo_accumulated_loss_seq_packing_kill(
            _patch_grpo_accumulated_loss_prefix_grouper_kill(
                _patch_grpo_accumulated_loss_prefix_grouper_vllm_gate(
                    _patch_grpo_accumulated_loss_prefix_grouper_gate(
                        _patch_grpo_accumulated_loss_head_hooks(
                            _patch_grpo_accumulated_loss_hidden_states_dispatch(
                                grpo_accumulated_loss
                            )
                        )
                    )
                )
            )
        )
    )
)
RL_PRE_ITEMS["grpo_trainer"].append(grpo_compute_loss_slow)
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(grpo_update_SamplingParams))
# TRL 0.22 to 0.27 RLOO builds vLLM SamplingParams, which patch_functions rewrites to call this.
RL_PRE_ITEMS["rloo_trainer"].append(inspect.getsource(grpo_update_SamplingParams))
# TRL <= 1.19 does not stop rollouts on the chat template's end-of-turn token.
for _eot_trainer_file in ("grpo_trainer", "rloo_trainer"):
    RL_PRE_ITEMS[_eot_trainer_file].append(inspect.getsource(_unsloth_chat_template_end_of_turn_id))
    RL_PRE_ITEMS[_eot_trainer_file].append(inspect.getsource(_unsloth_rl_end_of_turn_stop))
    RL_EXTRA_ARGS[_eot_trainer_file].append(rl_trainer_end_of_turn_stop(_eot_trainer_file))
del _eot_trainer_file
RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_get_inference_mode_context_manager))
# inspect.getsource does not inline module imports, so the generated cache must redefine these constants.
RL_PRE_ITEMS["grpo_trainer"].append(
    "import os as _unsloth_os\n"
    "UNSLOTH_ENABLE_LOGGING = _unsloth_os.environ.get('UNSLOTH_ENABLE_LOGGING', '0') in ('1', 'True', 'true')\n"
)
RL_PRE_ITEMS["grpo_trainer"].append(
    "UNSLOTH_GRPO_SEQ_PACKING_ON = _unsloth_os.environ.get('UNSLOTH_GRPO_SEQ_PACKING', '1').lower() not in ('0', 'false', 'no', 'off')\n"
)
RL_PRE_ITEMS["grpo_trainer"].append(
    "try:\n"
    "    import inspect as _unsloth_inspect\n"
    "    from unsloth_zoo.rl_replacements import RL_REPLACEMENTS as _unsloth_zoo_RL\n"
    "    UNSLOTH_ZOO_HAS_MASKED_COL_GUARD = 'torch.where(_keep, new' in _unsloth_inspect.getsource(_unsloth_zoo_RL['grpo_compute_loss'])\n"
    "except Exception:\n"
    "    UNSLOTH_ZOO_HAS_MASKED_COL_GUARD = False\n"
)
RL_PRE_ITEMS["grpo_trainer"].append(
    "try:\n"
    "    import inspect as _unsloth_inspect\n"
    "    from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax as _unsloth_chunked_lsm\n"
    "    UNSLOTH_ZOO_HAS_HEAD_BIAS = 'lm_head_bias' in _unsloth_inspect.signature(_unsloth_chunked_lsm).parameters\n"
    "except Exception:\n"
    "    UNSLOTH_ZOO_HAS_HEAD_BIAS = False\n"
)
RL_PRE_ITEMS["grpo_trainer"].append(
    "_pg_build_layout = _pg_enabled_fn = _pg_verify_on = _pg_tol_ok = _PG_TOL_KILL = None\n"
    "UNSLOTH_GRPO_PREFIX_GROUPER_ON = _unsloth_os.environ.get('UNSLOTH_GRPO_PREFIX_GROUPER', '1').lower() not in ('0', 'false', 'no', 'off')\n"
    "UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON = _unsloth_os.environ.get('UNSLOTH_GRPO_PREFIX_GROUPER_VLLM', '1').lower() not in ('0', 'false', 'no', 'off')\n"
    "if UNSLOTH_GRPO_PREFIX_GROUPER_ON:\n"
    "    try:\n"
    "        from unsloth.utils.prefix_grouper import build_group_layout as _pg_build_layout, prefix_grouper_enabled as _pg_enabled_fn, verify_on as _pg_verify_on, tol_ok as _pg_tol_ok, TOL_KILL as _PG_TOL_KILL\n"
    "    except Exception:\n"
    "        UNSLOTH_GRPO_PREFIX_GROUPER_ON = False\n"
)
# The generated cache needs its own guarded import, or detect_logit_transforms is a NameError.
RL_PRE_ITEMS["grpo_trainer"].append(
    "try:\n"
    "    from unsloth_zoo.device_map_planner import detect_logit_transforms\n"
    "except Exception:\n"
    "    detect_logit_transforms = None\n"
)


def grpo_trainer_compute_loss(function_name, function):
    if function_name != "compute_loss" or "_unsloth_trl_compute_loss" in function:
        return function

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        # Body-local import: this source is copied out without this module's imports.
        from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

        if grpo_subclass_compute_loss(self) is not None:
            from unsloth.models._grpo_subclass_loss import grpo_run_subclass_compute_loss
            return grpo_run_subclass_compute_loss(self, model, inputs)

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = (
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        _vision_inputs = _unsloth_grpo_vision_inputs(inputs)
        pixel_values = _vision_inputs.get("pixel_values", None)
        image_grid_thw = _vision_inputs.get("image_grid_thw", None)
        pixel_attention_mask = _vision_inputs.get("pixel_attention_mask", None)
        image_sizes = _vision_inputs.get("image_sizes", None)
        num_images = _vision_inputs.get("num_images", None)
        # Transformers 5.x needs token_type_ids/mm_token_type_ids for some vision models.
        token_type_ids = _vision_inputs.get("token_type_ids", None)
        mm_token_type_ids = _vision_inputs.get("mm_token_type_ids", None)
        video_grid_thw = _vision_inputs.get("video_grid_thw", None)
        num_items_in_batch = inputs.get("num_items_in_batch", None)
        sampling_per_token_logps = inputs.get("sampling_per_token_logps", None)
        tool_mask = inputs.get("tool_mask", None)
        _rollout_logps_as_old = inputs.get("unsloth_rollout_logps_as_old", None) is not None
        _old_logps_from_new = inputs.get("unsloth_old_logps_from_new", None) is not None
        _old_logps_store = inputs.get("unsloth_old_logps_store", None)
        _store_old_logps = False
        _stored_old_logps = None
        if _old_logps_store is not None and inputs.get("old_per_token_logps", None) is None:
            if not bool(_old_logps_store.any()):
                raise RuntimeError(
                    "Unsloth: GRPO lost the old-policy logprobs kept from the first pass over this "
                    "batch. Set UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0 to score them separately."
                )
            _store_old_logps = True
        # The logps pass is skipped under vLLM / beta = 0, but the zoo loss still packs.
        _unsloth_grpo_refuse_boundary_blind_packing(self, model)
        _unsloth_grpo_refuse_rank_local_forwards(self, model)
        _loss_delta = getattr(self.args, "delta", None)
        if _rollout_logps_as_old and _loss_delta is None:
            # verl's dual-clip default (clip_ratio_c = 3.0).
            _loss_delta = 3.0
        current_gradient_accumulation_steps = _unsloth_grpo_accumulation_steps(self)
        num_processes = self.accelerator.num_processes

        input_ids = torch.cat([prompt_ids, completion_ids], dim = 1)
        bsz, qlen = input_ids.shape
        attention_mask = torch.cat([prompt_mask, completion_mask], dim = 1)
        if (
            mm_token_type_ids is not None
            or image_grid_thw is not None
            or video_grid_thw is not None
        ):
            mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
                self.processing_class,
                input_ids,
                mm_token_type_ids,
                completion_ids = completion_ids,
            )
            _vision_inputs["mm_token_type_ids"] = mm_token_type_ids
        # Only the keys the processor produced: an older zoo must not see unknown kwargs.
        _vision_inputs = {k: v for k, v in _vision_inputs.items() if v is not None}
        logits_to_keep = completion_ids.size(1)
        _input_ids = input_ids
        _logits_to_keep = logits_to_keep

        get_logps_func = (
            lambda model,
            input_ids,
            attention_mask,
            logits_to_keep,
            batch_size = None,
            compute_entropy = False,
            compute_efficient = False: (
                self._get_per_token_logps(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    compute_efficient = compute_efficient,
                )
                if hasattr(self, "_get_per_token_logps")
                else self._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    compute_efficient,
                )[0]
            )
        )

        # Dropped when rollout logprobs are not normalised over the sets, or the zoo is too old to score them.
        _sampling_mask = inputs.get("sampling_mask", None)
        if _sampling_mask is not None:
            try:
                from unsloth_zoo.rl_replacements import grpo_sampling_mask_support
                if grpo_sampling_mask_support(self, _sampling_mask) is None:
                    _sampling_mask = None
            except ImportError:
                _sampling_mask = None
        self._unsloth_grpo_sampling_mask = _sampling_mask is not None
        per_token_logps = get_logps_func(
            model, input_ids, attention_mask, logits_to_keep, compute_efficient = True
        )
        ref_logps = inputs.get("ref_per_token_logps", None)
        advantages = inputs["advantages"]
        # On-policy distillation: the teacher's per-token advantages join the rewards'.
        _distill_advantages = inputs.get("unsloth_distillation_advantages", None)
        if _distill_advantages is not None:
            if advantages.dim() == 1:
                advantages = advantages.unsqueeze(1)
            advantages = advantages + _distill_advantages.to(
                device = advantages.device, dtype = advantages.dtype
            )
        old_logps = inputs.get("old_per_token_logps", None)

        input_ids = input_ids[:, -logits_to_keep:]

        model_config = _unsloth_get_model_config(model)
        # Must read the transforms as the old / reference logps pass does, or the ratio compares two different policies.
        if detect_logit_transforms is not None:
            _transforms = detect_logit_transforms(model_config)
            logit_softcapping = _transforms["logit_softcapping"]
            logit_scale_multiply = _transforms["logit_scale_multiply"]
            logit_scale_divide = _transforms["logit_scale_divide"]
        else:
            logit_softcapping = _unsloth_get_final_logit_softcapping(model)
            logit_scale_multiply, logit_scale_divide = _unsloth_resolve_logit_scales(model_config)

        max_left_pad = inputs.get("max_left_pad", 0)
        # Read the trainer's values: `args` can already hold the next trial's.
        temperature = getattr(self, "temperature", self.args.temperature)
        loss_type = getattr(self, "loss_type", getattr(self.args, "loss_type", None))
        max_completion_length = getattr(
            self, "max_completion_length", self.args.max_completion_length
        )
        # importance_sampling_level is absent before TRL 0.20.0 (token level).
        importance_sampling_level = getattr(
            self,
            "importance_sampling_level",
            getattr(self.args, "importance_sampling_level", "token"),
        )
        if per_token_logps is not None:
            loss_mask = completion_mask
            if tool_mask is not None:
                if tool_mask.shape != completion_mask.shape:
                    raise ValueError(
                        "tool_mask/env_mask must have the same shape as completion_mask"
                    )
                loss_mask = completion_mask * tool_mask.to(
                    device = completion_mask.device,
                    dtype = completion_mask.dtype,
                )
            if _rollout_logps_as_old:
                old_logps, sampling_per_token_logps = sampling_per_token_logps, None
            elif (_old_logps_from_new or _store_old_logps) and old_logps is None:
                old_logps = per_token_logps.detach()
                if _store_old_logps:
                    _stored_old_logps = old_logps
            (
                loss,
                completion_length,
                mean_kl,
                delta,
                flat_is_ratio,
                coef_1,
                completion_mask,
            ) = grpo_compute_loss_slow(
                ref_logps,
                per_token_logps,
                old_logps,
                sampling_per_token_logps,
                input_ids,
                loss_mask,
                self.beta,
                advantages,
                pixel_values = pixel_values,
                image_grid_thw = image_grid_thw,
                loss_type = loss_type,
                importance_sampling_level = importance_sampling_level,
                epsilon_low = self.epsilon_low,
                epsilon_high = self.epsilon_high,
                max_completion_length = max_completion_length,
                delta = _loss_delta,
                temperature = temperature,
                max_left_pad = max_left_pad,
                logit_softcapping = logit_softcapping,
                logit_scale_multiply = logit_scale_multiply,
                logit_scale_divide = logit_scale_divide,
                num_items_in_batch = num_items_in_batch,
                current_gradient_accumulation_steps = current_gradient_accumulation_steps,
                num_processes = num_processes,
                # Only when on: grpo_check_sampler_kl has then verified the zoo takes them.
                **(
                    {
                        "sampler_kl_coef": float(self.args.unsloth_sampler_kl_coef),
                        "sampler_kl_estimator": getattr(
                            self.args, "unsloth_sampler_kl_estimator", None
                        )
                        or "k1",
                    }
                    if float(getattr(self.args, "unsloth_sampler_kl_coef", 0.0) or 0.0) != 0.0
                    else {}
                ),
            )
        else:
            # An older grpo_accumulated_loss silently drops pixel_values, and the no-grad path's zoo gate may never run.
            if pixel_values is not None and not getattr(
                self, "_unsloth_grpo_vision_zoo_checked", False
            ):
                _grpo_vision_chunks = None
                try:
                    from unsloth_zoo.rl_replacements import (
                        grpo_vision_chunks as _grpo_vision_chunks,
                    )
                except Exception:
                    pass
                if _grpo_vision_chunks is None:
                    raise RuntimeError(
                        "Unsloth: vision GRPO needs an unsloth_zoo build that exports "
                        "grpo_vision_chunks, the shared multimodal key tuple and chunker "
                        "used by both GRPO logprob paths. Please upgrade unsloth_zoo to "
                        "2026.9.5 or newer: pip install -U unsloth_zoo"
                    )
                self._unsloth_grpo_vision_zoo_checked = True

            def _unsloth_requires_multi_image_zoo(value):
                if value is None:
                    return False
                if isinstance(value, torch.Tensor):
                    counts = value.detach().cpu().reshape(-1).tolist()
                else:
                    counts = list(value)
                return any(int(n) != 1 for n in counts)

            if _unsloth_requires_multi_image_zoo(num_images) and not getattr(
                self, "_unsloth_grpo_zoo_checked", False
            ):
                _supports_num_images = (
                    "num_images" in inspect.signature(grpo_accumulated_loss).parameters
                )
                if not _supports_num_images:
                    # Probe by import: the grep below cries "upgrade unsloth_zoo" falsely.
                    try:
                        from unsloth_zoo.rl_replacements import grpo_vision_chunks
                        _supports_num_images = grpo_vision_chunks is not None
                    except Exception:
                        pass
                if not _supports_num_images:
                    try:
                        _zoo_src = inspect.getsource(grpo_accumulated_loss)
                    except (TypeError, OSError):
                        _zoo_src = ""
                    _supports_num_images = "num_images" in _zoo_src
                if not _supports_num_images:
                    raise RuntimeError(
                        "Multi-image GRPO requires an unsloth_zoo build whose "
                        "grpo_accumulated_loss handles num_images. Please upgrade "
                        "unsloth_zoo (see https://github.com/unslothai/unsloth-zoo/pull/613)."
                    )
                self._unsloth_grpo_zoo_checked = True
            if tool_mask is not None and not getattr(
                self, "_unsloth_grpo_tool_mask_zoo_checked", False
            ):
                _supports_tool_mask = (
                    "tool_mask" in inspect.signature(grpo_accumulated_loss).parameters
                )
                if not _supports_tool_mask:
                    try:
                        _zoo_src = inspect.getsource(grpo_accumulated_loss)
                    except (TypeError, OSError):
                        _zoo_src = ""
                    _supports_tool_mask = "tool_mask" in _zoo_src
                if not _supports_tool_mask:
                    raise RuntimeError(
                        "env_mask/tool_mask GRPO requires an unsloth_zoo build whose "
                        "grpo_accumulated_loss handles tool_mask. Please upgrade "
                        "unsloth_zoo."
                    )
                self._unsloth_grpo_tool_mask_zoo_checked = True
            _grpo_accumulated_loss_kwargs = {}
            _sample_weight = inputs.get("unsloth_sample_weight", None)
            if _sample_weight is not None:
                if "sample_weight" not in inspect.getsource(grpo_compute_loss):
                    raise RuntimeError(
                        "UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION need a "
                        "newer unsloth_zoo. Please upgrade unsloth_zoo."
                    )
                _grpo_accumulated_loss_kwargs["sample_weight"] = _sample_weight
            if tool_mask is not None:
                _grpo_accumulated_loss_kwargs["tool_mask"] = tool_mask
            if _sampling_mask is not None:
                _grpo_accumulated_loss_kwargs["sampling_mask"] = _sampling_mask
            if _rollout_logps_as_old:
                _grpo_accumulated_loss_kwargs["rollout_logps_as_old"] = True
            if _old_logps_from_new:
                _grpo_accumulated_loss_kwargs["old_logps_from_new"] = True
            if _store_old_logps:
                _grpo_accumulated_loss_kwargs["old_logps_from_new"] = True
                _grpo_accumulated_loss_kwargs["store_old_logps"] = True
                self.__dict__.pop("_unsloth_grpo_stored_old_logps", None)
            if hasattr(self.args, "loss_type"):
                (
                    loss,
                    completion_length,
                    mean_kl,
                    delta,
                    flat_is_ratio,
                    coef_1,
                    completion_mask,
                ) = grpo_accumulated_loss(
                    trainer = self,
                    input_ids = _input_ids,
                    logits_to_keep = logits_to_keep,
                    completion_mask = completion_mask,
                    advantages = advantages,
                    old_logps = old_logps,
                    ref_logps = ref_logps,
                    n_chunks = self.args.unsloth_num_chunks,
                    loss_type = loss_type,
                    importance_sampling_level = importance_sampling_level,
                    epsilon_low = self.epsilon_low,
                    epsilon_high = self.epsilon_high,
                    max_completion_length = max_completion_length,
                    delta = _loss_delta,
                    temperature = temperature,
                    max_left_pad = max_left_pad,
                    logit_softcapping = logit_softcapping,
                    logit_scale_multiply = logit_scale_multiply,
                    logit_scale_divide = logit_scale_divide,
                    attention_mask = attention_mask,
                    num_items_in_batch = num_items_in_batch,
                    current_gradient_accumulation_steps = current_gradient_accumulation_steps,
                    num_processes = num_processes,
                    sampling_per_token_logps = sampling_per_token_logps,
                    **_vision_inputs,
                    **_grpo_accumulated_loss_kwargs,
                )
            else:
                # For backwards compatibility with trl 0.15.2 and maybe 0.17.
                loss, completion_length, mean_kl, coef_1, completion_mask = grpo_accumulated_loss(
                    trainer = self,
                    input_ids = _input_ids,
                    logits_to_keep = logits_to_keep,
                    completion_mask = completion_mask,
                    advantages = advantages,
                    old_logps = old_logps,
                    ref_logps = ref_logps,
                    n_chunks = self.args.unsloth_num_chunks,
                    temperature = temperature,
                    logit_softcapping = logit_softcapping,
                    logit_scale_multiply = logit_scale_multiply,
                    logit_scale_divide = logit_scale_divide,
                    attention_mask = attention_mask,
                    **_vision_inputs,
                    **_grpo_accumulated_loss_kwargs,
                )
        if _store_old_logps:
            if _stored_old_logps is None:
                _stored_old_logps = self.__dict__.pop("_unsloth_grpo_stored_old_logps", None)
            if _stored_old_logps is None:
                raise RuntimeError(
                    "Unsloth: unsloth_zoo did not return the old-policy logprobs for the later GRPO "
                    "iterations. Set UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0 or upgrade unsloth_zoo."
                )
            inputs["old_per_token_logps"] = _stored_old_logps
            _old_logps_store.zero_()
            self._unsloth_old_logps_stored = getattr(self, "_unsloth_old_logps_stored", 0) + 1
        if "train" in self._metrics:
            # model.training like TRL; should_evaluate is False under eval_on_start and evaluate().
            mode = "train" if self.model.training else "eval"
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["completion_length"], completion_length
            )
            if self.beta != 0.0:
                _unsloth_grpo_defer_metric(self, self._metrics[mode]["kl"], mean_kl)
        else:
            _unsloth_grpo_defer_metric(self, self._metrics["completion_length"], completion_length)
            if self.beta != 0.0:
                _unsloth_grpo_defer_metric(self, self._metrics["kl"], mean_kl)
        # Reuses the loss's entropy mean (set only if it scored entropies); no extra vocab pass.
        _entropy_mean = self.__dict__.pop("_unsloth_grpo_entropy_mean", None)
        if _entropy_mean is not None:
            _entropy_target = (
                self._metrics[mode]["entropy"]
                if "train" in self._metrics
                else self._metrics["entropy"]
            )
            _unsloth_grpo_defer_metric(self, _entropy_target, _entropy_mean)

        if delta is not None and (
            (self.use_vllm and getattr(self, "vllm_importance_sampling_correction", False))
            or _rollout_logps_as_old
        ):
            delta, flat_is_ratio = _unsloth_grpo_is_metric_values(
                delta,
                flat_is_ratio,
                completion_mask,
                (not _rollout_logps_as_old)
                and _unsloth_grpo_is_sequence_level(
                    getattr(self.args, "vllm_importance_sampling_mode", None)
                ),
            )
            mean_delta = (
                torch.mean(delta)
                if delta.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            max_delta = (
                torch.max(delta)
                if delta.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/sampling_logp_difference/mean"],
                self.accelerator.gather(mean_delta).mean(),
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/sampling_logp_difference/max"],
                self.accelerator.gather(max_delta).max(),
            )

            min_importance_sampling_ratio = (
                torch.min(flat_is_ratio)
                if flat_is_ratio.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            mean_importance_sampling_ratio = (
                torch.mean(flat_is_ratio)
                if flat_is_ratio.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            max_importance_sampling_ratio = (
                torch.max(flat_is_ratio)
                if flat_is_ratio.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/importance_sampling_ratio/min"],
                self.accelerator.gather(min_importance_sampling_ratio)
                .nan_to_num(nan = float("inf"))
                .min(),
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/importance_sampling_ratio/mean"],
                self.accelerator.gather(mean_importance_sampling_ratio).nanmean(),
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/importance_sampling_ratio/max"],
                self.accelerator.gather(max_importance_sampling_ratio)
                .nan_to_num(nan = float("-inf"))
                .max(),
            )

        completion_token_count = completion_mask.sum().clamp(min = 1.0)

        def masked_batch_mean(x):
            # a width-1 tensor is sequence-level only when the completion mask spans multiple tokens
            if x.shape[1] == 1 and completion_mask.shape[1] != 1:
                return x.mean()
            else:
                return (x * completion_mask).sum() / completion_token_count

        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)
        if (
            advantages.shape[1] != 1
            and coef_1.dim() == 2
            and advantages.shape[1] != coef_1.shape[1]
        ):
            # Distillation's per-token advantages use the completion layout, coef_1 the zoo's left-packed one.
            if completion_mask.shape == coef_1.shape:
                from unsloth_zoo.rl_replacements import (
                    align_logprobs_with_mask as _unsloth_align_logprobs_with_mask,
                )
                advantages = _unsloth_align_logprobs_with_mask(
                    advantages.to(completion_mask.device), completion_mask.to(torch.int32)
                )
            else:
                advantages = inputs["advantages"].reshape(-1, 1)

        if self.loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
            is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)
            is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)
            is_region_clipped = is_low_clipped | is_high_clipped

            low_clip = masked_batch_mean(is_low_clipped.float())
            high_clip = masked_batch_mean(is_high_clipped.float())
            clip_ratio = masked_batch_mean(is_region_clipped.float())

            gathered_low_clip = self.accelerator.gather(low_clip)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["clip_ratio/low_mean"], gathered_low_clip.nanmean()
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["clip_ratio/low_min"],
                _unsloth_grpo_nanmin(gathered_low_clip),
            )
            gathered_high_clip = self.accelerator.gather(high_clip)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["clip_ratio/high_mean"], gathered_high_clip.nanmean()
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["clip_ratio/high_max"],
                _unsloth_grpo_nanmax(gathered_high_clip),
            )
            gathered_clip_ratio = self.accelerator.gather(clip_ratio)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["clip_ratio/region_mean"], gathered_clip_ratio.nanmean()
            )
        elif self.loss_type == "cispo":
            is_cispo_clipped = (coef_1 > self.epsilon_high) & (advantages > 0)
            cispo_clip_ratio = masked_batch_mean(is_cispo_clipped.float())
            gathered_cispo_clip_ratio = self.accelerator.gather(cispo_clip_ratio)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["cispo_clip_ratio"], gathered_cispo_clip_ratio.nanmean()
            )

        return loss

    function = inspect.getsource(compute_loss)
    return function


RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer_compute_loss)


def grpo_trainer_listed_images(function_name, function):
    input_ids = {
        "compute_loss": "torch.cat([prompt_ids, completion_ids], dim = 1)",
        "_get_per_token_logps_and_entropies": "input_ids",
    }.get(function_name)
    if input_ids is None or trl_version < Version("1.21.0"):
        return function
    return re.sub(
        r"^( *)((\w+) = _unsloth_grpo_vision_inputs\((\w+)\))$",
        rf"\1\2\n\1\3 = _unsloth_grpo_vision_inputs(_unsloth_grpo_process_images(self, \4, {input_ids}))",
        function,
        flags = re.MULTILINE,
    )


# After the two functions it edits.
RL_FUNCTIONS["grpo_trainer"].append(grpo_trainer_listed_images)


# Unsloth's forward may truncate input_ids but not labels, so logits can be shorter than labels.
def kto_trainer_get_batch_logps(function_name, function):
    if function_name != "get_batch_logps":
        return function
    # The raise sits inside an if inside the method, so its exact indentation must be preserved.
    old = 'raise ValueError("Logits (batch and sequence length dim) and labels must have the same shape.")'
    new = (
        "# Unsloth: auto-truncate to shorter sequence length (model may have truncated input_ids)\n"
        "            _min_len = min(logits.shape[1], labels.shape[1])\n"
        "            logits = logits[:, :_min_len, :]\n"
        "            labels = labels[:, :_min_len]"
    )
    function = function.replace(old, new)
    return function


RL_FUNCTIONS["kto_trainer"].append(kto_trainer_get_batch_logps)


# TRL 1.x dropped get_batch_logps; its successors need logits, ids and mask clamped to the shorter length.
_KTO_COMPLETION_RE = re.compile(
    r"(?P<ws>[ \t]*)shift_logits = completion_logits\[:, :-1, :\]\.contiguous\(\)\n"
    r"(?P=ws)per_token_logps = selective_log_softmax\(\s*shift_logits,\s*"
    r"(?P<var>\w+)\[[\"']completion_input_ids[\"']\]\[:, 1:\]\.contiguous\(\)\s*\)\n"
    r"(?P=ws)per_token_logps\[(?P=var)\[[\"']completion_mask[\"']\]\[:, 1:\] == 0\] = 0\.0"
)
_KTO_KL_RE = re.compile(
    r"(?P<ws>[ \t]*)shift_KL_logits = KL_logits\[:, :-1, :\]\.contiguous\(\)\n"
    r"(?P=ws)KL_per_token_logps = selective_log_softmax\(\s*shift_KL_logits,\s*"
    r"(?P<var>\w+)\[[\"']KL_completion_input_ids[\"']\]\[:, 1:\]\.contiguous\(\)\s*\)\n"
    r"(?P=ws)KL_per_token_logps\[(?P=var)\[[\"']KL_completion_mask[\"']\]\[:, 1:\] == 0\] = 0\.0"
)


def _kto_completion_repl(m):
    ws, var = m.group("ws"), m.group("var")
    return (
        f"{ws}shift_logits = completion_logits[:, :-1, :].contiguous()\n"
        f"{ws}# Unsloth: clamp logits/ids/mask to shorter seq len (model may truncate input_ids)\n"
        f'{ws}_uns_ids = {var}["completion_input_ids"][:, 1:].contiguous()\n'
        f"{ws}_uns_n = min(shift_logits.shape[1], _uns_ids.shape[1])\n"
        f"{ws}per_token_logps = selective_log_softmax(shift_logits[:, :_uns_n], _uns_ids[:, :_uns_n])\n"
        f'{ws}per_token_logps[{var}["completion_mask"][:, 1:][:, :_uns_n] == 0] = 0.0'
    )


def _kto_kl_repl(m):
    ws, var = m.group("ws"), m.group("var")
    return (
        f"{ws}shift_KL_logits = KL_logits[:, :-1, :].contiguous()\n"
        f"{ws}# Unsloth: clamp logits/ids/mask to shorter seq len (model may truncate input_ids)\n"
        f'{ws}_uns_kl_ids = {var}["KL_completion_input_ids"][:, 1:].contiguous()\n'
        f"{ws}_uns_kl_n = min(shift_KL_logits.shape[1], _uns_kl_ids.shape[1])\n"
        f"{ws}KL_per_token_logps = selective_log_softmax(shift_KL_logits[:, :_uns_kl_n], _uns_kl_ids[:, :_uns_kl_n])\n"
        f'{ws}KL_per_token_logps[{var}["KL_completion_mask"][:, 1:][:, :_uns_kl_n] == 0] = 0.0'
    )


def kto_trainer_align_completion_logps(function_name, function):
    if function_name not in (
        "_compute_logps",
        "compute_ref_log_probs",
        "_compute_kl_logps",
    ):
        return function
    function = _KTO_COMPLETION_RE.sub(_kto_completion_repl, function)
    function = _KTO_KL_RE.sub(_kto_kl_repl, function)
    return function


RL_FUNCTIONS["kto_trainer"].append(kto_trainer_align_completion_logps)


from .._kto_row_order import kto_trainer_shuffle_rows_once

RL_FUNCTIONS["kto_trainer"].append(kto_trainer_shuffle_rows_once)


def grpo_trainer_fix_batch_size(RLTrainer_source, RLConfig_source):
    if "divisible by the number of generations" not in RLTrainer_source:
        return ""
    if "num_generations" not in RLConfig_source:
        return ""

    check_batch_size = (
        "div = per_device_train_batch_size // num_generations\n"
        "if div * num_generations != per_device_train_batch_size:\n"
        "    print('Unsloth: We now expect `per_device_train_batch_size` to be a multiple of `num_generations`.\\n"
        "We will change the batch size of ' + str(per_device_train_batch_size) + ' to the `num_generations` of ' + str(num_generations))\n"
        "    per_device_train_batch_size = num_generations\n"
    )
    return check_batch_size


RL_CONFIG_CHANGES["grpo_trainer"].append(grpo_trainer_fix_batch_size)


def grpo_trainer_metrics(RLTrainer_source, RLConfig_source):
    if "reward_funcs" not in RLTrainer_source:
        return ""

    use_mean = "rewards/{reward_func_name}/mean" in RLTrainer_source
    use_std = "rewards/{reward_func_name}/std" in RLTrainer_source
    if not use_mean:
        use_normal = "rewards/{reward_func_name}" in RLTrainer_source
    else:
        use_normal = False

    log_metrics = (
        "if not isinstance(reward_funcs, list): _reward_funcs = [reward_funcs]\n"
        "else: _reward_funcs = reward_funcs\n"
        "for reward_func in _reward_funcs:\n"
        "    try:\n"
        "        reward_func_name = reward_func.__name__\n"
        f"        if {use_mean}:\n"
        "            other_metrics.append(f'rewards/{reward_func_name}/mean')\n"
        f"        if {use_std}:\n"
        "            other_metrics.append(f'rewards/{reward_func_name}/std')\n"
        f"        if {use_normal}:\n"
        "            other_metrics.append(f'rewards/{reward_func_name}')\n"
        "    except: pass\n"
    )
    return log_metrics


RL_METRICS_CHANGES["grpo_trainer"].append(grpo_trainer_metrics)


def openenv_vllm_reload_weights():
    # TRL's wake_up(tags=["kv_cache"]) leaves is_sleeping=True, so a second wake double maps handles.
    if importlib.util.find_spec("trl") is None:
        return
    if Version(importlib_version("trl")) < Version("0.26.0"):
        return
    try:
        import trl.experimental.openenv.utils as openenv_utils
        import trl.experimental.openenv as openenv
    except (ImportError, NameError, Exception) as e:
        logger.info(f"Unsloth: Failed to import trl openenv: {e}")
        logger.info(
            "Unsloth: trl.experimental.openenv not available — skipping RL openenv patches."
        )
        return

    patch_target_name = "_generate_rollout_completions_colocate"
    if hasattr(openenv_utils, patch_target_name):
        patch_target = getattr(openenv_utils, patch_target_name)
    else:
        # Older TRL versions may keep sleep/wake logic in the public dispatcher.
        patch_target_name = "generate_rollout_completions"
        patch_target = getattr(openenv_utils, patch_target_name)
    if getattr(patch_target, "_unsloth_rollout_lora", False):
        return

    def install(function):
        from ._rollout_lora import openenv_with_lora

        function = openenv_with_lora(function)
        setattr(openenv_utils, patch_target_name, function)
        if patch_target_name == "generate_rollout_completions":
            openenv.generate_rollout_completions = function

    # TRL 0.29.1+ ships some openenv helpers without source, so inspect.getsource raises OSError.
    try:
        src = inspect.getsource(patch_target)
    except OSError as e:
        logger.warning(
            f"Unsloth: Could not retrieve source for trl openenv "
            f"{patch_target_name} ({e}); skipping rewrite. The unmodified "
            f"TRL openenv path will run, so the duplicate reload_weights "
            f"strip and the wake_up tag rewrite are NOT applied. Open an "
            f"issue if you see redundant reload_weights or partial wake_up "
            f"on openenv GRPO with this TRL build."
        )
        install(patch_target)
        return
    src = textwrap.dedent(src)
    original_src = src

    reload_weights_pattern = re.compile(
        r"^(?P<indent>[ \t]*)(?P<obj>\S+)\.collective_rpc\(\s*(['\"])reload_weights\3\s*\)\s*$",
        re.MULTILINE,
    )

    def replace_reload_weights(match):
        indent = match.group("indent")
        obj = match.group("obj")
        return (
            f"{indent}if not getattr({obj}, 'shared_weights', False):\n"
            f'{indent}    {obj}.collective_rpc("reload_weights")\n'
        )

    src = reload_weights_pattern.sub(replace_reload_weights, src)

    # Untagged wake_up() sets is_sleeping=False, preventing a double wake; Unsloth's allocator skips weights.
    src = re.sub(r"\.wake_up\(tags=\[.*?\]\)", ".wake_up()", src)

    if original_src == src:
        logger.warning("Unsloth: Warning - regex did not match, patch may have failed")
        install(patch_target)
        return

    local_ns = {}
    exec(compile(src, "<unsloth>", "exec"), openenv_utils.__dict__, local_ns)
    install(local_ns[patch_target_name])
    logger.info(f"Unsloth: Patched trl openenv {patch_target_name}")


RL_ADDITIONAL_FUNCTIONS["openenv"].append(openenv_vllm_reload_weights)


def _vllm_weight_sync_bucket_bytes():
    raw = os.environ.get("UNSLOTH_VLLM_WEIGHT_SYNC_BUCKET_MB", "1024")
    try:
        mb = float(raw)
    except ValueError:
        mb = 1024.0
    return int(mb * 2**20) if mb > 0 else 0


def _unsloth_engine_returns_sampling_mask(llm):
    """vLLM >= 0.28 flag; an engine built without it returns sampling_mask = None."""
    for owner in (llm, getattr(llm, "llm_engine", None)):
        model_config = getattr(owner, "model_config", None)
        if model_config is not None:
            return bool(getattr(model_config, "return_sampling_mask", False))
    return False


def _unsloth_dtensor_type():
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        try:
            from torch.distributed._tensor import DTensor
        except Exception:
            return None
    return DTensor


def _unsloth_vllm_sync_colocate(generation, vllm_model):
    """Send colocate weights in buckets; UNSLOTH_VLLM_WEIGHT_SYNC_BUCKET_MB = 0 restores per-tensor."""
    # Drop a filter a previous sync left unconsumed.
    generation.__dict__.pop("_unsloth_vllm_keep_packed", None)
    # With the source parameter, so frozen split experts are skipped like any other frozen weight.
    if getattr(generation._iter_named_params, "_unsloth_out_of_place", False):
        weights = generation._unsloth_iter_named_params_sources()
    else:
        weights = ((name, param, None) for name, param in generation._iter_named_params())
    cap = _vllm_weight_sync_bucket_bytes()
    state = getattr(getattr(generation, "accelerator", None), "state", None)
    # full_tensor() is a collective: every rank must gather in the same parameter order.
    dtensor = _unsloth_dtensor_type()
    native_fsdp2 = dtensor is not None and any(
        isinstance(p, dtensor) for p in getattr(generation.model, "parameters", tuple)()
    )
    if native_fsdp2:
        weights = (
            (name, param.full_tensor() if isinstance(param, dtensor) else param, source)
            for name, param, source in weights
        )
    sharded = native_fsdp2 or (
        state is not None
        and (
            getattr(state, "deepspeed_plugin", None) is not None
            or getattr(state, "fsdp_plugin", None) is not None
        )
    )
    runner = _unsloth_vllm_reload_runner(getattr(generation, "llm", None), vllm_model)
    if runner is not None:
        weights = ((name, param) for name, param, _ in weights)
        # The reload holds tensors past where gathered or in-place merged ones stay valid, so copy those.
        if (
            state is None
            or sharded
            or (
                getattr(generation.model, "peft_config", None) is not None
                and not _unsloth_vllm_generation_merges_out_of_place(generation)
            )
        ):
            weights = ((name, param.detach().clone()) for name, param in weights)
        _unsloth_vllm_reload(runner, weights)
        return
    if not sharded:
        model = generation.model
        # Adapted base weights arrive merged, so they are always sent.
        adapted = ()
        if getattr(model, "peft_config", None) is not None:
            adapted = _unsloth_vllm_tuner_groups(model)
        frozen_sync = _UnslothVllmFrozenSync(
            generation,
            model,
            vllm_model,
            engine = getattr(generation, "llm", None),
            adapted_ids = adapted,
        )
        generation._unsloth_vllm_keep_packed = frozen_sync.keep_packed
        weights = (
            (name, param, source)
            for name, param, source in weights
            if frozen_sync.keep(name, param, source)
        )
    weights = ((name, param) for name, param, _ in weights)
    # ZeRO-3 / FSDP gathered tensors die at the next step and PEFT unmerges in place: never hold references.
    unsafe = (
        state is None
        or native_fsdp2
        or getattr(state, "deepspeed_plugin", None) is not None
        or getattr(state, "fsdp_plugin", None) is not None
        or getattr(generation.model, "peft_config", None) is not None
    )
    if cap == 0 or unsafe:
        for name, param in weights:
            vllm_model.load_weights([(name, param)])
        return
    bucket, size = [], 0
    for name, param in weights:
        bucket.append((name, param))
        size += param.numel() * param.element_size()
        if size >= cap:
            vllm_model.load_weights(bucket)
            bucket, size = [], 0
    if bucket:
        vllm_model.load_weights(bucket)
    generation._unsloth_bucketed_weight_syncs = (
        getattr(generation, "_unsloth_bucketed_weight_syncs", 0) + 1
    )


def vllm_generation_init_patch():
    # TRL 0.28.0+ must not build a second vLLM instance when fast_inference already has one.

    if importlib.util.find_spec("trl") is None:
        return
    if Version(importlib_version("trl")) < Version("0.28.0"):
        return

    try:
        import trl.generation.vllm_generation as vllm_generation
    except (ImportError, NameError, Exception) as e:
        logger.info(f"Unsloth: Failed to import trl.generation.vllm_generation: {e}")
        return

    def patch_vllm_generation_method(method_name, transform, marker, filename_suffix):
        method = getattr(vllm_generation.VLLMGeneration, method_name, None)
        if method is None:
            logger.info(f"Unsloth: Could not find VLLMGeneration.{method_name}")
            return False

        try:
            src = inspect.getsource(method)
        except Exception as e:
            logger.info(f"Unsloth: Could not get source of VLLMGeneration.{method_name}: {e}")
            return False

        src = textwrap.dedent(src)
        if marker in src:
            return True

        src = transform(src)
        filename = f"<unsloth_trl_vllm_generation_{filename_suffix}_patch>"
        source_lines = [line + "\n" for line in src.splitlines()]
        linecache.cache[filename] = (
            len(src),
            None,
            source_lines,
            filename,
        )

        local_ns = {}
        exec(compile(src, filename, "exec"), vllm_generation.__dict__, local_ns)
        setattr(vllm_generation.VLLMGeneration, method_name, local_ns[method_name])
        return True

    def patch_init_vllm(src):
        pattern = re.compile(
            r"(?P<llm_block>^(?P<indent>[ \t]*)self\.llm\s*=\s*LLM\s*\(\n(?:.*\n)*?^(?P=indent)\))",
            re.MULTILINE,
        )

        def replace_llm_block(match):
            indent = match.group("indent")
            llm_block = textwrap.dedent(match.group("llm_block"))
            return (
                f"{indent}if hasattr(model, 'vllm_engine'):\n"
                f"{indent}    # Unsloth already inits vLLM in fast inference mode. Do not redo :)\n"
                f"{indent}    self.llm = model.vllm_engine\n"
                f"{indent}    self.unsloth_fast_inference_lora = getattr(self.llm, 'shared_weights', False)\n"
                f"{indent}    if getattr(self.llm, 'shared_weights', False):\n"
                f"{indent}        _unsloth_bind_adapter_request(model)\n"
                f"{indent}        if hasattr(model, 'load_lora'):\n"
                f"{indent}            self._unsloth_load_lora = model.load_lora\n"
                f"{indent}    # TRL >= 1.18 reads output.sampling_mask when it asked for it; this engine was built\n"
                f"{indent}    # before the trainer existed, so only keep the request if the engine returns masks.\n"
                f"{indent}    if getattr(self, 'return_sampling_mask', False) and not _unsloth_engine_returns_sampling_mask(self.llm):\n"
                f"{indent}        self.return_sampling_mask = False\n"
                f"{indent}else:\n"
                f"{indent}    _unsloth_vllm_keeps_expanded_prompts()\n"
                f"{indent}    try:\n"
                + textwrap.indent(llm_block, indent + "        ")
                + "\n"
                + f"{indent}    except Exception as _unsloth_init_error:\n"
                f"{indent}        _unsloth_replacement = _unsloth_trl_vllm_init_error(_unsloth_init_error)\n"
                f"{indent}        if _unsloth_replacement is None:\n"
                f"{indent}            raise\n"
                f"{indent}        raise _unsloth_replacement from _unsloth_init_error\n"
                + f"{indent}    _unsloth_trl_vllm_engine_check(self, model)"
            )

        patched_src, num_replacements = pattern.subn(replace_llm_block, src, count = 1)
        if num_replacements == 0:
            raise RuntimeError(
                "Unsloth: Warning - regex did not match, VLLMGeneration._init_vllm patch may have failed"
            )
        vllm_generation._unsloth_engine_returns_sampling_mask = (
            _unsloth_engine_returns_sampling_mask
        )
        vllm_generation._unsloth_trl_vllm_engine_check = _unsloth_trl_vllm_engine_check
        vllm_generation._unsloth_bind_adapter_request = _unsloth_bind_adapter_request
        vllm_generation._unsloth_vllm_keeps_expanded_prompts = _unsloth_vllm_keeps_expanded_prompts
        vllm_generation._unsloth_trl_vllm_init_error = _unsloth_trl_vllm_init_error
        return patched_src

    def patch_sync_weights(src):
        pattern = re.compile(
            r"^(?P<def_line>def sync_weights\(self\):\n)(?P<body>(?:.*\n)*)",
            re.MULTILINE,
        )

        def replace_sync_weights(match):
            body = match.group("body")
            # Chain getattr because self.llm is unset in server mode.
            guard = (
                "    if getattr(getattr(self, 'llm', None), 'shared_weights', False) or "
                "getattr(self, 'unsloth_fast_inference_lora', False):\n"
                "        # Unsloth fast inference LoRA shares weights with vLLM already,\n"
                "        # so there is nothing to push. But TRL >= 1.x only wakes the\n"
                "        # engine from sleep mode inside this method, and generate()\n"
                "        # delegates that wake-up to it, so still do it here or the next\n"
                "        # generate runs against a sleeping engine. Unsloth's allocator\n"
                "        # skips weights, so wake everything rather than a tag subset.\n"
                "        if getattr(self, '_llm_weights_sleeping', False) and "
                "getattr(self, 'llm', None) is not None:\n"
                "            self.llm.wake_up()\n"
                "            self._llm_weights_sleeping = False\n"
                "        return\n\n"
            )
            return match.group("def_line") + guard + body

        patched_src, num_replacements = pattern.subn(replace_sync_weights, src, count = 1)
        if num_replacements == 0:
            raise RuntimeError(
                "Unsloth: Warning - regex did not match, VLLMGeneration.sync_weights patch may have failed"
            )
        # TRL >= 1.10 colocate loop; older layouts stay per-tensor.
        colocate_loop = re.compile(
            r"^(?P<indent>[ \t]*)for name, param in self\._iter_named_params\(\):\n"
            r"(?P=indent)[ \t]+self\.llm\.llm_engine\.model_executor\.driver_worker\.model_runner\.model"
            r"\.load_weights\(\[\(name, param\)\]\)\n",
            re.MULTILINE,
        )
        patched_src, n_loops = colocate_loop.subn(
            lambda m: (
                f"{m.group('indent')}_unsloth_vllm_sync_colocate(self, "
                "self.llm.llm_engine.model_executor.driver_worker.model_runner.model)\n"
            ),
            patched_src,
            count = 1,
        )
        if n_loops:
            vllm_generation._unsloth_vllm_sync_colocate = _unsloth_vllm_sync_colocate
        if not hasattr(vllm_generation.VLLMGeneration, "_iter_named_params"):
            patched_src, n_merges = re.subn(
                r"^([ \t]*)if is_peft_model\(model\):\n",
                r"\1if _unsloth_vllm_generation_sync_merged(self):\n\1    return\n\1if is_peft_model(model):\n",
                patched_src,
                count = 1,
                flags = re.MULTILINE,
            )
            if n_merges:
                vllm_generation._unsloth_vllm_generation_sync_merged = (
                    _unsloth_vllm_generation_sync_merged
                )
        return patched_src

    # generate is deliberately not source-patched: its anchors drifted, which silently dropped the LoRA.
    _UNSLOTH_GENERATE_WRAPPED = "_unsloth_vllm_generation_lora_wrapped"

    def _accepts_detokenize(sampling_params_cls):
        try:
            return "detokenize" in inspect.signature(sampling_params_cls).parameters
        except (TypeError, ValueError):
            return False

    def install_generate_wrapper():
        from ._rollout_lora import engine_methods, with_lora, without_reload

        original_generate = getattr(vllm_generation.VLLMGeneration, "generate", None)
        if original_generate is None:
            logger.info("Unsloth: Could not find VLLMGeneration.generate")
            return False
        if getattr(original_generate, _UNSLOTH_GENERATE_WRAPPED, False):
            return True

        def generate(self, *args, **kwargs):
            llm = getattr(self, "llm", None)
            sharing = getattr(llm, "shared_weights", False) or getattr(
                self, "unsloth_fast_inference_lora", False
            )
            if llm is None or not sharing:
                # Server mode, or a vLLM engine TRL created itself: keep upstream behaviour.
                return original_generate(self, *args, **kwargs)

            load_lora = getattr(self, "_unsloth_load_lora", None)
            # TRL >= 0.28 builds SamplingParams inside this call, so swap the class for this call only.
            user_sampling_params = getattr(self, "_unsloth_vllm_sampling_params", None)
            original_sampling_params = vllm_generation.__dict__.get("SamplingParams", None)
            if user_sampling_params is not None and original_sampling_params is not None:

                def unsloth_sampling_params(*sp_args, **sp_kwargs):
                    if sp_args:
                        return original_sampling_params(*sp_args, **sp_kwargs)
                    return original_sampling_params(
                        **grpo_update_SamplingParams(
                            original_sampling_params, sp_kwargs, user_sampling_params
                        )
                    )

                vllm_generation.SamplingParams = unsloth_sampling_params
            elif original_sampling_params is not None and _accepts_detokenize(
                original_sampling_params
            ):

                def unsloth_sampling_params(*sp_args, **sp_kwargs):
                    if not sp_args and "detokenize" not in sp_kwargs and not sp_kwargs.get("stop"):
                        sp_kwargs["detokenize"] = False
                    return original_sampling_params(*sp_args, **sp_kwargs)

                vllm_generation.SamplingParams = unsloth_sampling_params
            else:
                original_sampling_params = None
            add_lora = functools.partial(with_lora, load_lora = load_lora)
            try:
                # sync_weights is a no-op on a shared engine, so pass the adapter explicitly.
                with engine_methods(
                    llm,
                    {"generate": add_lora, "chat": add_lora, "collective_rpc": without_reload},
                ):
                    return original_generate(self, *args, **kwargs)
            finally:
                if original_sampling_params is not None:
                    vllm_generation.SamplingParams = original_sampling_params

        generate.__name__ = getattr(original_generate, "__name__", "generate")
        generate.__qualname__ = getattr(
            original_generate, "__qualname__", "VLLMGeneration.generate"
        )
        generate.__doc__ = getattr(original_generate, "__doc__", None)
        # inspect unwraps this, so source-reading patches still see TRL's own generate.
        generate.__wrapped__ = original_generate
        setattr(generate, _UNSLOTH_GENERATE_WRAPPED, True)
        vllm_generation.VLLMGeneration.generate = generate
        return True

    # TRL's in-place PEFT merge and unmerge rounds twice in bf16 / fp16 and drifts the frozen base every sync.
    if _unsloth_vllm_patch_iter_named_params(vllm_generation.VLLMGeneration):
        logger.info("Unsloth: Patched trl VLLMGeneration._iter_named_params")

    # Before install_generate_wrapper() so the wrapper wraps the slice-fixed generate.
    if os.environ.get("UNSLOTH_GRPO_SYNC_TOOL_LOOP", "1") != "0":
        try:
            generate_source = inspect.getsource(vllm_generation.VLLMGeneration.generate)
            if _SERVER_PROCESS_SLICE.search(generate_source) and patch_vllm_generation_method(
                "generate",
                _unsloth_rank_count_process_slice,
                "_unsloth_rank_counts",
                "server_slice",
            ):
                logger.info("Unsloth: Patched trl VLLMGeneration.generate server slice")
        except Exception as e:
            logger.info(f"Unsloth: Could not patch the VLLMGeneration.generate server slice: {e}")

    # Also before install_generate_wrapper().
    if os.environ.get("UNSLOTH_VLLM_TP_LOCAL_OUTPUTS", "1") != "0":
        try:
            vllm_generation._unsloth_tp_rows_local_ok = _unsloth_tp_rows_local_ok
            if patch_vllm_generation_method(
                "generate",
                _unsloth_tp_local_outputs,
                "_unsloth_local_tp_outputs",
                "local_tp_outputs",
            ):
                logger.info(
                    "Unsloth: Patched trl VLLMGeneration.generate tensor parallel output slice"
                )
        except Exception as e:
            logger.info(f"Unsloth: Kept TRL's tensor parallel output extraction: {e}")

    # A half-patched VLLMGeneration silently gives base-model rollouts, so restore all three if one fails.
    method_names = ("_init_vllm", "sync_weights", "generate")
    originals = {name: getattr(vllm_generation.VLLMGeneration, name, None) for name in method_names}
    try:
        init_patched = patch_vllm_generation_method(
            "_init_vllm",
            patch_init_vllm,
            "self.unsloth_fast_inference_lora = getattr(self.llm, 'shared_weights', False)",
            "init_vllm",
        )
        sync_patched = patch_vllm_generation_method(
            "sync_weights",
            patch_sync_weights,
            "if getattr(getattr(self, 'llm', None), 'shared_weights', False) or getattr(self, 'unsloth_fast_inference_lora', False):",
            "sync_weights",
        )
        generate_patched = install_generate_wrapper()
    except RuntimeError as e:
        for name, original in originals.items():
            if original is not None:
                setattr(vllm_generation.VLLMGeneration, name, original)
        logger.warning(str(e))
        return

    if init_patched:
        logger.info("Unsloth: Patched trl VLLMGeneration._init_vllm")
    if sync_patched:
        logger.info("Unsloth: Patched trl VLLMGeneration.sync_weights")
    if generate_patched:
        logger.info("Unsloth: Patched trl VLLMGeneration.generate")


RL_ADDITIONAL_FUNCTIONS["vllm_generation"].append(vllm_generation_init_patch)


# GKD chunked JSD: anything not reproduced exactly returns None and TRL's own compute_loss runs.
try:
    from unsloth_zoo.rl_replacements import distillation_chunked_jsd
except Exception:
    distillation_chunked_jsd = None
try:
    from unsloth_zoo.fused_losses.fused_linear import fused_linear_jsd as _unsloth_fused_linear_jsd
except Exception:
    _unsloth_fused_linear_jsd = None


def _unsloth_gkd_canonical(source):
    """Source without docstrings or comments, so checks survive reformatting; None if unparsable."""
    import ast as _ast
    import textwrap as _textwrap

    try:
        tree = _ast.parse(_textwrap.dedent(source))
    except Exception:
        return None
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, _ast.Expr)
                and isinstance(getattr(first, "value", None), _ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body = node.body[1:] or [_ast.Pass()]
    try:
        return _ast.unparse(tree)
    except Exception:
        return None


def _unsloth_gkd_layout(source):
    """Layout is prompt (TRL < 1.7) or shift (TRL >= 1.7); None for any compute_loss not reproduced exactly."""
    source = _unsloth_gkd_canonical(source)
    if source is None:
        return None
    call_args = "(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])"
    if len(re.findall(r"(?<![\w.])model" + re.escape(call_args), source)) != 1:
        return None
    if source.count("self.teacher_model" + call_args) != 1:
        return None
    if "return (loss, student_outputs) if return_outputs else loss" not in source:
        return None
    # A TRL that already scales by processes must not also get _unsloth_gkd_token_share's factor.
    if "num_processes" in source or "average_tokens_across_devices" in source:
        return None
    calls = re.findall(
        r"self\.generalized_jsd_loss\(student_logits=shifted_student_logits, "
        r"teacher_logits=shifted_teacher_logits, labels=shifted_labels, beta=self\.beta"
        r"(, num_items_in_batch=num_items_in_batch)?\)",
        source,
    )
    if len(calls) != 1 or source.count("self.generalized_jsd_loss(") != 1:
        return None
    prompt_layout = (
        "prompt_lengths = inputs['prompts'].shape[1]",
        "shifted_student_logits = student_outputs.logits[:, prompt_lengths - 1:-1, :]",
        "shifted_teacher_logits = teacher_outputs.logits[:, prompt_lengths - 1:-1, :]",
        "shifted_labels = inputs['labels'][:, prompt_lengths:]",
    )
    shift_layout = (
        "shifted_student_logits = student_outputs.logits[:, :-1, :]",
        "shifted_teacher_logits = teacher_outputs.logits[:, :-1, :]",
        "shifted_labels = inputs['labels'][:, 1:]",
    )
    is_prompt = all(x in source for x in prompt_layout)
    is_shift = all(x in source for x in shift_layout)
    if is_prompt == is_shift:
        return None
    return {"shift": "prompt" if is_prompt else "shift", "num_items_in_batch": bool(calls[0])}


def _unsloth_global_module_hooks():
    # torch's register_module_*_hook globals apply to every module, the head included.
    from torch.nn.modules import module as _module
    return bool(
        getattr(_module, "_global_forward_hooks", None)
        or getattr(_module, "_global_forward_pre_hooks", None)
        or getattr(_module, "_global_backward_hooks", None)
        or getattr(_module, "_global_backward_pre_hooks", None)
    )


def _unsloth_fsdp2_own_hook(hook):
    """FSDP2's own head hooks can be skipped: chunked losses gather the head first, the root reduces its gradient."""
    hook = getattr(hook, "func", hook)
    module = getattr(hook, "__module__", None) or ""
    return module.startswith(("torch.distributed.fsdp.", "torch.distributed._composable.fsdp."))


def _unsloth_gkd_head_hooks(head):
    # TRL's activation_offloading hooks on lm_head only pause offloading, so skipping them is safe.
    forward = (*head._forward_hooks.values(), *head._forward_pre_hooks.values())
    return bool(
        any(
            getattr(hook, "__module__", None) != "trl.models.activation_offloading"
            and not _unsloth_fsdp2_own_hook(hook)
            for hook in forward
        )
        or head._backward_hooks
        or getattr(head, "_backward_pre_hooks", None)
    )


def _unsloth_gkd_dense_head(model):
    """The plain dense [vocab, hidden] output head, else None; bnb heads subclass nn.Linear but hold packed weights."""
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    if not callable(get_output_embeddings):
        return None
    # UNSLOTH_FSDP2_SHARD_REF: a held reference / teacher root keeps a DTensor head until gathered.
    if getattr(model, "_unsloth_ref_hold_root", 0) and hasattr(model, "unshard"):
        model.unshard()
    try:
        head = get_output_embeddings()
    except Exception:
        return None
    _force_base = bool(getattr(model, "_unsloth_adapter_off_teacher", False))

    def _unwrap_saved(mod):
        saved = getattr(mod, "modules_to_save", None)
        orig = getattr(mod, "original_module", None)
        if not isinstance(saved, torch.nn.ModuleDict) or not isinstance(orig, torch.nn.Module):
            return mod
        if (
            hasattr(mod, "_hf_hook")
            or "forward" in vars(mod)
            or mod._forward_hooks
            or mod._forward_pre_hooks
            or mod._backward_hooks
            or getattr(mod, "_backward_pre_hooks", None)
        ):
            return None
        if _force_base or getattr(mod, "disable_adapters", False):
            return orig
        active = getattr(mod, "active_adapters", None)
        if active is None:
            active = getattr(mod, "active_adapter", ())
        if isinstance(active, str):
            active = (active,)
        active = list(active or ())
        names = getattr(mod, "_adapters", None)
        names = saved if names is None else names
        # PEFT runs original_module unless every active adapter has a saved copy, then copy [0].
        if not active or any(name not in names or name not in saved for name in active):
            return orig
        return saved[active[0]] if len(active) == 1 else None

    head = _unwrap_saved(head)
    if head is None:
        return None
    head_bases = type(head).__bases__
    # FSDP2 turns a head sharded as its own unit into FSDP<cls>(FSDPModule, cls).
    if type(head) is not torch.nn.Linear and not (
        len(head_bases) == 2
        and head_bases[0].__name__ == "FSDPModule"
        and head_bases[1] is torch.nn.Linear
    ):
        return None
    # An lm_head that is not the output embeddings runs before them (ModernBERT decoder, RoBERTa-style heads).
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, torch.nn.Module):
        lm_head = _unwrap_saved(lm_head)
        if lm_head is not head:
            return None
    weight = getattr(head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or weight.numel() == 0:
        return None
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return None
    if type(weight) not in (torch.Tensor, torch.nn.Parameter):
        return None
    bias = getattr(head, "bias", None)
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != weight.shape[0]):
        return None
    if weight.is_meta or (bias is not None and bias.is_meta):
        return None
    # Inlined, not a helper call: generated trainers embed this source and may lack the helper.
    _config = getattr(model, "config", None)
    for _holder in (_config, getattr(_config, "text_config", None)):
        _unpadded = getattr(_holder, "unpadded_vocab_size", None)
        if type(_unpadded) is int and 0 < _unpadded < weight.shape[0]:
            return None
    return head


def _unsloth_gkd_logit_transforms(model):
    """(scale, softcap) exactly as the model's own forward applies them to its logits."""
    model_config = _unsloth_get_model_config(model)
    if detect_logit_transforms is not None:
        _transforms = detect_logit_transforms(model_config)
        logit_softcapping = _transforms["logit_softcapping"]
        logit_scale_multiply = _transforms["logit_scale_multiply"]
        logit_scale_divide = _transforms["logit_scale_divide"]
    else:
        logit_softcapping = _unsloth_get_final_logit_softcapping(model)
        logit_scale_multiply, logit_scale_divide = _unsloth_resolve_logit_scales(model_config)
    scale = 1.0
    if logit_scale_multiply:
        scale = scale * float(logit_scale_multiply)
    if logit_scale_divide:
        scale = scale / float(logit_scale_divide)
    return scale, float(logit_softcapping or 0.0)


def _unsloth_gkd_project(hidden_states, head, scale, softcap):
    """Full logits from hidden states, for when only one of the two forwards honoured the flag."""
    hidden_states = hidden_states.to(device = head.weight.device, dtype = head.weight.dtype)
    logits = torch.nn.functional.linear(hidden_states, head.weight, head.bias)
    if scale != 1.0:
        logits = logits * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def _unsloth_gkd_jsd_supported(trainer_class):
    """True only when generalized_jsd_loss is one of TRL's own, unchanged; overrides keep the dense loss."""
    cache = trainer_class.__dict__.get("_unsloth_gkd_jsd_supported_cache", None)
    if cache is not None:
        return cache
    required = (
        "student_logits = student_logits / temperature",
        "teacher_logits = teacher_logits / temperature",
        "student_log_probs = F.log_softmax(student_logits, dim=-1)",
        "teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)",
        "if beta == 0:",
        "jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction='none', log_target=True)",
        "elif beta == 1:",
        "jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction='none', log_target=True)",
        "kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction='none', log_target=True)",
        "kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction='none', log_target=True)",
        "jsd = beta * kl_teacher + (1 - beta) * kl_student",
        "mask = labels != -100",
        "jsd = jsd[mask]",
        "if reduction == 'batchmean':",
    )
    known = set(required) | {
        "@staticmethod",
        # TRL 1.21; our loss scores in float32 too.
        "student_logits = student_logits.float()",
        "teacher_logits = teacher_logits.float()",
        "def generalized_jsd_loss(student_logits, teacher_logits, labels=None, beta=0.5, temperature=1.0, reduction='batchmean'):",
        "def generalized_jsd_loss(student_logits, teacher_logits, labels=None, beta=0.5, temperature=1.0, reduction='batchmean', num_items_in_batch=None):",
        "else:",
        "if labels is not None:",
        "beta = torch.tensor(beta, dtype=student_log_probs.dtype)",
        "beta = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)",
        "mixture_log_probs = torch.logsumexp(torch.stack([student_log_probs + torch.log(1 - beta), teacher_log_probs + torch.log(beta)]), dim=0)",
        "mixture_log_probs = torch.logsumexp(torch.stack([student_log_probs + torch.log1p(-beta), teacher_log_probs + torch.log(beta)]), dim=0)",
        "if num_items_in_batch is not None:",
        "jsd_sum = jsd.sum()",
        "if isinstance(num_items_in_batch, torch.Tensor):",
        "num_items_in_batch = num_items_in_batch.to(jsd_sum.device)",
        "return jsd_sum / num_items_in_batch",
        "return jsd.sum() / mask.sum() if labels is not None else jsd.sum() / (jsd.size(0) * jsd.size(1))",
        "return jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)",
        "denom = mask.sum().clamp_min(1) if labels is not None else max(jsd.size(0), 1)",
        "return jsd.sum() / denom",
        "elif reduction == 'sum':",
        "return jsd.sum()",
        "elif reduction == 'mean':",
        "return jsd.mean()",
        "return jsd",
    }
    ok = False
    try:
        source = _unsloth_gkd_canonical(inspect.getsource(trainer_class.generalized_jsd_loss))
        lines = [line.strip() for line in source.splitlines() if line.strip()]
        signature = next((line for line in lines if line.startswith("def ")), "")
        ok = (
            all(line in known for line in lines)
            and all(line in lines for line in required)
            # a num_items_in_batch parameter must come with its reduction, and vice versa
            and (
                ("num_items_in_batch=None" in signature)
                == ("return jsd_sum / num_items_in_batch" in lines)
            )
        )
    except Exception:
        ok = False
    try:
        setattr(trainer_class, "_unsloth_gkd_jsd_supported_cache", ok)
    except Exception:
        pass
    return ok


def _unsloth_gkd_note_fallback(trainer, reason):
    try:
        fallbacks = trainer.__dict__.setdefault("_unsloth_gkd_chunked_fallbacks", {})
    except Exception:
        return None
    if reason not in fallbacks:
        try:
            from unsloth_zoo.log import logger as _gkd_logger
            _gkd_logger.info(
                f"Unsloth: GKD chunked JSD not used ({reason}); using TRL's dense loss."
            )
        except Exception:
            pass
    fallbacks[reason] = fallbacks.get(reason, 0) + 1
    return None


def _unsloth_gkd_chunk_size(vocab_size):
    """Rows per chunk: UNSLOTH_GKD_CHUNK_SIZE when set, else about 2**26 logits, bounded to [64, 1024]."""
    requested = os.environ.get("UNSLOTH_GKD_CHUNK_SIZE", "")
    if requested.strip().isdigit() and int(requested) > 0:
        return int(requested)
    rows = (1 << 26) // max(int(vocab_size), 1)
    return int(min(1024, max(64, 1 << (max(rows, 1).bit_length() - 1))))


def _unsloth_gkd_right_align(
    inputs,
    layout,
    liger = False,
):
    """Roll left-padded rows to column 0: Unsloth's training forward drops the 2D mask (#11885)."""
    try:
        attention_mask = inputs["attention_mask"]
        left_pad = (attention_mask.cumsum(dim = 1) == 0).sum(dim = 1, keepdim = True)
    except Exception:
        return inputs
    if not bool(left_pad.any()):
        return inputs
    aligned = dict(inputs)
    labels = inputs["labels"]
    if layout["shift"] == "prompt" and not liger:  # TRL's Liger branch scores every label
        labels = labels.clone()
        labels[:, : inputs["prompts"].shape[1]] = -100
        aligned["prompts"] = inputs["prompts"][:, :1]
    width = attention_mask.shape[1]
    index = (torch.arange(width, device = attention_mask.device).unsqueeze(0) + left_pad) % width
    for key, value in (
        ("input_ids", inputs["input_ids"]),
        ("attention_mask", attention_mask),
        ("labels", labels),
    ):
        aligned[key] = value.gather(1, index)
    return aligned


def _unsloth_gkd_jsd_counts(self, device):
    counts = self.__dict__.get("_unsloth_gkd_jsd_counts_cache", None)
    if counts is None:
        logits = torch.eye(2, 1024, device = device).unsqueeze(0)
        labels = torch.zeros((1, 2), dtype = torch.long, device = device)
        try:
            one, two = (
                self.generalized_jsd_loss(
                    student_logits = logits,
                    teacher_logits = logits.flip(-1),
                    labels = labels,
                    beta = self.beta,
                    num_items_in_batch = torch.tensor(items, device = device),
                )
                for items in (1, 2)
            )
            counts = bool(one != 0) and bool(torch.isclose(one, 2 * two))
        except Exception:
            counts = False
        self._unsloth_gkd_jsd_counts_cache = counts
    return counts


def _unsloth_gkd_token_share(self, inputs, num_items_in_batch, layout):
    """Factor for a GKD loss when tokens are counted: TRL skips Trainer.compute_loss, which would apply it."""
    labels = inputs["labels"] if "labels" in inputs else None
    if labels is None or num_items_in_batch is None or getattr(self.args, "n_gpu", 1) > 1:
        return inputs, None
    processes = 1
    if getattr(self.args, "average_tokens_across_devices", False):
        from unsloth.models._utils import counted_processes
        processes = counted_processes(self)
    if layout["num_items_in_batch"]:
        if processes == 1 or not (
            getattr(self, "use_liger_gkd_loss", False)
            or _unsloth_gkd_jsd_supported(type(self))
            or _unsloth_gkd_jsd_counts(self, labels.device)
        ):
            return inputs, None
        return inputs, torch.tensor(float(processes))
    if (
        not getattr(self, "model_accepts_loss_kwargs", False)
        or not _unsloth_gkd_jsd_supported(type(self))
        or bool((labels[:, 0] != -100).any())  # a collator that leaves the prompts in the labels
    ):
        return inputs, None
    if layout["shift"] == "prompt" and labels.shape[0] > 1:
        # TRL cuts every row at the longest prompt and loses the first answer tokens of the others.
        inputs = dict(inputs, prompts = inputs["input_ids"][:, :1])
    share = (labels[:, 1:] != -100).sum() / torch.as_tensor(
        num_items_in_batch, device = labels.device
    ).clamp_min(1)
    return inputs, share * processes


def _unsloth_no_kv_cache_kwargs(model, model_kwargs = None):
    if model_kwargs is not None and "use_cache" in model_kwargs:
        return {}
    # On transformers 4.x, Gemma 3n/4 KV-shared layers read K/V from the cache; without it they recompute K/V.
    config = getattr(getattr(model, "module", model), "config", None)
    for c in (config, getattr(config, "text_config", None)):
        if getattr(c, "num_kv_shared_layers", None):
            return {}
    try:
        from unsloth.models._utils import _forward_takes_use_cache
    except Exception:
        return {}
    try:
        return {"use_cache": False} if _forward_takes_use_cache(model) else {}
    except Exception:
        return {}


def _unsloth_gkd_chunked_loss(self, model, inputs, num_items_in_batch, layout):
    """TRL's GKD loss without either full logits tensor, or None to run TRL's own compute_loss."""
    if layout is None:
        return None
    if distillation_chunked_jsd is None and _unsloth_fused_linear_jsd is None:
        return _unsloth_gkd_note_fallback(self, "unsloth_zoo has no distillation_chunked_jsd")
    if os.environ.get("UNSLOTH_GKD_CHUNKED", "1").lower() in ("0", "false", "no", "off"):
        return _unsloth_gkd_note_fallback(self, "UNSLOTH_GKD_CHUNKED=0")
    if os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        return _unsloth_gkd_note_fallback(self, "UNSLOTH_FUSED_LINEAR=0")
    use_fused = _unsloth_fused_linear_jsd is not None
    if getattr(self, "use_liger_gkd_loss", False):
        return _unsloth_gkd_note_fallback(self, "use_liger_gkd_loss")
    jsd_kwargs = {}
    scaler = getattr(self.accelerator, "scaler", None)
    if scaler is not None and scaler.is_enabled() and not use_fused:
        if "scaler" not in inspect.signature(distillation_chunked_jsd).parameters:
            return _unsloth_gkd_note_fallback(self, "unsloth_zoo JSD has no GradScaler support")
        jsd_kwargs["scaler"] = scaler
    try:
        missing = any(k not in inputs for k in ("input_ids", "attention_mask", "labels"))
    except Exception:
        missing = True
    if missing:
        return _unsloth_gkd_note_fallback(self, "inputs")
    if layout["shift"] == "prompt" and "prompts" not in inputs:
        return _unsloth_gkd_note_fallback(self, "inputs")
    teacher_model = getattr(self, "teacher_model", None)
    if teacher_model is None:
        return _unsloth_gkd_note_fallback(self, "no teacher_model")
    if not _unsloth_gkd_jsd_supported(type(self)):
        return _unsloth_gkd_note_fallback(self, "generalized_jsd_loss is not TRL's")
    try:
        unwrapped_student = self.accelerator.unwrap_model(model)
        unwrapped_teacher = self.accelerator.unwrap_model(teacher_model)
    except Exception:
        return _unsloth_gkd_note_fallback(self, "unwrap_model")
    if getattr(self, "is_fsdp_enabled", False) or getattr(self, "is_deepspeed_enabled", False):
        # accelerate FSDP2: gather each root (and head unit) now; FSDP1 / DeepSpeed keep TRL's loss.
        try:
            from unsloth.models.fsdp2 import fsdp2_gather_output_head
        except Exception:
            fsdp2_gather_output_head = None
        if fsdp2_gather_output_head is None or not all(
            fsdp2_gather_output_head(self, m) for m in (model, teacher_model)
        ):
            return _unsloth_gkd_note_fallback(self, "FSDP / DeepSpeed")
    # UNSLOTH_FSDP2_SHARD_REF: a sharded teacher's head is a DTensor until its root is gathered.
    try:
        from unsloth.models.fsdp2_native import native_fsdp2_gather_frozen_root
    except Exception:
        native_fsdp2_gather_frozen_root = None
    if native_fsdp2_gather_frozen_root is not None:
        native_fsdp2_gather_frozen_root(unwrapped_teacher)
    student_head = _unsloth_gkd_dense_head(unwrapped_student)
    teacher_head = _unsloth_gkd_dense_head(unwrapped_teacher)
    if student_head is None or teacher_head is None:
        return _unsloth_gkd_note_fallback(self, "output head is not a dense nn.Linear")
    if student_head.weight.shape[0] != teacher_head.weight.shape[0]:
        return _unsloth_gkd_note_fallback(self, "vocab mismatch")
    # The JSD bypasses head calls, so head / global hooks would not fire; accelerate's _hf_hook is fine.
    if _unsloth_global_module_hooks() or any(
        _unsloth_gkd_head_hooks(head) for head in (student_head, teacher_head)
    ):
        return _unsloth_gkd_note_fallback(self, "output head has forward / backward hooks")
    # MiniCPM3 divides hidden states by logits_scaling before lm_head; hidden_states[-1] may predate it.
    for unwrapped in (unwrapped_student, unwrapped_teacher):
        for config in _unsloth_text_configs(_unsloth_get_model_config(unwrapped)):
            if getattr(config, "model_type", None) == "minicpm3":
                return _unsloth_gkd_note_fallback(
                    self, "minicpm3 scales hidden states before the head"
                )
    # DDP(find_unused_parameters=True) marks a head skipped in forward as unused, then its grad hook fires twice.
    if getattr(model, "find_unused_parameters", False) and any(
        p is not None and p.requires_grad for p in (student_head.weight, student_head.bias)
    ):
        return _unsloth_gkd_note_fallback(self, "DDP find_unused_parameters with a trainable head")

    prior_hidden_states = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        student_outputs = model(
            input_ids = inputs["input_ids"],
            attention_mask = inputs["attention_mask"],
            **_unsloth_no_kv_cache_kwargs(model),
        )
        teacher_model.eval()
        with torch.no_grad():
            teacher_outputs = teacher_model(
                input_ids = inputs["input_ids"],
                attention_mask = inputs["attention_mask"],
                **_unsloth_no_kv_cache_kwargs(teacher_model),
            )
    finally:
        if prior_hidden_states is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior_hidden_states

    student_states = student_outputs.logits
    teacher_states = teacher_outputs.logits
    if layout["shift"] == "prompt":
        prompt_lengths = inputs["prompts"].shape[1]
        student_states = student_states[:, prompt_lengths - 1 : -1, :]
        teacher_states = teacher_states[:, prompt_lengths - 1 : -1, :]
        shifted_labels = inputs["labels"][:, prompt_lengths:]
    else:
        student_states = student_states[:, :-1, :]
        teacher_states = teacher_states[:, :-1, :]
        shifted_labels = inputs["labels"][:, 1:]

    student_scale, student_softcap = _unsloth_gkd_logit_transforms(unwrapped_student)
    teacher_scale, teacher_softcap = _unsloth_gkd_logit_transforms(unwrapped_teacher)
    items = num_items_in_batch if layout["num_items_in_batch"] else None

    student_hidden = _unsloth_grpo_returns_hidden_states(
        unwrapped_student, student_states, student_head.weight
    )
    teacher_hidden = _unsloth_grpo_returns_hidden_states(
        unwrapped_teacher, teacher_states, teacher_head.weight
    )
    if not (student_hidden and teacher_hidden):
        if student_hidden:
            student_states = _unsloth_gkd_project(
                student_states, student_head, student_scale, student_softcap
            )
        if teacher_hidden:
            with torch.no_grad():
                teacher_states = _unsloth_gkd_project(
                    teacher_states, teacher_head, teacher_scale, teacher_softcap
                )
        _unsloth_gkd_note_fallback(self, "a forward returned logits, not hidden states")
        # TRL's dense path expects both logits on the labels' device.
        student_states = student_states.to(shifted_labels.device)
        teacher_states = teacher_states.to(shifted_labels.device)
        extra = {}
        if layout["num_items_in_batch"]:
            extra["num_items_in_batch"] = num_items_in_batch
        return self.generalized_jsd_loss(
            student_logits = student_states,
            teacher_logits = teacher_states,
            labels = shifted_labels,
            beta = self.beta,
            **extra,
        )

    # A dispatched model can return hidden states off its head's device.
    student_states = student_states.to(student_head.weight.device)
    teacher_states = teacher_states.to(teacher_head.weight.device)
    if use_fused:
        # The student gradient is taken in forward, one row chunk at a time.
        rows = os.environ.get("UNSLOTH_GKD_CHUNK_SIZE", "")
        loss = _unsloth_fused_linear_jsd(
            student_states,
            student_head.weight,
            teacher_states.detach(),
            teacher_head.weight.detach(),
            labels = shifted_labels,
            beta = float(self.beta),
            # TRL passes no temperature to generalized_jsd_loss; GKDConfig.temperature is for sampling.
            temperature = 1.0,
            student_bias = student_head.bias,
            teacher_bias = None if teacher_head.bias is None else teacher_head.bias.detach(),
            student_logit_scale = student_scale,
            student_logit_softcapping = student_softcap,
            teacher_logit_scale = teacher_scale,
            teacher_logit_softcapping = teacher_softcap,
            num_items_in_batch = items,
            scaling = scaler.get_scale() if scaler is not None and scaler.is_enabled() else None,
            rows_per_chunk = int(rows) if rows.strip().isdigit() else None,
        )
        if not torch.compiler.is_compiling():
            try:
                self._unsloth_gkd_chunked_calls = getattr(self, "_unsloth_gkd_chunked_calls", 0) + 1
                self._unsloth_gkd_fused_calls = getattr(self, "_unsloth_gkd_fused_calls", 0) + 1
            except Exception:
                pass
        # The head may sit on another GPU (dispatched student); the Trainer accumulates on the input device.
        return loss.to(inputs["input_ids"].device)
    loss, _entropy_sum, _n_valid = distillation_chunked_jsd(
        student_states,
        teacher_states.detach(),
        student_head.weight,
        teacher_head.weight.detach(),
        shifted_labels != -100,
        beta = float(self.beta),
        chunk_size = _unsloth_gkd_chunk_size(student_head.weight.shape[0]),
        num_items_in_batch = items,
        student_lm_head_bias = student_head.bias,
        teacher_lm_head_bias = None if teacher_head.bias is None else teacher_head.bias.detach(),
        student_logit_scale = student_scale,
        teacher_logit_scale = teacher_scale,
        student_final_logit_softcapping = student_softcap,
        teacher_final_logit_softcapping = teacher_softcap,
        # TRL passes no temperature to generalized_jsd_loss; GKDConfig.temperature is for sampling.
        temperature = 1.0,
        **jsd_kwargs,
    )
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_gkd_chunked_calls = getattr(self, "_unsloth_gkd_chunked_calls", 0) + 1
        except Exception:
            pass
    return loss.to(inputs["input_ids"].device)


def _unsloth_prepare_frozen_teacher(accelerator, teacher, **placement):
    """prepare_model, but keeps a frozen teacher on another GPU if it fits (UNSLOTH_KD_TEACHER_PLACEMENT=0: off)."""
    default = lambda: accelerator.prepare_model(teacher, evaluation_mode = True, **placement)
    if getattr(teacher, "_unsloth_adapter_off_teacher", False):
        # teacher_model = "base" is the student itself with the adapter off: nothing to place or wrap.
        return teacher
    try:
        from accelerate.utils import DistributedType

        if (
            os.environ.get("UNSLOTH_KD_TEACHER_PLACEMENT", "1") == "0"
            or not isinstance(teacher, torch.nn.Module)
            or accelerator.distributed_type != DistributedType.NO
            or accelerator.device.type != "cuda"
            or getattr(teacher, "_is_accelerate_prepared", False)
        ):
            return default()
        params = list(teacher.parameters())
        if (
            len(params) == 0
            or any(p.requires_grad for p in params)
            or any(p.device.type != "cuda" for p in params)
        ):
            return default()
        # Buffers may sit on CPU by design (Unsloth's rotary inv_freq); those stay where they are.
        tensors = params + [b for b in teacher.buffers() if b.device.type == "cuda"]
        train = accelerator.device.index
        train = torch.cuda.current_device() if train is None else train
        on_device = {}
        for t in tensors:
            on_device[t.device.index] = on_device.get(t.device.index, 0) + t.nbytes
        if on_device.get(train, 0) > 0 and torch.cuda.device_count() > 1:

            def free_total(d):
                # NVML first: mem_get_info would open a CUDA context on every probed card.
                try:
                    total = torch.cuda.get_device_properties(d).total_memory
                    return total - torch.cuda.device_memory_used(d), total
                except Exception:
                    return torch.cuda.mem_get_info(d)

            free = {d: free_total(d) for d in range(torch.cuda.device_count()) if d != train}
            target = max(free, key = lambda d: free[d][0])
            available, total = free[target]
            need = sum(n for d, n in on_device.items() if d != target)
            if available - need >= max(2**30, total // 10):
                from accelerate.hooks import (
                    AlignDevicesHook,
                    add_hook_to_module,
                    remove_hook_from_module,
                )

                remove_hook_from_module(teacher, recurse = True)
                device = torch.device("cuda", target)
                teacher._apply(lambda t: t.to(device) if t.device.type == "cuda" else t)
                skip_keys = getattr(teacher, "_skip_keys_device_placement", None)
                add_hook_to_module(
                    teacher,
                    AlignDevicesHook(
                        execution_device = target, io_same_device = True, skip_keys = skip_keys
                    ),
                )
                teacher.hf_device_map = {"": target}
                try:
                    from unsloth_zoo.patching_utils import verify_and_set_device
                    for module in teacher.modules():
                        if "_per_layer_device_index" in module.__dict__:
                            verify_and_set_device(module)
                except Exception:
                    pass
                torch.cuda.empty_cache()
                on_device = {target: sum(on_device.values())}
                print(
                    f"Unsloth: moved the frozen teacher ({need / 2**30:.2f} GiB) to cuda:{target}, "
                    f"off the training card cuda:{train}."
                )
        if train in on_device:
            return default()
        # accelerate's 4/8-bit device check reads hf_device_map, so hide it for the call.
        if getattr(teacher, "_hf_hook", None) is None:
            from accelerate.hooks import AlignDevicesHook, add_hook_to_module
            add_hook_to_module(
                teacher,
                AlignDevicesHook(
                    execution_device = next(iter(on_device)),
                    io_same_device = True,
                    skip_keys = getattr(teacher, "_skip_keys_device_placement", None),
                ),
            )
        hidden = [
            (m, m.__dict__.pop("hf_device_map"))
            for m in teacher.modules()
            if "hf_device_map" in m.__dict__
        ]
        try:
            prepared = accelerator.prepare_model(
                teacher, device_placement = False, evaluation_mode = True
            )
        finally:
            for m, device_map in hidden:
                m.hf_device_map = device_map
        prepared._unsloth_teacher_devices = sorted(on_device)
        return prepared
    except Exception as e:
        print(f"Unsloth: frozen teacher placement skipped ({e}).")
        return default()


def gkd_trainer_prepare_teacher(function_name, function):
    if function_name != "__init__":
        return function
    # TRL 1.21 adds device_placement = True.
    return re.sub(
        r"self\.accelerator\.prepare_model\(\s*teacher_model\s*,\s*evaluation_mode\s*=\s*True"
        r"((?:\s*,\s*device_placement\s*=\s*True)?)\s*\)",
        r"_unsloth_prepare_frozen_teacher(self.accelerator, teacher_model\1)",
        function,
    )


RL_FUNCTIONS["gkd_trainer"].append(gkd_trainer_prepare_teacher)


def _unsloth_teacher_head_beside_student(trainer, teacher_head, student_head):
    device = student_head.weight.device
    weight = teacher_head.weight
    # Offloaded weights are on meta: TRL's own error names that better than a failed copy.
    if weight.device == device or weight.is_meta or student_head.weight.is_meta:
        return teacher_head
    copies = trainer.__dict__.setdefault("_unsloth_teacher_head_copies", {})
    if teacher_head not in copies:
        from types import SimpleNamespace

        bias = getattr(teacher_head, "bias", None)
        print(
            f"Unsloth: the teacher ends on {weight.device}, so its output head "
            f"({weight.nbytes / 2**30:.2f} GiB) is copied to the student's {device}."
        )
        copies[teacher_head] = SimpleNamespace(
            weight = weight.detach().to(device),
            bias = None if bias is None else bias.detach().to(device),
        )
    return copies[teacher_head]


def distillation_trainer_teacher_on_other_card(function_name, function):
    # device_map = "auto" (TRL's default for a teacher given by name) spreads the teacher over all visible cards.
    head = r"\n([ \t]*)teacher_lm_head = unwrapped_teacher\.get_output_embeddings\(\)[^\n]*\n"
    heads = list(re.finditer(head, function))
    if len(heads) != 1 or "student_lm_head = " not in function[: heads[0].start(1)]:
        return function
    aligned = re.compile(r"\n([ \t]*)with align_module_device\(teacher_lm_head\):[^\n]*\n").search(
        function, heads[0].end() - 1
    )
    found = aligned or heads[0]
    indent = found.group(1) + ("    " if aligned else "")
    lines = f"{indent}teacher_lm_head = _unsloth_teacher_head_beside_student(self, teacher_lm_head, student_lm_head)\n"
    if "teacher_hidden_states.to(teacher_lm_head.weight.device)" not in function:
        lines += f"{indent}teacher_hidden_states = teacher_hidden_states.to(teacher_lm_head.weight.device)\n"
    return function[: found.end()] + lines + function[found.end() :]


RL_FUNCTIONS["distillation_trainer"].append(distillation_trainer_teacher_on_other_card)
RL_PRE_ITEMS["distillation_trainer"].append(inspect.getsource(_unsloth_teacher_head_beside_student))


def gkd_trainer_compute_loss(function_name, function):
    """Route the generated compute_loss through the chunked loss, keeping TRL's body as the fallback."""
    if function_name != "compute_loss" or "_unsloth_trl_compute_loss" in function:
        return function
    layout = _unsloth_gkd_layout(function)
    if layout is None or (distillation_chunked_jsd is None and _unsloth_fused_linear_jsd is None):
        return function
    renamed, n = re.subn(
        r"\bdef compute_loss\(", "def _unsloth_trl_compute_loss(", function, count = 1
    )
    if n != 1:
        return function
    indent = re.search(r"^([ \t]*)def compute_loss\(", function, flags = re.MULTILINE).group(1)
    wrapper = textwrap.indent(
        "def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):\n"
        "    # Unsloth: chunked generalized JSD over hidden states; TRL's own loss below is the fallback.\n"
        f"    layout = {layout!r}\n"
        "    if return_outputs:\n"
        "        share = None\n"
        "        if layout['num_items_in_batch']:\n"
        "            share = _unsloth_gkd_token_share(self, inputs, num_items_in_batch, layout)[1]\n"
        "        if share is not None and not torch.is_grad_enabled():\n"
        "            # evaluate() averages the ranks' losses: each returns the mean of its own batch.\n"
        "            share = num_items_in_batch = None\n"
        "        loss, outputs = self._unsloth_trl_compute_loss(\n"
        "            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch,\n"
        "        )\n"
        "        return (loss if share is None else loss * share.to(loss.device)), outputs\n"
        "    inputs, share = _unsloth_gkd_token_share(self, inputs, num_items_in_batch, layout)\n"
        "    inputs = _unsloth_gkd_right_align(inputs, layout, getattr(self, 'use_liger_gkd_loss', False))\n"
        "    loss = _unsloth_gkd_chunked_loss(self, model, inputs, num_items_in_batch, layout)\n"
        "    if loss is None:\n"
        "        loss = self._unsloth_trl_compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)\n"
        "    return loss if share is None else loss * share.to(loss.device)\n",
        indent,
    )
    return wrapper + "\n" + renamed


RL_FUNCTIONS["gkd_trainer"].append(gkd_trainer_compute_loss)
for _gkd_item in (
    _unsloth_get_model_config,
    _unsloth_text_configs,
    _unsloth_get_final_logit_softcapping,
    _unsloth_resolve_logit_scales,
    _unsloth_grpo_returns_hidden_states,
    _unsloth_forward_returns_hidden_states,
    _unsloth_grpo_hidden_states_signal,
    _unsloth_gkd_canonical,
    _unsloth_gkd_jsd_supported,
    _unsloth_gkd_note_fallback,
    _unsloth_gkd_dense_head,
    _unsloth_gkd_head_hooks,
    _unsloth_global_module_hooks,
    _unsloth_fsdp2_own_hook,
    _unsloth_gkd_logit_transforms,
    _unsloth_gkd_project,
    _unsloth_gkd_chunk_size,
    _unsloth_gkd_right_align,
    _unsloth_gkd_jsd_counts,
    _unsloth_gkd_token_share,
    _unsloth_no_kv_cache_kwargs,
    _unsloth_gkd_chunked_loss,
    _unsloth_prepare_frozen_teacher,
):
    RL_PRE_ITEMS["gkd_trainer"].append(inspect.getsource(_gkd_item))
RL_PRE_ITEMS["gkd_trainer"].append(
    "import re\n"
    "import inspect\n"
    "try:\n"
    "    from unsloth_zoo.device_map_planner import detect_logit_transforms\n"
    "except Exception:\n"
    "    detect_logit_transforms = None\n"
    "try:\n"
    "    from unsloth_zoo.rl_replacements import distillation_chunked_jsd\n"
    "except Exception:\n"
    "    distillation_chunked_jsd = None\n"
    "try:\n"
    "    from unsloth_zoo.fused_losses.fused_linear import fused_linear_jsd as _unsloth_fused_linear_jsd\n"
    "except Exception:\n"
    "    _unsloth_fused_linear_jsd = None\n"
)


def _unsloth_gold_share(self, inputs, num_items_in_batch):
    """Factor for GOLD's mean loss of a micro-batch, which the Trainer adds up undivided once it counts tokens."""
    if (
        num_items_in_batch is None
        or not torch.is_grad_enabled()
        or getattr(self, "xtoken_loss_fn", None) is not None
        or "labels" not in inputs
        or getattr(self.args, "n_gpu", 1) > 1
    ):
        return None
    window = getattr(self, "_buffered_inputs", None)
    # Before TRL 1.0 each step writes its own answers, so nothing knows the total of the update in advance.
    unknown_total = not window and (self.lmbda > 0 or self.seq_kd)
    if unknown_total or (self.use_uld_loss and self.teacher_tokenizer is not None):
        return 1 / getattr(
            self, "current_gradient_accumulation_steps", self.args.gradient_accumulation_steps
        )
    count = lambda x: (x["labels"][:, 1:] != -100).sum()
    processes = self.accelerator.num_processes
    # TRL repeats each batch per step, so the Trainer's count is too high and does not know the student's answers.
    if window and all("labels" in x for x in window):
        cached = self.__dict__.get("_unsloth_gold_window")
        if cached is None or cached[0] is not window:
            total = sum(count(x) for x in window)
            if self.args.average_tokens_across_devices:
                total = self.accelerator.reduce(total, reduction = "sum")
            cached = self._unsloth_gold_window = (window, total)
        num_items_in_batch = cached[1]
    else:
        from unsloth.models._utils import counted_processes
        processes = counted_processes(self)
    share = count(inputs) / torch.as_tensor(
        num_items_in_batch, device = inputs["labels"].device
    ).clamp_min(1)
    return share * (processes if self.args.average_tokens_across_devices else 1)


def gold_trainer_compute_loss(function_name, function):
    if function_name != "compute_loss" or "_unsloth_trl_compute_loss" in function:
        return function
    renamed, n = re.subn(
        r"\bdef compute_loss\(", "def _unsloth_trl_compute_loss(", function, count = 1
    )
    if n != 1:
        return function
    # TRL < 1.7 cuts every row at the longest prompt: shorter prompts lose their first answer tokens.
    renamed = renamed.replace(
        'prompt_lengths = inputs["prompts"].shape[1]',
        'prompt_lengths = max(1, int((inputs["labels"] != -100).any(0).int().argmax()))',
    )
    indent = re.search(r"^([ \t]*)def compute_loss\(", function, flags = re.MULTILINE).group(1)
    wrapper = textwrap.indent(
        "def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):\n"
        "    share = _unsloth_gold_share(self, inputs, num_items_in_batch)\n"
        "    if share is None:\n"
        "        return self._unsloth_trl_compute_loss(model, inputs, return_outputs, num_items_in_batch)\n"
        "    result = self._unsloth_trl_compute_loss(model, inputs, return_outputs)\n"
        "    loss = result[0] if return_outputs else result\n"
        "    loss = loss * (share.to(loss.device) if torch.is_tensor(share) else share)\n"
        "    return (loss, result[1]) if return_outputs else loss\n",
        indent,
    )
    return wrapper + "\n" + renamed


def gold_trainer_on_policy_labels(function_name, function):
    """TRL < 1.0 counts a left-padded prompt without its padding: a short prompt's tokens become labels."""
    if (
        function_name != "generate_on_policy_outputs"
        or "prompt_lengths = prompt_mask.sum(dim=1)" not in function
    ):
        return function
    return re.sub(
        r"^([ \t]*)new_input_ids = generated_tokens\n",
        r"\1if not self.use_transformers_paged:\n"
        r'\1    prompt_lengths = torch.full_like(prompt_lengths, inputs["prompts"].shape[1])\n'
        r"\g<0>",
        function,
        count = 1,
        flags = re.MULTILINE,
    )


RL_FUNCTIONS["gold_trainer"].append(gold_trainer_compute_loss)
RL_FUNCTIONS["gold_trainer"].append(gold_trainer_on_policy_labels)
RL_PRE_ITEMS["gold_trainer"].append(inspect.getsource(_unsloth_gold_share))


# ORPO / CPO: anything the chunked head does not reproduce exactly runs TRL's body.
try:
    from unsloth_zoo.fused_losses.chunked_logprob import unsloth_chunked_logprobs
except Exception:
    unsloth_chunked_logprobs = None
# Older unsloth_zoo lacks these and scores every row.
try:
    from unsloth_zoo.fused_losses.chunked_logprob import (
        unsloth_masked_logprobs as _unsloth_pref_masked_logprobs,
    )
    from unsloth_zoo.fused_losses.preference_loss import (
        linear_mean_logits as _unsloth_linear_mean_logits,
    )
except Exception:
    _unsloth_pref_masked_logprobs = _unsloth_linear_mean_logits = None


def _unsloth_stock_logps_hook(
    self,
    method,
    hooks = ("get_batch_logps",),
):
    """False when a subclass overrides one of hooks, which TRL's body would call with full logits."""

    def own(klass, name):
        # Tell Unsloth's wrappers by module: functools.wraps copies a marker attribute onto a user's override.
        function = vars(klass).get(name)
        while hasattr(function, "__wrapped__") and str(
            getattr(function, "__globals__", {}).get("__name__")
        ).startswith("unsloth."):
            function = function.__wrapped__
        return function

    owner = None  # the deepest one: a wrapper of the rewritten body may sit on the class a user monkeypatches
    for klass in type(self).__mro__:
        # The rewritten body calls a chunked or fused-pass helper; a subclass wrapping it via super() does not.
        names = getattr(getattr(own(klass, method), "__code__", None), "co_names", ())
        if any(
            name.startswith("_unsloth_") and ("chunked" in name or "fused_pass" in name)
            for name in names
        ):
            owner = klass
    if owner is None:
        return True
    for name in hooks:
        hook = next((own(k, name) for k in type(self).__mro__ if name in vars(k)), None)
        stock = next((own(k, name) for k in owner.__mro__ if name in vars(k)), None)
        if hook is not stock:
            return False
    return True


def _unsloth_pref_chunked_head(self, model):
    """The dense output head when this concatenated_forward can score from hidden states, else None."""
    if unsloth_chunked_logprobs is None or os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        return None
    if os.environ.get("UNSLOTH_PREFERENCE_CHUNKED", "1").lower() in ("0", "false", "no", "off"):
        return None
    if getattr(self, "is_encoder_decoder", False) or getattr(self, "aux_loss_enabled", False):
        return None
    # Listing the method itself rejects a subclass wrapping it: it would see stand-in logits.
    if not _unsloth_stock_logps_hook(
        self,
        "concatenated_forward",
        ("get_batch_logps", "get_batch_loss_metrics", "concatenated_forward"),
    ):
        return None
    # TRL <= 0.25 scores labels against label_pad_token_id but nn.CrossEntropyLoss always ignores -100.
    if getattr(self, "label_pad_token_id", -100) != -100:
        return None
    if getattr(self, "is_fsdp_enabled", False) or getattr(self, "is_deepspeed_enabled", False):
        # accelerate FSDP2: gather the root (and head unit) now; FSDP1 / DeepSpeed keep TRL's loss.
        try:
            from unsloth.models.fsdp2 import fsdp2_gather_output_head
        except Exception:
            return None
        if not fsdp2_gather_output_head(self, model):
            return None
    try:
        unwrapped = self.accelerator.unwrap_model(model)
    except Exception:
        return None
    head = _unsloth_gkd_dense_head(unwrapped)
    if head is None:
        return None
    # The kernel reads weight/bias directly, so hooks on the head would be bypassed.
    if (
        hasattr(head, "_hf_hook")
        or "forward" in vars(head)
        or any(
            not _unsloth_fsdp2_own_hook(hook)
            for hook in (*head._forward_hooks.values(), *head._forward_pre_hooks.values())
        )
        or head._backward_hooks
        or getattr(head, "_backward_pre_hooks", None)
        or _unsloth_global_module_hooks()
    ):
        return None
    # MiniCPM3 divides hidden states by logits_scaling before the head.
    for config in _unsloth_text_configs(_unsloth_get_model_config(unwrapped)):
        if getattr(config, "model_type", None) == "minicpm3":
            return None
    # DDP(find_unused_parameters=True) marks a head skipped in forward as unused, then its grad hook fires twice.
    if getattr(model, "find_unused_parameters", False) and any(
        p is not None and p.requires_grad for p in (head.weight, head.bias)
    ):
        return None
    return head


def _unsloth_pref_logit_transforms(model):
    """(multiply, divide, softcap) for the chunked kernel; 0.0 means off."""
    scale, softcap = _unsloth_gkd_logit_transforms(model)
    return (0.0 if scale == 1.0 else scale), 0.0, softcap


def _unsloth_pref_chunked_forward(self, model, head, concatenated_batch, len_chosen, states, kind):
    """(outputs, all_logits): TRL's return tuple, or None with real logits for TRL's own body."""
    unwrapped = self.accelerator.unwrap_model(model)
    multiply, divide, softcap = _unsloth_pref_logit_transforms(unwrapped)
    if not _unsloth_pref_returns_hidden_states(unwrapped, states, head.weight):
        return None, states
    input_ids = concatenated_batch["concatenated_input_ids"]
    labels = concatenated_batch["concatenated_labels"]
    if states.dim() != 3 or states.shape[:2] != labels.shape or labels.shape != input_ids.shape:
        # TRL raises or reads these itself: hand it the logits it expects.
        logits = torch.nn.functional.linear(
            states.to(device = head.weight.device, dtype = head.weight.dtype), head.weight, head.bias
        )
        if multiply:
            logits = logits * multiply
        if divide:
            logits = logits / divide
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        return None, logits

    device = states.device
    labels = labels.to(device)
    input_ids = input_ids.to(device)
    shifted = labels[:, 1:]
    label_mask = shifted != -100
    # cat, not boolean slice assignment: CPU Inductor fails to vectorise that.
    rejected_off = torch.zeros_like(label_mask[len_chosen:])
    if kind == "orpo":
        # ORPO's NLL scores every attended token of prompt + chosen, from input_ids.
        nll_targets = input_ids[:, 1:]
        attention_mask = concatenated_batch["concatenated_attention_mask"].to(device)
        nll_mask = torch.cat((attention_mask[:len_chosen, 1:] == 1, rejected_off), dim = 0)
        average_log_prob = True
        # This check needs a host sync, so compiled graphs always take the second NLL pass (correct either way).
        is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        if is_compiling is not None and is_compiling():
            split_nll = True
        else:
            split_nll = bool((label_mask & nll_mask & (shifted != nll_targets)).any())
    else:
        nll_targets = shifted
        if self.cpo_alpha != 0:
            nll_mask = torch.cat((label_mask[:len_chosen], rejected_off), dim = 0)
        else:
            nll_mask = torch.zeros_like(label_mask)
        average_log_prob = self.loss_type in ["ipo", "simpo"]
        split_nll = False
    targets = torch.where(label_mask, shifted, torch.where(nll_mask, nll_targets, 0))

    # CPO's logits metric averages every position, ORPO's all but the last.
    rows = states if kind == "cpo" else states[:, :-1]
    kwargs = dict(
        logit_scale_multiply = multiply,
        logit_scale_divide = divide,
        logit_softcapping = softcap,
        lm_head_bias = head.bias,
    )
    if _unsloth_pref_masked_logprobs is not None and _unsloth_linear_mean_logits is not None:
        # Prompt and padding rows never reach the head; they only feed the mean metric.
        per_token = _unsloth_pref_masked_logprobs(
            states[:, :-1],
            head.weight,
            targets,
            mask = label_mask if split_nll else label_mask | nll_mask,
            **kwargs,
        )
        mean_logits = _unsloth_linear_mean_logits(
            rows, head.weight, head.bias, multiply, divide, softcap
        )
        if split_nll:
            nll_per_token = _unsloth_pref_masked_logprobs(
                states[:len_chosen, :-1],
                head.weight,
                nll_targets[:len_chosen],
                mask = nll_mask[:len_chosen],
                **kwargs,
            )
        else:
            nll_per_token = per_token[:len_chosen]
    else:
        if kind == "cpo":
            targets = torch.nn.functional.pad(targets, (0, 1))
        per_token, mean_logits = unsloth_chunked_logprobs(
            rows, head.weight, targets, return_mean_logits = True, **kwargs
        )
        if kind == "cpo":
            per_token = per_token[:, :-1]
        if split_nll:
            nll_per_token = unsloth_chunked_logprobs(
                states[:len_chosen, :-1],
                head.weight,
                torch.where(nll_mask, nll_targets, 0)[:len_chosen],
                **kwargs,
            )
        else:
            nll_per_token = per_token[:len_chosen]

    loss_mask = label_mask.to(per_token.dtype)
    all_logps = (per_token * loss_mask).sum(-1)
    if average_log_prob:
        all_logps = all_logps / loss_mask.sum(-1)
    chosen_nll_mask = nll_mask[:len_chosen].to(per_token.dtype)
    if kind == "cpo" and self.cpo_alpha == 0:
        nll_loss = torch.tensor(0.0).to(self.accelerator.device)
    else:
        nll_loss = -(nll_per_token * chosen_nll_mask).sum() / chosen_nll_mask.sum()
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_pref_chunked_calls = getattr(self, "_unsloth_pref_chunked_calls", 0) + 1
        except Exception:
            pass
    # Stand-ins: TRL only reads chosen/rejected logits as .detach().mean().
    return (
        all_logps[:len_chosen],
        all_logps[len_chosen:],
        mean_logits[:len_chosen],
        mean_logits[len_chosen:],
        nll_loss,
    ), states


_PREF_LAYOUTS = {
    "orpo": (
        "labels = torch.where(attention_mask == 1, labels,",
        "chosen_nll_loss = cross_entropy_loss(all_logits[:len_chosen], labels[:len_chosen])",
        "average_log_prob=True",
        "chosen_logits = all_logits[:len_chosen, :-1, :]",
        "rejected_logits = all_logits[len_chosen:, :-1, :]",
        "return (chosen_logps, rejected_logps, chosen_logits, rejected_logits, chosen_nll_loss)",
    ),
    "cpo": (
        "labels = concatenated_batch['concatenated_labels'].clone()",
        "nll_loss = cross_entropy_loss(all_logits[:len_chosen], labels[:len_chosen])",
        "average_log_prob=self.loss_type in ['ipo', 'simpo']",
        "chosen_logits = all_logits[:len_chosen]\n",
        "rejected_logits = all_logits[len_chosen:]\n",
        "return (chosen_logps, rejected_logps, chosen_logits, rejected_logits, nll_loss)",
    ),
}
_PREF_COMMON = (
    "len_chosen = batch['chosen_labels'].shape[0]",
    "all_logps = self.get_batch_logps(all_logits, concatenated_batch['concatenated_labels'], average_log_prob=",
    "chosen_logps = all_logps[:len_chosen]",
    "rejected_logps = all_logps[len_chosen:]",
    "loss_fct = nn.CrossEntropyLoss()",
)


def _unsloth_pref_rewrite_concatenated_forward(function, kind):
    canonical = _unsloth_gkd_canonical(function)
    if canonical is None or "_unsloth_pref_chunked_forward" in function:
        return function
    if not all(x in canonical for x in _PREF_COMMON + _PREF_LAYOUTS[kind]):
        return function
    pattern = re.compile(
        r"(?ms)^([ \t]*)(outputs = model\(\n.*?^\1\)\n)\1all_logits = outputs\.logits\n"
    )
    matches = list(pattern.finditer(function))
    if len(matches) != 1:
        return function
    match = matches[0]
    indent = match.group(1)
    call = textwrap.indent(match.group(2), "    ")
    block = (
        "_unsloth_pref_head = _unsloth_pref_chunked_head(self, model)\n"
        "_unsloth_pref_prior = os.environ.get('UNSLOTH_RETURN_HIDDEN_STATES')\n"
        "if _unsloth_pref_head is not None:\n"
        "    os.environ['UNSLOTH_RETURN_HIDDEN_STATES'] = '1'\n"
        "try:\n"
        f"{call}"
        "finally:\n"
        "    if _unsloth_pref_head is not None:\n"
        "        if _unsloth_pref_prior is None:\n"
        "            os.environ.pop('UNSLOTH_RETURN_HIDDEN_STATES', None)\n"
        "        else:\n"
        "            os.environ['UNSLOTH_RETURN_HIDDEN_STATES'] = _unsloth_pref_prior\n"
        "all_logits = outputs.logits\n"
        "if _unsloth_pref_head is not None:\n"
        "    _unsloth_pref_out, all_logits = _unsloth_pref_chunked_forward(\n"
        f"        self, model, _unsloth_pref_head, concatenated_batch, len_chosen, all_logits, {kind!r}\n"
        "    )\n"
        "    if _unsloth_pref_out is not None:\n"
        "        return _unsloth_pref_out\n"
    )
    return function[: match.start()] + textwrap.indent(block, indent) + function[match.end() :]


def orpo_trainer_concatenated_forward(function_name, function):
    if function_name != "concatenated_forward":
        return function
    return _unsloth_pref_rewrite_concatenated_forward(function, "orpo")


def cpo_trainer_concatenated_forward(function_name, function):
    if function_name != "concatenated_forward":
        return function
    return _unsloth_pref_rewrite_concatenated_forward(function, "cpo")


RL_FUNCTIONS["orpo_trainer"].append(orpo_trainer_concatenated_forward)
RL_FUNCTIONS["cpo_trainer"].append(cpo_trainer_concatenated_forward)
for _pref_trainer in ("orpo_trainer", "cpo_trainer"):
    for _pref_item in (
        _unsloth_get_model_config,
        _unsloth_text_configs,
        _unsloth_get_final_logit_softcapping,
        _unsloth_resolve_logit_scales,
        _unsloth_grpo_returns_hidden_states,
        _unsloth_forward_returns_hidden_states,
        _unsloth_grpo_hidden_states_signal,
        _unsloth_pref_returns_hidden_states,
        _unsloth_gkd_dense_head,
        _unsloth_global_module_hooks,
        _unsloth_fsdp2_own_hook,
        _unsloth_stock_logps_hook,
        _unsloth_pref_chunked_head,
        _unsloth_gkd_logit_transforms,
        _unsloth_pref_logit_transforms,
        _unsloth_pref_chunked_forward,
    ):
        RL_PRE_ITEMS[_pref_trainer].append(inspect.getsource(_pref_item))
    RL_PRE_ITEMS[_pref_trainer].append(
        "try:\n"
        "    from unsloth_zoo.device_map_planner import detect_logit_transforms\n"
        "except Exception:\n"
        "    detect_logit_transforms = None\n"
        "try:\n"
        "    from unsloth_zoo.fused_losses.chunked_logprob import unsloth_chunked_logprobs\n"
        "except Exception:\n"
        "    unsloth_chunked_logprobs = None\n"
        "try:\n"
        "    from unsloth_zoo.fused_losses.chunked_logprob import unsloth_masked_logprobs as _unsloth_pref_masked_logprobs\n"
        "    from unsloth_zoo.fused_losses.preference_loss import linear_mean_logits as _unsloth_linear_mean_logits\n"
        "except Exception:\n"
        "    _unsloth_pref_masked_logprobs = _unsloth_linear_mean_logits = None\n"
    )


# DPO for TRL < 0.29 (concatenated_forward); TRL >= 1.15 fuses the head itself.
try:
    from unsloth_zoo.fused_losses.chunked_logprob import (
        unsloth_masked_logprobs as _unsloth_masked_logprobs,
    )
except Exception:
    _unsloth_masked_logprobs = None


def _unsloth_dpo_chunked_head(
    self,
    model,
    concatenated_batch,
    method = "concatenated_forward",
    weighting_ok = False,
    vocab_parallel_ok = False,
    shared_reference = False,
):
    """Call pre-forward; vocab_parallel_ok needs scoring by _unsloth_dpo_loss_stats or _unsloth_dpo_hidden_logps."""
    reason = None
    if _unsloth_masked_logprobs is None:
        reason = "unsloth_zoo has no chunked_logprob"
    elif os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        reason = "UNSLOTH_FUSED_LINEAR=0"
    elif os.environ.get("UNSLOTH_DPO_CHUNKED", "1").lower() in ("0", "false", "no", "off"):
        reason = "UNSLOTH_DPO_CHUNKED=0"
    elif getattr(self, "is_encoder_decoder", False):
        reason = "encoder-decoder"
    elif getattr(self, "aux_loss_enabled", False):
        reason = "router aux loss needs the stock forward"
    elif not _unsloth_stock_logps_hook(
        self,
        method,
        ("get_batch_logps",)
        if method == "concatenated_forward"
        else ("get_batch_logps", "get_batch_loss_metrics", method),
    ):
        # KTO hands its callers logits stand-ins; DPO's outputs are exact, so a DPO wrapper is fine.
        reason = "get_batch_logps / get_batch_loss_metrics overridden"
    elif getattr(self, "padding_free", False):
        reason = "padding_free"
    elif getattr(self, "use_weighting", False) and not (
        weighting_ok and _unsloth_dpo_lssp_kwargs(_unsloth_fused_linear_logprobs)
    ):
        reason = "use_weighting needs full-vocabulary log-probs"
    elif getattr(self, "is_fsdp_enabled", False) or getattr(self, "is_deepspeed_enabled", False):
        # accelerate FSDP2: gather the root (and head unit) now; FSDP1 / DeepSpeed keep TRL's loss.
        try:
            from unsloth.models.fsdp2 import fsdp2_gather_output_head
        except Exception:
            fsdp2_gather_output_head = None
        if fsdp2_gather_output_head is None or not fsdp2_gather_output_head(self, model):
            reason = "FSDP / DeepSpeed"
    # Vision inputs are fine: hidden states are trimmed to the labels' length like LLaVA logits.
    if reason is None:
        try:
            unwrapped = self.accelerator.unwrap_model(model)
        except Exception:
            unwrapped = None
            reason = "unwrap_model"
    if reason is None:
        head = _unsloth_gkd_dense_head(unwrapped)
        # Inlined, not a helper call: every generated trainer embedding this function has it whole.
        _vocab_tp = __import__("sys").modules.get("unsloth.models.tp_native")
        _vocab_head = None
        if head is None and _vocab_tp is not None and vocab_parallel_ok:
            try:
                _vocab_head = unwrapped.get_output_embeddings()
                if not (
                    _vocab_tp.vocab_parallel_active(_vocab_head)
                    and _vocab_tp._vocab_logprobs_enabled()
                ):
                    _vocab_head = None
            except Exception:
                _vocab_head = None
        if _vocab_head is not None:
            head = _vocab_head
            _fsdp2 = getattr(
                __import__("sys").modules.get("unsloth.models.fsdp2_native"),
                "is_native_fsdp2",
                None,
            )
            _config = getattr(unwrapped, "config", None)
            if (
                hasattr(
                    head, "_hf_hook"
                )  # accelerate wraps forward; the scorer reads the weight directly
                or head._forward_hooks
                or head._forward_pre_hooks
                or head._backward_hooks
                or getattr(head, "_backward_pre_hooks", None)
                or _unsloth_global_module_hooks()
            ):
                reason = "output head has hooks or a patched forward"
            elif callable(_fsdp2) and _fsdp2(unwrapped):
                # FSDP2 swaps the head's parameter during unshard: a weight read before the forward goes stale.
                reason = "vocab-parallel head under FSDP2"
            elif any(
                type(getattr(_holder, "unpadded_vocab_size", None)) is int
                and 0 < _holder.unpadded_vocab_size < head.weight.shape[0]
                for _holder in (_config, getattr(_config, "text_config", None))
            ):
                reason = "vocab-parallel head padded past unpadded_vocab_size"
            elif shared_reference and "lora_A" in head._modules:
                # The projection runs after TRL restores the policy adapter: it would score with the policy head.
                reason = "vocab-parallel LoRA head on the shared reference pass"
        elif head is None:
            reason = "output head is not a dense nn.Linear"
        # The kernel reads weight/bias directly, so hooks on the head would be bypassed.
        elif (
            hasattr(head, "_hf_hook")
            or "forward" in vars(head)
            or any(
                not _unsloth_fsdp2_own_hook(hook)
                for hook in (*head._forward_hooks.values(), *head._forward_pre_hooks.values())
            )
            or head._backward_hooks
            or getattr(head, "_backward_pre_hooks", None)
            or _unsloth_global_module_hooks()
        ):
            reason = "output head has hooks or a patched forward"
    if reason is None:
        for config in _unsloth_text_configs(_unsloth_get_model_config(unwrapped)):
            if getattr(config, "model_type", None) == "minicpm3":
                reason = "minicpm3 scales hidden states before the head"
    if reason is None and getattr(model, "find_unused_parameters", False):
        if any(p is not None and p.requires_grad for p in (head.weight, head.bias)):
            reason = "DDP find_unused_parameters with a trainable head"
    if reason is not None:
        try:
            fallbacks = self.__dict__.setdefault("_unsloth_dpo_chunked_fallbacks", {})
            fallbacks[reason] = fallbacks.get(reason, 0) + 1
        except Exception:
            pass
        return None
    return unwrapped, head, _unsloth_pref_logit_transforms(unwrapped)


def _unsloth_dpo_lssp_kwargs(fn, _cache = {}):
    if fn is None:
        return None
    if fn not in _cache:
        try:
            import inspect
            _cache[fn] = "return_log_sum_sq_probs" in inspect.signature(fn).parameters
        except Exception:
            _cache[fn] = False
    return {"return_log_sum_sq_probs": True} if _cache[fn] else None


def _unsloth_dpo_model_forward(model, input_ids, model_kwargs, want_hidden_states):
    model_kwargs = {**model_kwargs, **_unsloth_no_kv_cache_kwargs(model, model_kwargs)}
    if not want_hidden_states:
        return model(input_ids, **model_kwargs)
    prior = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        return model(input_ids, **model_kwargs)
    finally:
        if prior is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior


def _unsloth_dpo_returns_hidden_states(self, chunked, logits):
    if chunked is None:
        return False
    unwrapped, head, _ = chunked
    hidden = _unsloth_pref_returns_hidden_states(unwrapped, logits, head.weight)
    if not hidden:
        fallbacks = self.__dict__.setdefault("_unsloth_dpo_chunked_fallbacks", {})
        reason = "forward returned logits, not hidden states"
        fallbacks[reason] = fallbacks.get(reason, 0) + 1
    return hidden


def _unsloth_dpo_hidden_logps(
    self,
    chunked,
    hidden_states,
    labels,
    loss_mask,
    want_lssp = False,
):
    """(logps [B, S], mean_logits [B, S, 1], log_sum_sq_probs [B, S] or None); logps are 0 outside loss_mask."""
    _, head, (multiply, divide, softcap) = chunked
    log_sum_sq_probs = None
    _vocab_tp = (
        __import__("sys").modules.get("unsloth.models.tp_native")
        if head.__dict__.get("_unsloth_vocab_parallel")
        else None
    )
    if _vocab_tp is not None:
        # Vocab-parallel lm_head: each rank scores its vocab slice; ranks combine per-row statistics only.
        out = _vocab_tp.vocab_parallel_masked_logprobs(
            hidden_states,
            head.weight,
            labels,
            bias = head.bias,
            mask = loss_mask,
            logit_scale_multiply = multiply or 0.0,
            logit_scale_divide = divide or 0.0,
            logit_softcapping = softcap or 0.0,
            return_mean_logits = True,
            return_log_sum_sq_probs = want_lssp,
            head = head,
        )
        per_token_logps, mean_logits = out[0], out[1].detach()
        if want_lssp:
            log_sum_sq_probs = out[2].detach().to(labels.device)
    elif want_lssp:
        mask = loss_mask.to(device = head.weight.device, dtype = torch.bool)
        per_token_logps, mean_logits, log_sum_sq_probs = _unsloth_fused_linear_logprobs(
            hidden_states.to(head.weight.device),
            head.weight,
            labels.to(head.weight.device),
            bias = head.bias,
            mask = mask,
            logit_scale_multiply = multiply or 0.0,
            logit_scale_divide = divide or 0.0,
            logit_softcapping = softcap or 0.0,
            return_mean_logits = True,
            **_unsloth_dpo_lssp_kwargs(_unsloth_fused_linear_logprobs),
        )
        log_sum_sq_probs = log_sum_sq_probs.detach().masked_fill(~mask, 0).to(labels.device)
    else:
        per_token_logps, mean_logits = _unsloth_masked_logprobs(
            hidden_states.to(head.weight.device),
            head.weight,
            labels,
            mask = loss_mask,
            logit_scale_multiply = multiply,
            logit_scale_divide = divide,
            logit_softcapping = softcap,
            lm_head_bias = head.bias,
            return_mean_logits = True,
        )
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_dpo_chunked_calls = getattr(self, "_unsloth_dpo_chunked_calls", 0) + 1
        except Exception:
            pass
    return (
        per_token_logps.to(labels.device),
        mean_logits.unsqueeze(-1).to(labels.device),
        log_sum_sq_probs,
    )


def _unsloth_dpo_nll(chosen_logps, keep):
    """Not legacy TRL's ignore_index=0, which wrongly drops completion tokens with id 0."""
    return -(chosen_logps * keep).sum() / keep.sum()


_DPO_CF_FORWARD = (
    "            outputs = model(input_ids, **model_kwargs)\n            logits = outputs.logits\n"
)
_DPO_CF_LOGPS = "        per_token_logps = selective_log_softmax(logits, labels)\n"
_DPO_CF_START = '        num_examples = batch["prompt_input_ids"].shape[0]\n'
_DPO_CF_CHOSEN = re.compile(r"^(?P<indent>[ \t]*)chosen_logits = (?P<expr>[^\n]+)\n", re.MULTILINE)
_DPO_CF_WPO = re.compile(
    r"^(?P<indent>[ \t]*)logprobs = F\.log_softmax\(logits, dim=-1\)\n"
    r"(?P=indent)weights_adjustment_factor = torch\.logsumexp\(2 \* logprobs, dim=-1\)[^\n]*\n",
    re.MULTILINE,
)
_DPO_CF_CE = re.compile(
    r"F\.cross_entropy\(\s*torch\.flatten\(chosen_logits, end_dim=1\),\s*"
    r"torch\.flatten\(chosen_labels, end_dim=1\),\s*ignore_index=0\s*\)"
)
_DPO_CF_LD = re.compile(
    r"^(?P<indent>[ \t]*)completion_lengths = loss_mask\.sum\(dim=1\)\n.*?"
    r"^(?P=indent)rear_logps = \(per_token_logps \* rear_mask\)\.sum\(dim=1\)\n",
    re.MULTILINE | re.DOTALL,
)


def dpo_trainer_chunked_logprobs(function_name, function):
    """Every anchor must match exactly once, else TRL's source is returned untouched."""
    if function_name != "concatenated_forward" or _unsloth_masked_logprobs is None:
        return function
    if "_unsloth_dpo_hidden" in function:
        return function
    if any(function.count(a) != 1 for a in (_DPO_CF_FORWARD, _DPO_CF_LOGPS, _DPO_CF_START)):
        return function
    chosen = list(_DPO_CF_CHOSEN.finditer(function))
    if len(chosen) != 1 or len(_DPO_CF_CE.findall(function)) != 1:
        return function
    # WPO without a matched block is refused at run time: it would read the stand-in logits.
    expr = chosen[0].group("expr")
    if "logits" not in expr or "shape" in expr:
        return function
    wpo = len(_DPO_CF_WPO.findall(function)) == 1
    new = function.replace(
        _DPO_CF_START,
        _DPO_CF_START + "        _unsloth_dpo_hidden = False\n",
    )
    new = new.replace(
        _DPO_CF_FORWARD,
        "            _unsloth_dpo_chunked = _unsloth_dpo_chunked_head(\n"
        f'                self, model, concatenated_batch, "concatenated_forward", {wpo}, True\n'
        "            )\n"
        "            outputs = _unsloth_dpo_model_forward(\n"
        "                model, input_ids, model_kwargs, _unsloth_dpo_chunked is not None\n"
        "            )\n"
        "            logits = outputs.logits\n"
        "            _unsloth_dpo_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_dpo_chunked, logits)\n",
    )
    new = new.replace(
        _DPO_CF_LOGPS,
        "        if _unsloth_dpo_hidden:\n"
        "            per_token_logps, logits, _unsloth_dpo_lssp = _unsloth_dpo_hidden_logps(\n"
        "                self, _unsloth_dpo_chunked, logits, labels, loss_mask,\n"
        '                bool(getattr(self, "use_weighting", False)),\n'
        "            )\n"
        "            _unsloth_dpo_token_logps = per_token_logps\n"
        "        else:\n"
        "            per_token_logps = selective_log_softmax(logits, labels)\n",
    )
    indent = chosen[0].group("indent")
    chosen_logps_expr = re.sub(r"\blogits\b", "_unsloth_dpo_token_logps", expr)
    chosen_mask_expr = re.sub(r"\blogits\b", "loss_mask", expr)
    new = _DPO_CF_CHOSEN.sub(
        lambda m: m.group(0)
        + f"{indent}_unsloth_dpo_chosen_mask = {chosen_mask_expr}\n"
        + f"{indent}if _unsloth_dpo_hidden:\n"
        + f"{indent}    _unsloth_dpo_chosen_logps = {chosen_logps_expr}\n",
        new,
        count = 1,
    )
    new = _DPO_CF_CE.sub(
        lambda m: "_unsloth_dpo_nll(\n"
        "                _unsloth_dpo_chosen_logps\n"
        "                if _unsloth_dpo_hidden\n"
        "                else -"
        + m.group(0).replace("ignore_index=0", 'reduction="none"')
        + ".view_as(chosen_labels),\n"
        "                _unsloth_dpo_chosen_mask,\n"
        "            )",
        new,
        count = 1,
    )
    # LD positions count from the first completion token (TRL 1.x), not absolute position.
    new = _DPO_CF_LD.sub(
        lambda m: textwrap.indent(
            'if getattr(self, "padding_free", False):\n'
            "    _unsloth_ld_mask = loss_mask.new_zeros(attention_mask.shape)\n"
            "    _unsloth_ld_mask[attention_mask.bool()] = torch.roll(loss_mask, shifts=1, dims=1)[0]\n"
            "else:\n"
            "    _unsloth_ld_mask = torch.roll(loss_mask, shifts=1, dims=1)\n"
            "_unsloth_ld_mask = _unsloth_ld_mask[:, 1:]\n"
            "_unsloth_ld_pos = _unsloth_ld_mask.cumsum(dim=1)\n"
            "completion_lengths = _unsloth_ld_mask.sum(dim=1)\n"
            "public_lengths = torch.minimum(completion_lengths[:num_examples], completion_lengths[num_examples:])\n"
            "public_lengths = torch.cat([public_lengths, public_lengths], dim=0).unsqueeze(1)\n"
            "front_mask = _unsloth_ld_mask & (_unsloth_ld_pos <= public_lengths)\n"
            "rear_mask = _unsloth_ld_mask & (_unsloth_ld_pos > public_lengths)\n"
            "front_logps = (per_token_logps[:, 1:] * front_mask).sum(dim=1)\n"
            "rear_logps = (per_token_logps[:, 1:] * rear_mask).sum(dim=1)\n",
            m.group("indent"),
        ),
        new,
        count = 1,
    )
    if wpo:
        new = _DPO_CF_WPO.sub(
            lambda m: f"{m.group('indent')}if _unsloth_dpo_hidden:\n"
            + f"{m.group('indent')}    weights_adjustment_factor = _unsloth_dpo_lssp\n"
            + f"{m.group('indent')}else:\n"
            + textwrap.indent(m.group(0), "    "),
            new,
            count = 1,
        )
    return new


RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_chunked_logprobs)


_ALL_HIDDEN_STATES = re.compile(
    r"""(\["output_hidden_states"\] = |\boutput_hidden_states=)True\b"""
)
_READS_ALL_HIDDEN_STATES = re.compile(
    r"""\.(?!output_)\w*hidden_states\b|["'](?!output_)\w*hidden_states["']"""
)
_RETURNED_HIDDEN_STATES = re.compile(r"(student_outputs = \w+\([^()]*output_hidden_states=)False\b")


def rl_trainer_last_hidden_state_only(function_name, function):
    """TRL < 0.29 DPO and the Liger losses request every layer's hidden states but read only the last."""
    if "output_hidden_states" not in function or _READS_ALL_HIDDEN_STATES.search(function):
        return function
    function = _ALL_HIDDEN_STATES.sub(r"\1False", function)
    if "(loss, student_outputs) if return_outputs" in function:
        function = _RETURNED_HIDDEN_STATES.sub(r"\1return_outputs", function)
    return function


RL_FUNCTIONS["dpo_trainer"].append(rl_trainer_last_hidden_state_only)
RL_FUNCTIONS["gkd_trainer"].append(rl_trainer_last_hidden_state_only)


try:
    from unsloth_zoo.fused_losses.fused_linear import (
        fused_linear_logprobs as _unsloth_fused_linear_logprobs,
    )
except Exception:
    _unsloth_fused_linear_logprobs = None


def _unsloth_dpo_forward(model, model_kwargs, want_hidden_states):
    if not want_hidden_states:
        return model(**model_kwargs)
    prior = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        return model(**model_kwargs)
    finally:
        if prior is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior


def _unsloth_dpo_loss_head(
    self,
    model,
    inputs,
    return_outputs = False,
    weighting_ok = False,
):
    """return_outputs keeps TRL's path: hidden states must not be returned as outputs.logits."""
    reason = None
    if _unsloth_fused_linear_logprobs is None:
        reason = "unsloth_zoo has no fused_linear_logprobs"
    elif os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        reason = "UNSLOTH_FUSED_LINEAR=0"
    elif return_outputs:
        reason = "return_outputs needs the logits"
    if reason is not None:
        try:
            fallbacks = self.__dict__.setdefault("_unsloth_dpo_chunked_fallbacks", {})
            fallbacks[reason] = fallbacks.get(reason, 0) + 1
        except Exception:
            pass
        return None
    return _unsloth_dpo_chunked_head(self, model, inputs, "_compute_loss", weighting_ok, True)


def _unsloth_top1_half_kwargs(fn, _cache = {}):
    """TRL <= 1.14 token accuracy is the half-logit argmax; older zoo lacks the kwarg and keeps fp32."""
    if fn not in _cache:
        try:
            import inspect
            _cache[fn] = "is_top1_half_logits" in inspect.signature(fn).parameters
        except Exception:
            _cache[fn] = False
    return {"is_top1_half_logits": True} if _cache[fn] else {}


def _unsloth_dpo_loss_stats(
    self,
    chunked,
    hidden_states,
    labels,
    mask,
    ref = False,
    want_lssp = False,
):
    """mean_logits [.., 1] stands in for the logits: x[mask].mean(-1) on it equals TRL's vocab mean."""
    _, head, (multiply, divide, softcap) = chunked
    _vocab_tp = (
        __import__("sys").modules.get("unsloth.models.tp_native")
        if head.__dict__.get("_unsloth_vocab_parallel")
        else None
    )
    # TRL projects reference logits under no_grad, so a trainable head must get no gradient from them.
    with torch.set_grad_enabled(torch.is_grad_enabled() and not ref):
        if _vocab_tp is not None:
            # Vocab-parallel lm_head: each rank scores its vocab slice; ranks combine per-row statistics only.
            out = _vocab_tp.vocab_parallel_masked_logprobs(
                hidden_states,
                head.weight,
                labels,
                bias = head.bias,
                mask = mask,
                logit_scale_multiply = multiply,
                logit_scale_divide = divide,
                logit_softcapping = softcap,
                return_entropy = not ref,
                return_mean_logits = not ref,
                return_is_top1 = not ref,
                return_log_sum_sq_probs = want_lssp and not ref,
                entropy_requires_grad = False,
                is_top1_half_logits = not ref,
                head = head,
            )
        else:
            out = _unsloth_fused_linear_logprobs(
                hidden_states,
                head.weight,
                labels,
                bias = head.bias,
                mask = mask,
                logit_scale_multiply = multiply,
                logit_scale_divide = divide,
                logit_softcapping = softcap,
                return_entropy = not ref,
                return_mean_logits = not ref,
                return_is_top1 = not ref,
                entropy_requires_grad = False,
                **({} if ref else _unsloth_top1_half_kwargs(_unsloth_fused_linear_logprobs)),
                **(
                    _unsloth_dpo_lssp_kwargs(_unsloth_fused_linear_logprobs)
                    if want_lssp and not ref
                    else {}
                ),
            )
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_dpo_chunked_calls = getattr(self, "_unsloth_dpo_chunked_calls", 0) + 1
        except Exception:
            pass
    if ref:
        return out
    if want_lssp:
        logps, entropy, mean_logits, log_sum_sq_probs, is_top1 = out
        log_sum_sq_probs = log_sum_sq_probs.detach().masked_fill(
            ~mask.to(log_sum_sq_probs.device).bool(), 0
        )
    else:
        (logps, entropy, mean_logits, is_top1), log_sum_sq_probs = out, None
    return logps, entropy, mean_logits.unsqueeze(-1), is_top1, log_sum_sq_probs


_DPO_CL_MODE = re.compile(
    r'^(?P<i>[ \t]*)mode = "train" if self\.model\.training else "eval"\n', re.MULTILINE
)
_DPO_CL_FORWARD = re.compile(r"^(?P<i>[ \t]*)outputs = model\(\*\*model_kwargs\)\n", re.MULTILINE)
_DPO_CL_SHIFT = re.compile(
    r"^[ \t]*shift_logits = outputs\.logits\[\.\.\., :-1, :\](?:\.contiguous\(\))?\n",
    re.MULTILINE,
)
# TRL < 1.14: separate log-prob and entropy calls; 1.14: one fused call with a row mask.
_DPO_CL_LOGPS = re.compile(
    r"^(?P<i>[ \t]*)per_token_logps = selective_log_softmax\(shift_logits, shift_labels\)\n",
    re.MULTILINE,
)
_DPO_CL_ENTROPY = re.compile(
    r"^(?P<i>[ \t]*)per_token_entropy = entropy_from_logits\(shift_logits\.detach\(\)\)\n",
    re.MULTILINE,
)
_DPO_CL_LOGPS_ENT = re.compile(
    r"^(?P<i>[ \t]*)per_token_logps, per_token_entropies = selective_log_softmax_and_entropy\(\s*"
    r"shift_logits, shift_labels, entropy_requires_grad=False, row_mask=shift_completion_mask\s*\)\n",
    re.MULTILINE,
)
_DPO_CL_REF_FORWARD = re.compile(
    r"^(?P<i>[ \t]*)ref_outputs = (?P<model>self\.model|self\.ref_model)\(\*\*(?P<kw>model_kwargs|ref_model_kwargs)\)\n",
    re.MULTILINE,
)
_DPO_CL_REF_LOGPS = re.compile(
    r"^(?P<i>[ \t]*)ref_per_token_logps = selective_log_softmax\(\s*ref_shift_logits, shift_labels"
    r"(?P<row_mask>, row_mask=shift_completion_mask)?\s*\)\n",
    re.MULTILINE,
)
_DPO_CL_ARGMAX = re.compile(
    r"^(?P<i>[ \t]*)predictions = chosen_logits\.argmax\(dim=-1\)\n", re.MULTILINE
)
_DPO_CL_WPO = re.compile(
    r"^(?P<i>[ \t]*)lse1 = torch\.logsumexp\(shift_logits, dim=-1\)\n"
    r"(?P=i)lse2 = torch\.logsumexp\(2\.0 \* shift_logits, dim=-1\)\n"
    r"(?P=i)log_denom = lse2 - 2\.0 \* lse1\n",
    re.MULTILINE,
)
_DPO_CL_SFT = (
    "F.cross_entropy(chosen_logits[chosen_mask.bool()], chosen_labels[chosen_mask.bool()])"
)


def dpo_trainer_compute_loss_chunked(function_name, function):
    """Score TRL 0.29 - 1.14 DPO from hidden states; TRL's source is kept unless every anchor matches once."""
    if function_name != "_compute_loss" or _unsloth_fused_linear_logprobs is None:
        return function
    if "_unsloth_dpo_hidden" in function:
        return function
    fused_entropy = len(_DPO_CL_LOGPS_ENT.findall(function)) == 1
    single = [
        _DPO_CL_MODE,
        _DPO_CL_FORWARD,
        _DPO_CL_SHIFT,
        _DPO_CL_ARGMAX,
        _DPO_CL_REF_LOGPS,
    ]
    single += [] if fused_entropy else [_DPO_CL_LOGPS, _DPO_CL_ENTROPY]
    if any(len(p.findall(function)) != 1 for p in single) or function.count(_DPO_CL_SFT) != 1:
        return function
    ref_forwards = _DPO_CL_REF_FORWARD.findall(function)
    if not 1 <= len(ref_forwards) <= 2 or len({m[1] for m in ref_forwards}) != len(ref_forwards):
        return function
    # Any other reader of the full logits would see the stand-in.
    if function.count("outputs.logits") != 2 or function.count("shift_logits") != (
        8 if fused_entropy else 9
    ):
        return function

    def _sub(pattern, make, text):
        return pattern.sub(lambda m: make(m.group("i"), m), text, count = 1)

    wpo = len(_DPO_CL_WPO.findall(function)) == 1

    new = _sub(
        _DPO_CL_MODE,
        lambda i, m: m.group(0) + f"{i}_unsloth_dpo_hidden = _unsloth_dpo_ref_hidden = False\n",
        function,
    )
    new = _sub(
        _DPO_CL_FORWARD,
        lambda i, m: (
            f"{i}_unsloth_dpo_chunked = _unsloth_dpo_loss_head(self, model, inputs, return_outputs, {wpo})\n"
            f"{i}outputs = _unsloth_dpo_forward(model, model_kwargs, _unsloth_dpo_chunked is not None)\n"
            f"{i}_unsloth_dpo_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_dpo_chunked, outputs.logits)\n"
        ),
        new,
    )
    stats = (
        "{i}if _unsloth_dpo_hidden:\n"
        "{i}    {lhs}, shift_logits, _unsloth_dpo_top1, _unsloth_dpo_lssp = _unsloth_dpo_loss_stats(\n"
        "{i}        self, _unsloth_dpo_chunked, shift_logits, shift_labels, shift_completion_mask,\n"
        '{i}        want_lssp = bool(getattr(self, "use_weighting", False)),\n'
        "{i}    )\n"
        "{i}else:\n"
    )
    if fused_entropy:
        new = _sub(
            _DPO_CL_LOGPS_ENT,
            lambda i, m: stats.format(i = i, lhs = "per_token_logps, per_token_entropies")
            + textwrap.indent(m.group(0)[len(i) :], i + "    "),
            new,
        )
    else:
        new = _sub(
            _DPO_CL_LOGPS,
            lambda i, m: stats.format(i = i, lhs = "per_token_logps, _unsloth_dpo_entropy")
            + f"{i}    {m.group(0).lstrip()}",
            new,
        )
        new = _sub(
            _DPO_CL_ENTROPY,
            lambda i, m: (
                f"{i}if _unsloth_dpo_hidden:\n"
                f"{i}    per_token_entropy = _unsloth_dpo_entropy\n"
                f"{i}else:\n"
                f"{i}    {m.group(0).lstrip()}"
            ),
            new,
        )

    def _ref_forward(m):
        i, model, kw = m.group("i"), m.group("model"), m.group("kw")
        shared = model == "self.model"
        return (
            f"{i}_unsloth_dpo_ref = (\n"
            f'{i}    _unsloth_dpo_chunked_head(self, {model}, inputs, "_compute_loss", {wpo}, True, {shared})'
            f" if _unsloth_dpo_hidden else None\n"
            f"{i})\n"
            f"{i}ref_outputs = _unsloth_dpo_forward({model}, {kw}, _unsloth_dpo_ref is not None)\n"
            f"{i}_unsloth_dpo_ref_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_dpo_ref, ref_outputs.logits)\n"
        )

    new = _DPO_CL_REF_FORWARD.sub(_ref_forward, new)
    new = _sub(
        _DPO_CL_REF_LOGPS,
        lambda i, m: (
            f"{i}if _unsloth_dpo_ref_hidden:\n"
            f"{i}    ref_per_token_logps = _unsloth_dpo_loss_stats(\n"
            f"{i}        self, _unsloth_dpo_ref, ref_shift_logits, shift_labels, shift_completion_mask, ref = True\n"
            f"{i}    )\n"
            f"{i}else:\n" + textwrap.indent(m.group(0)[len(i) :], i + "    ")
        ),
        new,
    )
    # TRL's argmax ties go to the first index, as does is_top1; -1 is never a token id.
    new = _sub(
        _DPO_CL_ARGMAX,
        lambda i, m: (
            f"{i}if _unsloth_dpo_hidden:\n"
            f"{i}    predictions = torch.where(\n"
            f"{i}        _unsloth_dpo_top1[: len(_unsloth_dpo_top1) // 2], shift_labels[: len(shift_labels) // 2], -1\n"
            f"{i}    )\n"
            f"{i}else:\n"
            f"{i}    {m.group(0).lstrip()}"
        ),
        new,
    )
    new = new.replace(
        _DPO_CL_SFT,
        "(\n"
        "                    -per_token_logps[: len(per_token_logps) // 2][chosen_mask.bool()].mean()\n"
        "                    if _unsloth_dpo_hidden\n"
        f"                    else {_DPO_CL_SFT}\n"
        "                )",
        1,
    )
    if wpo:
        new = _sub(
            _DPO_CL_WPO,
            lambda i, m: (
                f"{i}if _unsloth_dpo_hidden:\n"
                f"{i}    log_denom = _unsloth_dpo_lssp\n"
                f"{i}else:\n" + textwrap.indent(m.group(0), "    ")
            ),
            new,
        )
    return new


RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_compute_loss_chunked)
for _dpo_item in (
    _unsloth_get_model_config,
    _unsloth_text_configs,
    _unsloth_get_final_logit_softcapping,
    _unsloth_resolve_logit_scales,
    _unsloth_grpo_returns_hidden_states,
    _unsloth_forward_returns_hidden_states,
    _unsloth_grpo_hidden_states_signal,
    _unsloth_pref_returns_hidden_states,
    _unsloth_gkd_dense_head,
    _unsloth_global_module_hooks,
    _unsloth_fsdp2_own_hook,
    _unsloth_gkd_logit_transforms,
    _unsloth_pref_logit_transforms,
    _unsloth_stock_logps_hook,
    _unsloth_dpo_lssp_kwargs,
    _unsloth_dpo_chunked_head,
    _unsloth_no_kv_cache_kwargs,
    _unsloth_dpo_model_forward,
    _unsloth_dpo_returns_hidden_states,
    _unsloth_dpo_hidden_logps,
    _unsloth_dpo_nll,
    _unsloth_dpo_forward,
    _unsloth_dpo_loss_head,
    _unsloth_top1_half_kwargs,
    _unsloth_dpo_loss_stats,
):
    RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(_dpo_item))
RL_PRE_ITEMS["dpo_trainer"].append(
    "try:\n"
    "    from unsloth_zoo.device_map_planner import detect_logit_transforms\n"
    "except Exception:\n"
    "    detect_logit_transforms = None\n"
    "try:\n"
    "    from unsloth_zoo.fused_losses.chunked_logprob import (\n"
    "        unsloth_masked_logprobs as _unsloth_masked_logprobs,\n"
    "    )\n"
    "except Exception:\n"
    "    _unsloth_masked_logprobs = None\n"
    "try:\n"
    "    from unsloth_zoo.fused_losses.fused_linear import (\n"
    "        fused_linear_logprobs as _unsloth_fused_linear_logprobs,\n"
    "    )\n"
    "except Exception:\n"
    "    _unsloth_fused_linear_logprobs = None\n"
    f"_DPO_VISION_KEYS = {tuple(_DPO_VISION_KEYS)!r}\n"
)


try:
    from unsloth_zoo.fused_losses.chunked_logprob import (
        unsloth_chunked_logprobs as _unsloth_chunked_logprobs,
    )
except Exception:
    _unsloth_chunked_logprobs = None


def _unsloth_kto_hidden_logps(self, chunked, hidden_states, labels, label_pad_token_id):
    """The logits stand-in [B, S, 1] holds per-position vocab sums, so TRL's logits/*_sum metrics stay exact."""
    _, head, (multiply, divide, softcap) = chunked
    # The model may truncate input_ids: score the common length.
    n = min(hidden_states.shape[1], labels.shape[1])
    out_device = hidden_states.device
    hidden_states = hidden_states[:, :n]
    labels = labels[:, :n].to(head.weight.device)
    shifted = labels[:, 1:]
    mask = shifted != label_pad_token_id
    if _unsloth_masked_logprobs is not None and _unsloth_linear_mean_logits is not None:
        # Only completion tokens reach the head; the logits/* sums use the head's affine mean (no backward).
        hidden_states = hidden_states.to(head.weight.device)
        per_token_logps = _unsloth_masked_logprobs(
            hidden_states[:, :-1],
            head.weight,
            shifted,
            mask = mask,
            logit_scale_multiply = multiply,
            logit_scale_divide = divide,
            logit_softcapping = softcap,
            lm_head_bias = head.bias,
        )
        mean_logits = _unsloth_linear_mean_logits(
            hidden_states, head.weight, head.bias, multiply, divide, softcap
        )
    else:
        index = torch.cat(
            (shifted.masked_fill(~mask, 0), shifted.new_zeros(shifted.shape[0], 1)), dim = 1
        )
        per_token_logps, mean_logits = _unsloth_chunked_logprobs(
            hidden_states.to(head.weight.device),
            head.weight,
            index,
            logit_scale_multiply = multiply,
            logit_scale_divide = divide,
            logit_softcapping = softcap,
            lm_head_bias = head.bias,
            return_mean_logits = True,
        )
        per_token_logps = per_token_logps[:, :-1]
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_dpo_chunked_calls = getattr(self, "_unsloth_dpo_chunked_calls", 0) + 1
        except Exception:
            pass
    completion_logps = (per_token_logps * mask).sum(-1)
    logits_sum = (mean_logits * head.weight.shape[0]).unsqueeze(-1)
    return completion_logps.to(out_device), logits_sum.to(out_device)


_KTO_FORWARD = re.compile(
    r"^(?P<indent>[ \t]+)outputs = model\(\n"
    r"[ \t]+batch\[\"completion_input_ids\"\],\n"
    r"[ \t]+attention_mask=batch\[\"completion_attention_mask\"\],\n"
    r"[ \t]+\*\*model_kwargs,\n"
    r"[ \t]+\)\n"
    r"[ \t]+completion_logits = outputs\.logits\n",
    re.MULTILINE,
)
_KTO_LOGPS = re.compile(
    r"^(?P<indent>[ \t]+)completion_logps = self\.get_batch_logps\(\n"
    r"[ \t]+completion_logits,\n"
    r"[ \t]+batch\[\"completion_labels\"\],\n"
    r"[ \t]+average_log_prob=False,\n"
    r"(?P<rest>(?:[ \t]+(?:is_encoder_decoder=self\.is_encoder_decoder|label_pad_token_id=self\.label_pad_token_id),\n)*)"
    r"[ \t]+\)\n",
    re.MULTILINE,
)


def kto_trainer_chunked_logprobs(function_name, function):
    """completion_logits becomes the per-position vocab sum, which is all TRL's logits/*_sum metrics read."""
    if function_name != "forward" or _unsloth_chunked_logprobs is None:
        return function
    if "_unsloth_dpo_hidden" in function or "def get_batch_logps" in function:
        return function
    forward = list(_KTO_FORWARD.finditer(function))
    logps = list(_KTO_LOGPS.finditer(function))
    if len(forward) != 1 or len(logps) != 1:
        return function
    # completion_logits is a [B, S, 1] stand-in, exact only for row selection.
    tail = function[logps[0].end() :]
    reads = re.findall(r"[^\n]*\bcompletion_logits\b[^\n]*", tail)
    if any(
        not re.search(r"completion_logits(\.index_select\(0, \w+\)|\[\w+, \.\.\.\]|\.device)", line)
        for line in reads
    ):
        return function
    pad = "self.label_pad_token_id" if "label_pad_token_id" in logps[0].group("rest") else "-100"
    ind = forward[0].group("indent")
    new_forward = (
        f'{ind}_unsloth_dpo_chunked = _unsloth_dpo_chunked_head(self, model, batch, "forward")\n'
        f"{ind}outputs = _unsloth_dpo_model_forward(\n"
        f'{ind}    model, batch["completion_input_ids"],\n'
        f'{ind}    dict(model_kwargs, attention_mask=batch["completion_attention_mask"]),\n'
        f"{ind}    _unsloth_dpo_chunked is not None,\n"
        f"{ind})\n"
        f"{ind}completion_logits = outputs.logits\n"
        f"{ind}_unsloth_dpo_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_dpo_chunked, completion_logits)\n"
    )
    ind2 = logps[0].group("indent")
    original_logps = textwrap.indent(textwrap.dedent(logps[0].group(0)), ind2 + "    ")
    new_logps = (
        f"{ind2}if _unsloth_dpo_hidden:\n"
        f"{ind2}    completion_logps, completion_logits = _unsloth_kto_hidden_logps(\n"
        f'{ind2}        self, _unsloth_dpo_chunked, completion_logits, batch["completion_labels"], {pad}\n'
        f"{ind2}    )\n"
        f"{ind2}else:\n"
        f"{original_logps}"
    )
    out = (
        function[: forward[0].start()] + new_forward + function[forward[0].end() : logps[0].start()]
    )
    return out + new_logps + function[logps[0].end() :]


RL_FUNCTIONS["kto_trainer"].append(kto_trainer_chunked_logprobs)


_KTO_KL = re.compile(
    r"^(?P<indent>[ \t]+)with torch\.no_grad\(\):\n"
    r"[ \t]+KL_logits = model\(\*\*KL_model_kwargs\)\.logits\n"
    r"\n?"
    r"(?P<logps>[ \t]+KL_logps = self\.get_batch_logps\(\n"
    r"[ \t]+KL_logits,\n"
    r"[ \t]+batch\[\"KL_completion_labels\"\],\n"
    r"[ \t]+average_log_prob=False,\n"
    r"(?P<rest>(?:[ \t]+(?:is_encoder_decoder=self\.is_encoder_decoder|label_pad_token_id=self\.label_pad_token_id),\n)*)"
    r"[ \t]+\)\n)",
    re.MULTILINE,
)


def kto_trainer_chunked_kl_logps(function_name, function):
    if function_name != "_compute_kl_logps" or _unsloth_masked_logprobs is None:
        return function
    if "_unsloth_dpo_hidden" in function:
        return function
    matches = list(_KTO_KL.finditer(function))
    if len(matches) != 1:
        return function
    match = matches[0]
    ind = match.group("indent")
    pad = "self.label_pad_token_id" if "label_pad_token_id" in match.group("rest") else "-100"
    original_logps = textwrap.indent(textwrap.dedent(match.group("logps")), ind + "    ")
    new = (
        f'{ind}_unsloth_dpo_chunked = _unsloth_dpo_chunked_head(self, model, batch, "_compute_kl_logps")\n'
        f"{ind}with torch.no_grad():\n"
        f"{ind}    _unsloth_kl_outputs = _unsloth_dpo_model_forward(\n"
        f'{ind}        model, KL_model_kwargs["input_ids"],\n'
        f'{ind}        {{k: v for k, v in KL_model_kwargs.items() if k != "input_ids"}},\n'
        f"{ind}        _unsloth_dpo_chunked is not None,\n"
        f"{ind}    )\n"
        f"{ind}    KL_logits = _unsloth_kl_outputs.logits\n"
        f"{ind}    _unsloth_dpo_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_dpo_chunked, KL_logits)\n"
        f"{ind}    if _unsloth_dpo_hidden:\n"
        f"{ind}        KL_logps, _ = _unsloth_kto_hidden_logps(\n"
        f'{ind}            self, _unsloth_dpo_chunked, KL_logits, batch["KL_completion_labels"], {pad}\n'
        f"{ind}        )\n"
        f"{ind}if not _unsloth_dpo_hidden:\n"
        f"{original_logps}"
    )
    return function[: match.start()] + new + function[match.end() :]


RL_FUNCTIONS["kto_trainer"].append(kto_trainer_chunked_kl_logps)
for _kto_item in (
    _unsloth_get_model_config,
    _unsloth_text_configs,
    _unsloth_get_final_logit_softcapping,
    _unsloth_resolve_logit_scales,
    _unsloth_grpo_returns_hidden_states,
    _unsloth_forward_returns_hidden_states,
    _unsloth_grpo_hidden_states_signal,
    _unsloth_pref_returns_hidden_states,
    _unsloth_gkd_dense_head,
    _unsloth_global_module_hooks,
    _unsloth_fsdp2_own_hook,
    _unsloth_gkd_logit_transforms,
    _unsloth_pref_logit_transforms,
    _unsloth_stock_logps_hook,
    _unsloth_dpo_lssp_kwargs,
    _unsloth_dpo_chunked_head,
    _unsloth_no_kv_cache_kwargs,
    _unsloth_dpo_model_forward,
    _unsloth_dpo_returns_hidden_states,
    _unsloth_kto_hidden_logps,
):
    RL_PRE_ITEMS["kto_trainer"].append(inspect.getsource(_kto_item))
RL_PRE_ITEMS["kto_trainer"].append(
    "try:\n"
    "    from unsloth_zoo.device_map_planner import detect_logit_transforms\n"
    "except Exception:\n"
    "    detect_logit_transforms = None\n"
    "try:\n"
    "    from unsloth_zoo.fused_losses.chunked_logprob import (\n"
    "        unsloth_chunked_logprobs as _unsloth_chunked_logprobs,\n"
    "        unsloth_masked_logprobs as _unsloth_masked_logprobs,\n"
    "    )\n"
    "except Exception:\n"
    "    _unsloth_chunked_logprobs = _unsloth_masked_logprobs = None\n"
    "try:\n"
    "    from unsloth_zoo.fused_losses.preference_loss import linear_mean_logits as _unsloth_linear_mean_logits\n"
    "except Exception:\n"
    "    _unsloth_linear_mean_logits = None\n"
    f"_DPO_VISION_KEYS = {tuple(_DPO_VISION_KEYS)!r}\n"
)


def _unsloth_fused_pass_head(self, model, inputs, return_outputs, method):
    """return_outputs keeps TRL's path because the caller reads outputs.logits."""
    reason = None
    if _unsloth_fused_linear_logprobs is None:
        reason = "unsloth_zoo has no fused_linear_logprobs"
    elif os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        reason = "UNSLOTH_FUSED_LINEAR=0"
    elif return_outputs:
        reason = "return_outputs needs the logits"
    elif getattr(self, "use_liger_kernel", False):
        reason = "use_liger_kernel runs TRL's own chunked head"
    if reason is not None:
        try:
            fallbacks = self.__dict__.setdefault("_unsloth_dpo_chunked_fallbacks", {})
            fallbacks[reason] = fallbacks.get(reason, 0) + 1
        except Exception:
            pass
        return None
    return _unsloth_dpo_chunked_head(self, model, inputs, method)


def _unsloth_fused_pass_logps(
    self,
    chunked,
    hidden_states,
    labels,
    mask,
    stats = False,
    grad = False,
):
    """Only the policy pass (grad) keeps a graph: TRL scores reference / KL logits under no_grad."""
    _, head, (multiply, divide, softcap) = chunked
    width = labels.shape[1]
    n = min(hidden_states.shape[1], width)
    weight, bias = head.weight, head.bias
    if hasattr(weight, "full_tensor") and not hasattr(hidden_states, "full_tensor"):
        weight = weight.full_tensor()
        bias = None if bias is None else bias.full_tensor()
    with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
        out = _unsloth_fused_linear_logprobs(
            hidden_states[:, :n],
            weight,
            labels[:, :n],
            bias = bias,
            mask = mask[:, :n].bool(),
            logit_scale_multiply = multiply,
            logit_scale_divide = divide,
            logit_softcapping = softcap,
            return_entropy = stats,
            return_mean_logits = stats,
            entropy_requires_grad = False,
        )
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_dpo_chunked_calls = getattr(self, "_unsloth_dpo_chunked_calls", 0) + 1
        except Exception:
            pass
    out = out if isinstance(out, tuple) else (out,)
    out = tuple(torch.nn.functional.pad(x, (0, width - n)) if n != width else x for x in out)
    if not stats:
        return out[0].to(labels.device)
    logps, entropy, mean_logits = out
    return (
        logps.to(labels.device),
        entropy.to(labels.device),
        mean_logits.unsqueeze(-1).to(labels.device),
    )


def _unsloth_fused_pass_vocab_sums(self, chunked, hidden_states):
    """[B, S, 1] vocab sums: TRL 1.6 - 1.8 KTO logs a nansum over every position and vocab entry."""
    _, head, (multiply, divide, softcap) = chunked
    with torch.no_grad():
        hidden_states = hidden_states.detach()
        _, mean_logits = _unsloth_fused_linear_logprobs(
            hidden_states,
            head.weight,
            torch.zeros(hidden_states.shape[:-1], dtype = torch.long, device = hidden_states.device),
            bias = head.bias,
            logit_scale_multiply = multiply,
            logit_scale_divide = divide,
            logit_softcapping = softcap,
            return_mean_logits = True,
        )
    return (mean_logits * head.weight.shape[0]).unsqueeze(-1).to(hidden_states.device)


_KTO_IDS = r'batch\["(?:KL_)?(?:completion_)?input_ids"\]\[:, 1:\](?:\.contiguous\(\))?'
_KTO_MASK = r'batch\["(?:KL_)?completion_mask"\]\[:, 1:\]'
_DPO_REF_IDS = r'(?:shift_labels|inputs\["input_ids"\]\[\.\.\., 1:\])'
_DPO_REF_MASK = r'(?:shift_completion_mask|inputs\["completion_mask"\]\[\.\.\., 1:\])'


def _fused_pass_logps_re(ids, mask):
    # TRL 1.6 - 1.13 zeroes x[mask == 0] after selective_log_softmax; 1.14 passes row_mask=.
    return re.compile(
        r"^(?P<i>[ \t]*)(?P<lhs>(?P<out>\w+)(?:, (?P<out2>\w+))?) = "
        r"(?P<fn>selective_log_softmax(?:_and_entropy)?)\(\s*"
        r"(?P<logits>\w+),\s*(?P<ids>" + ids + r"),?\s*"
        r"(?P<ent>entropy_requires_grad=False,\s*)?"
        r"(?:row_mask=(?P<rm>" + mask + r"),?\s*)?\)\n"
        r"(?:(?P=i)(?P=out)\[(?P<zm>" + mask + r") == 0\] = 0\.0\n)?",
        re.MULTILINE,
    )


_KTO_LOGPS_RE = _fused_pass_logps_re(_KTO_IDS, _KTO_MASK)
_DPO_REF_LOGPS_RE = _fused_pass_logps_re(_DPO_REF_IDS, _DPO_REF_MASK)


def _fused_pass_logps_ok(m):
    """One mask, and a two-name target only for TRL 1.14's ``selective_log_softmax_and_entropy``."""
    if (m.group("rm") is None) == (m.group("zm") is None):
        return False
    both = m.group("fn") == "selective_log_softmax_and_entropy"
    return both == (m.group("out2") is not None) == (m.group("ent") is not None)


def _fused_pass_mask(m):
    return m.group("rm") or m.group("zm")


def _fused_pass_else(m):
    i = m.group("i")
    return f"{i}else:\n" + textwrap.indent(textwrap.dedent(m.group(0)), i + "    ")


def _fused_pass_reads_ok(text, name, allowed):
    """Any unlisted read of name would see hidden states or a stand-in where TRL expects logits."""
    for line in text.splitlines():
        if re.search(name, line) and not any(re.fullmatch(p, line.strip()) for p in allowed):
            return False
    return True


_KTO_KL_INIT = re.compile(r"^(?P<i>[ \t]*)KL_logps = None\n", re.MULTILINE)
_KTO_KL_FORWARD = re.compile(
    r"^(?P<i>[ \t]*)KL_logits = model\(\*\*KL_model_kwargs\)\.logits\n", re.MULTILINE
)
_KTO_CL_MODE = re.compile(
    r'^(?P<i>[ \t]*)mode = "train" if self\.model\.training else "eval"\n', re.MULTILINE
)
_KTO_CL_FORWARD = re.compile(r"^(?P<i>[ \t]*)outputs = model\(\*\*model_kwargs\)\n", re.MULTILINE)
_KTO_CL_REF_FORWARD = re.compile(
    r"^(?P<i>[ \t]*)ref_outputs = (?P<model>self\.model|self\.ref_model)\(\*\*ref_model_kwargs\)\n",
    re.MULTILINE,
)
_KTO_CL_ENTROPY = re.compile(
    r"^(?P<i>[ \t]*)per_token_entropy = entropy_from_logits\(shift_logits\.detach\(\)\)\n",
    re.MULTILINE,
)
_KTO_CL_SUMS = "outputs.logits.index_select(0, "


def _kto_rewrite_kl(function):
    if len(_KTO_KL_INIT.findall(function)) != 1 or len(_KTO_KL_FORWARD.findall(function)) != 1:
        return function
    logps = [m for m in _KTO_LOGPS_RE.finditer(function) if m.group("logits") == "shift_KL_logits"]
    if (
        len(logps) != 1
        or not _fused_pass_logps_ok(logps[0])
        or "KL_" not in _fused_pass_mask(logps[0])
    ):
        return function
    if logps[0].group("fn") != "selective_log_softmax" or "KL_" not in logps[0].group("ids"):
        return function
    rest = function[: logps[0].start()] + function[logps[0].end() :]
    if not _fused_pass_reads_ok(
        rest,
        r"\bshift_KL_logits\b",
        [r"shift_KL_logits = KL_logits\[:, :-1, :\](?:\.contiguous\(\))?"],
    ) or not _fused_pass_reads_ok(
        rest,
        r"\bKL_logits\b",
        [
            r"KL_logits = model\(\*\*KL_model_kwargs\)\.logits",
            r"shift_KL_logits = KL_logits\[:, :-1, :\](?:\.contiguous\(\))?",
            # TRL 1.9 - 1.13's liger branch builds real logits; the flag stays False there.
            r"KL_logits = KL_hidden_states @ lm_head\.weight\.t\(\)",
            r"KL_logits = KL_logits \+ lm_head\.bias",
        ],
    ):
        return function
    m = logps[0]
    i = m.group("i")
    new = (
        function[: m.start()]
        + f"{i}if _unsloth_kto_kl_hidden:\n"
        + f"{i}    {m.group('out')} = _unsloth_fused_pass_logps(\n"
        + f"{i}        self, _unsloth_kto_kl, {m.group('logits')}, {m.group('ids')}, {_fused_pass_mask(m)}\n"
        + f"{i}    )\n"
        # TRL 1.6's shape gets the truncation clamp kto_trainer_align_completion_logps would have added.
        + _kto_ref_else(function, m)
        + function[m.end() :]
    )
    new = _KTO_KL_INIT.sub(
        lambda m: m.group(0) + f"{m.group('i')}_unsloth_kto_kl_hidden = False\n", new, count = 1
    )
    return _KTO_KL_FORWARD.sub(
        lambda m: (
            f'{m.group("i")}_unsloth_kto_kl = _unsloth_fused_pass_head(self, model, batch, False, "_compute_kl_logps")\n'
            f"{m.group('i')}KL_logits = _unsloth_dpo_forward(model, KL_model_kwargs, _unsloth_kto_kl is not None).logits\n"
            f"{m.group('i')}_unsloth_kto_kl_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_kto_kl, KL_logits)\n"
        ),
        new,
        count = 1,
    )


def _kto_rewrite_loss(function):
    for pattern in (_KTO_CL_MODE, _KTO_CL_FORWARD):
        if len(pattern.findall(function)) != 1:
            return function
    ref_forwards = _KTO_CL_REF_FORWARD.findall(function)
    if not 1 <= len(ref_forwards) <= 2 or len({m[1] for m in ref_forwards}) != len(ref_forwards):
        return function
    matches = list(_KTO_LOGPS_RE.finditer(function))
    policy = [m for m in matches if m.group("logits") == "shift_logits"]
    ref = [m for m in matches if m.group("logits") == "ref_shift_logits"]
    if len(policy) != 1 or len(ref) != 1 or len(matches) != 2:
        return function
    policy, ref = policy[0], ref[0]
    if not (_fused_pass_logps_ok(policy) and _fused_pass_logps_ok(ref)) or ref.group("out2"):
        return function
    if any("KL_" in m.group(0) for m in (policy, ref)):
        return function
    # TRL 1.14: fused logps + entropy; 1.9 - 1.13: entropy_from_logits; 1.6 - 1.8: logits sums.
    fused_entropy = policy.group("out2") is not None
    entropy = len(_KTO_CL_ENTROPY.findall(function))
    sums = function.count(_KTO_CL_SUMS)
    stats = fused_entropy or entropy == 1
    # 1.8 has both: entropy_from_logits and the logits sums.
    if entropy > 1 or (fused_entropy and entropy) or (fused_entropy and sums) or sums not in (0, 2):
        return function
    if not stats and not sums:
        return function
    rest = function[: policy.start()] + function[policy.end() : ref.start()] + function[ref.end() :]
    shift_def = r"shift_logits = outputs\.logits\[:, :-1, :\](?:\.contiguous\(\))?"
    sliced = re.findall(
        r"^[ \t]*(\w+) = shift_logits\.detach\(\)\.index_select\(0, \w+\)\n", rest, re.MULTILINE
    )
    sliced += re.findall(
        r"^[ \t]*(\w+) = outputs\.logits\.index_select\(0, \w+\)\n", rest, re.MULTILINE
    )
    checks = [
        (
            r"(?<!ref_)\bshift_logits\b",
            [
                shift_def,
                r"per_token_entropy = entropy_from_logits\(shift_logits\.detach\(\)\)",
                r"\w+ = shift_logits\.detach\(\)\.index_select\(0, \w+\)",
            ],
        ),
        (
            r"(?<!ref_)\boutputs\.logits\b",
            [
                shift_def,
                r"device = outputs\.logits\.device",
                r"\w+ = outputs\.logits\.index_select\(0, \w+\)",
            ],
        ),
        (
            r"\bref_shift_logits\b",
            [r"ref_shift_logits = ref_outputs\.logits\[:, :-1, :\](?:\.contiguous\(\))?"],
        ),
        (
            r"\bref_outputs\.logits\b",
            [r"ref_shift_logits = ref_outputs\.logits\[:, :-1, :\](?:\.contiguous\(\))?"],
        ),
    ]
    # The sliced stand-ins are only read as TRL's masked row mean (1.9+) or the full sum (1.6 - 1.8).
    for name in sliced:
        checks.append(
            (
                rf"\b{name}\b",
                [
                    rf"{name} = (?:shift_logits\.detach\(\)|outputs\.logits)\.index_select\(0, \w+\)",
                    rf"\w+ = {name}\[\w+\.bool\(\)\]\.mean\(-1\)\.sum\(\)",
                    rf"self\.accelerator\.gather_for_metrics\({name}\.nansum\(\)\)\.nansum\(\)\.item\(\) / \w+",
                ],
            )
        )
    if len(sliced) != 2 or any(not _fused_pass_reads_ok(rest, n, allowed) for n, allowed in checks):
        return function
    i = policy.group("i")
    policy_new = f"{i}if _unsloth_kto_hidden:\n"
    if sums:
        policy_new += f"{i}    _unsloth_kto_sums = _unsloth_fused_pass_vocab_sums(self, _unsloth_kto_chunked, outputs.logits)\n"
    if stats:
        entropy_name = policy.group("out2") or "_unsloth_kto_entropy"
        policy_new += (
            f"{i}    {policy.group('out')}, {entropy_name}, shift_logits = _unsloth_fused_pass_logps(\n"
            f"{i}        self, _unsloth_kto_chunked, shift_logits, {policy.group('ids')}, {_fused_pass_mask(policy)},\n"
            f"{i}        stats = True, grad = True,\n"
            f"{i}    )\n"
        )
    else:
        policy_new += (
            f"{i}    {policy.group('out')} = _unsloth_fused_pass_logps(\n"
            f"{i}        self, _unsloth_kto_chunked, shift_logits, {policy.group('ids')}, {_fused_pass_mask(policy)},\n"
            f"{i}        grad = True,\n"
            f"{i}    )\n"
        )
    j = ref.group("i")
    ref_new = (
        f"{j}if _unsloth_kto_ref_hidden:\n"
        f"{j}    {ref.group('out')} = _unsloth_fused_pass_logps(\n"
        f"{j}        self, _unsloth_kto_ref, ref_shift_logits, {ref.group('ids')}, {_fused_pass_mask(ref)}\n"
        f"{j}    )\n"
    )
    new = (
        function[: policy.start()]
        + policy_new
        + _fused_pass_else(policy)
        + function[policy.end() : ref.start()]
        + ref_new
        + _fused_pass_else(ref)
        + function[ref.end() :]
    )
    new = _KTO_CL_MODE.sub(
        lambda m: m.group(0)
        + f"{m.group('i')}_unsloth_kto_hidden = _unsloth_kto_ref_hidden = False\n",
        new,
        count = 1,
    )
    new = _KTO_CL_FORWARD.sub(
        lambda m: (
            f'{m.group("i")}_unsloth_kto_chunked = _unsloth_fused_pass_head(self, model, inputs, return_outputs, "_compute_loss")\n'
            f"{m.group('i')}outputs = _unsloth_dpo_forward(model, model_kwargs, _unsloth_kto_chunked is not None)\n"
            f"{m.group('i')}_unsloth_kto_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_kto_chunked, outputs.logits)\n"
        ),
        new,
        count = 1,
    )
    new = _KTO_CL_REF_FORWARD.sub(
        lambda m: (
            f'{m.group("i")}_unsloth_kto_ref = _unsloth_fused_pass_head(self, {m.group("model")}, inputs, False, "_compute_loss")\n'
            f"{m.group('i')}ref_outputs = _unsloth_dpo_forward({m.group('model')}, ref_model_kwargs, _unsloth_kto_ref is not None)\n"
            f"{m.group('i')}_unsloth_kto_ref_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_kto_ref, ref_outputs.logits)\n"
        ),
        new,
    )
    if entropy:
        new = _KTO_CL_ENTROPY.sub(
            lambda m: (
                f"{m.group('i')}if _unsloth_kto_hidden:\n"
                f"{m.group('i')}    per_token_entropy = _unsloth_kto_entropy\n"
                f"{m.group('i')}else:\n"
                f"{m.group('i')}    {m.group(0).lstrip()}"
            ),
            new,
            count = 1,
        )
    if sums:
        new = new.replace(
            _KTO_CL_SUMS,
            "(_unsloth_kto_sums if _unsloth_kto_hidden else outputs.logits).index_select(0, ",
        )
    return new


def kto_trainer_compute_loss_chunked(function_name, function):
    """Score TRL 1.6 - 1.14 KTO from hidden states; TRL's source is kept unless every anchor matches once."""
    if _unsloth_fused_linear_logprobs is None or "_unsloth_kto_" in function:
        return function
    if function_name == "_compute_kl_logps":
        return _kto_rewrite_kl(function)
    if function_name == "_compute_loss":
        return _kto_rewrite_loss(function)
    return function


_DPO_REF_FORWARD = re.compile(
    r"^(?P<i>[ \t]*)ref_outputs = (?P<model>self\.model|self\.ref_model|model)\(\*\*model_kwargs\)\n",
    re.MULTILINE,
)
_DPO_REF_SHIFT = r"ref_shift_logits = ref_outputs\.logits\[\.\.\., :-1, :\](?:\.contiguous\(\))?"


def dpo_trainer_ref_log_probs_chunked(function_name, function):
    """Covers the precompute_ref_log_probs pass of TRL 0.29 - 1.14; each forward picks its own head."""
    if function_name not in ("compute_ref_log_probs", "_compute_ref_log_probs"):
        return function
    if _unsloth_fused_linear_logprobs is None or "_unsloth_dpo_ref" in function:
        return function
    forwards = _DPO_REF_FORWARD.findall(function)
    logps = list(_DPO_REF_LOGPS_RE.finditer(function))
    if not 1 <= len(forwards) <= 3 or len(logps) != 1:
        return function
    m = logps[0]
    if not _fused_pass_logps_ok(m) or m.group("logits") != "ref_shift_logits" or m.group("out2"):
        return function
    rest = function[: m.start()] + function[m.end() :]
    if not _fused_pass_reads_ok(
        rest, r"\bref_shift_logits\b", [_DPO_REF_SHIFT]
    ) or not _fused_pass_reads_ok(rest, r"\bref_outputs\.logits\b", [_DPO_REF_SHIFT]):
        return function
    i = m.group("i")
    new = (
        function[: m.start()]
        + f"{i}if _unsloth_dpo_ref_hidden:\n"
        + f"{i}    {m.group('out')} = _unsloth_fused_pass_logps(\n"
        + f"{i}        self, _unsloth_dpo_ref, ref_shift_logits, {m.group('ids')}, {_fused_pass_mask(m)}\n"
        + f"{i}    )\n"
        + _fused_pass_else(m)
        + function[m.end() :]
    )
    return _DPO_REF_FORWARD.sub(
        lambda f: (
            f'{f.group("i")}_unsloth_dpo_ref = _unsloth_fused_pass_head(self, {f.group("model")}, inputs, False, "{function_name}")\n'
            f"{f.group('i')}ref_outputs = _unsloth_dpo_forward({f.group('model')}, model_kwargs, _unsloth_dpo_ref is not None)\n"
            f"{f.group('i')}_unsloth_dpo_ref_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_dpo_ref, ref_outputs.logits)\n"
        ),
        new,
    )


def _unsloth_kto_ref_chunked_forward(model, want_hidden_states, *args, **kwargs):
    """Returns hidden states as .logits when want_hidden_states is set."""
    if not want_hidden_states:
        return model(*args, **kwargs)
    prior = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        return model(*args, **kwargs)
    finally:
        if prior is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior


def _unsloth_kto_ref_batch_logps(self, chunked, hidden_states, labels, label_pad_token_id):
    """TRL < 1.6's decoder-only get_batch_logps (average_log_prob=False), from hidden states."""
    shifted = labels[:, 1:]
    mask = shifted != label_pad_token_id
    return _unsloth_fused_pass_logps(
        self, chunked, hidden_states[:, :-1], shifted.masked_fill(~mask, 0), mask
    ).sum(-1)


_KTO_REF_NAMES = ("compute_reference_log_probs", "compute_ref_log_probs", "_compute_ref_log_probs")
_KTO_REF_LOGPS_RE = _fused_pass_logps_re(
    r'inputs\["(?:KL_)?(?:completion_)?input_ids"\]\[:, 1:\](?:\.contiguous\(\))?',
    r'inputs\["(?:KL_)?completion_mask"\]\[:, 1:\]',
)
# TRL < 1.6 layout.
_KTO_REF_BATCH_LOGPS = re.compile(
    r"^(?P<i>[ \t]*)(?P<out>completion_logps|KL_logps) = self\.get_batch_logps\(\n"
    r"[ \t]+(?P<logits>completion_logits|KL_logits),\n"
    r"[ \t]+(?P<labels>padded_batch\[\"(?:KL_)?completion_labels\"\]),\n"
    r"[ \t]+average_log_prob=False,\n"
    r"(?P<rest>(?:[ \t]+(?:is_encoder_decoder=self\.is_encoder_decoder|label_pad_token_id=self\.label_pad_token_id),\n)*)"
    r"[ \t]+\)\n",
    re.MULTILINE,
)
_KTO_REF_ASSIGN = re.compile(
    r"^(?P<i>[ \t]*)(?P<lhs>completion_logits|KL_logits) = (?P<model>self\.model|self\.ref_model|model)\(",
    re.MULTILINE,
)
# Decoder-only forwards: [^()]* rejects nested calls, which the encoder-decoder ones have.
_KTO_REF_FORWARD = re.compile(
    r"^(?P<i>[ \t]*)(?P<lhs>completion_logits|KL_logits) = (?P<model>self\.model|self\.ref_model|model)\("
    r"(?P<args>[^()]*)\)\.logits\n",
    re.MULTILINE,
)
_KTO_REF_BODY = re.compile(r"^(?P<def>[ \t]*def [^\n]*:\n)(?P<doc>[ \t]+\"\"\"[^\n]*\"\"\"\n)?")


def _kto_ref_else(function, m):
    """TRL 1.6's layout needs the truncation clamp of kto_trainer_align_completion_logps in the else branch."""
    line_start = function.rfind("\n", 0, m.start() - 1) + 1
    pair = function[line_start : m.start()] + m.group(0)
    for regex, repl in ((_KTO_COMPLETION_RE, _kto_completion_repl), (_KTO_KL_RE, _kto_kl_repl)):
        clamped, n = regex.subn(repl, pair)
        if n == 1:
            i = m.group("i")
            body = clamped.split("\n", 1)[1]
            return f"{i}else:\n" + textwrap.indent(textwrap.dedent(body), i + "    ")
    return _fused_pass_else(m)


def kto_trainer_ref_log_probs_chunked(
    function_name,
    function,
    keys = ("KL", "completion"),
):
    """Covers TRL 0.22 - 1.14's KTO reference precompute; TRL >= 1.15 fuses the head itself (no match)."""
    if function_name not in _KTO_REF_NAMES or _unsloth_fused_linear_logprobs is None:
        return function
    if "_unsloth_kto_ref" in function:
        return function
    body = _KTO_REF_BODY.match(function)
    if body is None:
        return function
    batch_var = "padded_batch" if function_name == "compute_reference_log_probs" else "inputs"
    old_style = list(_KTO_REF_BATCH_LOGPS.finditer(function))
    new_style = list(_KTO_REF_LOGPS_RE.finditer(function))
    if old_style and new_style:
        return function
    logps = {}
    if old_style:
        if batch_var != "padded_batch":
            return function
        for m in old_style:
            key = "completion" if m.group("logits") == "completion_logits" else "KL"
            if (m.group("out") == "KL_logps") != (key == "KL") or ("KL_" in m.group("labels")) != (
                key == "KL"
            ):
                return function
            logps.setdefault(key, []).append(m)
    else:
        if batch_var != "inputs":
            return function
        for m in new_style:
            if (
                not _fused_pass_logps_ok(m)
                or m.group("out2")
                or m.group("fn") != "selective_log_softmax"
            ):
                return function
            key = {"shift_logits": "completion", "shift_KL_logits": "KL"}.get(m.group("logits"))
            if key is None or ("KL_" in m.group("ids")) != (key == "KL"):
                return function
            if ("KL_" in _fused_pass_mask(m)) != (key == "KL"):
                return function
            logps.setdefault(key, []).append(m)
    # KTO scores a completion and a KL batch; BCO only the completions.
    if sorted(logps) != sorted(keys) or any(len(v) != 1 for v in logps.values()):
        return function
    # Encoder-decoder forwards are refused at run time, so their flag stays False.
    forwards = list(_KTO_REF_FORWARD.finditer(function))
    starts = {m.start() for m in forwards}
    for m in _KTO_REF_ASSIGN.finditer(function):
        if m.start() in starts:
            continue
        call = function[m.end() : function.find(".logits", m.end())]
        if "decoder_input_ids" not in call:
            return function
    wanted = {"completion_logits"} | ({"KL_logits"} if "KL" in keys else set())
    if {f.group("lhs") for f in forwards} != wanted:
        return function
    for f in forwards:
        args = f.group("args")
        if f"{batch_var}[" not in args or "**" in args:
            return function
    # The logits (hidden states once rewritten) may only reach the rewritten statements.
    matched = sorted((v[0] for v in logps.values()), key = lambda m: m.start())
    rest = function
    for m in reversed(matched):
        rest = rest[: m.start()] + rest[m.end() :]
    shift = (
        r"shift_(?:KL_)?logits = (?:completion_logits|KL_logits)\[:, :-1, :\](?:\.contiguous\(\))?"
    )
    assign = r"(?:completion_logits|KL_logits) = (?:self\.model|self\.ref_model|model)\(.*"
    if not _fused_pass_reads_ok(rest, r"\b(?:completion_logits|KL_logits)\b", [assign, shift]):
        return function
    if not _fused_pass_reads_ok(rest, r"\bshift_(?:KL_)?logits\b", [shift]):
        return function
    flag = {"completion": "_unsloth_kto_ref_hidden", "KL": "_unsloth_kto_ref_kl_hidden"}
    head = {"completion": "_unsloth_kto_ref", "KL": "_unsloth_kto_ref_kl"}
    new = function
    # Back to front, so earlier offsets stay valid.
    edits = [(m.start(), m.end(), "logps", m) for m in matched]
    edits += [(f.start(), f.end(), "forward", f) for f in forwards]
    for start, end, kind, m in sorted(edits, key = lambda e: e[0], reverse = True):
        i = m.group("i")
        if kind == "forward":
            key = "completion" if m.group("lhs") == "completion_logits" else "KL"
            model = m.group("model")
            args = " ".join(m.group("args").split()).rstrip(",")
            text = (
                f'{i}{head[key]} = _unsloth_fused_pass_head(self, {model}, {batch_var}, False, "{function_name}")\n'
                f"{i}{m.group('lhs')} = _unsloth_kto_ref_chunked_forward(\n"
                f"{i}    {model}, {head[key]} is not None, {args}\n"
                f"{i}).logits\n"
                f"{i}{flag[key]} = _unsloth_dpo_returns_hidden_states(self, {head[key]}, {m.group('lhs')})\n"
            )
        elif old_style:
            key = "completion" if m.group("logits") == "completion_logits" else "KL"
            pad = "self.label_pad_token_id" if "label_pad_token_id" in m.group("rest") else "-100"
            text = (
                f"{i}if {flag[key]}:\n"
                f"{i}    {m.group('out')} = _unsloth_kto_ref_batch_logps(\n"
                f"{i}        self, {head[key]}, {m.group('logits')}, {m.group('labels')}, {pad}\n"
                f"{i}    )\n"
                f"{i}else:\n" + textwrap.indent(textwrap.dedent(m.group(0)), i + "    ")
            )
        else:
            key = "completion" if m.group("logits") == "shift_logits" else "KL"
            text = (
                f"{i}if {flag[key]}:\n"
                f"{i}    {m.group('out')} = _unsloth_fused_pass_logps(\n"
                f"{i}        self, {head[key]}, {m.group('logits')}, {m.group('ids')}, {_fused_pass_mask(m)}\n"
                f"{i}    )\n" + _kto_ref_else(function, m)
            )
        new = new[:start] + text + new[end:]
    # Flags start False: a forward that is not rewritten (encoder-decoder) keeps TRL's statements.
    first = new[body.end() :].split("\n", 1)[0]
    indent = first[: len(first) - len(first.lstrip())]
    return (
        new[: body.end()]
        + f"{indent}_unsloth_kto_ref_hidden = _unsloth_kto_ref_kl_hidden = False\n"
        + new[body.end() :]
    )


# Must precede kto_trainer_align_completion_logps, which would reshape TRL 1.6's KL statement first.
RL_FUNCTIONS["kto_trainer"].insert(
    RL_FUNCTIONS["kto_trainer"].index(kto_trainer_align_completion_logps),
    kto_trainer_compute_loss_chunked,
)
RL_FUNCTIONS["kto_trainer"].insert(
    RL_FUNCTIONS["kto_trainer"].index(kto_trainer_align_completion_logps),
    kto_trainer_ref_log_probs_chunked,
)
RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_ref_log_probs_chunked)
RL_PRE_ITEMS["kto_trainer"].append(inspect.getsource(_unsloth_kto_ref_chunked_forward))
RL_PRE_ITEMS["kto_trainer"].append(inspect.getsource(_unsloth_kto_ref_batch_logps))
for _fused_pass_item in (
    _unsloth_dpo_forward,
    _unsloth_fused_pass_head,
    _unsloth_fused_pass_logps,
    _unsloth_fused_pass_vocab_sums,
):
    RL_PRE_ITEMS["kto_trainer"].append(inspect.getsource(_fused_pass_item))
    if _fused_pass_item is not _unsloth_dpo_forward:
        RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(_fused_pass_item))
RL_PRE_ITEMS["kto_trainer"].append(
    "try:\n"
    "    from unsloth_zoo.fused_losses.fused_linear import (\n"
    "        fused_linear_logprobs as _unsloth_fused_linear_logprobs,\n"
    "    )\n"
    "except Exception:\n"
    "    _unsloth_fused_linear_logprobs = None\n"
)


class _unsloth_no_grad_pass(torch.no_grad):
    """The weights autocast cast in this pass have no gradient: older torch reuses them in the pass that trains."""

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if self.prev:
            torch.clear_autocast_cache()


def kto_trainer_kl_pass_keeps_lora_grads(function_name, function):
    # Must run last: earlier patches match TRL's own text. No training pass follows the ones skipped here.
    if function_name in (
        "compute_reference_log_probs",
        "compute_ref_log_probs",
        "prediction_step",
    ):
        return function
    return function.replace("with torch.no_grad()", "with _unsloth_no_grad_pass()")


RL_FUNCTIONS["kto_trainer"].append(kto_trainer_kl_pass_keeps_lora_grads)
RL_PRE_ITEMS["kto_trainer"].append(_class_source(_unsloth_no_grad_pass))


# BCO (TRL 0.22 - 1.10) shares the forward and precompute layout of KTO in TRL < 1.6.
def _unsloth_preference_chunked_off():
    return os.environ.get("UNSLOTH_PREFERENCE_CHUNKED", "1").lower() in ("0", "false", "no", "off")


def _unsloth_bco_chunked_head(self, model, batch, method):
    if _unsloth_preference_chunked_off():
        return None
    return _unsloth_dpo_chunked_head(self, model, batch, method)


def _unsloth_bco_fused_pass_head(self, model, batch, return_outputs, method):
    if _unsloth_preference_chunked_off():
        return None
    return _unsloth_fused_pass_head(self, model, batch, return_outputs, method)


def bco_trainer_chunked_logprobs(function_name, function):
    """BCO reads completion_logits only by row selection for logits/*_sum, so the vocab-sum stand-in is exact."""
    if function_name == "forward":
        new = kto_trainer_chunked_logprobs(function_name, function)
        old = '_unsloth_dpo_chunked_head(self, model, batch, "forward")'
        if new == function or new.count(old) != 1:
            return function
        return new.replace(old, '_unsloth_bco_chunked_head(self, model, batch, "forward")')
    if function_name == "compute_reference_log_probs":
        new = kto_trainer_ref_log_probs_chunked(function_name, function, keys = ("completion",))
        if new == function:
            return function
        return new.replace(
            "= _unsloth_fused_pass_head(self, ", "= _unsloth_bco_fused_pass_head(self, "
        )
    return function


RL_FUNCTIONS["bco_trainer"].append(bco_trainer_chunked_logprobs)


def _unsloth_odpo_chunked_head(self, model, batch, method):
    reason = None
    if _unsloth_fused_linear_logprobs is None:
        reason = "unsloth_zoo has no fused_linear_logprobs"
    elif os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        reason = "UNSLOTH_FUSED_LINEAR=0"
    elif _unsloth_preference_chunked_off():
        reason = "UNSLOTH_PREFERENCE_CHUNKED=0"
    elif any(
        k
        not in (
            "attention_mask",
            "input_ids",
            # TRL's vision kwargs: image tokens are placed by position, so hidden states align with the ids.
            "pixel_values",
            "pixel_attention_mask",
            "image_sizes",
            "image_grid_thw",
            "token_type_ids",
            "mm_token_type_ids",
        )
        for k in batch
    ):
        reason = "extra model inputs"
    if reason is not None:
        try:
            fallbacks = self.__dict__.setdefault("_unsloth_dpo_chunked_fallbacks", {})
            fallbacks[reason] = fallbacks.get(reason, 0) + 1
        except Exception:
            pass
        return None
    return _unsloth_dpo_chunked_head(self, model, batch, method)


def _unsloth_odpo_hidden_logps(
    self,
    chunked,
    hidden_states,
    completion_ids,
    mask = None,
):
    """Rows outside mask are 0; a shape TRL would reject or broadcast gets real logits and TRL's math."""
    _, head, (multiply, divide, softcap) = chunked
    if hidden_states.dim() != 3 or hidden_states.shape[:2] != completion_ids.shape:
        logits = torch.nn.functional.linear(
            hidden_states.to(device = head.weight.device, dtype = head.weight.dtype),
            head.weight,
            head.bias,
        )
        if multiply:
            logits = logits * multiply
        if divide:
            logits = logits / divide
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        return torch.take_along_dim(
            logits.log_softmax(dim = -1), completion_ids.unsqueeze(-1), dim = 2
        ).squeeze(-1)
    logps = _unsloth_fused_linear_logprobs(
        hidden_states,
        head.weight,
        completion_ids,
        bias = head.bias,
        mask = None if mask is None else mask.bool(),
        logit_scale_multiply = multiply,
        logit_scale_divide = divide,
        logit_softcapping = softcap,
    )
    if not torch.compiler.is_compiling():
        try:
            self._unsloth_dpo_chunked_calls = getattr(self, "_unsloth_dpo_chunked_calls", 0) + 1
        except Exception:
            pass
    return logps.to(completion_ids.device)


_ODPO_CALL = re.compile(
    r"^(?P<i>[ \t]*)output = model\(prompt_completion_ids, "
    r"(?P<kwargs>attention_mask=prompt_completion_mask|\*\*model_kwargs)\)[ \t]*\n",
    re.MULTILINE,
)
_ODPO_LOGPS = re.compile(
    r"^(?P<i>[ \t]*)logprobs = torch\.take_along_dim\(logits\.log_softmax\(dim=-1\), "
    r"completion_ids\.unsqueeze\(-1\), dim=2\)\.squeeze\(-1\)[ \t]*\n",
    re.MULTILINE,
)
# Between the forward and the log-probs, the logits may only be sliced or row-gathered.
_ODPO_READS = (
    r"logits = output\.logits\[:, (?:start_idx|prompt_ids\.size\(1\) - 1) ?: ?(?:end_idx|-1)\]",
    r"_unsloth_index = _unsloth_index\.clamp\(0, output\.logits\.size\(1\) - 1\)",
    r"_unsloth_rows, _unsloth_len = output\.logits\.shape\[:2\]",
    r"logits = output\.logits\.reshape\(_unsloth_rows \* _unsloth_len, -1\)\.index_select\(",
    r"\).view\(_unsloth_rows, -1, output\.logits\.size\(-1\)\)",
)


def online_dpo_trainer_chunked_logprobs(function_name, function):
    """Scores padding positions too, which objective/kl and objective/entropy read; TRL applies no temperature."""
    if function_name != "_forward" or _unsloth_fused_linear_logprobs is None:
        return function
    if "_unsloth_odpo" in function:
        return function
    calls = list(_ODPO_CALL.finditer(function))
    logps = list(_ODPO_LOGPS.finditer(function))
    if len(calls) != 1 or len(logps) != 1 or calls[0].end() > logps[0].start():
        return function
    between = function[calls[0].end() : logps[0].start()]
    code = "\n".join(line for line in between.splitlines() if not line.lstrip().startswith("#"))
    if not _fused_pass_reads_ok(code, r"\blogits\b", _ODPO_READS):
        return function
    if (
        re.search(r"\blogits\b", function[logps[0].end() :])
        or "output.logits" in function[: calls[0].start()]
    ):
        return function
    c, m = calls[0], logps[0]
    i = c.group("i")
    kwargs = (
        "model_kwargs"
        if c.group("kwargs") == "**model_kwargs"
        else "dict(attention_mask=prompt_completion_mask)"
    )
    forward = (
        f"{i}_unsloth_odpo_kwargs = {kwargs}\n"
        f'{i}_unsloth_odpo = _unsloth_odpo_chunked_head(self, model, _unsloth_odpo_kwargs, "_forward")\n'
        f"{i}output = _unsloth_dpo_model_forward(\n"
        f"{i}    model, prompt_completion_ids, _unsloth_odpo_kwargs, _unsloth_odpo is not None\n"
        f"{i})\n"
        f"{i}_unsloth_odpo_hidden = _unsloth_dpo_returns_hidden_states(self, _unsloth_odpo, output.logits)\n"
    )
    j = m.group("i")
    score = (
        f"{j}if _unsloth_odpo_hidden:\n"
        f"{j}    logprobs = _unsloth_odpo_hidden_logps(self, _unsloth_odpo, logits, completion_ids)\n"
        f"{j}else:\n" + textwrap.indent(textwrap.dedent(m.group(0)), j + "    ")
    )
    return function[: c.start()] + forward + between + score + function[m.end() :]


_XPO_LOGPS = re.compile(
    r"^(?P<i>[ \t]*)output = m\(data\[\"input_ids\"\], attention_mask=data\[\"attention_mask\"\]\)\n"
    r"(?P=i)logits = output\.logits\[:, context_length - 1 : -1\]\n"
    r"(?P=i)token_logprobs = selective_log_softmax\(logits, data\[\"input_ids\"\]\[:, context_length:\]\)\n"
    r"(?P=i)return token_logprobs\n",
    re.MULTILINE,
)


def xpo_trainer_chunked_logprobs(function_name, function):
    """Padding rows come back 0, matching TRL's masked_fill(padding_mask, 0.0)."""
    if function_name != "_compute_logprobs" or _unsloth_fused_linear_logprobs is None:
        return function
    if "_unsloth_odpo" in function:
        return function
    found = list(_XPO_LOGPS.finditer(function))
    if len(found) != 1 or len(re.findall(r"\blogits\b", function)) != 3:
        return function
    if (
        len(
            re.findall(
                r"model_padding_mask = model_data\[\"attention_mask\"\]\[:, context_length:\] == 0",
                function,
            )
        )
        != 1
    ):
        return function
    i = found[0].group("i")
    new = (
        f'{i}_unsloth_odpo_kwargs = dict(attention_mask=data["attention_mask"])\n'
        f'{i}_unsloth_odpo = _unsloth_odpo_chunked_head(self, m, _unsloth_odpo_kwargs, "_compute_logprobs")\n'
        f"{i}output = _unsloth_dpo_model_forward(\n"
        f'{i}    m, data["input_ids"], _unsloth_odpo_kwargs, _unsloth_odpo is not None\n'
        f"{i})\n"
        f"{i}logits = output.logits[:, context_length - 1 : -1]\n"
        f"{i}if _unsloth_dpo_returns_hidden_states(self, _unsloth_odpo, output.logits):\n"
        f"{i}    return _unsloth_odpo_hidden_logps(\n"
        f'{i}        self, _unsloth_odpo, logits, data["input_ids"][:, context_length:],\n'
        f'{i}        data["attention_mask"][:, context_length:] != 0,\n'
        f"{i}    )\n"
        f'{i}token_logprobs = selective_log_softmax(logits, data["input_ids"][:, context_length:])\n'
        f"{i}return token_logprobs\n"
    )
    return function[: found[0].start()] + new + function[found[0].end() :]


# After online_dpo_trainer__forward, whose right-align gather the rewrite reuses on hidden states.
RL_FUNCTIONS["online_dpo_trainer"].append(online_dpo_trainer_chunked_logprobs)
RL_FUNCTIONS["xpo_trainer"].append(xpo_trainer_chunked_logprobs)
RL_FUNCTIONS["nash_md_trainer"].append(xpo_trainer_chunked_logprobs)
for _odpo_trainer in ("bco_trainer", "online_dpo_trainer", "xpo_trainer", "nash_md_trainer"):
    for _odpo_item in (
        _unsloth_get_model_config,
        _unsloth_text_configs,
        _unsloth_get_final_logit_softcapping,
        _unsloth_resolve_logit_scales,
        _unsloth_grpo_returns_hidden_states,
        _unsloth_forward_returns_hidden_states,
        _unsloth_grpo_hidden_states_signal,
        _unsloth_pref_returns_hidden_states,
        _unsloth_gkd_dense_head,
        _unsloth_global_module_hooks,
        _unsloth_fsdp2_own_hook,
        _unsloth_gkd_logit_transforms,
        _unsloth_pref_logit_transforms,
        _unsloth_stock_logps_hook,
        _unsloth_dpo_chunked_head,
        _unsloth_no_kv_cache_kwargs,
        _unsloth_dpo_model_forward,
        _unsloth_dpo_returns_hidden_states,
        _unsloth_preference_chunked_off,
    ):
        RL_PRE_ITEMS[_odpo_trainer].append(inspect.getsource(_odpo_item))
    if _odpo_trainer == "bco_trainer":
        for _odpo_item in (
            _unsloth_kto_hidden_logps,
            _unsloth_bco_chunked_head,
            _unsloth_kto_ref_chunked_forward,
            _unsloth_kto_ref_batch_logps,
            _unsloth_fused_pass_head,
            _unsloth_bco_fused_pass_head,
            _unsloth_fused_pass_logps,
        ):
            RL_PRE_ITEMS[_odpo_trainer].append(inspect.getsource(_odpo_item))
    else:
        for _odpo_item in (_unsloth_odpo_chunked_head, _unsloth_odpo_hidden_logps):
            RL_PRE_ITEMS[_odpo_trainer].append(inspect.getsource(_odpo_item))
    RL_PRE_ITEMS[_odpo_trainer].append(
        "try:\n"
        "    from unsloth_zoo.device_map_planner import detect_logit_transforms\n"
        "except Exception:\n"
        "    detect_logit_transforms = None\n"
        "try:\n"
        "    from unsloth_zoo.fused_losses.chunked_logprob import (\n"
        "        unsloth_chunked_logprobs as _unsloth_chunked_logprobs,\n"
        "        unsloth_masked_logprobs as _unsloth_masked_logprobs,\n"
        "    )\n"
        "except Exception:\n"
        "    _unsloth_chunked_logprobs = _unsloth_masked_logprobs = None\n"
        "try:\n"
        "    from unsloth_zoo.fused_losses.preference_loss import linear_mean_logits as _unsloth_linear_mean_logits\n"
        "except Exception:\n"
        "    _unsloth_linear_mean_logits = None\n"
        "try:\n"
        "    from unsloth_zoo.fused_losses.fused_linear import (\n"
        "        fused_linear_logprobs as _unsloth_fused_linear_logprobs,\n"
        "    )\n"
        "except Exception:\n"
        "    _unsloth_fused_linear_logprobs = None\n"
        f"_DPO_VISION_KEYS = {tuple(_DPO_VISION_KEYS)!r}\n"
    )


# With distillation_is_clip=None TRL discards SDFT's old log-probs; skipping them only shifts dropout RNG.
_SDFT_OLD_LOGPS_ANCHORS = (
    # TRL >= 1.6: SDFTTrainer._compute_rollout_logps
    "if self.args.gradient_accumulation_steps % generate_every != 0:",
    # TRL 1.0 - 1.5: inline in SDFTTrainer._build_buffered_batch
    "if not self.generate_from_teacher and self.args.gradient_accumulation_steps % generate_every != 0:",
)
# An override of these outside TRL / the generated trainer may read inputs["old_per_token_logps"].
_SDFT_OLD_LOGPS_READERS = (
    "compute_loss",
    "training_step",
    "prediction_step",
    "_prepare_inputs",
    "_prepare_training_batch",
    "_build_buffered_batch",
    "sample_rollouts",
    "_compute_self_distillation_loss",
    "_compute_server_distillation_loss",
)


def _unsloth_sdft_needs_old_logps(trainer):
    if os.environ.get("UNSLOTH_SDFT_KEEP_OLD_LOGPS", "0") == "1":
        return True
    if getattr(trainer.args, "distillation_is_clip", None) is not None:
        return True
    handler = getattr(trainer, "callback_handler", None)
    for callback in getattr(handler, "callbacks", ()) or ():
        if getattr(callback, "on_self_distillation_batch_prepared", None) is not None:
            return True
    for name in _SDFT_OLD_LOGPS_READERS:
        owner = next((k for k in type(trainer).__mro__ if name in k.__dict__), None)
        if owner is None:
            continue
        module = getattr(owner, "__module__", "") or ""
        if module.split(".")[0] in ("trl", "transformers"):
            continue
        if owner.__name__ in ("UnslothSDFTTrainer", "_UnslothSDFTTrainer"):
            continue
        return True
    return False


def sdft_trainer_skip_unread_old_logps(function_name, function):
    if function_name not in ("_compute_rollout_logps", "_build_buffered_batch"):
        return function
    if "_unsloth_sdft_needs_old_logps" in function:
        return function
    for anchor in _SDFT_OLD_LOGPS_ANCHORS:
        new = _unsloth_replace_block(
            function,
            (anchor,),
            (
                "from unsloth.models.rl_replacements import _unsloth_sdft_needs_old_logps",
                anchor[:-1] + " and _unsloth_sdft_needs_old_logps(self):",
            ),
        )
        if new is not None:
            return new
    return function


RL_FUNCTIONS["sdft_trainer"].append(sdft_trainer_skip_unread_old_logps)


def _unsloth_paged_generation_supported(model, enabled):
    """Unsloth's fast forwards do not read transformers' paged KV cache, so generate_batch fails every request."""
    if not enabled or isinstance(model, str):
        return enabled
    base = model
    get_base_model = getattr(base, "get_base_model", None)
    if callable(get_base_model):
        try:
            base = get_base_model()
        except Exception:
            pass
    modules = [base, getattr(base, "model", None)]
    for module in modules:
        forward = getattr(type(module), "forward", None) if module is not None else None
        owner = getattr(forward, "__module__", "") or ""
        if owner.split(".")[0].startswith("unsloth"):
            logger.warning(
                "Unsloth: transformers paged / continuous batching generation does not run on Unsloth's fast "
                "forward, so this trainer generates with model.generate instead. Use fast_inference = True for "
                "vLLM rollouts."
            )
            return False
    return enabled


def rl_trainer_paged_generation_fallback(function_name, function):
    if function_name != "__init__":
        return function
    return re.sub(
        r"\n(\s+)self\.(use_transformers_paged|use_transformers_continuous_batching) = args\.\2\n",
        r"\n\1from unsloth.models.rl_replacements import _unsloth_paged_generation_supported\n"
        r"\1self.\2 = _unsloth_paged_generation_supported(model, args.\2)\n",
        function,
        count = 1,
    )


RL_FUNCTIONS["grpo_trainer"].append(rl_trainer_paged_generation_fallback)
RL_FUNCTIONS["rloo_trainer"].append(rl_trainer_paged_generation_fallback)


def _unsloth_follow_trainer_temperature(trainer):
    """Pass a later trainer.temperature on to the samplers, which keep __init__'s value (None: generation_kwargs set it)."""
    temperature = trainer.temperature
    if getattr(trainer, "_unsloth_rollout_temperature", None) in (None, temperature):
        return
    trainer._unsloth_rollout_temperature = temperature
    for name in ("generation_config", "vllm_generation"):
        sampler = getattr(trainer, name, None)
        if sampler is not None:
            sampler.temperature = temperature
    kwargs = getattr(trainer, "generation_kwargs", None)
    if isinstance(kwargs, dict) and "temperature" in kwargs:
        kwargs["temperature"] = temperature


def rl_trainer_follow_temperature(function_name, function):
    if function_name != "_generate_and_score_completions":
        return function
    return _insert_after_docstring(function, ["_unsloth_follow_trainer_temperature(self)"])


def rloo_trainer_follow_temperature(function_name, function):
    import trl.trainer.utils as trl_utils

    # RLOO's loss keeps __init__'s temperature in this head, so its sampler must too.
    if hasattr(trl_utils, "add_fused_lm_head"):
        return function
    return rl_trainer_follow_temperature(function_name, function)


RL_FUNCTIONS["grpo_trainer"].append(rl_trainer_follow_temperature)
RL_FUNCTIONS["rloo_trainer"].append(rloo_trainer_follow_temperature)
for _temperature_trainer in ("grpo_trainer", "rloo_trainer"):
    RL_PRE_ITEMS[_temperature_trainer].append(
        inspect.getsource(_unsloth_follow_trainer_temperature)
    )
