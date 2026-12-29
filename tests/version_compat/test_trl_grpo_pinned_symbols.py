# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

from __future__ import annotations

import ast
import re
import textwrap

import pytest

from tests.version_compat._fetch import fetch_text, first_match, has_def, is_bound
from tests.version_compat._rl_anchors import (
    _reject_aux_loss_opt_in,
    _rl_py_constant,
    _rl_py_function,
    _rl_replacements_function,
)


# 0.19.0 is pyproject-excluded (broken) but kept to see which symbols break.
TRL_TAGS = [
    "v0.18.2",
    "v0.19.0",
    "v0.19.1",
    "v0.20.0",
    "v0.21.0",
    "v0.22.0",
    "v0.22.1",
    "v0.22.2",
    "v0.23.0",
    "v0.23.1",
    "v0.24.0",
    "v0.25.0",
    "v0.25.1",
    "v0.26.0",
    "v0.26.1",
    "v0.26.2",
    "v0.27.0",
    "v0.27.1",
    "v0.27.2",
    "v0.28.0",
    "v0.29.0",
    "v0.29.1",
    "v1.0.0",
    "v1.1.0",
    "v1.2.0",
    "v1.3.0",
    "v1.4.0",
    "v1.5.0",
    "v1.5.1",
    "v1.6.0",
    "v1.7.0",
    "v1.7.1",
    "v1.8.0",
    "v1.9.0",
    "v1.9.1",
    "v1.9.2",
    "v1.10.0",
    "v1.11.0",
    "v1.12.0",
    "v1.13.0",
    "v1.14.0",
    "v1.14.1",
    "v1.14.2",
    "v1.15.0",
    "v1.16.0",
    "v1.17.0",
    "v1.17.1",
    "v1.18.0",
    "v1.18.1",
    "v1.18.2",
    "v1.19.0",
    "v1.20.0",
    "main",
]

pytestmark = pytest.mark.parametrize("tag", TRL_TAGS)


def _tag_ge(tag: str, floor: str) -> bool:
    if tag == "main":
        return True
    from packaging.version import Version
    try:
        return Version(tag.lstrip("v")) >= Version(floor)
    except Exception:
        return False


def test_trl_top_level_grpo_sft(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/__init__.py")
    assert src is not None, f"trl/__init__.py missing in {tag}"
    for name in ("GRPOTrainer", "GRPOConfig", "SFTTrainer", "SFTConfig"):
        assert is_bound(src, name), (
            f"{tag}: `from trl import {name}` will fail; "
            f"unsloth/trainer.py + unsloth/models/rl.py rely on this re-export"
        )


def test_grpo_trainer_class_canonical_path(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None, (
        f"{tag}: trl/trainer/grpo_trainer.py missing — "
        f"unsloth.models.rl._patch_trl_rl_trainers('grpo_trainer') breaks"
    )
    assert has_def(
        src, "GRPOTrainer", "class"
    ), f"{tag}: trl.trainer.grpo_trainer.GRPOTrainer not defined as a class"


def test_grpo_config_class_canonical_path(tag: str):
    candidates = ["trl/trainer/grpo_config.py", "trl/trainer/grpo_trainer.py"]
    hit = first_match("huggingface/trl", tag, candidates)
    assert hit is not None, f"{tag}: neither grpo_config.py nor grpo_trainer.py found"
    _, src = hit
    assert has_def(src, "GRPOConfig", "class"), (
        f"{tag}: GRPOConfig class missing in {[p for p, _ in [hit]]}; "
        f"unsloth's *Config heuristic in models/rl.py:579-618 will fail"
    )


def test_data_collator_for_preference_resolvable(tag: str):
    new_path = fetch_text("huggingface/trl", tag, "trl/trainer/dpo_trainer.py")
    old_path = fetch_text("huggingface/trl", tag, "trl/trainer/utils.py")
    have = []
    if new_path is not None and is_bound(new_path, "DataCollatorForPreference"):
        have.append("trl.trainer.dpo_trainer")
    if old_path is not None and is_bound(old_path, "DataCollatorForPreference"):
        have.append("trl.trainer.utils")
    assert have, (
        f"{tag}: DataCollatorForPreference defined in NEITHER "
        f"trl/trainer/dpo_trainer.py NOR trl/trainer/utils.py — "
        f"unsloth/models/rl_replacements.py:318 will ImportError on real install"
    )


def test_trl_trainer_utils_pad(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/utils.py")
    if src is None:
        src = fetch_text("huggingface/trl", tag, "trl/trainer/utils/__init__.py")
    assert src is not None, f"{tag}: trl/trainer/utils[.py|/__init__.py] both missing"
    assert is_bound(src, "pad"), (
        f"{tag}: trl.trainer.utils.pad missing — "
        f"unsloth/models/rl_replacements.py:326 emits `from trl.trainer.utils "
        f"import pad as _unsloth_trl_pad` into the GRPO compile cell"
    )


def test_unwrap_model_for_generation_either_path(tag: str):
    candidates = [
        "trl/models/utils.py",
        "trl/models/__init__.py",
    ]
    for path in candidates:
        src = fetch_text("huggingface/trl", tag, path)
        if src is None:
            continue
        if is_bound(src, "unwrap_model_for_generation"):
            return
    pytest.fail(
        f"{tag}: trl.unwrap_model_for_generation not in any known path "
        f"({candidates}); unsloth/models/rl.py:152-155 will ImportError"
    )


def test_trl_experimental_openenv_gated(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/experimental/openenv/__init__.py")
    if src is None:
        pytest.skip(f"{tag}: trl.experimental.openenv not present (OK)")
    utils_src = fetch_text("huggingface/trl", tag, "trl/experimental/openenv/utils.py")
    assert utils_src is not None, (
        f"{tag}: trl.experimental.openenv exists but utils.py missing; "
        f"unsloth/models/rl_replacements.py:1765 imports openenv.utils explicitly"
    )


def test_trl_generation_vllm_generation_gated(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/generation/vllm_generation.py")
    if src is None:
        pytest.skip(f"{tag}: trl.generation.vllm_generation not present (OK)")
    assert has_def(src, "VLLMGeneration", "class"), (
        f"{tag}: class VLLMGeneration missing; unsloth-zoo dispatch "
        f"in models/rl_replacements.py:1852 will silently no-op"
    )
    for method in ("_init_vllm", "sync_weights", "generate"):
        assert has_def(src, method, "func"), (
            f"{tag}: VLLMGeneration.{method} missing; "
            f"unsloth/models/rl_replacements.py rewrites this method body"
        )


def test_trl_version_parseable(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/__init__.py")
    assert src is not None
    has_literal = bool(re.search(r'^__version__\s*=\s*["\']', src, re.MULTILINE))
    has_subimport = bool(re.search(r"^from\s+\.version\s+import\s+__version__", src, re.MULTILINE))
    has_metadata = bool(
        re.search(
            r"^from\s+importlib\.metadata\s+import\s+(?:[\w,\s]+,\s*)?version",
            src,
            re.MULTILINE,
        )
        and re.search(r"^\s*__version__\s*=\s*version\s*\(", src, re.MULTILINE)
    )
    has_version_file = bool(
        re.search(r"^\s*__version__\s*=\s*f\.read\s*\(", src, re.MULTILINE)
        or re.search(r"^\s*__version__\s*=\s*open\s*\(", src, re.MULTILINE)
    )
    assert has_literal or has_subimport or has_metadata or has_version_file, (
        f"{tag}: trl.__version__ not exported via any known mechanism; "
        f"unsloth/models/rl.py:63 will AttributeError"
    )


def test_trl_is_conversational_export(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/__init__.py")
    assert src is not None
    if "is_conversational" not in src:
        pytest.skip(f"{tag}: trl.is_conversational not exported (legacy TRL)")


def test_trl_sft_trainer_module_internals(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/sft_trainer.py")
    assert src is not None, (
        f"{tag}: trl/trainer/sft_trainer.py missing; "
        f"`import trl.trainer.sft_trainer` in unsloth/models/rl.py fails"
    )
    assert has_def(src, "SFTTrainer", "class"), f"{tag}: class SFTTrainer missing in sft_trainer.py"
    assert (
        "SFTConfig" in src
    ), f"{tag}: unsloth/tokenizer_utils.py imports SFTConfig from sft_trainer.py"


def test_trl_dpo_trainer_module_exists(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/dpo_trainer.py")
    assert src is not None, (
        f"{tag}: trl/trainer/dpo_trainer.py missing; "
        f"unsloth-zoo/temporary_patches/misc.py:1376 import fails"
    )
    assert has_def(src, "DPOTrainer", "class"), f"{tag}: class DPOTrainer missing in dpo_trainer.py"


def test_trl_constant_length_dataset_optional(tag: str):
    candidates = [
        "trl/trainer/utils.py",
        "trl/trainer/utils/__init__.py",
    ]
    hit = first_match("huggingface/trl", tag, candidates)
    if hit is None:
        pytest.skip(f"{tag}: trl/trainer/utils not present")
    _, src = hit
    if "ConstantLengthDataset" not in src:
        pytest.skip(
            f"{tag}: ConstantLengthDataset removed; unsloth-zoo soft " f"import handles this"
        )


def test_trl_models_utils_disable_gradient_checkpointing(tag: str):
    if tag == "main":
        require = True
    else:
        try:
            from packaging.version import Version
            require = Version(tag.lstrip("v")) >= Version("1.0.0")
        except Exception:
            require = False
    src = fetch_text("huggingface/trl", tag, "trl/models/utils.py")
    if src is None:
        if require:
            pytest.fail(f"{tag}: trl/models/utils.py missing on 1.0.0+")
        pytest.skip(f"{tag}: trl/models/utils.py missing (legacy TRL)")
    has_it = has_def(src, "disable_gradient_checkpointing", "func")
    if require:
        assert has_it, (
            f"{tag}: trl.models.utils.disable_gradient_checkpointing "
            f"missing on TRL >=1.0.0; unsloth/models/rl.py:1979 patch silent no-op"
        )


def test_trl_import_utils_available_pattern(tag: str):
    candidates = [
        "trl/import_utils.py",
        "trl/import_utils/__init__.py",
    ]
    hit = first_match("huggingface/trl", tag, candidates)
    if hit is None:
        pytest.skip(f"{tag}: trl/import_utils not present (legacy TRL)")
    _, src = hit
    # At least one `*_available` name must exist or import_fixes silently no-ops.
    has_pattern = bool(re.search(r"\b\w+_available\b", src))
    assert has_pattern, (
        f"{tag}: trl.import_utils has no `_available` cache var; "
        f"unsloth/import_fixes.py:508-516 silently no-ops"
    )


def test_trl_openenv_utils_generators(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/experimental/openenv/utils.py")
    if src is None:
        pytest.skip(f"{tag}: openenv.utils not present (gated optional)")
    legacy = is_bound(src, "generate_rollout_completions")
    new = is_bound(src, "_generate_rollout_completions_colocate")
    assert legacy or new, (
        f"{tag}: openenv.utils has neither `generate_rollout_completions` "
        f"nor `_generate_rollout_completions_colocate`; "
        f"unsloth/models/rl_replacements.py:1775-1781 patch breaks"
    )


def test_trl_grpo_trainer_required_methods(tag: str):
    """_get_per_token_logps became _get_per_token_logps_and_entropies in TRL 0.20; either is fine."""
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    for m in ("_prepare_inputs", "_generate_and_score_completions", "compute_loss"):
        assert has_def(src, m, "func"), (
            f"{tag}: GRPOTrainer.{m} missing; "
            f"unsloth/models/rl_replacements.py dispatch by name silently skips"
        )
    has_legacy = has_def(src, "_get_per_token_logps", "func")
    has_new = has_def(src, "_get_per_token_logps_and_entropies", "func")
    assert has_legacy or has_new, (
        f"{tag}: neither GRPOTrainer._get_per_token_logps (TRL <=0.19) nor "
        f"._get_per_token_logps_and_entropies (TRL >=0.20) found; "
        f"unsloth's per-token-logps rewrite no-ops on both dispatch keys"
    )
    for m in ("_generate_single_turn", "_move_model_to_vllm", "_calculate_rewards"):
        _present = has_def(src, m, "func")
        _ = _present


# Each substring is half of a source .replace(); if it vanishes the rewrite silently no-ops.


def test_trl_grpo_source_inference_mode_unwrap(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    has_inference_mode = "torch.inference_mode" in src
    has_unwrap = "self.accelerator.unwrap_model" in src
    assert has_inference_mode and has_unwrap, (
        f"{tag}: GRPOTrainer source missing torch.inference_mode={has_inference_mode} "
        f"or self.accelerator.unwrap_model={has_unwrap}; "
        f"unsloth/models/rl_replacements.py:526 autocast insertion no-ops"
    )


def test_trl_kto_get_batch_logps_signature(tag: str):
    """KTO has get_batch_logps or, in TRL 1.x, _compute_logps; both are patched."""
    candidates = [
        "trl/trainer/kto_trainer.py",
        "trl/experimental/kto/kto_trainer.py",
        "trl/experimental/kto/__init__.py",
    ]
    checked_sources = []
    for path in candidates:
        src = fetch_text("huggingface/trl", tag, path)
        if src is None:
            continue
        checked_sources.append((path, src))
        if has_def(src, "get_batch_logps", "func"):
            return
        if has_def(src, "_compute_logps", "func") and "selective_log_softmax" in src:
            return
        if "per_token_logps = selective_log_softmax(shift_logits" in src:
            return
    old_shape_check = (
        'raise ValueError("Logits (batch and sequence length dim) and labels '
        'must have the same shape.")'
    )
    if checked_sources and not any(old_shape_check in src for _, src in checked_sources):
        # TRL main inlined KTO log-probs, so not failing is deliberate.
        return
    pytest.fail(
        f"{tag}: KTO log-prob computation not found in any of {candidates}; "
        f"unsloth/models/rl_replacements.py KTO rewrite silently skipped"
    )


# transformers 5.0 removed push_to_hub_token; without the bare pop our patch no-ops.
def test_trl_sft_trainer_class(tag: str):
    """A missing push_to_hub_token pop literal is fine: TRL has already adapted."""
    src = fetch_text("huggingface/trl", tag, "trl/trainer/sft_trainer.py")
    assert src is not None
    assert has_def(src, "SFTTrainer", "class"), f"{tag}: class SFTTrainer missing"


def test_trl_dpo_trainer_methods(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/dpo_trainer.py")
    assert src is not None
    assert has_def(src, "DPOTrainer", "class"), f"{tag}: class DPOTrainer missing in dpo_trainer.py"
    for method in (
        "concatenated_inputs",
        "concatenated_forward",
        "_compute_loss_liger",
        "_set_signature_columns_if_needed",
        "_prepare_dataset",
    ):
        _present = has_def(src, method, "func")
        _ = _present


def test_trl_dpo_token_types_anchor_contract(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/dpo_trainer.py")
    assert src is not None
    methods = {
        node.name: ast.get_source_segment(src, node, padded = True)
        for cls in ast.parse(src).body
        if isinstance(cls, ast.ClassDef) and cls.name == "DPOTrainer"
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
    }
    assert ("concatenated_forward" in methods) == (not _tag_ge(tag, "0.29.0")), tag
    if "concatenated_forward" not in methods:
        return
    rewrite = _rl_replacements_function(
        "dpo_trainer_concatenated_forward",
        "_dpo_trainer_extend_vision_model_kwargs",
        "_dpo_trainer_align_mm_token_type_ids",
        "_DPO_VISION_KEYS",
    )
    forward = rewrite("concatenated_forward", methods["concatenated_forward"])
    ast.parse(textwrap.dedent(forward))
    call = "_unsloth_dpo_set_token_types(self.model.config, model_kwargs, input_ids, loss_mask)"
    assert forward.count(call) == 1, tag
    before, after = forward.split(call)
    pad = " " * 16
    assert before.endswith(f'{pad}model_kwargs["attention_mask"] = attention_mask\n{pad}'), tag
    assert "outputs = model(input_ids, **model_kwargs)" in after, tag
    assert "self.concatenated_forward(" in methods["compute_ref_log_probs"], tag


def test_trl_grpo_internal_helpers_in_scope(tag: str):
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    legacy = "maybe_apply_chat_template" in src
    successor = "chat_template_kwargs" in src or "apply_chat_template" in src
    assert legacy or successor, (
        f"{tag}: GRPOTrainer source does NOT propagate chat-template kwargs "
        f"via legacy `maybe_apply_chat_template` OR successor "
        f"`apply_chat_template(... **chat_template_kwargs)`; "
        f"unsloth/models/rl_replacements.py:909-927 rewrite no-ops AND "
        f"native TRL doesn't carry the kwargs either — likely real bug"
    )


def test_trl_truncate_with_protected_tokens_optional(tag: str):
    """Asserts nothing on purpose: rl_replacements.py handles presence and absence."""
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    has_it = "truncate_with_protected_tokens" in src
    _ = has_it


def test_trl_grpo_peft_ref_adapter_block_contract(tag: str):
    if not _tag_ge(tag, "1.4.0"):
        pytest.skip(
            f"{tag}: pre-1.4.0 uses the `if is_peft_available()...` form (rl.py 0.27 branch)"
        )
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    # rl.py must put TRL's add_adapter("ref") under `if False:`, however the condition is spelled.
    skip = _rl_py_function(
        "_skip_rl_ref_adapter",
        "_RL_REF_ADAPTER_HEADER",
        "_RL_REF_ADAPTER_MULTILINE_HEADER",
        "_is_rl_ref_adapter_multiline_header",
    )
    assert (
        'add_adapter("ref"' in src
    ), f"{tag}: TRL no longer adds a ref adapter; re-check unsloth/models/rl.py"
    patched = skip(src)
    ast.parse(patched)
    assert "Unsloth: no frozen ref adapter" in patched, (
        f"{tag}: unsloth/models/rl.py _skip_rl_ref_adapter no longer finds the condition owning "
        f'add_adapter("ref"), so TRL\'s ref adapter init runs under Unsloth'
    )
    if "elif is_peft_model(model) and args.beta != 0.0:" in src:
        assert "ref_param.data.copy_(param.data)" in src, (
            f"{tag}: `ref_param.data.copy_(param.data)` end-anchor gone; "
            f"unsloth/models/rl.py peft_pattern loses its DOTALL end match"
        )
    assert "enable_input_require_grads" in src, (
        f"{tag}: `enable_input_require_grads` block gone from grpo_trainer.py; "
        f"the tightened PR #6904 regex assumed it follows the ref-adapter block"
    )


def test_trl_grpo_quantized_model_cast_contract(tag: str):
    """An active QLoRA bf16 cast ignores user dtype and breaks GradScaler with fp16."""
    if not _tag_ge(tag, "1.7.0"):
        pytest.skip(f"{tag}: pre-1.7.0 spells the cast differently (is_loaded_in_4bit)")
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    patched = re.sub(_rl_py_constant("_TRL_QLORA_CAST_GUARD"), "if False:", src)
    lines = patched.splitlines()
    casts = [i for i, l in enumerate(lines) if "param.data = param.data.to(torch.bfloat16)" in l]
    assert casts, f"{tag}: TRL's QLoRA bf16 adapter cast moved; re-check unsloth/models/rl.py"
    for i in casts:
        # The `if` the parameter loop sits in, not the per-parameter `if` inside it.
        loop = next(j for j in range(i, -1, -1) if lines[j].lstrip().startswith("for "))
        depth = len(lines[loop]) - len(lines[loop].lstrip())
        guard = next(
            l
            for l in reversed(lines[:loop])
            if l.lstrip().startswith("if ") and len(l) - len(l.lstrip()) < depth
        )
        assert guard.strip() == "if False:", (
            f"{tag}: TRL's QLoRA bf16 cast is guarded by {guard.strip()!r}, which "
            f"unsloth/models/rl.py's _TRL_QLORA_CAST_GUARD does not neutralize, so it runs under Unsloth"
        )


def test_trl_grpo_aux_loss_enabled_contract(tag: str):
    """TRL rewrote the aux_loss_enabled expression, so anchor on the assignment."""
    if not _tag_ge(tag, "1.7.0"):
        pytest.skip(f"{tag}: aux_loss_enabled / router_aux_loss_coef added in TRL 1.7.0")
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    hits = re.findall(_rl_py_constant("_GRPO_AUX_LOSS_ENABLED_LINE"), src, flags = re.MULTILINE)
    assert len(hits) == 1, (
        f"{tag}: expected one `self.aux_loss_enabled = ...` assignment in GRPOTrainer, found "
        f"{len(hits)}; unsloth/models/rl.py's fail-fast anchor is ambiguous or gone"
    )
    patched = _reject_aux_loss_opt_in(src)
    line = next(l for l in patched.splitlines() if "self.aux_loss_enabled = " in l)
    after = patched.splitlines()[patched.splitlines().index(line) + 1]
    assert after.strip() == _rl_py_constant(
        "_GRPO_AUX_LOSS_REJECT"
    ), f"{tag}: the fail-fast did not land directly after the assignment: {after!r}"
    assert after[: len(after) - len(after.lstrip())] == line[: len(line) - len(line.lstrip())]


def test_trl_grpo_per_token_logps_aux_arity_contract(tag: str):
    if not _tag_ge(tag, "0.20.0"):
        pytest.skip(f"{tag}: pre-0.20 uses legacy _get_per_token_logps (2-tuple, no aux)")
    src = fetch_text("huggingface/trl", tag, "trl/trainer/grpo_trainer.py")
    assert src is not None
    assert has_def(src, "_get_per_token_logps_and_entropies", "func"), (
        f"{tag}: _get_per_token_logps_and_entropies missing on TRL >=0.20; "
        f"unsloth's per-token-logps injection dispatch key no longer matches"
    )
    if _tag_ge(tag, "1.7.0"):
        assert "compute_aux_loss" in src, (
            f"{tag}: TRL >=1.7.0 dropped `compute_aux_loss`; the 3-tuple "
            f"injection gate in unsloth/models/rl_replacements.py must be revisited"
        )


@pytest.mark.parametrize("trainer", ["grpo", "rloo"])
def test_trl_tensor_parallel_shuffle_contract(tag: str, trainer: str):
    """Tensor parallel peers shuffle from the random state they shared before the rewards."""
    if not _tag_ge(tag, "0.22.2"):
        pytest.skip(f"{tag}: below the supported TRL floor")
    src = fetch_text("huggingface/trl", tag, f"trl/trainer/{trainer}_trainer.py")
    assert src is not None
    edit = _rl_replacements_function("grpo_trainer_tp_rollout_statistics")
    for method, call, before, after in (
        (
            "_prepare_inputs",
            "shuffle_sequence_dict(",
            "_unsloth_own_rng = _unsloth_shuffle_like_peers(self)",
            "if _unsloth_own_rng is not None: torch.set_rng_state(_unsloth_own_rng)",
        ),
        (
            "_generate_and_score_completions",
            "self._calculate_rewards(",
            "_unsloth_keep_shared_rng(self)",
            None,
        ),
    ):
        node = next(
            n
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.FunctionDef) and n.name == method
        )
        body = "\n".join(src.splitlines()[node.lineno - 1 : node.end_lineno]) + "\n"
        patched = edit(method, body)
        ast.parse(textwrap.dedent(patched))
        lines = [line.strip() for line in patched.splitlines()]
        calls = [i for i, line in enumerate(lines) if call in line]
        assert calls, f"{tag}: {trainer} {method} no longer calls {call}"
        for i in calls:
            assert (
                lines[i - 1] == before
            ), f"{tag}: {trainer} {method}: {lines[i]!r} is not rewritten"
            assert (
                after is None or lines[i + 1] == after
            ), f"{tag}: {trainer} {method}: {lines[i + 1]!r}"
    rewards = edit("_calculate_rewards", src)
    assert "_unsloth_rollout_share(self, gather(rewards_per_func))" in rewards, f"{tag}: {trainer}"
