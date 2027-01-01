# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pp_gloo_train import MOE, moe_layer_modes  # noqa: E402
from test_pp_moe_checkpoint_gloo import CASES, _checkpoint, _close, _train  # noqa: E402

pytestmark = pytest.mark.timeout(900)
FAMILIES = (
    "qwen3_5_moe",
    "qwen4_exp",
    "qwen4_moe",
    "gemma4",
    "nemochonk",
    "qwen3_next",
    "muse_spark",
)
TEXT_MODELS = ("nemochonk", "qwen3_next")
SHARED = {"qwen3_next": "qwen3_next_noaux", "muse_spark": "muse_spark_vl"}
VOCAB = 128


def _tokenizer():
    import tokenizers
    import transformers

    vocab = {w: i for i, w in enumerate(["<unk>", "<pad>", "</s>", "<s>"])}
    vocab.update({f"t{i}": i for i in range(4, VOCAB)})
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok,
        unk_token = "<unk>",
        pad_token = "<pad>",
        eos_token = "</s>",
        bos_token = "<s>",
        model_input_names = ["input_ids", "attention_mask"],
    )


def _qwen(family):
    import transformers
    from test_pp_mm_moe_aux_gloo import MEDIA, QWEN4EXP, TEXT, VISION

    text = dict(TEXT, vocab_size = 512, pad_token_id = 1, eos_token_id = 2, bos_token_id = 3)
    if family == "qwen3_5_moe":
        prefix = "Qwen3_5Moe"
    else:
        text.update(QWEN4EXP, indexer_budget = 16, eos_token_id = 2, bos_token_id = 3)
        prefix = {"qwen4_exp": "Qwen4Exp", "qwen4_moe": "Qwen4Moe"}[family]
        text.update({"num_mtp_layers": 0} if family == "qwen4_moe" else {})
    config = getattr(transformers, prefix + "Config")(
        text_config = text, vision_config = VISION, **MEDIA
    )
    return getattr(transformers, prefix + "ForConditionalGeneration")(config)


def _gemma4():
    import transformers

    text = dict(
        vocab_size = VOCAB,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 4,
        layer_types = ["sliding_attention"] * 3 + ["full_attention"],
        sliding_window = 16,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        hidden_size_per_layer_input = 0,
        enable_moe_block = True,
        num_experts = 4,
        top_k_experts = 2,
        moe_intermediate_size = 32,
        max_position_embeddings = 256,
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
    )
    vision = dict(
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        patch_size = 4,
        position_embedding_size = 32,
    )
    config = transformers.Gemma4Config(
        text_config = text,
        vision_config = vision,
        audio_config = None,
        image_token_id = 120,
        video_token_id = 121,
        audio_token_id = 122,
        boi_token_id = 123,
        eoi_token_id = 124,
        boa_token_id = 125,
        eoa_token_id = 126,
    )
    return transformers.Gemma4ForConditionalGeneration(config)


def _save(family, path):
    if family == "nemochonk":
        import _nemochonk_reference
        from unsloth.models.nemochonk.convert import convert_checkpoint

        params = _nemochonk_reference.params(idx_topk = 6, pattern = "MEM-*EME")
        params["vocab_size"] = VOCAB
        _nemochonk_reference.make(path + "_released", params)
        convert_checkpoint(path + "_released", path)
    else:
        torch.manual_seed(0)
        if family in SHARED:
            from test_qwen4_cp_pp_families_gloo import _build_pp_candidate
            model = _build_pp_candidate(SHARED[family])[0]
            model.config.get_text_config().output_router_logits = False
        else:
            model = _gemma4() if family == "gemma4" else _qwen(family)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(("mlp.gate.weight", "router.proj.weight")):
                    p.normal_(0.0, 0.5)  # clear routes: rounding must not choose the experts
        model.save_pretrained(path)
    _tokenizer().save_pretrained(path)


def _close_grads(
    two,
    one,
    family,
    limits = (1e-5, 5e-3, 5e-3),
):
    # After step 0, Adam amplifies float32 rounding. Muse Spark's later gradients move 5% or more
    # from one rounding step in its start weights: only step 0 tells.
    for step, want in one["grads"].items():
        if step and family == "muse_spark":
            continue
        got = {**two[0]["grads"][step], **two[1]["grads"][step]}
        _close(got, want, limits[min(step, 2)])


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("family", FAMILIES)
def test_pp2_moe_family_matches_one_process(family, case, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    transformers = pytest.importorskip("transformers")
    trl = pytest.importorskip("trl")
    name = {"nemochonk": "nemotron_h"}.get(family, family)
    pytest.importorskip(f"transformers.models.{name}")
    if "router_aux_loss_coef" not in getattr(trl.SFTConfig, "__dataclass_fields__", {}):
        pytest.skip("this TRL's SFTConfig has no router_aux_loss_coef")
    four = CASES[case].get("four", 0)
    if four:
        pytest.importorskip("bitsandbytes")
    path = str(tmp_path / "model")
    _save(family, path)
    aux = family.startswith("qwen")  # the others have no router loss, or train with it off
    extra = {"TEST_LONGEST_FIRST": "1", "TEST_WRAPPER": str(int(family not in TEXT_MODELS))}
    if family == "gemma4" and not four:
        extra["TEST_DTYPE"] = "float64"  # float32 rounding grows over the steps on some CPUs.
    [one] = _train(str(tmp_path), "one", 1, path, CASES[case], aux, **extra)
    for compiled in (False, True) if torch.__version__ >= "2.13" else (False,):
        if compiled:
            extra.update(TEST_BLOCK_COMPILE = "1", TEST_OFFLOAD_HOOKS = "1")
        two = _train(str(tmp_path), f"two{int(compiled)}", 2, path, CASES[case], aux, **extra)
        for rank, res in enumerate(two):
            assert "PipelineParallel" in res["stage"] and f"stage {rank}" in res["stage"]
            assert res["memory"] == "gc" and res["compiled"] == ("block" if compiled else "eager")
            assert (res["packed"] > 0) == bool(four)
            if compiled:
                assert sum(b["compiled"] for b in res["blocks"].values()), res["blocks"]
                for b in res["blocks"].values():
                    assert not b["fallback"] + b["recompile_limit"] + b["compile_error"], b
            assert res["loss"] == pytest.approx(one["loss"], abs = 1e-3 if four else 5e-5)
        # Gemma 4 in 4-bit: one process moves 3.4e-3 by step 3 when its start weights differ by 4e-6.
        if four and family == "gemma4":
            limits = (1e-4, 1e-3, 2e-2)
        else:
            limits = (2e-3 if four else 1e-5, 5e-3, 5e-3)
        _close_grads(two, one, family, limits)
        assert not set(two[0]["weights"]) & set(two[1]["weights"])
        _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], 5e-3)


@pytest.mark.parametrize("mode", ["padding_free", "packing"])
@pytest.mark.parametrize("family", [*MOE, *(f for f in FAMILIES if f != "nemochonk")])
def test_pp2_moe_family_packed_rows_match_one_process(family, mode, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip(f"transformers.models.{family}")
    trl = pytest.importorskip("trl")
    if "router_aux_loss_coef" not in getattr(trl.SFTConfig, "__dataclass_fields__", {}):
        pytest.skip("this TRL's SFTConfig has no router_aux_loss_coef")
    path = str(tmp_path / "model")
    (_checkpoint if family in MOE else _save)(family, path)
    args = {
        "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
        "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
    }[mode]
    wrapper = str(int(family not in (*TEXT_MODELS, *MOE)))
    extra = dict(TEST_WRAPPER = wrapper, TEST_ROWS = "80", TEST_ARGS = json.dumps(args))
    if family == "gemma4":
        extra["TEST_DTYPE"] = "float64"
    packs = family in ("gemma4", "muse_spark", *MOE)
    aux = not packs and mode == "padding_free"
    # One process of Muse Spark with AVX2 instead of AVX-512: the fourth loss moves 9e-5, the weights 14%.
    muse = family == "muse_spark"
    case = CASES["lora_experts"]
    [one] = _train(str(tmp_path), "one", 1, path, case, aux, **extra)
    # Qwen's linear-attention layers make Unsloth pad documents, not pack them.
    assert any("position_ids" in keys for keys in one["seen"]) == packs, one["seen"][:1]
    if packs and mode == "padding_free":
        extra["TEST_ARGS"] = json.dumps(dict(args, padding_free = False))
        [padded] = _train(str(tmp_path), "padded", 1, path, case, aux, **extra)
        assert not any("position_ids" in keys for keys in padded["seen"]), padded["seen"][:1]
        assert padded["loss"] == pytest.approx(one["loss"], abs = 3e-4 if muse else 5e-5)
        _close(padded["grads"][0], one["grads"][0], 5e-5)
        extra["TEST_ARGS"] = json.dumps(args)
    for compiled in moe_layer_modes():
        if compiled:
            extra.update(TEST_BLOCK_COMPILE = "1", TEST_OFFLOAD_HOOKS = "1", UNSLOTH_BLOCK_COMPILE = "1")
        two = _train(str(tmp_path), f"two{int(compiled)}", 2, path, case, aux, **extra)
        for rank, res in enumerate(two):
            assert f"stage {rank}" in res["stage"] and res["seen"] == one["seen"]
            blocks = res["blocks"].values()
            assert any(b["compiled"] for b in blocks) == compiled, res["blocks"]
            assert not any(
                b["fallback"] + b["recompile_limit"] + b["compile_error"] for b in blocks
            )
            assert not packs or res["fold"]["windows"] == 4, res["fold"]
            assert res["loss"][:3] == pytest.approx(one["loss"][:3], abs = 5e-5)
            assert res["loss"] == pytest.approx(one["loss"], abs = 3e-4 if muse else 5e-5)
        _close_grads(two, one, family, (1e-4 if muse else 1e-5, 5e-3, 5e-3))
        _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], 3e-2 if muse else 5e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_pp2_moe_family_with_a_loss_of_the_trainer_matches_one_process(family, tmp_path):
    """label_smoothing_factor makes the last stage run the trainer's own step (pp_driver)."""
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("transformers.models." + {"nemochonk": "nemotron_h"}.get(family, family))
    path = str(tmp_path / "model")
    _save(family, path)
    extra = dict(TEST_ARGS = json.dumps(dict(label_smoothing_factor = 0.1)))
    extra["TEST_WRAPPER"] = str(int(family not in TEXT_MODELS))
    if family == "gemma4":
        extra["TEST_DTYPE"] = "float64"
    [one] = _train(str(tmp_path), "one", 1, path, CASES["lora_experts"], False, **extra)
    two = _train(str(tmp_path), "two", 2, path, CASES["lora_experts"], False, **extra)
    for rank, res in enumerate(two):
        assert f"stage {rank}" in res["stage"]
        assert res["loss"] == pytest.approx(one["loss"], abs = 5e-5)
    _close_grads(two, one, family)
    _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], 5e-3)
