# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""DiffusionGemma block-diffusion SFT objective matching TRL's examples/sft_diffusion_gemma recipe."""

import contextlib

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache

from .diffusion_loss import chunked_cross_entropy, compile_loss
from .diffusion_profiles import DiffusionProfile, register_diffusion_profile, unwrap_diffusion_model

__all__ = ["DiffusionGemmaProfile"]

try:
    from trl.trainer.utils import maybe_gather_lm_head_ctx as _gather_lm_head
except ImportError:  # trl < 1.x: no ZeRO-3 aware helper, plain access is fine off ZeRO-3

    def _gather_lm_head(*params):
        return contextlib.nullcontext()


def _find_attr(model, name):
    seen = set()
    stack = [model]
    while stack:
        m = stack.pop()
        if m is None or id(m) in seen:
            continue
        seen.add(id(m))
        value = m.__dict__.get(name) if hasattr(m, "__dict__") else None
        if value is not None:
            return value
        stack += [
            getattr(m, "base_model", None),
            getattr(m, "model", None),
            getattr(m, "module", None),
        ]
    return None


def _eos_token_id(model):
    eos = _find_attr(model, "_unsloth_diffusion_eos_token_id")
    if eos is None:
        config = model.config
        eos = getattr(getattr(config, "text_config", config), "eos_token_id", None)
        if eos is None:
            eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    if eos is None:
        raise ValueError(
            "Unsloth: DiffusionGemma training needs an eos_token_id to fill the canvas."
        )
    return int(eos)


class _DiffusionGemmaPrefixCache(DynamicCache):
    """Keep the sampled prefix for decoding while the encoder processes the full AR sequence."""

    def __init__(
        self,
        ddp_cache_data = None,
        *,
        config = None,
        prefix_indices = None,
    ):
        super().__init__(ddp_cache_data = ddp_cache_data, config = config)
        self.prefix_indices = prefix_indices

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # The encoder attends to the full returned K/V; only the stored decoder context is regathered.
        keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        layer = self.layers[layer_idx]
        cache_length = layer.keys.shape[-2]
        indices = self.prefix_indices[:, self.prefix_indices.shape[1] - cache_length :]
        indices = indices.to(keys.device)[:, None, :, None]
        layer.keys = keys.gather(2, indices.expand(-1, keys.shape[1], -1, keys.shape[-1]))
        layer.values = values.gather(2, indices.expand(-1, values.shape[1], -1, values.shape[-1]))
        return keys, values


_PREFIX_INDICES_KWARG = "_unsloth_diffusion_prefix_indices"


def _forward_with_prefix_cache(model, model_kwargs, text_config, prefix_indices):
    if not isinstance(model, torch.nn.DataParallel):
        return model(
            **model_kwargs,
            past_key_values = _DiffusionGemmaPrefixCache(
                config = text_config, prefix_indices = prefix_indices
            ),
        )

    # DataParallel scatters tensors but shares Python objects: pass the indices as a tensor, build a cache per replica.
    def build_cache(module, args, kwargs):
        indices = kwargs.pop(_PREFIX_INDICES_KWARG, None)
        if indices is not None:
            kwargs["past_key_values"] = _DiffusionGemmaPrefixCache(
                config = text_config, prefix_indices = indices
            )
        return args, kwargs

    # DataParallel cannot gather DynamicCache outputs, and the loss never reads them.
    def drop_cache(module, args, output):
        if isinstance(output, dict) and any(isinstance(v, Cache) for v in output.values()):
            output = type(output)(**{k: v for k, v in output.items() if not isinstance(v, Cache)})
        return output

    handles = (
        model.module.register_forward_pre_hook(build_cache, with_kwargs = True),
        model.module.register_forward_hook(drop_cache),
    )
    try:
        return model(**model_kwargs, **{_PREFIX_INDICES_KWARG: prefix_indices})
    finally:
        for handle in handles:
            handle.remove()


def _encoder_has_dropout(encoder):
    # Only a deterministic encoder gives the conditioning pass the same prefix the gradient pass sees.
    for module in encoder.modules():
        if not module.training:
            continue
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p > 0:
            return True
        p = getattr(module, "attention_dropout", 0.0)
        if isinstance(p, (int, float)) and p > 0:
            return True
    return False


def _forward_self_conditioned(model, base, model_kwargs, text_config, prefix_indices, sc_mask):
    """One forward that encodes the prefix once: the no-grad conditioning decode reads the cache the
    gradient decode reads, so the encoder (and its prefix cache) is not run a second time."""
    decoder = base.model.decoder
    busy, conditioned = [], []

    def condition(module, args, kwargs):
        if busy:
            return None
        if args:
            raise RuntimeError(
                "Unsloth: DiffusionGemma's decoder must be called with keyword arguments."
            )
        busy.append(True)
        try:
            # Decoder-only call (no input_ids) through the full head: logits exactly as a separate pass gives.
            inner = {k: v for k, v in kwargs.items() if k != "self_conditioning_mask"}
            with torch.no_grad():
                logits = base(**inner).logits
        finally:
            busy.clear()
        conditioned.append(True)
        kwargs["self_conditioning_logits"] = logits
        kwargs["self_conditioning_mask"] = sc_mask
        return args, kwargs

    handle = decoder.register_forward_pre_hook(condition, with_kwargs = True)
    try:
        outputs = _forward_with_prefix_cache(model, model_kwargs, text_config, prefix_indices)
    finally:
        handle.remove()
    if not conditioned:
        raise RuntimeError(
            "Unsloth: DiffusionGemma's decoder never ran, so self-conditioning was not applied."
        )
    return outputs


class DiffusionGemmaProfile(DiffusionProfile):
    def prepare_model(self, model, tokenizer):
        tok = getattr(tokenizer, "tokenizer", tokenizer)
        eos = getattr(tok, "eos_token_id", None)
        if eos is not None:
            model._unsloth_diffusion_eos_token_id = int(eos)
        return model

    def compute_loss(
        self,
        model,
        inputs,
        args,
        num_items_in_batch = None,
    ):
        eps = self.option(args, "diffusion_eps")
        sc_p = self.option(args, "diffusion_self_conditioning_p")
        ar_weight = self.option(args, "diffusion_encoder_ar_weight")
        prediction_type = self.option(args, "diffusion_prediction_type")
        if prediction_type not in ("mean", "mean_loo"):
            raise ValueError(
                f"Unsloth: diffusion_prediction_type must be 'mean' or 'mean_loo', got {prediction_type!r}."
            )

        base = unwrap_diffusion_model(model)
        config = base.config
        text_config = config.text_config
        block_size = config.canvas_length
        vocab_size = text_config.vocab_size
        softcap = text_config.final_logit_softcapping
        eos_token_id = _eos_token_id(base)
        max_length = getattr(args, "max_length", None)

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        labels = inputs.get("labels")
        if labels is None:
            labels = input_ids.masked_fill(~attention_mask.bool(), -100)
        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        # The canvas covers the last supervised span only: the denoising loss needs one contiguous response.
        supervised = labels != -100
        positions = torch.arange(seq_len, device = device)
        span_starts = supervised & ~F.pad(supervised, (1, 0))[:, :-1]
        span_end = torch.where(supervised, positions, -1).amax(dim = 1)
        prefix_len = torch.where(span_starts, positions, -1).amax(dim = 1).clamp(min = 0)
        response_len = (span_end - prefix_len + 1) * (span_end >= 0)

        # A clipped response has no real end, so its EOS fill must not teach the model to stop there.
        if max_length is None:
            truncated = torch.zeros(batch_size, dtype = torch.bool, device = device)
        else:
            real_len = attention_mask.sum(dim = 1)
            truncated = (real_len >= max_length) & (span_end == real_len - 1)

        # One response block per example; the decoder sees the prompt plus clean blocks before it, nothing later.
        num_blocks = (response_len - 1).clamp(min = 0) // block_size + 1
        block_idx = (torch.rand(batch_size, device = device) * num_blocks).long()
        encoder_len = prefix_len + block_idx * block_size

        offsets = torch.arange(block_size, device = device)
        abs_idx = (encoder_len[:, None] + offsets).clamp(max = seq_len - 1)
        in_response = offsets < (response_len - block_idx * block_size)[:, None]
        canvas_target = torch.where(in_response, input_ids.gather(1, abs_idx), eos_token_id)

        t = eps + (1 - 2 * eps) * torch.rand(batch_size, 1, device = device)
        corrupt = torch.rand(batch_size, block_size, device = device) < t
        random_tokens = torch.randint(vocab_size, (batch_size, block_size), device = device)
        canvas_ids = torch.where(corrupt, random_tokens, canvas_target)

        # Right-align each prefix so sliding layers keep the window ending at the sampled block, as inference does.
        prefix_positions = positions + encoder_len[:, None] - seq_len
        prefix_indices = prefix_positions.clamp(min = 0)
        cache_mask = (prefix_positions >= 0) & attention_mask.bool().gather(1, prefix_indices)
        canvas_mask = torch.ones(batch_size, block_size, dtype = torch.bool, device = device)
        model_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": canvas_ids,
            "decoder_attention_mask": torch.cat([cache_mask, canvas_mask], dim = 1),
            "decoder_position_ids": encoder_len[:, None] + offsets,
        }
        # Two-pass self-conditioning: a no-grad first decode supplies the logits, kept per example with prob p.
        encoder = getattr(getattr(base, "model", None), "encoder", None)
        decoder = getattr(getattr(base, "model", None), "decoder", None)
        if (
            sc_p > 0
            and isinstance(encoder, torch.nn.Module)
            and isinstance(decoder, torch.nn.Module)
            and not isinstance(model, torch.nn.DataParallel)
            and not _encoder_has_dropout(encoder)
        ):
            # Deterministic encoder: both decodes read one prefix cache, the encoder runs once with grad.
            sc_mask = torch.rand(batch_size, device = device) < sc_p
            outputs = _forward_self_conditioned(
                model, base, model_kwargs, text_config, prefix_indices, sc_mask
            )
        else:
            if sc_p > 0:
                with torch.no_grad():
                    model_kwargs["self_conditioning_logits"] = _forward_with_prefix_cache(
                        model, model_kwargs, text_config, prefix_indices
                    ).logits
                model_kwargs["self_conditioning_mask"] = (
                    torch.rand(batch_size, device = device) < sc_p
                )
            outputs = _forward_with_prefix_cache(model, model_kwargs, text_config, prefix_indices)

        # Flat CE over the whole canvas, corrupted and clean alike: the uniform kernel's ELBO has no 1/t weight.
        diffusion_target = canvas_target.masked_fill(truncated[:, None] & ~in_response, -100)
        # A row with no supervised token (completion truncated away) would otherwise train an all-EOS canvas.
        diffusion_target = diffusion_target.masked_fill((span_end < 0)[:, None], -100)
        diffusion_logits = outputs.logits
        if prediction_type == "mean_loo":
            # The softmax parameterises the leave-one-out posterior (arXiv 2605.22765): convert in fp32, ~log(K) nats.
            alpha = (1 - t).float()
            bump = torch.log1p(diffusion_logits.shape[-1] * alpha / (1 - alpha))
            diffusion_logits = diffusion_logits.float().scatter_add(
                2, canvas_ids.unsqueeze(-1), bump[:, :, None].expand(-1, block_size, 1)
            )
        # Eager under "auto": compiled chunks were 5-10% slower per step on DiffusionGemma-26B-A4B (B200) at equal memory.
        compiled = compile_loss(args, device, auto = False)
        # Sum / count instead of a mean: an all-ignored batch gives 0 (with grad), not NaN, and needs no branch.
        diffusion_sum, _, diffusion_count = chunked_cross_entropy(
            diffusion_logits, diffusion_target, compiled = compiled
        )
        diffusion_loss = diffusion_sum / diffusion_count.clamp_min(1)

        # Encoder AR co-loss straight from the hidden states: the [B, L, V] encoder logits never exist.
        lm_head = base.get_output_embeddings()
        hidden_states = outputs.encoder_last_hidden_state.to(lm_head.weight.dtype)
        ar_mask = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()
        ar_targets = torch.where(ar_mask, input_ids[:, 1:], -100)
        from .llama import fake_quantize_lm_head_inputs, lm_head_needs_forward

        if lm_head_needs_forward(lm_head):
            ar_sum, _, ar_count = chunked_cross_entropy(
                lm_head(hidden_states[:, :-1]), ar_targets, softcap = softcap, compiled = compiled
            )
        elif hasattr(lm_head.weight, "ds_id"):
            # ZeRO-3 re-partitions the head when the gather exits, so the projection must happen inside it
            # (autograd then keeps the gathered tensor); the fused path would re-read it in backward.
            with _gather_lm_head(lm_head.weight, lm_head.bias):
                encoder_hidden, weight = fake_quantize_lm_head_inputs(
                    lm_head, hidden_states[:, :-1], lm_head.weight
                )
                encoder_logits = F.linear(encoder_hidden, weight, lm_head.bias)
            ar_sum, _, ar_count = chunked_cross_entropy(
                encoder_logits, ar_targets, softcap = softcap, compiled = compiled
            )
        else:
            encoder_hidden, weight = fake_quantize_lm_head_inputs(
                lm_head, hidden_states[:, :-1], lm_head.weight
            )
            ar_sum, _, ar_count = chunked_cross_entropy(
                encoder_hidden,
                ar_targets,
                weight = weight,
                bias = lm_head.bias,
                softcap = softcap,
                compiled = compiled,
            )
        ar_loss = ar_sum / ar_count.clamp_min(1)

        loss = diffusion_loss + ar_weight * ar_loss
        metrics = {
            "diffusion_loss": diffusion_loss.detach(),
            "encoder_ar_loss": ar_loss.detach(),
            "mean_t": t.mean().detach(),
        }
        return loss, outputs, metrics


DIFFUSION_GEMMA_PROFILE = register_diffusion_profile(
    DiffusionGemmaProfile(
        name = "diffusion_gemma",
        model_types = ("diffusion_gemma", "diffusion_gemma4"),
        architectures = (
            "DiffusionGemmaForBlockDiffusion",
            "DiffusionGemma4ModelForBlockDiffusion",
            "DiffusionGemma4ForBlockDiffusion",
        ),
        noise = "uniform",
        # Encoder + decoder attention / dense MLP only; suffix targets would also wrap the self-conditioning block.
        lora_target_modules = (
            r".*model\.(encoder\.language_model|decoder)\.layers\.\d+\."
            r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
        ),
        defaults = {
            "diffusion_eps": 1e-4,
            "diffusion_self_conditioning_p": 0.5,
            "diffusion_encoder_ar_weight": 1.0,
            "diffusion_prediction_type": "mean",
            "attn_implementation": "eager",
        },
    )
)
