# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .loader_utils import DEFAULT_DEVICE_MAP
from ._cache_kwarg import pop_cache_kwarg
from .llama import *
import os
from ._utils import __version__, config_return_dict
from unsloth_zoo.utils import _get_dtype
from unsloth_zoo.hf_utils import dtype_from_config
from ..utils.packing import (
    get_packed_info_from_kwargs,
    mask_packed_boundary_labels,
    mask_packed_sequence_boundaries,
)
from ..context_parallel import get_cp_manager
from ..utils.attention_dispatch import (
    AttentionConfig,
    AttentionContext,
    context_parallel_attention,
    run_attention,
    SDPA,
    select_attention_backend,
    resolve_prefix_seg_info,
    applies_prefix_seg_info,
)
from .llama import (
    LlamaRotaryEmbedding,
    LlamaLinearScalingRotaryEmbedding,
    original_apply_qkv,
    original_apply_o,
    apply_logit_transforms,
    resolve_logit_scaling,
    resolve_logit_transforms,
    fake_quantize_lm_head_inputs,
    output_head_ce_not_fusable,
    output_head_weight,
    lm_head_needs_forward,
    output_head_not_fusable,
    _cache_as_legacy_tuple,
    _cached_prefill_defaults,
    _run_backbone,
    _scoring_output_hidden_states,
    logits_to_keep_tensor,
    slice_hidden_to_keep,
    unsloth_fsdp_unshard,
    _decode_graphs,
    _decode_logits,
    _decode_step_mask,
)
from transformers.models.mistral.modeling_mistral import (
    MistralAttention,
    MistralDecoderLayer,
    MistralModel,
    MistralForCausalLM,
)

# For Pytorch 2.1.1
try:
    from transformers.models.mistral.modeling_mistral import (
        MistralSdpaAttention,
        MistralFlashAttention2,
    )
except:
    MistralSdpaAttention = MistralAttention
    MistralFlashAttention2 = MistralAttention
from unsloth_zoo.utils import Version


@applies_prefix_seg_info
@context_parallel_attention
def MistralAttention_fast_forward(
    self,
    hidden_states: torch.Tensor,
    causal_mask: Optional[BlockDiagonalCausalMask] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    padding_mask: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    *args,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    if hasattr(self, "paged_attention"):
        del self.paged_attention_K
        del self.paged_attention_V
        del self.paged_attention
        del self.temp_QA
        del self.temp_KV
        del self.RH_Q
        del self.attention

    bsz, q_len, _ = hidden_states.size()

    n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
    n_groups = self.num_key_value_groups
    n_kv_heads = self.__dict__.get("_unsloth_tp_kv_heads", self.config.num_key_value_heads)
    head_dim = self.head_dim
    assert n_kv_heads * n_groups == n_heads

    Q, K, V = getattr(self, "apply_qkv", original_apply_qkv)(self, hidden_states)
    Q = Q.view(bsz, q_len, n_heads, head_dim).transpose(1, 2)
    K = K.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
    V = V.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
    seq_info = get_packed_info_from_kwargs(kwargs, Q.device)

    kv_seq_len = K.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]

    # Under context parallel this rank holds a shard of the sequence but its positions are global.
    cp_manager = get_cp_manager()
    rope_seq_len = kv_seq_len * cp_manager.size if cp_manager is not None else kv_seq_len

    # Extend RoPE dynamically to fit in VRAM; useful for LongRoPE.
    self.rotary_emb.extend_rope_embedding(V, seq_len = rope_seq_len)
    cos, sin = self.rotary_emb.get_cached(rope_seq_len, Q.device.index)

    rope_position_ids = position_ids if position_ids is not None else kwargs.get("position_ids")
    # Useful for LongRoPE
    Q, K = fast_rope_embedding(Q, K, cos, sin, rope_position_ids)

    if past_key_value is not None:
        K = torch.cat([past_key_value[0], K], dim = 2)
        V = torch.cat([past_key_value[1], V], dim = 2)
    # Incoming cache; past_key_value is reassigned below (eval keeps use_cache on).
    had_cache = past_key_value is not None
    past_key_value = (K, V) if use_cache else None

    sw_cfg = getattr(self.config, "sliding_window", None)
    # A non-positive window means no local attention: 0 would give an all-false SDPA mask.
    if sw_cfg is None or sw_cfg == "null" or (isinstance(sw_cfg, int) and sw_cfg <= 0):
        sw = kv_seq_len
    else:
        sw = sw_cfg
    # transformers' window: k > q - sliding_window, so flash's left window is sliding_window - 1.
    window_size = (-1, -1) if (kv_seq_len <= sw) else (sw - 1, sw - 1)

    # Packed rows always take varlen: dense flash would let a document attend into the one before it.
    use_varlen = seq_info is not None and not had_cache
    backend = SDPA if attention_mask is not None else select_attention_backend(use_varlen)
    attention_config = AttentionConfig(
        backend = backend,
        n_kv_heads = n_kv_heads,
        n_groups = n_groups,
        flash_dense_kwargs = {"causal": True, "window_size": window_size},
        flash_varlen_kwargs = {
            "dropout_p": 0.0,
            "causal": True,
            "softmax_scale": getattr(self, "softmax_scale", None),
            "window_size": window_size,
        },
    )
    # PrefixGrouper seg table rides in **kwargs; misuse (KV cache or padding mask) raises; None is default
    _pg_seg = resolve_prefix_seg_info(kwargs, past_key_value, attention_mask)
    context = AttentionContext(
        bsz = bsz,
        q_len = q_len,
        kv_seq_len = kv_seq_len,
        n_heads = n_heads,
        head_dim = head_dim,
        requires_grad = hidden_states.requires_grad,
        seq_info = seq_info,
        training = self.training,
        attention_mask = attention_mask,
        causal_mask = causal_mask,
        # SDPA needs the window too: training builds no 4D mask, so without it every sequence past
        # sliding_window attended its whole causal history.
        sliding_window = None if window_size == (-1, -1) else sw,
        prefix_seg_info = _pg_seg,
    )

    A = run_attention(config = attention_config, context = context, Q = Q, K = K, V = V)
    attn_output = A.reshape(bsz, q_len, n_heads * head_dim)
    attn_output = getattr(self, "apply_o", original_apply_o)(self, attn_output)
    attn_weights = None
    return attn_output, attn_weights, past_key_value


def MistralForCausalLM_fast_forward(
    self,
    input_ids: torch.LongTensor = None,
    causal_mask: Optional[BlockDiagonalCausalMask] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    num_logits_to_keep: Optional[int] = 0,
    logits_to_keep: Optional[int] = 0,
    *args,
    **kwargs,
) -> Union[Tuple, CausalLMOutputWithPast]:
    shift_labels = kwargs.pop("shift_labels", None)
    # transformers 5.24 callers pass the cache as `cache`, which would otherwise ride along in kwargs.
    if "cache" in kwargs:
        past_key_values = pop_cache_kwarg(kwargs, past_key_values)
    # Training may resume without for_training() (trainer callback sampling): free kept graphs here.
    if _decode_graphs.HELD in self.__dict__ and self.training and torch.is_grad_enabled():
        _decode_graphs.release_if_training(self)
    past_key_values = _cache_as_legacy_tuple(past_key_values)
    if past_key_values is not None and len(past_key_values) == 0:
        past_key_values = None
    if input_ids is not None and inputs_embeds is not None:
        raise ValueError(
            "Unsloth: You cannot specify both decoder_input_ids and "
            "decoder_inputs_embeds at the same time"
        )
    if input_ids is None and inputs_embeds is None:
        raise ValueError(
            "Unsloth: You have to specify either decoder_input_ids or decoder_inputs_embeds"
        )
    if (
        past_key_values is not None
        and input_ids is not None
        and input_ids.shape[1] == 1
        and labels is None
        and shift_labels is None
        # A tensor row selector is applied by the eager path below; the graph returns every row.
        and not isinstance(logits_to_keep, torch.Tensor)
        and not isinstance(num_logits_to_keep, torch.Tensor)
        and _decode_graphs.enabled()
    ):
        # The Llama decode step (window-sliced eager attention core), replayed as in CausalLM_fast_forward.
        graphed = _decode_graphs.decode_step(
            self, LlamaModel_fast_forward_inference, _decode_logits, _decode_step_mask, input_ids,
            past_key_values, position_ids, attention_mask,
        )  # fmt: skip
        if graphed is not None:
            if not (return_dict if return_dict is not None else config_return_dict(self.config)):
                return (graphed[0], graphed[1], [], [])
            return CausalLMOutputWithPast(
                loss = None, logits = graphed[0], past_key_values = graphed[1],
                hidden_states = [], attentions = [],
            )  # fmt: skip
    ref = input_ids if input_ids is not None else inputs_embeds
    # PrefixGrouper brings its own mask; a synthesized one would force a fallback.
    if (
        ref is not None
        and causal_mask is None
        and past_key_values is None
        and kwargs.get("prefix_seg_info", None) is None
    ):
        bsz, q_len = ref.shape[:2]
        device = ref.device
        sliding_window = getattr(self.config, "sliding_window", None)

        if HAS_XFORMERS:
            if sliding_window is None or sliding_window == "null" or sliding_window <= 0:
                causal_mask = xformers.attn_bias.LowerTriangularMask()
            elif q_len <= sliding_window:
                causal_mask = xformers.attn_bias.LowerTriangularMask()
            else:
                causal_mask = xformers.attn_bias.BlockDiagonalCausalMask.from_seqlens(
                    [q_len] * bsz
                ).make_local_attention(window_size = sliding_window)

            # If attention_mask exists, it is handled in the attention forward.

        elif self.training or kwargs.get("packed_seq_lengths", None) is not None:
            # LlamaModel_fast_forward's DPO embed-masking block needs the 2D attention_mask; it nulls the mask
            # before attention anyway, so leaving it 2D avoids a 4D conversion that crashes DPO.
            # Packed rows need no mask: a row-wide causal mask would let documents attend across.
            pass

        else:
            if (
                sliding_window is None
                or sliding_window == "null"
                or sliding_window <= 0
                or q_len <= sliding_window
            ):
                causal_mask_values = torch.triu(
                    torch.full((q_len, q_len), -torch.inf, device = device),
                    diagonal = 1,
                )
            else:
                q_indices = torch.arange(q_len, device = device).view(-1, 1)
                k_indices = torch.arange(q_len, device = device).view(1, -1)

                causal_bool_mask = k_indices <= q_indices
                window_bool_mask = (q_indices - k_indices) < sliding_window

                causal_mask_values = torch.where(
                    causal_bool_mask & window_bool_mask, 0.0, -torch.inf
                )

            # Combine with existing attention_mask if present
            if attention_mask is None:
                attention_mask = causal_mask_values[None, None, :, :].expand(bsz, 1, q_len, q_len)
            else:
                if attention_mask.dim() == 2:
                    padding_mask = torch.where(
                        attention_mask[:, None, None, :].bool(),
                        0.0,
                        -torch.inf,
                    )
                    attention_mask = causal_mask_values[None, None, :, :] + padding_mask
                else:
                    attention_mask = attention_mask + causal_mask_values[None, None, :, :]

            attention_mask = attention_mask.to(dtype = _get_dtype(dtype_from_config(self.config)))

    output_attentions = (
        output_attentions if output_attentions is not None else self.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else _scoring_output_hidden_states(self.config)
    )
    return_dict = return_dict if return_dict is not None else config_return_dict(self.config)

    self.model._has_no_labels = labels is None and shift_labels is None

    if past_key_values is not None and not (input_ids is not None and input_ids.shape[1] == 1):
        position_ids, attention_mask = _cached_prefill_defaults(
            past_key_values, input_ids, inputs_embeds, position_ids, attention_mask
        )

    if past_key_values is not None and input_ids is not None and input_ids.shape[1] == 1:
        outputs = LlamaModel_fast_forward_inference(
            self,
            input_ids,
            past_key_values,
            position_ids = position_ids,
            attention_mask = attention_mask,
        )
    else:
        outputs = _run_backbone(
            self,
            input_ids = input_ids,
            causal_mask = causal_mask,
            attention_mask = attention_mask,
            position_ids = position_ids,
            past_key_values = past_key_values,
            inputs_embeds = inputs_embeds,
            use_cache = use_cache,
            output_attentions = output_attentions,
            output_hidden_states = output_hidden_states,
            return_dict = return_dict,
            **kwargs,
        )

    hidden_states = outputs[0]

    bsz, q_len, hd = hidden_states.shape
    unsloth_fsdp_unshard(self.lm_head)
    lm_head, lm_head_meta = output_head_weight(self.lm_head)
    lm_head_device = lm_head_meta.device

    hidden_states = hidden_states.to(lm_head_device)
    if labels is not None:
        labels = labels.to(lm_head_device)
    if shift_labels is not None:
        shift_labels = shift_labels.to(lm_head_device)

    keep = logits_to_keep_tensor(num_logits_to_keep, logits_to_keep)
    if keep is not None and (labels is not None or shift_labels is not None):
        keep = None
    # Merge spellings first so the decode last-token slice hits the normal path; no int max() on tensors.
    # Labels span the whole sequence, so a suffix slice would misalign the loss.
    if (
        isinstance(num_logits_to_keep, torch.Tensor)
        or isinstance(logits_to_keep, torch.Tensor)
        or labels is not None
        or shift_labels is not None
    ):
        num_logits_to_keep = 0
    else:
        num_logits_to_keep = max(num_logits_to_keep or 0, logits_to_keep or 0)

    # In GRPO mode, return raw hidden states.
    if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
        if keep is not None:
            hidden_states = slice_hidden_to_keep(hidden_states, keep)
        elif num_logits_to_keep != 0:
            hidden_states = hidden_states[:, -num_logits_to_keep:, :]
        return CausalLMOutputWithPast(
            loss = None,
            logits = hidden_states,
            # return_dict = False hands back a tuple: the logits slot is all this branch promises.
            past_key_values = getattr(outputs, "past_key_values", None),
            hidden_states = getattr(outputs, "hidden_states", None),
            attentions = getattr(outputs, "attentions", None),
        )

    if keep is not None:
        logits = self.lm_head(slice_hidden_to_keep(hidden_states, keep).to(lm_head_meta.dtype))
    elif (
        bsz == 1
        and q_len == 1
        and type(self.lm_head) is torch.nn.Linear
        and self.lm_head.bias is None
    ):
        logits = torch.mv(lm_head, hidden_states.ravel().to(lm_head_meta.dtype))
        logits = logits.unsqueeze(0).unsqueeze(0)
    elif num_logits_to_keep != 0:
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :].to(lm_head_meta.dtype))
    else:
        RETURN_LOGITS = os.environ.get("UNSLOTH_RETURN_LOGITS", "0") == "1" or (
            lm_head_needs_forward(self.lm_head)
        )
        # Below 1024 normal Unsloth uses less VRAM.
        if bsz * q_len <= 1024 and not RETURN_LOGITS:
            # unsloth_fused_ce_loss calculates the best chunk size to reduce VRAM usage.
            RETURN_LOGITS = False

        # A head bias or a live adapter on the head (the fused CE reads lm_head.weight alone) takes the
        # logits branch. Checked only with labels, so inference never pays for it.
        if (
            not RETURN_LOGITS
            and (labels is not None or shift_labels is not None)
            and not output_head_ce_not_fusable(self.lm_head)
        ):
            n_items = kwargs.get("num_items_in_batch", None)
            if n_items is None:
                n_items = kwargs.get("n_items", None)
            # Same source as llama.py's fused branch.
            logit_softcapping, logit_scale_multiply, logit_scale_divide = resolve_logit_transforms(
                self.config
            )

            # This branch returns early, so mask_packed_sequence_boundaries() below is never reached
            if shift_labels is None:
                labels = mask_packed_boundary_labels(
                    labels,
                    kwargs.get("packed_seq_lengths"),
                )

            hidden_states, lm_head = fake_quantize_lm_head_inputs(
                self.lm_head, hidden_states, lm_head
            )

            loss = unsloth_fused_ce_loss(
                trainer = None,
                hidden_states = hidden_states,
                lm_head_weight = lm_head,
                lm_head_bias = None,
                labels = labels if shift_labels is None else shift_labels,
                shift_labels = shift_labels is None,
                mask = None,
                n_items = n_items,
                scaling = getattr(self, "accelerator_scaler", None),
                target_gb = None,
                torch_compile = True,
                logit_softcapping = logit_softcapping,
                logit_scale_multiply = logit_scale_multiply,
                logit_scale_divide = logit_scale_divide,
                **({"lm_head_module": self.lm_head} if lm_head is None else {}),
            )
            if not return_dict:
                # Fused CE never materializes logits; use EMPTY_LOGITS like the return_dict branch below (#2068).
                output = (EMPTY_LOGITS,) + outputs[1:]
                return (loss,) + output if loss is not None else output

            output = CausalLMOutputWithPast(
                loss = loss,
                logits = EMPTY_LOGITS,
                past_key_values = outputs.past_key_values,
                hidden_states = outputs.hidden_states,
                attentions = outputs.attentions,
            )
            return output
        pass
        logits = self.lm_head(hidden_states.to(lm_head_meta.dtype))
    logits = logits.to(_get_dtype(dtype_from_config(self.config)))

    loss = None
    # Same answer the fused branch above reads, so the two branches cannot drift apart.
    logit_softcapping, logit_scaling = resolve_logit_scaling(self.config)

    if labels is not None or shift_labels is not None:
        shift_logits = logits
        if shift_labels is None:
            shift_labels = torch.empty_like(labels)
            shift_labels[..., :-1] = labels[..., 1:]
            shift_labels[..., -1] = -100
            mask_packed_sequence_boundaries(
                shift_labels,
                kwargs.get("packed_seq_lengths"),
            )
        n_items = kwargs.get("num_items_in_batch", None)
        if n_items is None:
            n_items = kwargs.get("n_items", None)
        loss = fast_cross_entropy_loss(
            logits = shift_logits,
            labels = shift_labels,
            logit_softcapping = logit_softcapping,
            logit_scaling = logit_scaling,
            n_items = n_items,
        )
    # After the loss: the kernel reads the raw logits, and this is in place without grad.
    logits = apply_logit_transforms(logits, logit_softcapping, logit_scaling)

    if not return_dict:
        output = (logits,) + outputs[1:]
        return (loss,) + output if loss is not None else output

    return CausalLMOutputWithPast(
        loss = loss,
        logits = logits,
        past_key_values = outputs.past_key_values,
        hidden_states = outputs.hidden_states,
        attentions = outputs.attentions,
    )


# Honours UNSLOTH_RETURN_HIDDEN_STATES itself, so GRPO's hidden-state fallback wrapper must not wrap it. The marker
# is the function itself, so a replacement that copied it with functools.wraps does not inherit the capability.
MistralForCausalLM_fast_forward.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = (
    MistralForCausalLM_fast_forward
)


# Transformers had to update for Mistral Nemo 12b since Attention is (5120, 4096) now.
def patch_mistral_nemo_attention(function):
    function = function.replace(
        "(self.head_dim * self.config.num_attention_heads) != self.config.hidden_size",
        "False",
    )
    function = function.replace(
        "self.head_dim = self.config.hidden_size // self.config.num_attention_heads",
        "self.head_dim = config.head_dim",
    )
    function = function.replace(
        "self.o_proj = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)",
        "self.o_proj = nn.Linear(self.config.num_attention_heads * self.head_dim, self.config.hidden_size, bias=False)",
    )
    return function


class FastMistralModel(FastLlamaModel):
    @staticmethod
    def pre_patch():
        init_name, function = patch_linear_scaling(
            model_name = "mistral",
            rope_module = LlamaRotaryEmbedding,
            scaled_rope_module = LlamaLinearScalingRotaryEmbedding,
            attention_module = MistralAttention,
        )
        if function is not None and init_name is not None:
            function = patch_mistral_nemo_attention(function)
            exec(function, globals())
            MistralAttention.__init__ = eval(init_name)
        MistralAttention.forward = MistralAttention_fast_forward
        MistralSdpaAttention.forward = MistralAttention_fast_forward
        MistralFlashAttention2.forward = MistralAttention_fast_forward
        MistralDecoderLayer.forward = LlamaDecoderLayer_fast_forward
        MistralModel.forward = LlamaModel_fast_forward
        MistralForCausalLM.forward = MistralForCausalLM_fast_forward
        PeftModelForCausalLM.forward = PeftModel_fast_forward
        fix_prepare_inputs_for_generation(MistralForCausalLM)

        # Static KV cache (4.38.0) slowed training (#168), so the old rotary embeddings are retained.
        import transformers.models.mistral.modeling_mistral

        transformers.models.mistral.modeling_mistral.MistralRotaryEmbedding = LlamaRotaryEmbedding
        return

    @staticmethod
    def from_pretrained(
        model_name = "unsloth/mistral-7b-bnb-4bit",
        max_seq_length = None,
        dtype = None,
        load_in_4bit = True,
        token = None,
        device_map = DEFAULT_DEVICE_MAP,
        rope_scaling = None,  # Mistral does not support RoPE scaling
        fix_tokenizer = True,
        model_patcher = None,
        tokenizer_name = None,
        trust_remote_code = False,
        **kwargs,
    ):
        return FastLlamaModel.from_pretrained(
            model_name = model_name,
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
            token = token,
            device_map = device_map,
            rope_scaling = rope_scaling,
            fix_tokenizer = fix_tokenizer,
            model_patcher = FastMistralModel,
            tokenizer_name = tokenizer_name,
            trust_remote_code = trust_remote_code,
            **kwargs,
        )
