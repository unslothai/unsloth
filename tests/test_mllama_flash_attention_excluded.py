# SPDX-License-Identifier: AGPL-3.0-only
import pytest
import torch
import unsloth  # noqa: F401
import transformers

from unsloth.models import _utils
from real_accelerator import accelerator_device_type, accelerator_module, has_real_cuda_or_xpu

DEVICE = accelerator_device_type()

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "MllamaConfig"), reason = "needs transformers with Mllama"
)


def _tiny_mllama():
    from transformers.models.mllama.modeling_mllama import MllamaForConditionalGeneration

    config = transformers.MllamaConfig()
    v = config.vision_config
    v.hidden_size, v.attention_heads, v.intermediate_size = 64, 4, 128
    v.num_hidden_layers, v.num_global_layers, v.vision_output_dim = 2, 1, 128
    v.image_size, v.patch_size, v.max_num_tiles = 56, 14, 1
    v.intermediate_layers_indices, v.supported_aspect_ratios = [0], [[1, 1]]
    t = config.text_config
    t.hidden_size, t.num_attention_heads, t.num_key_value_heads, t.intermediate_size = 64, 4, 2, 128
    t.num_hidden_layers, t.cross_attention_layers, t.vocab_size, t.pad_token_id = 3, [1], 256, 0
    # Transformers 4.x defaults rope_scaling to None, which MllamaRotaryEmbedding subscripts.
    if getattr(t, "rope_scaling", None) is None:
        t.rope_scaling = {"rope_type": "default"}
    config.image_token_index = 255
    return MllamaForConditionalGeneration, config


def test_mllama_resolves_off_flash_even_when_flash_is_available(monkeypatch):
    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", True)
    model_class, config = _tiny_mllama()
    # Transformers <= 5.18 declares flash support here (later versions declare none), so only
    # Unsloth's own exclusion keeps Mllama off flash there.
    if not _utils._model_class_supports_flash_attention(model_class):
        monkeypatch.setattr(model_class, "_supports_flash_attn", True)
        monkeypatch.setattr(model_class, "_supports_flash_attn_2", True, raising = False)
        assert _utils._model_class_supports_flash_attention(model_class)
    impl = _utils.resolve_attention_implementation(model_class, config, supports_sdpa = True)
    assert impl in ("sdpa", "eager")
    assert _utils._get_flash_attention_disable_reason(config) is not None


@pytest.mark.parametrize(
    "requested",
    [{"": "eager"}, {"": "sdpa", "vision_config": "eager"}],
)
def test_explicit_non_flash_mappings_are_kept(monkeypatch, requested):
    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", True)
    model_class, config = _tiny_mllama()
    impl = _utils.resolve_attention_implementation(
        model_class, config, requested_attn_implementation = dict(requested), supports_sdpa = True
    )
    assert impl == requested


def test_flash_entries_of_a_mapping_fall_back(monkeypatch):
    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", True)
    model_class, config = _tiny_mllama()
    impl = _utils.resolve_attention_implementation(
        model_class,
        config,
        requested_attn_implementation = {"": "flash_attention_2", "vision_config": "eager"},
        supports_sdpa = True,
    )
    assert impl == {"": "sdpa", "vision_config": "eager"}


# has_real_cuda_or_xpu(): the zoo CUDA spoof patches torch.cuda.is_available() True process-wide.
@pytest.mark.skipif(not has_real_cuda_or_xpu(), reason = "needs CUDA or XPU")
def test_mllama_image_forward_runs_on_the_resolved_implementation(monkeypatch):
    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", True)
    model_class, config = _tiny_mllama()
    impl = _utils.resolve_attention_implementation(model_class, config, supports_sdpa = True)
    dtype = torch.bfloat16 if accelerator_module().is_bf16_supported() else torch.float16
    # No dtype keyword: Transformers 4.x names it torch_dtype, 5.x dtype.
    model = model_class._from_config(config, attn_implementation = impl).to(DEVICE, dtype).eval()
    ids = torch.tensor([[255, 5, 6, 7, 8, 9]], device = DEVICE)
    pixels = torch.randn(1, 1, 1, 3, 56, 56, device = DEVICE, dtype = dtype)
    with torch.no_grad():
        out = model(
            input_ids = ids,
            pixel_values = pixels,
            aspect_ratio_ids = torch.tensor([[1]], device = DEVICE),
            aspect_ratio_mask = torch.ones(1, 1, 1, device = DEVICE, dtype = torch.long),
            cross_attention_mask = torch.ones(1, 6, 1, 1, device = DEVICE, dtype = torch.long),
        )
    assert torch.isfinite(out.logits.float()).all()


def test_mapping_entries_keep_the_backend_exclusions(monkeypatch):
    # A mapping must not re-enable what a scalar request cannot: flex on mllama, sdpa on gpt_oss.
    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", True)
    model_class, config = _tiny_mllama()
    impl = _utils.resolve_attention_implementation(
        model_class,
        config,
        requested_attn_implementation = {"": "flex_attention", "vision_config": "eager"},
        supports_sdpa = True,
    )
    assert impl == {"": "sdpa", "vision_config": "eager"}
    if not hasattr(transformers, "GptOssConfig"):
        return
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    impl = _utils.resolve_attention_implementation(
        GptOssForCausalLM,
        transformers.GptOssConfig(),
        requested_attn_implementation = {"": "sdpa"},
    )
    values = impl.values() if isinstance(impl, dict) else [impl]
    assert "sdpa" not in values


def test_mapping_fallback_is_applied_per_key(monkeypatch):
    # A large-head VLM falls back to {"": sdpa, text_config: flex}; a dict must not collapse it.
    if not hasattr(transformers, "Qwen2VLConfig"):
        pytest.skip("needs transformers with Qwen2-VL")
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLForConditionalGeneration

    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", True)

    def config():
        c = transformers.Qwen2VLConfig()
        t = c.text_config
        t.hidden_size, t.num_attention_heads, t.num_key_value_heads, t.head_dim = 2048, 4, 2, 512
        return c

    scalar = _utils.resolve_attention_implementation(
        Qwen2VLForConditionalGeneration, config(), "flash_attention_2", supports_sdpa = True
    )
    if not isinstance(scalar, dict):
        pytest.skip("flex attention cannot be scoped to the decoder here")
    impl = _utils.resolve_attention_implementation(
        Qwen2VLForConditionalGeneration,
        config(),
        {"": "flash_attention_2", "text_config": "flash_attention_2"},
        supports_sdpa = True,
    )
    assert impl == {"": scalar[""], "text_config": scalar["text_config"]}
