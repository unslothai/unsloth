"""Explicit dense model configurations; recognizing a model is not qualification."""

from pathlib import Path
import hashlib, json

FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
)
DENSE_SHAPES = {
    "qwen3": {
        "0.6B": (1024, 3072, 28, 16, 8),
        "1.7B": (2048, 6144, 28, 16, 8),
        "4B": (2560, 9728, 36, 32, 8),
        "8B": (4096, 12288, 36, 32, 8),
        "14B": (5120, 17408, 40, 40, 8),
        "32B": (5120, 25600, 64, 64, 8),
    },
    "qwen2": {"0.5B": (896, 4864, 24, 14, 2), "1.5B": (1536, 8960, 28, 12, 2)},
    "llama": {"SmolLM2-135M": (576, 1536, 30, 9, 3), "SmolLM2-360M": (960, 2560, 32, 15, 5)},
}
ARCHITECTURES = {
    "qwen3": "Qwen3ForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "llama": "LlamaForCausalLM",
}


def inspect_config(config):
    family = config.get("model_type")
    if family not in DENSE_SHAPES or config.get("architectures") != [ARCHITECTURES[family]]:
        raise ValueError(
            "Supported dense causal-LM architecture required; MoE needs a separate contract"
        )
    if config.get("hidden_act") != "silu" or config.get("quantization_config"):
        raise ValueError("Unquantized SiLU model required")
    if config.get("torch_dtype", config.get("dtype")) not in (None, "bfloat16"):
        raise ValueError("BF16 model configuration required")
    if config.get("use_sliding_window", False) or any(
        x != "full_attention" for x in config.get("layer_types", []) or []
    ):
        raise ValueError("Full attention on every layer required")
    if family == "qwen3" and (
        config.get("attention_bias", False) or config.get("sliding_window") is not None
    ):
        raise ValueError("Bias-free full Qwen3 attention required")
    if family == "llama" and config.get("attention_bias", False):
        raise ValueError("This Llama contract requires bias-free projections")
    shape = tuple(config.get(k) for k in FIELDS)
    if any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError("Positive integer dimensions required")
    sizes = [name for name, value in DENSE_SHAPES[family].items() if shape == value]
    if len(sizes) != 1:
        raise ValueError("Unrecognized dense geometry; local adaptation required")
    h, i, l, q, kv = shape
    d = config.get("head_dim", h // q)
    if type(d) is not int or d != (128 if family == "qwen3" else h // q):
        raise ValueError("Unsupported head dimension")
    v = config.get("vocab_size")
    tied = config.get("tie_word_embeddings", False)
    if type(v) is not int or v <= 0 or type(tied) is not bool:
        raise ValueError("Invalid vocabulary or tied-embedding configuration")
    bias = (q + 2 * kv) * d if family == "qwen2" else 0
    count = (
        v * h * (1 if tied else 2)
        + l
        * (
            2 * h * q * d
            + 2 * h * kv * d
            + 3 * h * i
            + 2 * h
            + (2 * d if family == "qwen3" else 0)
            + bias
        )
        + h
    )
    return dict(
        model_type = family,
        architecture = ARCHITECTURES[family],
        size = sizes[0],
        **dict(zip(FIELDS, shape)),
        head_dim = d,
        gqa_group_size = q // kv,
        norm_modules = (4 if family == "qwen3" else 2) * l + 1,
        mlp_modules = l,
        bf16_parameter_bytes = count * 2,
        parameter_count = count,
        qualification = "UNMEASURED_FOR_THIS_ENTRY",
    )


def inspect_model(model):
    path = Path(model).expanduser().resolve()
    source = path / "config.json"
    config = json.loads(source.read_text())
    result = inspect_config(config)
    result.update(
        model = str(path),
        config_sha256 = hashlib.sha256(source.read_bytes()).hexdigest(),
        weights_present = bool(
            list(path.glob("*.safetensors")) or list(path.glob("pytorch_model*.bin"))
        ),
        memory_note = "BF16 parameter storage only; excludes activations, KV cache, gradients, optimizer, allocator, runtime and workspace. Not a fit guarantee.",
    )
    return result


def quantization_contract(result, scheme, backend, attention_impl):
    if scheme == "bf16":
        return {"scheme": "bf16", "estimated_base_storage_bytes": result["bf16_parameter_bytes"]}
    if scheme != "w8a16":
        raise ValueError("W8A16 scheme required")
    native_representative = (
        backend == "native"
        and attention_impl == "legacy"
        and (result["model_type"], result["size"]) in {("qwen3", "0.6B"), ("qwen3", "1.7B")}
    )
    if not native_representative and (backend != "pto" or attention_impl != "streaming"):
        raise ValueError("W8A16 requires PTO streaming or explicit representative native SDPA")
    if (result["model_type"], result["size"]) not in {
        ("qwen2", "0.5B"),
        ("qwen2", "1.5B"),
        ("qwen3", "0.6B"),
        ("qwen3", "1.7B"),
        ("qwen3", "4B"),
        ("qwen3", "8B"),
        ("qwen3", "14B"),
        ("llama", "SmolLM2-135M"),
        ("llama", "SmolLM2-360M"),
    }:
        raise ValueError(
            "W8A16 original-nine model required; 32B and new geometries remain unadmitted"
        )
    h = result["hidden_size"]
    i = result["intermediate_size"]
    l = result["num_hidden_layers"]
    q = result["num_attention_heads"]
    kv = result["num_key_value_heads"]
    d = result["head_dim"]
    weights = l * (2 * h * q * d + 2 * h * kv * d + 3 * h * i)
    scales = l * ((q + 2 * kv) * d + 2 * h + 2 * i)
    return {
        "scheme": "w8a16-symmetric-channel-v1",
        "source_checkpoint": "unquantized BF16 only",
        "estimated_int8_weight_bytes": weights,
        "estimated_bf16_scale_bytes": scales * 2,
        "estimated_base_storage_bytes": result["bf16_parameter_bytes"] - weights + scales * 2,
        "estimate_excludes": "LoRA, model constant buffers, activations, optimizer, KV cache, allocator and temporary dequantization; initial BF16 loading and conversion peak are not reduced",
    }


def admit_model(
    model,
    backend,
    attention_impl = "legacy",
    quantization = "bf16",
):
    result = inspect_model(model)
    result["precision_contract"] = quantization_contract(
        result, quantization, backend, attention_impl
    )
    if backend == "pto" and attention_impl == "streaming":
        from .attention_routes import select_route
        select_route(
            1, result["num_attention_heads"], result["num_key_value_heads"], 1, result["head_dim"]
        )
    if not result["weights_present"]:
        raise ValueError("Local model weights missing: " + result["model"])
    # Keep hard admission until geometry-specific kernels are built and validated.
    # Accepting a model name alone must not silently route unsupported PTO work to native.
    if (
        backend == "pto"
        and attention_impl == "legacy"
        and (result["model_type"] != "qwen3" or result["size"] != "8B")
    ):
        raise ValueError(
            f"{result['model_type']}-{result['size']} recognized, but its PTO kernel specialization is not yet qualified; native reference is available via --backend native"
        )
    return result
