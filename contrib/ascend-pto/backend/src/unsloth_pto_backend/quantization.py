"""Explicit post-PEFT W8A16 conversion, identity and training evidence."""

from pathlib import Path
import gc, hashlib, json, ast, inspect, textwrap
from types import MethodType
import torch
from transformers import TrainerCallback
from .w8a16 import FORMAT, W8A16Linear


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def memory():
    torch.npu.synchronize()
    return {
        "allocated": torch.npu.memory_allocated(),
        "reserved": torch.npu.memory_reserved(),
        "peak_allocated": torch.npu.max_memory_allocated(),
        "peak_reserved": torch.npu.max_memory_reserved(),
        "device_free_total": list(torch.npu.mem_get_info()),
    }


def storage(model):
    return {
        "parameters": sum(p.numel() * p.element_size() for p in model.parameters()),
        "buffers": sum(p.numel() * p.element_size() for p in model.buffers()),
    }


def _amp_cast_input(module, x, dtype):
    if (
        x is not None
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and dtype == torch.float32
        and getattr(module, "cast_input_dtype_enabled", True)
        and isinstance(module.base_layer, W8A16Linear)
        and not module.lora_variant
        and torch.is_autocast_enabled("npu")
        and torch.get_autocast_dtype("npu") == torch.bfloat16
    ):
        active = [a for a in module.active_adapters if a in module.lora_A]
        if active and all(
            module.lora_A[a].weight.dtype == torch.float32
            and module.lora_B[a].weight.dtype == torch.float32
            and (
                isinstance(module.lora_dropout[a], torch.nn.Identity)
                or type(module.lora_dropout[a]) is torch.nn.Dropout
                and module.lora_dropout[a].p == 0
            )
            for a in active
        ):
            # Autocast linear already consumes BF16. The original BF16->FP32
            # ->BF16 activation round trip is exact and redundant; keep FP32
            # master LoRA parameters and their normal autocast gradients.
            module.__dict__["_pto_amp_input_cast_stats"][0] += 1
            return x
    return module.__dict__["_pto_amp_original_cast"](module, x, dtype)


def enable_amp_input_elision(module):
    from peft.tuners.tuners_utils import BaseTunerLayer

    original = getattr(module._cast_input_dtype, "__func__", None)
    if original is not BaseTunerLayer._cast_input_dtype:
        return False
    node = ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
    if (
        node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        node.body = node.body[1:]
    if (
        hashlib.sha256(ast.dump(node, include_attributes = False).encode()).hexdigest()
        != "9671e64990b8178d5c804259e56b780edf9a7539c365c28559740f3987aa1980"
    ):
        return False
    module.__dict__["_pto_amp_original_cast"] = original
    module.__dict__["_pto_amp_input_cast_stats"] = [0]
    module._cast_input_dtype = MethodType(_amp_cast_input, module)
    return True


def install(
    model,
    model_path,
    *,
    elide_casts = True,
):
    # Model recognition and capacity are explicit; qualification remains evidence-specific.
    c = model.config
    from .model_contract import admit_model

    admit_model(model_path, "pto", "streaming", "w8a16")
    from peft.tuners.lora.layer import Linear as PeftLinear

    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    rows = []
    before = storage(model)
    load_peak = memory()
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] not in targets:
            continue
        if "layers." not in name:
            raise ValueError("unexpected quantization target " + name)
        peft = isinstance(module, PeftLinear)
        base = module.base_layer if peft else module
        if type(base) is not torch.nn.Linear:
            raise ValueError("unexpected base type " + name)
        if peft and (
            "forward" in module.__dict__ or type(module).forward is not PeftLinear.forward
        ):
            raise ValueError("unverified patched LoRA forward " + name)
        converted = W8A16Linear.from_linear(base)
        row = {
            "module": name,
            "shape": [converted.out_features, converted.in_features],
            "original_weight_bytes": base.weight.numel() * base.weight.element_size(),
            "storage_bytes": converted.storage_bytes(),
            "q_sha256": tensor_digest(converted.qweight),
            "scale_sha256": tensor_digest(converted.scale),
            "bias_sha256": tensor_digest(converted.bias) if converted.bias is not None else None,
            "dispatch": "PEFT module fallback" if peft else "direct W8A16 module",
        }
        if peft:
            module.base_layer = converted
            if elide_casts:
                enable_amp_input_elision(module)
        else:
            parent, leaf = name.rsplit(".", 1)
            model.get_submodule(parent)._modules[leaf] = converted
        rows.append(row)
    del base, module, converted
    if len(rows) != 7 * c.num_hidden_layers:
        raise ValueError("incomplete decoder quantization coverage")
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise ValueError("only LoRA parameters may train")
    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    checkpoint = Path(model_path)
    identity = {
        "format": FORMAT,
        "base_config_sha256": digest(checkpoint / "config.json"),
        "base_files": {p.name: digest(p) for p in sorted(checkpoint.glob("*.safetensors"))},
        "modules": rows,
        "module_count": len(rows),
        "excluded": "embedding/tied lm_head, norm, bias and LoRA; no outlier branch",
        "implementation_sha256": digest(Path(__file__).with_name("w8a16.py")),
    }
    identity["identity_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys = True).encode()
    ).hexdigest()
    model._w8a16_identity = identity
    return identity, {
        "before_storage": before,
        "after_storage": storage(model),
        "load_peak_before_conversion": load_peak,
        "after_conversion": memory(),
    }


def save_identity(model, directory):
    identity = getattr(model, "_w8a16_identity", None)
    if identity is not None:
        Path(directory, "quantization.json").write_text(json.dumps(identity, indent = 2) + "\n")


def verify_identity(model, directory):
    saved = json.loads(Path(directory, "quantization.json").read_text())
    if saved != model._w8a16_identity:
        raise ValueError("quantization/base identity mismatch")


def summary(model):
    modules = {name: m for name, m in model.named_modules() if isinstance(m, W8A16Linear)}
    rows = {
        name: {
            "calls": m.calls,
            "grad_enabled_calls": m.grad_calls,
            "phase_calls": dict(m.phase_calls),
        }
        for name, m in modules.items()
    }
    # Rehash actual buffers: proves optimizer did not update frozen quantized base.
    before = {r["module"]: r for r in model._w8a16_identity["modules"]}
    unchanged = True
    for name, m in modules.items():
        key = name.removesuffix(".base_layer")
        old = before[key]
        unchanged &= (
            tensor_digest(m.qweight) == old["q_sha256"]
            and tensor_digest(m.scale) == old["scale_sha256"]
        )
        if m.bias is not None:
            unchanged &= tensor_digest(m.bias) == old["bias_sha256"]
    amp_stats = {
        name: m.__dict__["_pto_amp_input_cast_stats"][0]
        for name, m in model.named_modules()
        if "_pto_amp_input_cast_stats" in m.__dict__
    }
    return {
        "amp_input_cast_modules": len(amp_stats),
        "amp_input_cast_elisions": sum(amp_stats.values()),
        "module_count": len(rows),
        "calls": rows,
        "all_modules_called": all(r["calls"] > 0 for r in rows.values()),
        "frozen_buffers_unchanged": bool(unchanged),
        "storage": storage(model),
    }


class LearningEvidence(TrainerCallback):
    def __init__(
        self,
        model,
        output,
        allow_zero_grad = False,
    ):
        self.allow_zero_grad = allow_zero_grad
        self.output = Path(output)
        self.initial = {
            n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
        }
        self.steps = []

    def on_pre_optimizer_step(
        self,
        args,
        state,
        control,
        model = None,
        optimizer = None,
        **kwargs,
    ):
        gradients = {
            n: p.grad.detach()
            for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        if gradients:
            # Preserve each tensor's exact finite/nonzero reductions, then read
            # one packed result instead of synchronizing for every scalar.
            finite_flags = torch.stack([torch.isfinite(g).all() for g in gradients.values()])
            nonzero_counts = torch.stack([torch.count_nonzero(g) for g in gradients.values()])
            metrics = torch.cat((finite_flags.to(torch.int64), nonzero_counts)).cpu()
            count = len(gradients)
            finite = bool(metrics[:count].all())
            nonzero = int((metrics[count:] != 0).sum())
        else:
            finite = True
            nonzero = 0
        if not finite or (not nonzero and not self.allow_zero_grad):
            raise FloatingPointError("LoRA gradients nonfinite or all zero")
        trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
        if any(id(p) not in trainable_ids for g in optimizer.param_groups for p in g["params"]):
            raise ValueError("optimizer includes frozen base")
        self.steps.append(
            {
                "step": state.global_step + 1,
                "finite": finite,
                "nonzero_tensors": nonzero,
                "gradient_tensors": len(gradients),
                "learning_rates": [g["lr"] for g in optimizer.param_groups],
            }
        )

    def finish(self, model):
        changes = {
            n: float((p.detach().cpu().float() - self.initial[n].float()).abs().max())
            for n, p in model.named_parameters()
            if n in self.initial
        }
        result = {
            "steps": self.steps,
            "max_abs_updates": changes,
            "updated_tensors": sum(v > 0 for v in changes.values()),
            "trainable_tensors": len(changes),
        }
        result["status"] = (
            "NONZERO_UPDATE" if result["updated_tensors"] else "WARMUP_ONLY_NO_UPDATE"
        )
        (self.output / "learning-evidence.json").write_text(json.dumps(result, indent = 2) + "\n")
        if not self.steps or (
            not result["updated_tensors"]
            and any(lr > 0 for step in self.steps for lr in step["learning_rates"])
        ):
            raise ValueError("no verified learning signal despite positive learning rate")
        return result
