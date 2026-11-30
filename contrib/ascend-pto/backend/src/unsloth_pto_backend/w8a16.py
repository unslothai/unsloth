"""W8A16 native-forward v2: frozen INT8 with explicit BF16 dX.

Forward uses the installed npu weight-quant inference primitive inside custom
autograd. Backward reconstructs the current Linear BF16 matrix for dX only.
No BF16 matrix is saved for backward or retained in a per-layer cache.
"""

from collections import Counter
import torch
from torch import nn
from torch.utils._python_dispatch import _get_current_dispatch_mode

FORMAT = {
    "version": "w8a16-symmetric-channel-native-forward-v2",
    "storage": "int8",
    "activation": "bfloat16",
    "scale": "bfloat16",
    "axis": 0,
    "range": [-127, 127],
    "zero_point": 0,
    "outliers": "none",
    "dequantization": "bf16(q) * bf16(scale), rounded to bf16",
    "execution": "npu-weight-quant-forward-explicit-bf16-dx",
    "exclude": ["embedding", "lm_head", "norm", "bias", "lora"],
}


@torch.no_grad()
def quantize(weight):
    if weight.ndim != 2 or not torch.isfinite(weight).all():
        raise ValueError("finite matrix required")
    # Quantize against the stored BF16 scale, not an unstored FP32 scale.
    scale = (
        (weight.float().abs().amax(dim = 1, keepdim = True) / 127).clamp_min(1e-12).to(torch.bfloat16)
    )
    q = (weight.float() / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def dequantize(q, scale):
    return q.to(torch.bfloat16) * scale


class FrozenLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, q, scale, bias):
        if x.dtype != torch.bfloat16:
            raise ValueError("W8A16 requires BF16 activation")
        ctx.save_for_backward(q, scale)
        import torch_npu

        flat = x.reshape(-1, q.shape[1])
        # Local 2.6 signature only; BF16 input requires FP32 bias. No output quant.
        y = torch_npu.npu_weight_quant_batchmatmul(
            flat, q.t(), scale.flatten(), bias = bias.float() if bias is not None else None
        )
        return y.reshape(*x.shape[:-1], q.shape[0])

    @staticmethod
    def backward(ctx, dy):
        q, scale = ctx.saved_tensors
        # Only q and scale survive between forward and backward.
        dx = dy.matmul(dequantize(q, scale)) if ctx.needs_input_grad[0] else None
        return dx, None, None, None


class _NoGradContext:
    # Only used for ordinary no-grad generation. Retains no tensor or state.
    __slots__ = ()

    def save_for_backward(self, *tensors):
        pass


_NO_GRAD_CONTEXT = _NoGradContext()


class W8A16Linear(nn.Module):
    def __init__(
        self,
        q,
        scale,
        bias = None,
    ):
        super().__init__()
        self.in_features = q.shape[1]
        self.out_features = q.shape[0]
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.phase_provider = None
        self.phase_calls = Counter()
        self.calls = 0
        self.grad_calls = 0

    @classmethod
    @torch.no_grad()
    def from_linear(cls, module):
        if type(module) is not nn.Linear or module.weight.requires_grad:
            raise ValueError("frozen torch.nn.Linear required")
        q, scale = quantize(module.weight.detach())
        return cls(q, scale, module.bias.detach().clone() if module.bias is not None else None)

    def forward(self, x):
        phase = self.phase_provider() if self.phase_provider else "policy"
        self.phase_calls[phase] += 1
        # These are ordinary live Python-int telemetry fields, not registered
        # parameters/buffers/modules. Preserve custom subclasses and other types.
        fields = self.__dict__
        if (
            type(self) is W8A16Linear
            and type(fields.get("calls")) is int
            and type(fields.get("grad_calls")) is int
        ):
            fields["calls"] += 1
            fields["grad_calls"] += int(torch.is_grad_enabled())
        else:
            self.calls += 1
            self.grad_calls += int(torch.is_grad_enabled())
        if (
            phase == "generation"
            and type(self) is W8A16Linear
            and not torch.is_grad_enabled()
            and type(x) is torch.Tensor
            and x.device.type == "npu"
            and not x.requires_grad
            and not torch.is_autocast_enabled("npu")
            and not torch.is_inference_mode_enabled()
            and not torch._C._are_functorch_transforms_active()
            and torch._C._get_tracing_state() is None
            and not torch._C._is_torch_function_mode_enabled()
            and _get_current_dispatch_mode() is None
        ):
            # Same original native forward and live buffers. No backward graph
            # exists in this admitted context, so no autograd context is needed.
            return FrozenLinearFunction.forward(
                _NO_GRAD_CONTEXT, x, self.qweight, self.scale, self.bias
            )
        return FrozenLinearFunction.apply(x, self.qweight, self.scale, self.bias)

    def storage_bytes(self):
        return {
            name: value.numel() * value.element_size()
            for name, value in self.named_buffers()
            if value is not None
        }
