"""Exercise an isolated operator installer using real CPU modules and pre-existing forwards."""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import MethodType, SimpleNamespace
import torch

path = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("candidate_install", path)
impl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)


class Qwen3RMSNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4), requires_grad = False)
        self.variance_epsilon = 1e-6

    def __setattr__(self, key, value):
        super().__setattr__(key, value)
        if key == "forward" and vars(self).get("fail_next_assignment"):
            self.fail_next_assignment = False
            raise RuntimeError("injected setter failure after assignment")

    def forward(self, x):
        return x * self.weight


class Qwen3MLP(torch.nn.Module):
    def forward(self, x):
        return x


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type = "qwen3", num_hidden_layers = 1)
        self.norms = torch.nn.ModuleList([Qwen3RMSNorm() for _ in range(5)])
        self.mlp = Qwen3MLP()
        self.norms[0].forward = MethodType(lambda self, x: x + 7, self.norms[0])


rt = SimpleNamespace(active = lambda: False, counts = Counter(), drain = lambda: None)


def snapshot(model):
    return [(m, "forward" in vars(m), vars(m).get("forward")) for m in model.modules()]


def same(records):
    return all(
        ("forward" in vars(m)) == had and vars(m).get("forward") is obj for m, had, obj in records
    )


def reject(model):
    before = snapshot(model)
    try:
        impl.install(model, rt)
    except ValueError:
        return same(before)
    return False


out = {}
model = Model()
model.norms[-1].weight.requires_grad_(True)
out["later_trainable_weight_rollback"] = reject(model)
model = Model()
del model.norms[-1]
out["wrong_coverage_rollback"] = reject(model)
model = Model()
before = snapshot(model)
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
expected = [m(x) for m in model.norms]
close, counts = impl.install(model, rt)
out["counts_and_bypassed_output"] = counts == {"norm_modules": 5, "mlp_modules": 1} and all(
    torch.equal(m(x), y) for m, y in zip(model.norms, expected)
)
close.set_enabled(False)
out["disabled_exact_methods"] = same(before)
close.set_enabled(True)
out["reactivated"] = not same(before) and all(
    torch.equal(m(x), y) for m, y in zip(model.norms, expected)
)
close()
out["uninstalled_exact_methods"] = same(before)
model = Model()
before = snapshot(model)
model.norms[2].fail_next_assignment = True
try:
    impl.install(model, rt)
except RuntimeError:
    out["partial_install_rollback"] = same(before)
else:
    out["partial_install_rollback"] = False
model = Model()
close, _ = impl.install(model, rt)
close.set_enabled(False)
before = snapshot(model)
model.norms[2].fail_next_assignment = True
try:
    close.set_enabled(True)
except RuntimeError:
    out["partial_reactivation_rollback"] = same(before) and not close.selection["enabled"]
else:
    out["partial_reactivation_rollback"] = False
print(json.dumps(out, indent = 2))
sys.exit(0 if all(out.values()) else 1)
