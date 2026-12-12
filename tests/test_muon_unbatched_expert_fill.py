import importlib.util
import os
import sys
import types
import weakref

import pytest
import torch

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)


def _muon():
    name = "_test_muon_unbatched_fill_pkg"
    pkg = types.ModuleType(name)
    pkg.__path__ = [_OPT]
    sys.modules[name] = pkg
    for mod in ("muon_8bit", "muon"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{mod}", os.path.join(_OPT, f"{mod}.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("shape", [(4, 12, 20), (3, 24, 10)])
def test_unbatched_expert_stack_matches_separate_matrices_and_keeps_one_result(
    monkeypatch, nesterov, shape
):
    """batched = False: a 3-D expert stack steps like its matrices as separate 2-D weights, and the stack is filled
    as each expert finishes, so no earlier expert result is alive while the next one runs."""
    M = _muon()
    torch.manual_seed(0)
    data = torch.randn(shape)
    grads = [torch.randn(shape) for _ in range(2)]
    stack = torch.nn.Parameter(data.clone())
    mats = [torch.nn.Parameter(t.clone()) for t in data.unbind(0)]
    a = M.UnslothMuon([stack], lr = 0.02, batched = False, nesterov = nesterov)
    b = M.UnslothMuon(mats, lr = 0.02, batched = False, nesterov = nesterov)

    real, alive, most = M._zeropower_2d, [], [0]

    def tracked(*args, **kwargs):
        most[0] = max(most[0], sum(r() is not None for r in alive))
        out = real(*args, **kwargs)
        alive.append(weakref.ref(out))
        return out

    monkeypatch.setattr(M, "_zeropower_2d", tracked)
    for g in grads:
        stack.grad = g.clone()
        a.step()
    assert most[0] == 0
    monkeypatch.setattr(M, "_zeropower_2d", real)
    for g in grads:
        for p, gi in zip(mats, g.unbind(0)):
            p.grad = gi.clone()
        b.step()
    assert torch.equal(stack.detach(), torch.stack([p.detach() for p in mats]))
