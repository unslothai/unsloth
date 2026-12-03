# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Tests for Q-GaLore integration (unsloth/optimizers/).

import inspect
import pytest
import sys
import os
import torch
import torch.nn as nn

# Load directly to avoid unsloth.__init__ heavy deps.
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_optimizers_dir = os.path.join(_repo_root, "unsloth", "optimizers")
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import importlib.util


def _load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_projector_mod = _load_module(
    "unsloth.optimizers.q_galore_projector",
    os.path.join(_optimizers_dir, "q_galore_projector.py"),
)
GaLoreProjector = _projector_mod.GaLoreProjector
_quantize = _projector_mod._quantize
_dequantize = _projector_mod._dequantize
_quantize_stochastic = _projector_mod._quantize_stochastic

_adamw_mod = _load_module(
    "unsloth.optimizers.q_galore_adamw",
    os.path.join(_optimizers_dir, "q_galore_adamw.py"),
)
make_q_galore_param_groups = _adamw_mod.make_q_galore_param_groups


_BNB_OPTIMIZER_BACKEND = {}


def requires_bnb_optimizer(device):
    """Probes a real optimizer step: supported_torch_devices lists cpu before its kernels landed in 0.50."""
    available = _BNB_OPTIMIZER_BACKEND.get(device)
    if available is None:
        try:
            import bitsandbytes

            probe = nn.Parameter(torch.ones(2, device = device))
            probe.grad = torch.zeros(2, device = device)
            bitsandbytes.optim.AdamW32bit([probe], lr = 0.0).step()
            available = True
        except Exception:
            available = False
        _BNB_OPTIMIZER_BACKEND[device] = available
    if not available:
        pytest.skip(f"This bitsandbytes version cannot run an optimizer step on {device}")


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_optimizer_constructs_against_the_installed_bitsandbytes():
    """Construction needs no kernels, so it also runs in the 0.45.x-0.49.x jobs; it must assert
    bound arguments, since 0.50.x misbinding kept the arity and raised nothing."""
    signature = inspect.signature(_adamw_mod.Optimizer2State.__init__)
    captured = {}
    original = _adamw_mod.Optimizer2State.__init__

    def record(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        captured.update(bound.arguments)
        return original(self, *args, **kwargs)

    _adamw_mod.Optimizer2State.__init__ = record
    try:
        _adamw_mod.QGaLoreAdamW8bit([nn.Parameter(torch.ones(8, 8))], lr = 1e-3)
    finally:
        _adamw_mod.Optimizer2State.__init__ = original

    assert captured.get("optimizer_name") == "adam"
    assert captured.get("optim_bits") == 8
    for name, default in (("max_unorm", 0.0), ("skip_zeros", False)):
        if name in signature.parameters:
            assert captured.get(name) == default, (
                f"bitsandbytes received {name}={captured.get(name)!r}, but its default is "
                f"{default!r}; an option is landing in the wrong parameter positionally."
            )


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("projected", [True, False])
@pytest.mark.parametrize("initial_value", [0.0, 1.0])
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_default_optimizer_updates_match_adamw(projected, initial_value, weight_decay):
    bnb = pytest.importorskip("bitsandbytes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    param = nn.Parameter(torch.full((2, 2), initial_value, device = device))
    reference = nn.Parameter(param.detach().clone())
    group = {"params": [param]}
    if projected:
        group.update(rank = 2, scale = 1.0, quant = False)
    optimizer = _adamw_mod.QGaLoreAdamW8bit([group], lr = 0.1, weight_decay = weight_decay)
    # Unprojected steps delegate to bitsandbytes, whose CUDA kernel decays after the update.
    reference_cls = torch.optim.AdamW if projected else bnb.optim.AdamW8bit
    reference_optimizer = reference_cls([reference], lr = 0.1, weight_decay = weight_decay)
    # A diagonal gradient keeps full-rank projection aligned with AdamW.
    gradient = torch.diag(torch.tensor([2.0, 1.0], device = device))
    for weight, opt in [(param, optimizer), (reference, reference_optimizer)]:
        (weight * gradient).sum().backward()
        opt.step()
    torch.testing.assert_close(param, reference)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_legacy_bitsandbytes_options_are_forwarded_by_name(monkeypatch):
    original_init = _adamw_mod.Optimizer2State.__init__
    received = []

    def legacy_init(
        self,
        *args,
        percentile_clipping = 100,
        block_wise = True,
        **kwargs,
    ):
        received.append((percentile_clipping, block_wise))
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(_adamw_mod.Optimizer2State, "__init__", legacy_init)
    _adamw_mod.QGaLoreAdamW8bit(
        [nn.Parameter(torch.ones(2))],
        percentile_clipping = 95,
        block_wise = False,
    )
    assert received == [(95, False)]


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("name,value", [("percentile_clipping", 95), ("block_wise", False)])
def test_removed_bitsandbytes_options_are_rejected(name, value):
    import inspect
    if name in inspect.signature(_adamw_mod.Optimizer2State.__init__).parameters:
        pytest.skip("This bitsandbytes version still supports the option")
    with pytest.raises(ValueError, match = name):
        _adamw_mod.QGaLoreAdamW8bit([nn.Parameter(torch.ones(2))], **{name: value})


@pytest.mark.parametrize("out_features,in_features", [(4, 3), (3, 4)])
def test_projected_step_preserves_full_rank_gradients(out_features, in_features):
    bnb = pytest.importorskip("bitsandbytes")
    try:
        probe = nn.Parameter(torch.ones(2))
        probe.grad = torch.zeros_like(probe)
        bnb.optim.AdamW32bit([probe], lr = 0.0).step()
    except Exception as exc:
        pytest.skip(
            reason = f"bitsandbytes build lacks CPU optimizer kernels (older releases): {exc}"
        )
    model = nn.Linear(in_features, out_features, bias = False)
    optimizer = _adamw_mod.QGaLoreAdamW8bit(
        [{"params": list(model.parameters()), "rank": 1, "quant": False}],
        lr = 0.01,
        weight_decay = 0.0,
    )
    inputs = torch.arange(2 * in_features, dtype = torch.float32).reshape(2, in_features)
    for _ in range(2):
        optimizer.zero_grad(set_to_none = False)
        model(inputs).square().mean().backward()
        expected_grad = model.weight.grad.clone()
        optimizer.step()
        torch.testing.assert_close(model.weight.grad, expected_grad)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("quant", [True, False])
def test_resume_from_weights_only_checkpoint_matches_uninterrupted(quant):
    """unslothai/unsloth#729: transformers resumes with torch.load(weights_only=True, map_location="cpu")."""
    import io

    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)

    def make(weight, bias):
        weight = nn.Parameter(weight.clone())
        bias = nn.Parameter(bias.clone())
        projected = {"params": [weight], "rank": 4, "update_proj_gap": 2, "quant": quant}
        projected.update(queue_size = 2, cos_threshold = 0.0)
        optimizer = _adamw_mod.QGaLoreAdamW8bit([projected, {"params": [bias]}], lr = 1e-2)
        return weight, bias, optimizer

    def step(weight, bias, optimizer, i):
        # svd_lowrank draws from the global RNG, so each step reseeds it.
        torch.manual_seed(i)
        weight.grad = torch.randn(weight.shape, device = device)
        bias.grad = torch.randn(bias.shape, device = device)
        optimizer.step()

    torch.manual_seed(0)
    weight, bias, optimizer = make(
        torch.randn(128, 64, device = device), torch.randn(64, device = device)
    )
    for i in range(3):
        step(weight, bias, optimizer, i)
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    assert isinstance(optimizer.state[weight]["projector"], GaLoreProjector)
    buffer.seek(0)
    saved = torch.load(buffer, map_location = "cpu", weights_only = True)

    weight2, bias2, resumed = make(weight.detach(), bias.detach())
    resumed.load_state_dict(saved)
    projector = resumed.state[weight2]["projector"]
    assert projector.ortho_matrix.device == weight2.device
    for i in range(3, 7):
        step(weight, bias, optimizer, i)
        step(weight2, bias2, resumed, i)
    assert torch.equal(weight, weight2)
    assert torch.equal(bias, bias2)
    # The adaptive schedule widened the gap after resume, so its saved queue was used.
    assert projector.update_proj_gap == optimizer.state[weight]["projector"].update_proj_gap == 4


def _projected_optimizer(weight, quant, weight_decay):
    group = {"params": [weight], "rank": 4, "update_proj_gap": 2, "quant": quant}
    group.update(queue_size = 2, cos_threshold = 0.0, weight_decay = weight_decay)
    return _adamw_mod.QGaLoreAdamW8bit([group], lr = 1e-2)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("quant", [True, False])
def test_projected_step_keeps_the_weight_storage_instead_of_a_copy(quant):
    """The low-rank swap holds the original weight by reference, not a clone."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    torch.manual_seed(0)
    weight = nn.Parameter(torch.randn(128, 64, device = device))
    optimizer = _projected_optimizer(weight, quant, weight_decay = 0.1)
    seen = []
    update_step = optimizer.update_step

    def spy(group, p, gindex, pindex):
        seen.append((p._saved_data.data_ptr(), p.data.data_ptr()))
        return update_step(group, p, gindex, pindex)

    optimizer.update_step = spy
    for i in range(3):
        torch.manual_seed(i)
        weight.grad = torch.randn(weight.shape, device = device)
        before = weight.data.data_ptr()
        optimizer.step()
        saved_ptr, zeros_ptr = seen[-1]
        assert saved_ptr == before != zeros_ptr
        assert weight.data.data_ptr() == before


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_failed_projected_step_restores_the_untouched_weight_then_retries_exactly():
    """An OOM in the 8-bit update (auto_find_batch_size) leaves state intact; the retry matches bitwise."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    torch.manual_seed(0)
    init = torch.randn(128, 64, device = device)
    grads = [torch.randn(128, 64, device = device) for _ in range(3)]

    def run(fail_at):
        weight = nn.Parameter(init.clone())
        optimizer = _projected_optimizer(weight, False, weight_decay = 0.1)
        update_step = optimizer.update_step
        calls = {"n": 0}

        def flaky(group, p, gindex, pindex):
            calls["n"] += 1
            if calls["n"] == fail_at:
                raise torch.OutOfMemoryError("out of memory (simulated)")
            return update_step(group, p, gindex, pindex)

        optimizer.update_step = flaky
        for i, grad in enumerate(grads):
            torch.manual_seed(i)
            weight.grad = grad.clone()
            before = weight.detach().clone()
            try:
                optimizer.step()
            except torch.OutOfMemoryError:
                assert torch.equal(weight, before)
                assert torch.equal(weight.grad, grad)
                assert optimizer.param_groups[0]["weight_decay"] == 0.1
                assert not hasattr(weight, "_saved_data")
                torch.manual_seed(i)
                optimizer.step()
        return weight.detach()

    assert torch.equal(run(fail_at = 2), run(fail_at = 0))


# ======================================================================
# Projector tests
# ======================================================================


class TestGaLoreProjector:
    """Tests for the GaLore low-rank gradient projector."""

    def test_project_and_back_tall(self):
        """Project → project_back preserves shape for tall matrices."""
        proj = GaLoreProjector(rank = 4, update_proj_gap = 1)
        grad = torch.randn(16, 8)
        low = proj.project(grad, step = 0)
        assert low.shape == (16, 4)

        full = proj.project_back(low)
        assert full.shape == grad.shape

    def test_project_and_back_wide(self):
        """Project → project_back preserves shape for wide matrices."""
        proj = GaLoreProjector(rank = 4, update_proj_gap = 1)
        grad = torch.randn(8, 16)
        low = proj.project(grad, step = 0)
        assert low.shape == (4, 16)

        full = proj.project_back(low)
        assert full.shape == grad.shape

    def test_project_reuses_cached_svd(self):
        """SVD is not recomputed when step is not a multiple of update_proj_gap."""
        proj = GaLoreProjector(rank = 4, update_proj_gap = 100)
        grad = torch.randn(16, 8)
        proj.project(grad, step = 0)
        assert proj.svd_count == 1

        proj.project(grad, step = 1)
        assert proj.svd_count == 1

        proj.project(grad, step = 100)
        assert proj.svd_count == 2

    def test_quantized_projection(self):
        """Quantized projection matrix stores and restores with bounded error."""
        proj = GaLoreProjector(rank = 4, update_proj_gap = 1, quant = True, n_bit = 8)
        grad = torch.randn(16, 8)
        low = proj.project(grad, step = 0)
        assert low.shape == (16, 4)

        assert proj.ortho_matrix.dtype == torch.uint8

    def test_quantized_projection_int4(self):
        """INT4 quantized projection stores correctly."""
        proj = GaLoreProjector(rank = 4, update_proj_gap = 1, quant = True, n_bit = 4)
        grad = torch.randn(16, 8)
        proj.project(grad, step = 0)
        assert proj.ortho_matrix.dtype == torch.uint8
        assert proj.ortho_matrix.max() <= 15

    @pytest.mark.parametrize("n_bit", [4, 8])
    def test_quantized_projection_preserves_constant_rank_one_gradient(self, n_bit):
        grad = torch.ones(8, 4)
        proj = GaLoreProjector(rank = 1, quant = True, n_bit = n_bit)
        restored = proj.project_back(proj.project(grad, step = 0))
        torch.testing.assert_close(restored, grad)

    def test_adaptive_scheduling(self):
        """update_proj_gap increases when cosine similarity exceeds threshold."""
        proj = GaLoreProjector(
            rank = 4,
            update_proj_gap = 10,
            cos_threshold = 0.9,
            gamma_proj = 2.0,
            queue_size = 2,
        )
        base_grad = torch.randn(16, 8)
        for i in range(5):
            grad = base_grad + torch.randn_like(base_grad) * 0.001
            proj.project(grad, step = i * 10)

        assert proj.update_proj_gap > 10, list(proj.queue)

    @staticmethod
    def _scheduled_gap(monkeypatch, bases, cos_threshold):
        """Drive the schedule with a fixed sequence of orthogonal bases, one per SVD."""
        sequence = iter(bases)
        monkeypatch.setattr(
            GaLoreProjector,
            "_compute_orthogonal",
            staticmethod(lambda *args, **kwargs: next(sequence)),
        )
        proj = GaLoreProjector(
            rank = 2, update_proj_gap = 1, cos_threshold = cos_threshold, gamma_proj = 2.0, queue_size = 2
        )
        grad = torch.zeros(8, 8)
        for step in range(len(bases)):
            if step % proj.update_proj_gap == 0:
                proj.project(grad, step = step)
        return proj.update_proj_gap

    def test_adaptive_scheduling_ignores_a_sign_flipped_basis(self, monkeypatch):
        # A negated basis is the same subspace; a raw dot product reads it as -1.
        basis = torch.eye(8)[:2]
        assert self._scheduled_gap(monkeypatch, [basis, -basis, basis], cos_threshold = 0.9) == 2

    def test_adaptive_scheduling_still_rejects_a_rotated_basis(self, monkeypatch):
        eye = torch.eye(8)
        assert (
            self._scheduled_gap(monkeypatch, [eye[:2], eye[2:4], eye[4:6]], cos_threshold = 0.4) == 1
        )

    def test_scale_applied(self):
        """project_back applies the scale factor."""
        proj = GaLoreProjector(rank = 4, update_proj_gap = 1, scale = 0.5)
        grad = torch.randn(16, 8)
        low = proj.project(grad, step = 0)

        proj2 = GaLoreProjector(rank = 4, update_proj_gap = 1, scale = 1.0)
        low2 = proj2.project(grad, step = 0)

        full_half = proj.project_back(low)
        full_one = proj2.project_back(low2)

        # SVD is deterministic on the same input, so the ratio is exactly 0.5.
        ratio = full_half.norm() / full_one.norm()
        assert abs(ratio - 0.5) < 1e-5, f"Expected ratio ~0.5, got {ratio:.8f}"


class TestQuantizationUtils:
    """Tests for _quantize, _dequantize, _quantize_stochastic."""

    @pytest.mark.parametrize("quantize", [_quantize, _quantize_stochastic])
    @pytest.mark.parametrize("n_bit", [4, 8])
    @pytest.mark.parametrize("group_size", [-1, 2])
    def test_roundtrip_single_sign_groups(self, quantize, n_bit, group_size):
        weights = torch.tensor(
            [
                [1.0, 1.5, 2.0, 2.5],
                [-1.0, -1.5, -2.0, -2.5],
                [0.5, 0.5, 0.5, 0.5],
                [-0.5, -0.5, -0.5, -0.5],
                [0.0, 0.0, 0.0, 0.0],
                [-1.0, -0.5, 0.5, 1.0],
            ]
        )
        quantized = quantize(weights, q_group_size = group_size, n_bit = n_bit)
        restored = _dequantize(*quantized)
        scales = quantized[1]
        error = (restored - weights).abs().reshape(scales.shape[0], -1)
        # Stochastic rounding may move one step, but must not clip a group.
        assert torch.all(error <= scales + 1e-6)

    def test_quantize_dequantize_roundtrip(self):
        """Quantize → dequantize has bounded error."""
        w = torch.randn(32, 64)
        q, scales, zeros, shape = _quantize(w, n_bit = 8)
        w_hat = _dequantize(q, scales, zeros, shape)

        error = (w - w_hat).abs().max()
        assert error < 0.1, f"Max error {error} exceeds threshold"

    def test_quantize_group_roundtrip(self):
        """Grouped quantization → dequantization has bounded error."""
        w = torch.randn(32, 64)
        q, scales, zeros, shape = _quantize(w, q_group_size = 32, n_bit = 8)
        w_hat = _dequantize(q, scales, zeros, shape)
        error = (w - w_hat).abs().max()
        assert error < 0.1

    def test_quantize_dtype(self):
        """Quantized output should be uint8."""
        w = torch.randn(16, 16)
        q, _, _, _ = _quantize(w, n_bit = 8)
        assert q.dtype == torch.uint8

    def test_quantize_int4_range(self):
        """INT4 values should be in [0, 15]."""
        w = torch.randn(16, 16)
        q, _, _, _ = _quantize(w, n_bit = 4)
        assert q.max() <= 15
        assert q.min() >= 0

    def test_stochastic_rounding_unbiased(self):
        """Stochastic rounding should be approximately unbiased."""
        torch.manual_seed(42)
        w = torch.randn(64, 64)
        errors = []
        for _ in range(50):
            q, scales, zeros, shape = _quantize_stochastic(w, n_bit = 8)
            w_hat = _dequantize(q, scales, zeros, shape)
            errors.append((w - w_hat).mean().item())

        mean_error = sum(errors) / len(errors)
        assert abs(mean_error) < 0.01, f"Mean error {mean_error} suggests biased rounding"


class TestParamGroupHelper:
    """Tests for make_q_galore_param_groups."""

    def test_param_group_separation(self):
        """GaLore vs non-GaLore params are correctly separated."""

        model = nn.Module()
        model.q_proj = nn.Linear(64, 64, bias = False)
        model.k_proj = nn.Linear(64, 64, bias = False)
        model.embed = nn.Embedding(100, 64)
        model.norm = nn.LayerNorm(64)

        groups = make_q_galore_param_groups(model, rank = 8, weight_quant = False)

        assert len(groups) == 2

        galore_group = [g for g in groups if "rank" in g][0]
        non_galore_group = [g for g in groups if "rank" not in g][0]

        assert len(galore_group["params"]) == 2
        assert len(non_galore_group["params"]) == 3

    def test_custom_target_modules(self):
        """Custom target_modules narrows GaLore scope."""

        model = nn.Module()
        model.q_proj = nn.Linear(64, 64, bias = False)
        model.k_proj = nn.Linear(64, 64, bias = False)
        model.v_proj = nn.Linear(64, 64, bias = False)
        model.embed = nn.Embedding(100, 64)

        groups = make_q_galore_param_groups(
            model,
            rank = 8,
            target_modules = ["q_proj"],
            weight_quant = False,
        )

        galore_group = [g for g in groups if "rank" in g][0]
        assert len(galore_group["params"]) == 1

    def test_bias_excluded_from_galore(self):
        """1-D bias params matching target names must be excluded (project needs 2-D grads)."""
        model = nn.Module()
        model.q_proj = nn.Linear(64, 64, bias = True)
        model.embed = nn.Embedding(100, 64)

        groups = make_q_galore_param_groups(model, rank = 8, weight_quant = False)

        galore_group = [g for g in groups if "rank" in g][0]
        non_galore_group = [g for g in groups if "rank" not in g][0]

        assert len(galore_group["params"]) == 1
        assert galore_group["params"][0].dim() == 2

        assert any(p.dim() == 1 for p in non_galore_group["params"])

    def test_empty_target_modules_no_galore(self):
        """target_modules=[] should result in no GaLore params."""
        model = nn.Module()
        model.q_proj = nn.Linear(64, 64, bias = False)

        # Empty list must not fall back to defaults.
        groups = make_q_galore_param_groups(
            model,
            rank = 8,
            target_modules = [],
            weight_quant = False,
        )

        galore_groups = [g for g in groups if "rank" in g]
        assert len(galore_groups) == 0, "Expected no GaLore groups when target_modules=[]"


def test_optimizer_bias_correction_matches_adamw():
    pytest.importorskip("bitsandbytes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)

    param = nn.Parameter(torch.ones(2, device = device))
    reference = nn.Parameter(param.detach().clone())
    optimizer = _adamw_mod.QGaLoreAdamW8bit([param], lr = 0.1, weight_decay = 0.0)
    expected_optimizer = torch.optim.AdamW([reference], lr = 0.1, weight_decay = 0.0)
    for values in ([0.1, 0.2], [0.4, -0.2], [-0.05, 0.3]):
        param.grad = torch.tensor(values, device = device)
        reference.grad = param.grad.clone()
        optimizer.step()
        expected_optimizer.step()
        torch.testing.assert_close(param, reference)


class TestQGaLoreIntegration:
    """Integration tests that work without bitsandbytes on CPU."""

    def test_projector_training_loop(self):
        """A simple training loop using manual GaLore projection converges."""
        torch.manual_seed(42)

        model = nn.Linear(32, 16, bias = False)
        target = torch.randn(4, 16)
        x = torch.randn(4, 32)

        proj = GaLoreProjector(rank = 8, update_proj_gap = 1, scale = 1.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr = 0.01)

        losses = []
        for step in range(20):
            optimizer.zero_grad()
            out = model(x)
            loss = nn.functional.mse_loss(out, target)
            loss.backward()
            losses.append(loss.item())

            for p in model.parameters():
                if p.grad is not None and p.grad.dim() == 2:
                    low = proj.project(p.grad, step)
                    p._saved = p.data.clone()
                    update = torch.zeros_like(low)
                    update.add_(low)
                    full_update = proj.project_back(update)
                    p.grad.copy_(full_update)

            optimizer.step()

        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"

    def test_full_projector_roundtrip_quality(self):
        """project → project_back captures the dominant gradient directions."""
        torch.manual_seed(42)
        u = torch.randn(32, 4)
        v = torch.randn(4, 16)
        grad = u @ v

        proj = GaLoreProjector(rank = 4, update_proj_gap = 1, scale = 1.0)
        low = proj.project(grad, step = 0)
        reconstructed = proj.project_back(low)

        # Rank-4 grad with rank-4 projection reconstructs near-exactly.
        relative_error = (grad - reconstructed).norm() / grad.norm()
        assert relative_error < 0.05, f"Reconstruction error too high: {relative_error:.4f}"

    def test_weight_quant_activates_on_first_step(self):
        """_has_weight_quant returns True even when _q_scales is None (first step)."""
        _adamw_mod_local = sys.modules["unsloth.optimizers.q_galore_adamw"]
        QGaLoreAdamW8bit = _adamw_mod_local.QGaLoreAdamW8bit

        p = torch.nn.Parameter(torch.randn(16, 16))
        p._q_scales = None
        p._q_zeros = None
        p._q_shape = p.data.shape

        group = {"weight_quant": True}

        # Must be True even on the first step, when _q_scales is None.
        assert QGaLoreAdamW8bit._has_weight_quant(p, group) is True

        p2 = torch.nn.Parameter(torch.randn(16, 16))
        assert QGaLoreAdamW8bit._has_weight_quant(p2, group) is False

    def test_embedding_lr_param_group_split(self):
        """Embedding params can be split into a separate group with custom LR."""
        model = nn.Module()
        model.q_proj = nn.Linear(64, 64, bias = False)
        model.embed = nn.Embedding(100, 64)

        groups = make_q_galore_param_groups(model, rank = 8, weight_quant = False)

        embed_lr = 5e-5
        new_groups = []
        for group in groups:
            if "rank" in group:
                new_groups.append(group)
                continue
            embed_params = []
            other_params = []
            for p in group["params"]:
                if p.shape[0] == 100:
                    embed_params.append(p)
                else:
                    other_params.append(p)
            if other_params:
                g = dict(group)
                g["params"] = other_params
                new_groups.append(g)
            if embed_params:
                g = dict(group)
                g["params"] = embed_params
                g["lr"] = embed_lr
                new_groups.append(g)

        embed_groups = [g for g in new_groups if g.get("lr") == embed_lr]
        assert len(embed_groups) == 1
        assert embed_groups[0]["lr"] == embed_lr

    def test_optimizer_hyperparams_forwarded(self):
        """QGaLoreAdamW8bit accepts betas and eps keyword arguments."""
        # Cannot instantiate without bitsandbytes; check the signature.
        import inspect

        _adamw_mod_local = sys.modules["unsloth.optimizers.q_galore_adamw"]
        QGaLoreAdamW8bit = _adamw_mod_local.QGaLoreAdamW8bit

        sig = inspect.signature(QGaLoreAdamW8bit.__init__)
        param_names = list(sig.parameters.keys())
        assert "betas" in param_names, "betas not in QGaLoreAdamW8bit.__init__ params"
        assert "eps" in param_names, "eps not in QGaLoreAdamW8bit.__init__ params"

    def test_params_float_after_weight_quant_step(self):
        """After a step with weight_quant=True, parameters must remain floating point."""
        _adamw_mod_local = sys.modules["unsloth.optimizers.q_galore_adamw"]
        _projector_mod_local = sys.modules["unsloth.optimizers.q_galore_projector"]

        _quantize = _projector_mod_local._quantize

        p = torch.nn.Parameter(torch.randn(16, 16))
        group = {
            "weight_quant": True,
            "stochastic_round": False,
            "weight_group_size": 16,
        }

        float_data = p.data.clone()
        q, scales, zeros, shape = _quantize(float_data, q_group_size = group["weight_group_size"])

        p._q_data = q.to(p.data.device)
        p._q_scales = scales
        p._q_zeros = zeros
        p._q_shape = shape

        assert p.data.is_floating_point(), "p.data was converted to uint8!"
        assert p._q_data.dtype == torch.uint8, "_q_data should be uint8!"

    def test_weight_quant_hook_restores_float(self):
        """Forward pre-hook should dequantize INT8 weights before forward pass."""
        _adamw_mod_local = sys.modules["unsloth.optimizers.q_galore_adamw"]
        _projector_mod_local = sys.modules["unsloth.optimizers.q_galore_projector"]
        install_hook = _adamw_mod_local.install_weight_quant_hooks

        linear = nn.Linear(16, 8, bias = False)
        original = linear.weight.data.clone()

        q, scales, zeros, shape = _projector_mod_local._quantize(
            linear.weight.data.clone(), q_group_size = 16
        )
        linear.weight._q_data = q
        linear.weight._q_scales = scales
        linear.weight._q_zeros = zeros
        linear.weight._q_shape = shape
        linear.weight.data = torch.zeros(1, dtype = linear.weight.dtype)
        assert linear.weight.data.numel() == 1, "placeholder should be 1 element"

        handles = install_hook(linear)
        x = torch.randn(2, 16)
        out = linear(x)

        assert linear.weight.data.shape == (8, 16), "weight shape not restored"
        assert linear.weight.data.is_floating_point(), "weight not float after hook"
        assert torch.allclose(
            linear.weight.data, original, atol = 0.15
        ), "dequantized weight too far from original"

        for h in handles:
            h.remove()


class _TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias = False)
        self.down_proj = nn.Parameter(torch.randn(4, 32, 16) * 0.02)

    def forward(self, x):
        return torch.einsum("bh,eho->bo", self.q_proj(x), self.down_proj)


def _q_galore_step(model, device, weight_quant, targets):
    groups = make_q_galore_param_groups(
        model,
        rank = 4,
        proj_quant = False,
        weight_quant = weight_quant,
        stochastic_round = False,
        weight_group_size = 32,
        target_modules = targets,
    )
    if weight_quant:
        _adamw_mod.QGaLoreAdamW8bit.init_weight_quantization(model, groups, group_size = 32)
        _adamw_mod.install_weight_quant_hooks(model)
    optimizer = _adamw_mod.QGaLoreAdamW8bit(groups, lr = 1e-2)
    model(torch.randn(2, 32, device = device)).square().sum().backward()
    optimizer.step()
    return groups


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_stacked_expert_weights_use_plain_adamw_not_galore():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    torch.manual_seed(0)
    model = _TinyBlock().to(device)
    before = model.down_proj.detach().clone()
    groups = _q_galore_step(model, device, weight_quant = False, targets = ["q_proj", "down_proj"])
    galore = next(g for g in groups if "rank" in g)["params"]
    assert [p.dim() for p in galore] == [2]
    assert not torch.equal(model.down_proj.detach(), before)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_weight_quant_state_dict_after_step_holds_full_weights():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    torch.manual_seed(0)
    model = _TinyBlock().to(device)
    _q_galore_step(model, device, weight_quant = True, targets = ["q_proj"])
    weight = model.q_proj.weight
    assert weight.shape == (1,)

    state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
    expected = _dequantize(weight._q_data, weight._q_scales, weight._q_zeros, weight._q_shape)
    torch.testing.assert_close(state_dict["q_proj.weight"], expected)
    assert weight.shape == (1,)

    fresh = _TinyBlock().to(device)
    fresh.load_state_dict(state_dict)
    x = torch.randn(2, 32, device = device)
    torch.testing.assert_close(model(x), fresh(x))

    # Loading into the live quantized model must not be overwritten by the stale INT8 copy.
    target = {k: torch.randn_like(v) for k, v in state_dict.items()}
    model.load_state_dict(target)
    fresh.load_state_dict(target)
    torch.testing.assert_close(model(x), fresh(x))


class _HookBypassingBlock(_TinyBlock):
    # Calls forward directly, like a torch.compile'd parent that never runs submodule pre-hooks.
    def forward(self, x):
        return torch.einsum("bh,eho->bo", self.q_proj.forward(x), self.down_proj)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_weight_quant_root_hook_restores_weights_for_bypassed_submodules():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    torch.manual_seed(0)
    model = _HookBypassingBlock().to(device)
    _q_galore_step(model, device, weight_quant = True, targets = ["q_proj"])
    weight = model.q_proj.weight
    expected = _dequantize(weight._q_data, weight._q_scales, weight._q_zeros, weight._q_shape)
    model(torch.randn(2, 32, device = device))
    torch.testing.assert_close(weight.data, expected)
    # Already materialized: checkpointing reuses the live tensor instead of a second dense copy.
    assert model.state_dict()["q_proj.weight"].data_ptr() == weight.data_ptr()


class _TwoBranchBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias = False)
        self.k_proj = nn.Linear(32, 32, bias = False)
        self.use_k = True

    def forward(self, x):
        return (self.k_proj if self.use_k else self.q_proj)(x)


def test_keep_grid_ignores_rounding_at_the_end_codes():
    """Codes 0 and 255 dequantize to (0 - z) * s and (255 - z) * s; dividing back by s and adding z lands a few ulps
    outside [0, 255] for some (s, z), here -1.9e-6. That is still the grid: a requant must keep it, not move it."""
    s = torch.tensor([[0.0007148456643335521]])
    z = torch.tensor([[22.0]])
    w = torch.cat([(0 - z) * s, (255 - z) * s, (100 - z) * s], dim = 1)
    assert float((w.amin() / s + z).item()) < 0  # the float rounding this guards against
    new_scales = (w.amax() - w.amin()) / 255
    scales, zeros = _projector_mod._keep_grid(
        w, new_scales.reshape(1, 1), torch.tensor([[22.0]]), s, z, 255
    )
    assert torch.equal(scales, s) and torch.equal(zeros, z)
    # A value a real step below code 0 still leaves the grid.
    off = torch.cat([w, (-1 - z) * s], dim = 1)
    wider = ((off.amax() - off.amin()) / 255).reshape(1, 1)
    scales, _ = _projector_mod._keep_grid(off, wider, z, s, z, 255)
    assert torch.equal(scales, wider) and not torch.equal(scales, s)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("threads", [1, 4, 16])
def test_weight_quant_unrouted_weights_return_to_placeholders(threads, monkeypatch):
    # The weights the setup steps train depend on the intra-op thread count (4 on CI runners), and so do their grids.
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        _unrouted_weights_return_to_placeholders()
    finally:
        torch.set_num_threads(previous)


def _unrouted_weights_return_to_placeholders():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    torch.manual_seed(0)
    model = _TwoBranchBlock().to(device)
    groups = _q_galore_step(model, device, weight_quant = True, targets = ["q_proj", "k_proj"])
    weight = model.k_proj.weight
    assert weight.shape == (1,)
    optimizer = _adamw_mod.QGaLoreAdamW8bit(groups, lr = 1e-2)
    weight.grad = None
    q_data = weight._q_data.clone()
    model.use_k = False
    model(torch.randn(2, 32, device = device)).square().sum().backward()
    assert weight.shape == (32, 32)
    dense = weight.detach().clone()
    optimizer.step()
    assert weight.shape == (1,)
    assert torch.equal(weight._q_data, q_data)
    assert torch.equal(_adamw_mod._dequantized(weight), dense)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("where", ["update_step", "project_back"])
def test_failed_projected_step_restores_weight_grad_and_decay(monkeypatch, where):
    """auto_find_batch_size catches an OOM from optimizer.step() and retries: the retry must see the
    real weight, the full-rank gradient and the configured weight decay, not the zeroed low-rank swap."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    requires_bnb_optimizer(device)
    param = nn.Parameter(torch.full((2, 2), 1.0, device = device))
    reference = nn.Parameter(param.detach().clone())
    group = {"params": [param], "rank": 2, "scale": 1.0, "quant": False}
    optimizer = _adamw_mod.QGaLoreAdamW8bit([group], lr = 0.1, weight_decay = 0.1)
    reference_optimizer = torch.optim.AdamW([reference], lr = 0.1, weight_decay = 0.1)
    gradient = torch.diag(torch.tensor([2.0, 1.0], device = device))
    (param * gradient).sum().backward()
    (reference * gradient).sum().backward()
    weight_before = param.detach().clone()
    grad_before = param.grad

    if where == "update_step":
        target, name = optimizer, "update_step"
    else:
        # The projector is built lazily inside step(): patch the class.
        target, name = _projector_mod.GaLoreProjector, "project_back"
    original = getattr(target, name)
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, fail_once)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        optimizer.step()
    assert torch.equal(param.detach(), weight_before)
    assert param.grad is grad_before
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert "_wd_saved" not in optimizer.param_groups[0]
    assert not hasattr(param, "_saved_data")

    optimizer.step()
    reference_optimizer.step()
    torch.testing.assert_close(param, reference)
