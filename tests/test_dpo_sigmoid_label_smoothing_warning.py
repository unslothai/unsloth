# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _dpo_module():
    path = ROOT / "unsloth" / "models" / "dpo.py"
    spec = importlib.util.spec_from_file_location("unsloth_dpo_label_smoothing_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert pathlib.Path(module.__file__).resolve() == path.resolve()
    return module


def _trainer_cls(module):
    class FakeDPOTrainer:
        def __init__(
            self,
            loss_types,
            label_smoothing,
            new_api = True,
        ):
            if new_api:
                self.loss_types = loss_types
            else:
                self.loss_type = loss_types if isinstance(loss_types, list) else [loss_types]
            self.label_smoothing = label_smoothing

    assert module.wrap_dpo_label_smoothing_warning(FakeDPOTrainer)
    assert not module.wrap_dpo_label_smoothing_warning(FakeDPOTrainer)
    return FakeDPOTrainer


def test_warns_once_for_sigmoid_with_label_smoothing(capsys):
    module = _dpo_module()
    Trainer = _trainer_cls(module)
    trainer = Trainer(["sigmoid"], 0.1)
    out = capsys.readouterr().out
    assert out.count("label_smoothing") >= 1 and "loss_type = 'robust'" in out
    assert trainer.loss_types == ["sigmoid"] and trainer.label_smoothing == 0.1
    Trainer(["sigmoid", "sft"], 0.2)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "loss_types, label_smoothing, new_api",
    [
        (["sigmoid"], 0.0, True),
        (["robust"], 0.1, True),
        (["exo_pair"], 1e-3, True),
        ("sigmoid", None, True),
        # Silent: TRL < 0.29 (self.loss_type) applies label_smoothing to sigmoid as cDPO.
        (["sigmoid"], 0.1, False),
    ],
)
def test_silent_when_label_smoothing_is_used(capsys, loss_types, label_smoothing, new_api):
    module = _dpo_module()
    Trainer = _trainer_cls(module)
    Trainer(loss_types, label_smoothing, new_api = new_api)
    assert capsys.readouterr().out == ""
    assert module._SIGMOID_LABEL_SMOOTHING_WARNED[0] is False


def test_str_loss_types_still_warn(capsys):
    module = _dpo_module()
    assert module.warn_sigmoid_label_smoothing(
        types.SimpleNamespace(loss_types = "sigmoid", label_smoothing = 0.1)
    )
    assert "robust" in capsys.readouterr().out


def test_gate_matches_installed_trl():
    pytest.importorskip("trl")
    spec = importlib.util.find_spec("trl.trainer.dpo_trainer")
    if spec is None or spec.origin is None:
        pytest.skip("this TRL has no trl.trainer.dpo_trainer")
    # Read TRL's file on disk: Unsloth rebinds trl's DPOTrainer to its own class.
    source = pathlib.Path(spec.origin).read_text()
    new_api = "self.loss_types =" in source
    if new_api:
        start = source.index('if loss_type == "sigmoid":')
        branch = source[start : source.index("elif", start)]
        assert "label_smoothing" not in branch, branch
    else:
        name = "trl.trainer.dpo_trainer_label_smoothing_reference"
        module = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location(name, spec.origin)
        )
        sys.modules[name] = module
        try:
            module.__spec__.loader.exec_module(module)
        finally:
            sys.modules.pop(name, None)
        assert not module.DPOTrainer.__name__.startswith("Unsloth")

        def loss(label_smoothing):
            self = types.SimpleNamespace(
                beta = 0.1,
                label_smoothing = label_smoothing,
                f_divergence_type = "reverse_kl",
                f_alpha_divergence_coef = 1.0,
                reference_free = False,
                use_weighting = False,
                loss_type = ["sigmoid"],
                is_encoder_decoder = False,
                args = types.SimpleNamespace(),
                accelerator = types.SimpleNamespace(device = torch.device("cpu")),
            )
            c, r = (
                torch.tensor([-1.0, -2.0], dtype = torch.float64),
                torch.tensor([-3.0, -1.5], dtype = torch.float64),
            )
            rc, rr = (
                torch.tensor([-1.5, -2.0], dtype = torch.float64),
                torch.tensor([-2.5, -2.0], dtype = torch.float64),
            )
            return module.DPOTrainer.dpo_loss(self, c, r, rc, rr, loss_type = "sigmoid")[0]

        assert not torch.allclose(loss(0.0), loss(0.1))
