# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest

pytest.importorskip("transformers")
utils = pytest.importorskip("unsloth_zoo.temporary_patches.utils")

from unsloth.models._utils import patch_gradient_accumulation_fix

pytestmark = pytest.mark.skipif(
    not hasattr(utils, "apply_pending_eager_fallbacks"),
    reason = "unsloth_zoo without the deferred compile-mode switch",
)


@pytest.fixture
def FakeTrainer():
    """Omits num_items_in_batch on purpose, so the grad-accum rewrite skips it."""

    class _FakeTrainer:
        def training_step(self, model, inputs):
            return "stepped"

    return _FakeTrainer


def test_training_step_settles_pending_eager_fallbacks(FakeTrainer, monkeypatch):
    calls = []
    monkeypatch.setattr(
        utils,
        "apply_pending_eager_fallbacks",
        lambda: calls.append(1),
    )
    patch_gradient_accumulation_fix(FakeTrainer)

    assert getattr(FakeTrainer, "_unsloth_settles_eager_fallbacks", False)
    assert FakeTrainer().training_step("model", "inputs") == "stepped"
    assert calls == [1], "every step must settle the pending switch exactly once"


def test_a_settler_failure_never_breaks_the_step(FakeTrainer, monkeypatch):
    def _boom():
        raise RuntimeError("no")

    monkeypatch.setattr(utils, "apply_pending_eager_fallbacks", _boom)
    patch_gradient_accumulation_fix(FakeTrainer)
    assert FakeTrainer().training_step("model", "inputs") == "stepped"


def test_the_settler_is_installed_only_once(FakeTrainer):
    patch_gradient_accumulation_fix(FakeTrainer)
    first = FakeTrainer.training_step
    patch_gradient_accumulation_fix(FakeTrainer)
    assert FakeTrainer.training_step is first, "re-patching must not stack wrappers"
