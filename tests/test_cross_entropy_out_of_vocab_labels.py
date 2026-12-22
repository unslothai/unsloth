# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Out-of-vocabulary labels (not -100) are rejected by the Triton cross entropy like F.cross_entropy, through a
device-side assert (no host sync); before, the kernel read the neighbouring row's logit and returned a loss."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int32, torch.int64])
def test_narrow_label_dtypes_compare_without_wrapping(dtype):
    from unsloth.kernels import cross_entropy_loss as ce
    vocab = 256 if dtype == torch.uint8 else 65536
    ce._check_ce_labels(torch.tensor([0, 10], dtype = dtype), vocab)  # valid: no error


@pytest.mark.parametrize("bad", [64, 64 + 7, -1, -101])
def test_check_rejects_out_of_vocab_labels_on_cpu_tensors(bad):
    from unsloth.kernels import cross_entropy_loss as ce

    assert Path(ce.__file__).resolve().is_relative_to(REPO_ROOT)
    labels = torch.tensor([3, -100, 63, 0])
    ce._check_ce_labels(labels, 64)  # valid labels and -100 pass
    labels[2] = bad
    with pytest.raises(RuntimeError):
        ce._check_ce_labels(labels, 64)


_CHILD = textwrap.dedent(
    """
    import sys, torch
    sys.path.insert(0, {root!r})
    from unsloth.kernels import cross_entropy_loss as ce
    assert ce.__file__.startswith({root!r}), ce.__file__
    print("SETUP_OK", flush = True)
    vocab = {vocab}
    for label in {labels!r}:
        torch.manual_seed(0)
        logits = torch.randn(2, 4, vocab, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        labels = torch.randint(0, vocab, (2, 4), device = "cuda")
        labels[1, 2] = label
        torch.cuda.set_sync_debug_mode("error")  # the check must not sync
        loss = ce.Fast_CrossEntropyLoss.apply(logits.view(8, vocab), labels.view(-1))
        torch.cuda.set_sync_debug_mode(0)
        loss.sum().backward()
        print("LOSS", label, float(loss.sum()))
    """
)


def _child(
    vocab,
    labels,
    env = None,
):
    code = _CHILD.format(root = str(REPO_ROOT), vocab = vocab, labels = list(labels))
    run_env = dict(os.environ, **(env or {}))
    return subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = run_env, timeout = 600
    )


def _bad_labels(vocab):
    return [vocab, vocab + 7, -1]


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA Triton kernels required")
@pytest.mark.parametrize("vocab", [256, 70000])  # one-block and chunked forward
@pytest.mark.parametrize("which", [0, 1, 2])
def test_out_of_vocab_label_fires_the_device_assert(vocab, which):
    # A device-side assert poisons the CUDA context: one process per bad label.
    bad = _child(vocab, [_bad_labels(vocab)[which]])
    assert bad.returncode != 0 and "SETUP_OK" in bad.stdout and "LOSS" not in bad.stdout, (
        bad.stdout,
        bad.stderr[-2000:],
    )
    assert "out of bounds" in bad.stderr or "device-side assert" in bad.stderr, bad.stderr[-2000:]


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA Triton kernels required")
@pytest.mark.parametrize("vocab", [256, 70000])
def test_kill_switch_and_valid_labels(vocab):
    # UNSLOTH_CE_CHECK_LABELS=0: the unchecked kernel still returns a loss (the old behaviour).
    unchecked = _child(vocab, _bad_labels(vocab), {"UNSLOTH_CE_CHECK_LABELS": "0"})
    assert unchecked.returncode == 0 and unchecked.stdout.count("LOSS") == 3, unchecked.stderr[
        -2000:
    ]
    # Valid labels (-100 and the last id) pass, with no host sync.
    good = _child(vocab, [-100, vocab - 1, 0])
    assert good.returncode == 0 and good.stdout.count("LOSS") == 3, good.stderr[-2000:]
