# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RewardTrainer shared-prefix, unpadded backbone forward on a real Unsloth sequence classifier (CUDA).

* Per-row rewards and LoRA + score-head grads from the flat stream match the padded [2B, L] forward
  in fp32 over many layouts, in train and eval mode.
* RewardTrainer (TRL >= 0.24, one [2B, L] forward, UNSLOTH_REWARD_PREFIX_SHARE=1) runs the decoder on P + C + R real tokens per pair
  instead of 2B x L padded columns (fails without the feature), and its losses match
  UNSLOTH_DPO_PREFIX_SHARE=0 step for step inside the A/A spread (64 extra pad columns).

Model: UNSLOTH_RMS_TEST_MODEL (default Qwen/Qwen2.5-0.5B, num_labels = 1)."""

import os
import random
import types

import pytest

try:
    from real_accelerator import has_real_cuda
except Exception:  # run as a plain script

    def has_real_cuda():
        import torch
        return torch.cuda.is_available()


pytestmark = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")

MODEL = os.environ.get("UNSLOTH_RMS_TEST_MODEL", "Qwen/Qwen2.5-0.5B")
DTYPE = os.environ.get("UNSLOTH_RMS_TEST_DTYPE", "float32")
TOL = float(os.environ.get("UNSLOTH_RMS_TEST_TOL", "1e-4"))
GRAD_TOL = float(os.environ.get("UNSLOTH_RMS_TEST_GRAD_TOL", "1e-3"))


def _pin_fp32_attention():
    """fp32 reference on SDPA: FlashAttention / xformers would downcast the padded reference to bf16."""
    from unsloth.utils import attention_dispatch as ad

    if DTYPE != "float32":
        return {}
    pinned = {}
    for flag in ("HAS_XFORMERS", "HAS_FLASH_ATTENTION"):
        if getattr(ad, flag, False):
            pinned[flag] = getattr(ad, flag)
            setattr(ad, flag, False)
    return pinned


@pytest.fixture(scope = "module")
def loaded():
    os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch

    model, tok = FastLanguageModel.from_pretrained(
        MODEL,
        max_seq_length = 2048,
        load_in_4bit = False,
        dtype = getattr(torch, DTYPE),
        num_labels = 1,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 8,
        lora_alpha = 16,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing = "unsloth",
        random_state = 0,
    )
    g = torch.Generator(device = "cpu").manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name or "score" in name:
                p.copy_((torch.randn(p.shape, generator = g) * 0.02).to(p))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    model.get_base_model().config.pad_token_id = tok.pad_token_id
    pinned = _pin_fp32_attention()
    try:
        yield model, tok
    finally:
        from unsloth.utils import attention_dispatch as ad
        for flag, value in pinned.items():
            setattr(ad, flag, value)


def _batch(
    rng,
    B,
    vocab,
    pad_id,
    spec = None,
):
    import torch

    rows = [None] * (2 * B)
    for i in range(B):
        P, Cc, Cr = (
            spec[i]
            if spec is not None
            else (rng.randint(1, 300), rng.randint(1, 400), rng.randint(1, 400))
        )
        prompt = [rng.randrange(10, vocab) for _ in range(P)]
        rows[i] = prompt + [rng.randrange(10, vocab) for _ in range(Cc)]
        rows[B + i] = prompt + [rng.randrange(10, vocab) for _ in range(Cr)]
    L = max(map(len, rows))
    ids = torch.full((2 * B, L), pad_id, dtype = torch.long)
    am = torch.zeros((2 * B, L), dtype = torch.long)
    for r, row in enumerate(rows):
        ids[r, : len(row)] = torch.tensor(row)
        am[r, : len(row)] = 1
    return ids, am


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _rewards(model, ids, am, shared, train):
    import torch
    from unsloth.models import dpo_prefix_share as dps

    model.train(train)
    trainer = types.SimpleNamespace(model = model, ref_model = None, args = types.SimpleNamespace())
    model.zero_grad(set_to_none = True)
    before = dps.ENGAGED_COUNT
    ctx = dps.preference_prefix_share(trainer, model, count_padding = True) if shared else _null()
    with ctx:
        rewards = model(ids.cuda(), attention_mask = am.cuda(), use_cache = False).logits.squeeze(-1)
    chosen, rejected = torch.chunk(rewards, chunks = 2)
    w = torch.linspace(0.5, 1.5, chosen.numel(), device = chosen.device)
    (-torch.nn.functional.logsigmoid(chosen - rejected) * w).sum().backward()
    grads = {
        n: p.grad.detach().float().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return rewards.detach().float(), grads, dps.ENGAGED_COUNT - before


def _layouts():
    rng = random.Random(0)
    cases = [(f"rand{i}", None, rng.choice([1, 2, 4, 8])) for i in range(12)]
    cases += [
        ("one_token_prompt", [(1, 50, 60)], 1),
        ("one_token_completions", [(200, 1, 1)], 1),
        ("ragged", [(30, 600, 5), (40, 3, 7), (12, 100, 90), (300, 1, 1)], 4),
        ("long", [(900, 300, 280), (1000, 120, 300)], 2),
    ]
    return cases


_CASES = _layouts()


@pytest.mark.parametrize("train", [True, False], ids = ["train", "eval"])
@pytest.mark.parametrize("name,spec,B", _CASES, ids = [f"{c[0]}_{i}" for i, c in enumerate(_CASES)])
def test_rewards_and_grads_match_padded(loaded, name, spec, B, train, monkeypatch):
    import torch

    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_TOKR", "1.0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    model, tok = loaded
    rng = random.Random(sum(map(ord, name)) * 7919)
    ids, am = _batch(rng, B, min(len(tok), 30000), tok.pad_token_id, spec)
    ref, g_ref, n0 = _rewards(model, ids, am, False, train)
    got, g_got, n1 = _rewards(model, ids, am, True, train)
    pad = lambda x, v: torch.nn.functional.pad(x, (0, 64), value = v)
    aa, g_aa, _ = _rewards(model, pad(ids, tok.pad_token_id), pad(am, 0), False, train)
    rel = lambda a, b: max(
        float((a[k] - b[k]).abs().max() / a[k].abs().max().clamp_min(1e-12)) for k in a
    )

    def rel_l2(a, b):  # every grad as one vector
        num = sum(float((a[k] - b[k]).double().pow(2).sum()) for k in a)
        return (num / max(sum(float(a[k].double().pow(2).sum()) for k in a), 1e-30)) ** 0.5

    err, aa_err = float((ref - got).abs().max()), float((ref - aa).abs().max())
    gerr, aa_gerr = rel(g_ref, g_got), rel(g_ref, g_aa)
    l2, aa_l2 = rel_l2(g_ref, g_got), rel_l2(g_ref, g_aa)
    print(
        f"RMS_EXACT {name} train={train} B={B} reward_err={err:.3e} grad_rel_err={gerr:.3e} "
        f"grad_rel_l2={l2:.3e} aa_reward_err={aa_err:.3e} aa_grad_err={aa_gerr:.3e} "
        f"aa_grad_l2={aa_l2:.3e} rewards={ref.tolist()[:4]}"
    )
    assert n0 == 0 and n1 == 1, (n0, n1)
    assert err <= max(TOL, 2 * aa_err), (name, err, aa_err)
    # The shared forward runs FlexAttention, the padded one SDPA: fp32 accumulation order differs, so
    # the smallest grad tensors move by ~1e-3 of their max; the whole gradient by far less (a sibling
    # leak moves hidden states by 8e-2 relative on Qwen3-0.6B, see dpo_prefix_share._VERIFY_MEAN_TOL).
    assert l2 <= max(GRAD_TOL, 4 * aa_l2), (name, l2, aa_l2)
    assert gerr <= max(5 * GRAD_TOL, 4 * aa_gerr), (name, gerr, aa_gerr)


def test_reward_trainer_runs_shared_and_matches(loaded, tmp_path, monkeypatch):
    """Flip test: without the feature the decoder sees 2B x L columns per forward."""
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    monkeypatch.setenv("UNSLOTH_REWARD_PREFIX_SHARE", "1")
    import torch
    import trl
    from datasets import Dataset
    from unsloth.models import dpo_prefix_share as dps

    import inspect

    trainer_cls, config_cls = trl.RewardTrainer, trl.RewardConfig
    if "input_ids_chosen" in inspect.getsource(
        trl.trainer.reward_trainer.RewardTrainer.compute_loss
    ):
        pytest.skip(
            f"RewardTrainer on TRL {trl.__version__} scores chosen / rejected in two forwards"
        )
    assert getattr(trainer_cls.compute_loss, "_unsloth_dpo_prefix_share", False)
    model, tok = loaded
    rng = random.Random(5)
    vocab = min(len(tok), 30000)
    B = 4

    def text(n):
        return tok.decode([rng.randrange(1000, vocab) for _ in range(n)])

    # UltraFeedback-like spread: prompts 64-256 tokens, completions 16-512.
    rows = []
    for _ in range(B * 3):
        p = text(rng.randint(64, 256))
        rows.append(
            {"chosen": p + text(rng.randint(16, 512)), "rejected": p + text(rng.randint(16, 512))}
        )
    ds = Dataset.from_list(rows)
    init = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def pad64(features, collate):
        out = collate(features)
        out["input_ids"] = torch.nn.functional.pad(
            out["input_ids"], (0, 64), value = tok.pad_token_id
        )
        out["attention_mask"] = torch.nn.functional.pad(out["attention_mask"], (0, 64), value = 0)
        return out

    def run(mode, aa = False):
        os.environ["UNSLOTH_DPO_PREFIX_SHARE"] = mode
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in init:
                    p.copy_(init[n])
        seen, real, padded = [], [], []
        layer0 = model.get_base_model().model.layers[0]
        h = layer0.register_forward_pre_hook(
            lambda m, a, k: seen.append(int((a[0] if a else k["hidden_states"]).shape[:2].numel())),
            with_kwargs = True,
        )
        cfg = config_cls(
            output_dir = str(tmp_path / f"{mode}{'_aa' if aa else ''}"),
            per_device_train_batch_size = B,
            gradient_accumulation_steps = 1,
            max_steps = 3,
            learning_rate = 1e-3,
            optim = "sgd",
            logging_steps = 1,
            report_to = "none",
            seed = 0,
            save_strategy = "no",
            bf16 = False,
            fp16 = False,
            max_length = 2048,
        )
        trainer = trainer_cls(model = model, args = cfg, train_dataset = ds, processing_class = tok)
        collate = trainer.data_collator

        def counted(features):
            out = pad64(features, collate) if aa else collate(features)
            real.append(int(out["attention_mask"].sum()))
            padded.append(int(out["input_ids"].numel()))
            return out

        trainer.data_collator = counted
        engaged0 = dps.ENGAGED_COUNT
        try:
            trainer.train()
        finally:
            h.remove()
            trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper = False)
        losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
        return losses, seen, real, padded, dps.ENGAGED_COUNT - engaged0

    try:
        run(
            "0"
        )  # warm-up: the first RewardTrainer on this model differs at step 1, unshared or not
        base, base_seen, real, padded, e0 = run("0")
        aa, _, _, _, _ = run("0", aa = True)
        pg, pg_seen, _, _, e1 = run("1")
    finally:
        os.environ.pop("UNSLOTH_DPO_PREFIX_SHARE", None)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in init:
                    p.copy_(init[n])
    pg_diff = max(abs(a - b) for a, b in zip(base, pg))
    aa_diff = max(abs(a - b) for a, b in zip(base, aa))
    print(
        f"RMS_E2E trl={trl.__version__} base_seen={base_seen} pg_seen={pg_seen} real={real} "
        f"padded={padded} engaged={e1} pg_diff={pg_diff:.3e} aa_diff={aa_diff:.3e} base={base} aa={aa} pg={pg}"
    )
    assert len(base) == len(pg) == 3
    assert e0 == 0 and e1 >= 3, (e0, e1)
    # The unshared decoder runs every padded column (gradient checkpointing may rerun a layer); the
    # shared one runs each pair's prompt once and no pads, except the one verify forward.
    assert set(base_seen) <= set(padded), (base_seen, padded)
    assert sum(n in set(padded) for n in pg_seen) <= 1, (pg_seen, padded)
    assert max(n for n in pg_seen if n not in set(padded)) < max(real), (pg_seen, real)
    tol = 3 * aa_diff + 1e-6 * max(1.0, abs(base[0])) + 1.01e-4
    assert pg_diff <= tol, (pg_diff, aa_diff)
