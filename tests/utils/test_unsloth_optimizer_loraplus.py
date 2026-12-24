# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

import unsloth  # noqa: F401  (must precede transformers/trl)
from unsloth.trainer import UnslothTrainer, UnslothTrainingArguments

LR = 2e-4


def _peft_model(
    torch,
    nn,
    embeddings = False,
    normalization = False,
    output_head = False,
):
    from peft import LoraConfig, get_peft_model

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)
            self.q_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)
            self.norm = nn.LayerNorm(4)
            self.lm_head = nn.Linear(4, 8, bias = False)

        def forward(self, x):
            return self.lm_head(self.norm(self.v_proj(self.q_proj(self.embed_tokens(x)))))

    torch.manual_seed(0)
    saved = []
    if embeddings:
        saved.append("embed_tokens")
    if normalization:
        saved.append("norm")
    if output_head:
        saved.append("lm_head")
    config = LoraConfig(
        r = 2,
        target_modules = ["q_proj", "v_proj"],
        modules_to_save = saved or None,
    )
    return get_peft_model(Tiny(), config)


def _trainer(
    model,
    weight_decay = 0.0,
    **extra,
):
    from trl import SFTConfig

    args = SFTConfig(
        output_dir = "/tmp/unsloth-loraplus-test",
        learning_rate = LR,
        weight_decay = weight_decay,
        optim = "adamw_torch",
        report_to = [],
    )
    args.embedding_learning_rate = None
    args.loraplus_lr_ratio = None
    for key, value in extra.items():
        setattr(args, key, value)
    trainer = object.__new__(UnslothTrainer)
    trainer.args = args
    trainer.model = model
    trainer.optimizer = None
    trainer.lr_scheduler = None
    return trainer


def _lr_of(model, optimizer):
    named = {id(p): n for n, p in model.named_parameters()}
    return {named[id(p)]: group["lr"] for group in optimizer.param_groups for p in group["params"]}


def test_lora_b_gets_the_ratio_and_nothing_else_does():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn)
    optimizer = UnslothTrainer.create_optimizer(_trainer(model, loraplus_lr_ratio = 16.0), model)

    lrs = _lr_of(model, optimizer)
    lora_b = {n: lr for n, lr in lrs.items() if ".lora_B." in n}
    others = {n: lr for n, lr in lrs.items() if ".lora_B." not in n}
    assert len(lora_b) == 2 and len(others) == 2, lrs
    assert all(lr == pytest.approx(LR * 16) for lr in lora_b.values()), lrs
    assert all(lr == pytest.approx(LR) for lr in others.values()), lrs
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert set(lrs) == trainable, "every trainable parameter must be in exactly one group"


def test_loraplus_composes_with_embedding_lr_and_weight_decay():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn, embeddings = True)
    trainer = _trainer(model, 0.1, loraplus_lr_ratio = 4.0, embedding_learning_rate = 5e-6)
    optimizer = UnslothTrainer.create_optimizer(trainer, model)

    lrs = _lr_of(model, optimizer)
    embedding = [n for n in lrs if "modules_to_save" in n]
    assert embedding and all(lrs[n] == pytest.approx(5e-6) for n in embedding), lrs
    assert all(lrs[n] == pytest.approx(LR * 4) for n in lrs if ".lora_B." in n), lrs
    assert any(g["weight_decay"] == 0.1 for g in optimizer.param_groups)
    assert all(g["params"] for g in optimizer.param_groups), "no empty groups"


def test_an_embedding_nested_in_a_saved_block_keeps_the_base_lr():
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.position_embedding = torch.nn.Embedding(4, 4)
            self.proj = torch.nn.Linear(4, 4)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 4)
            self.q_proj = torch.nn.Linear(4, 4)
            self.tower = Block()

    model = get_peft_model(
        Tiny(),
        LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = ["embed_tokens", "tower"]),
    )
    trainer = _trainer(model, embedding_learning_rate = 5e-6)
    if UnslothTrainer.__module__ == "unsloth._cpu_init":
        optimizer = trainer.create_optimizer()
    else:
        optimizer = trainer.create_optimizer(model)

    lrs = _lr_of(model, optimizer)
    saved = "base_model.model.tower.modules_to_save.default."
    assert lrs[saved + "position_embedding.weight"] == pytest.approx(LR)
    assert lrs[saved + "proj.weight"] == pytest.approx(LR)
    assert lrs["base_model.model.embed_tokens.modules_to_save.default.weight"] == pytest.approx(
        5e-6
    )


@pytest.mark.parametrize("embeddings", [False, True])
def test_non_embedding_modules_to_save_do_not_use_the_embedding_lr(embeddings):
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn, embeddings = embeddings, normalization = True)
    trainer = _trainer(model, embedding_learning_rate = 5e-6)
    if UnslothTrainer.__module__ == "unsloth._cpu_init":
        optimizer = trainer.create_optimizer()
    else:
        optimizer = trainer.create_optimizer(model)

    lrs = _lr_of(model, optimizer)
    if embeddings:
        assert lrs["base_model.model.embed_tokens.modules_to_save.default.weight"] == pytest.approx(
            5e-6
        )
    assert lrs["base_model.model.norm.modules_to_save.default.weight"] == pytest.approx(LR)
    assert lrs["base_model.model.norm.modules_to_save.default.bias"] == pytest.approx(LR)


def test_q_galore_does_not_put_saved_norms_in_the_embedding_group():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn, embeddings = True, normalization = True, output_head = True)
    trainer = _trainer(model, embedding_learning_rate = 5e-6)
    config = SimpleNamespace(
        rank = 2,
        update_proj_gap = 200,
        scale = 0.25,
        proj_quant = False,
        proj_quant_group_size = -1,
        proj_quant_n_bit = 4,
        weight_quant = False,
        stochastic_round = False,
        weight_group_size = 128,
        cos_threshold = 0.4,
        gamma_proj = 2.0,
        queue_size = 5,
        target_modules = ["q_proj", "v_proj"],
    )

    optimizer = trainer._create_q_galore_optimizer(config, embedding_lr = 5e-6, model = model)

    lrs = _lr_of(model, optimizer)
    assert lrs["base_model.model.embed_tokens.modules_to_save.default.weight"] == pytest.approx(
        5e-6
    )
    assert lrs["base_model.model.norm.modules_to_save.default.weight"] == pytest.approx(LR)
    assert lrs["base_model.model.norm.modules_to_save.default.bias"] == pytest.approx(LR)
    assert lrs["base_model.model.lm_head.modules_to_save.default.weight"] == pytest.approx(5e-6)


@pytest.mark.parametrize("marked", [False, True])
def test_saved_norm_checkpoint_resumes_with_its_moments(marked):
    torch = pytest.importorskip("torch")
    from transformers import get_scheduler

    model = _peft_model(torch, torch.nn, embeddings = True, normalization = True)
    model.lm_head.weight.requires_grad_(marked)
    embedding_lr = 5e-6
    trainer = _trainer(model, 0.1, embedding_learning_rate = embedding_lr)
    trainer.args.warmup_steps = 0
    trainer.args.warmup_ratio = 0.0
    decay = trainer.get_decay_parameter_names(model)
    previous = {}
    named = {p: name for name, p in model.named_parameters() if p.requires_grad}
    for param, name in named.items():
        had_embedding_lr = name.endswith("modules_to_save.default.weight") or (
            marked and param is model.lm_head.weight
        )
        previous.setdefault((had_embedding_lr, name in decay), []).append(param)
    old = torch.optim.AdamW(
        [
            dict(
                params = previous[is_embedding, decays],
                lr = embedding_lr if is_embedding else LR,
                weight_decay = 0.1 if decays else 0.0,
            )
            for is_embedding, decays in sorted(previous, key = lambda key: (key[0], not key[1]))
        ]
    )
    if marked:
        for group in old.param_groups:
            group["unsloth_embedding_split"] = True
    old_scheduler = get_scheduler("linear", old, num_warmup_steps = 0, num_training_steps = 4)
    model(torch.arange(4)).square().mean().backward()
    old.step()
    old_scheduler.step()

    optimizer = trainer.create_optimizer()
    scheduler = trainer.create_scheduler(4)
    optimizer.load_state_dict(old.state_dict())
    scheduler.load_state_dict(old_scheduler.state_dict())

    assert optimizer.state.keys() == old.state.keys()
    for param in named:
        torch.testing.assert_close(optimizer.state[param]["exp_avg"], old.state[param]["exp_avg"])
        torch.testing.assert_close(
            optimizer.state[param]["exp_avg_sq"], old.state[param]["exp_avg_sq"]
        )
    norm = "base_model.model.norm.modules_to_save.default.weight"
    embed = "base_model.model.embed_tokens.modules_to_save.default.weight"
    assert _lr_of(model, optimizer)[norm] == pytest.approx(LR * 0.75)
    assert _lr_of(model, optimizer)[embed] == pytest.approx(embedding_lr * 0.75)
    optimizer.step()
    scheduler.step()
    assert _lr_of(model, optimizer)[norm] == pytest.approx(LR * 0.5)


def test_embeddings_stay_at_the_base_lr_when_only_loraplus_is_set():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn, embeddings = True)
    optimizer = UnslothTrainer.create_optimizer(_trainer(model, loraplus_lr_ratio = 16.0), model)

    lrs = _lr_of(model, optimizer)
    assert all(lr == pytest.approx(LR) for n, lr in lrs.items() if "modules_to_save" in n), lrs


def test_without_the_ratio_the_layout_is_unchanged():
    # Existing embedding_learning_rate runs must keep their group layout so checkpoints resume.
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn, embeddings = True)
    optimizer = UnslothTrainer.create_optimizer(
        _trainer(model, embedding_learning_rate = 5e-6), model
    )
    assert optimizer._unsloth_group_roles == ["non_embeddings", "embeddings"]
    assert sorted({g["lr"] for g in optimizer.param_groups}) == [5e-6, LR]


def test_a_custom_optimizer_cls_and_kwargs_is_kept():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn)
    trainer = _trainer(model, loraplus_lr_ratio = 16.0)
    trainer.optimizer_cls_and_kwargs = (torch.optim.SGD, {"momentum": 0.5})
    optimizer = UnslothTrainer.create_optimizer(trainer, model)

    assert type(optimizer) is torch.optim.SGD
    assert all(g["momentum"] == 0.5 for g in optimizer.param_groups)
    assert sorted({g["lr"] for g in optimizer.param_groups}) == [LR, pytest.approx(LR * 16)]


def test_a_ratio_with_no_lora_is_refused():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match = "loraplus_lr_ratio"):
        UnslothTrainer.create_optimizer(_trainer(model, loraplus_lr_ratio = 16.0), model)


def test_a_loraplus_checkpoint_resumes_with_its_learning_rates():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn)
    first = UnslothTrainer.create_optimizer(_trainer(model, loraplus_lr_ratio = 16.0), model)
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.randn_like(param)
    first.step()

    second = UnslothTrainer.create_optimizer(_trainer(model, loraplus_lr_ratio = 16.0), model)
    second.load_state_dict(first.state_dict())
    assert _lr_of(model, second) == _lr_of(model, first)


def test_a_legacy_checkpoint_is_refused_not_misread_under_loraplus():
    torch = pytest.importorskip("torch")
    model = _peft_model(torch, torch.nn, embeddings = True)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    legacy = torch.optim.AdamW(
        [
            {"params": [p for n, p in trainable if "modules_to_save" not in n], "lr": LR},
            {"params": [p for n, p in trainable if "modules_to_save" in n], "lr": 5e-6},
        ],
        lr = LR,
    )
    trainer = _trainer(model, loraplus_lr_ratio = 16.0, embedding_learning_rate = 5e-6)
    optimizer = UnslothTrainer.create_optimizer(trainer, model)
    with pytest.raises(ValueError):
        optimizer.load_state_dict(legacy.state_dict())


def test_training_arguments_store_and_validate_the_ratio():
    pytest.importorskip("torch")
    if UnslothTrainingArguments.__module__ != "unsloth.trainer":
        pytest.skip(
            "MLX maps loraplus_lr_ratio onto lora_plus_ratio (test_mlx_public_trainer_api.py)"
        )
    args = UnslothTrainingArguments(output_dir = "/tmp/unsloth-loraplus-test", loraplus_lr_ratio = 16)
    assert args.loraplus_lr_ratio == 16
    assert (
        UnslothTrainingArguments(output_dir = "/tmp/unsloth-loraplus-test").loraplus_lr_ratio is None
    )
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match = "loraplus_lr_ratio"):
            UnslothTrainingArguments(output_dir = "/tmp/unsloth-loraplus-test", loraplus_lr_ratio = bad)


def _q_galore_config():
    import unsloth.trainer
    if not hasattr(unsloth.trainer, "QGaloreConfig"):
        pytest.skip("the CPU / MLX trainer shims refuse q_galore_config in their own arguments")
    return unsloth.trainer.QGaloreConfig()


def test_a_ratio_with_q_galore_is_refused():
    pytest.importorskip("torch")
    config = _q_galore_config()
    with pytest.raises(ValueError, match = "q_galore_config"):
        UnslothTrainingArguments(
            output_dir = "/tmp/unsloth-loraplus-test",
            q_galore_config = config,
            loraplus_lr_ratio = 16,
        )
    args = UnslothTrainingArguments(output_dir = "/tmp/unsloth-loraplus-test", q_galore_config = config)
    assert args.loraplus_lr_ratio is None


def test_a_ratio_set_after_construction_with_q_galore_is_refused(monkeypatch):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 4)
    trainer = _trainer(model, q_galore_config = _q_galore_config())
    # create_optimizer calls it on the class, not on the trainer.
    monkeypatch.setattr(UnslothTrainer, "_create_q_galore_optimizer", lambda *a, **k: "q-galore")
    assert UnslothTrainer.create_optimizer(trainer, model) == "q-galore"
    trainer.args.loraplus_lr_ratio = 16
    with pytest.raises(ValueError, match = "q_galore_config"):
        UnslothTrainer.create_optimizer(trainer, model)
