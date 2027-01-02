# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""NEFTune divides its noise by the width of a batch, which padding for CUDA graphs must not change."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")

try:
    import unsloth.models._block_compile as blocks
    from unsloth.models._utils import _install_bucket_dataloader_hook
except ImportError:
    pytest.skip(
        reason = "unsloth cannot import on this host: it has no supported accelerator",
        allow_module_level = True,
    )

LENGTHS = [20, 24, 31, 40, 64, 70, 90, 20]


def _train(
    monkeypatch,
    tmp_path,
    stream = False,
    wanted = True,
    **options,
):
    """(width, widest noise as an alpha of the batch before padding, keys of the step's batch) per micro batch."""
    monkeypatch.setattr(blocks, "graph_buckets_wanted", lambda: wanted)
    seen = []

    class Trainer(transformers.Trainer):
        def training_step(self, model, inputs, *args, **kwargs):
            seen.append([inputs["input_ids"].shape[1], None, sorted(inputs)])
            return super().training_step(model, inputs, *args, **kwargs)

    _install_bucket_dataloader_hook(Trainer)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        pad_token_id = 0,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config)
    embeddings = model.get_input_embeddings()

    def noise(module, args, output):
        real = args[0].ne(0)
        clean = torch.nn.functional.embedding(args[0], module.weight)
        top = (output - clean)[real].detach().abs().max().item()
        seen[-1][1] = top * (int(real.sum()) * config.hidden_size) ** 0.5

    class Watch(transformers.TrainerCallback):
        def on_train_begin(self, *args, **kwargs):  # behind the hook that adds the noise
            embeddings.register_forward_hook(noise)

    rows = datasets.Dataset.from_list([{"input_ids": [1 + i] * n} for i, n in enumerate(LENGTHS)])
    args = dict(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 1,
        max_steps = 4,
        save_strategy = "no",
        report_to = [],
        use_cpu = True,
        disable_tqdm = True,
        neftune_noise_alpha = 5.0,
    )
    trainer = Trainer(
        model = model,
        args = transformers.TrainingArguments(**{**args, **options}),
        train_dataset = rows.to_iterable_dataset() if stream else rows,
        data_collator = transformers.DataCollatorForLanguageModeling(
            SimpleNamespace(
                mask_token = None,
                pad_token_id = 0,
                padding_side = "right",
                deprecation_warnings = {},
                pad = _pad,
            ),
            mlm = False,
        ),
        callbacks = [Watch()],
    )
    trainer.train()
    assert getattr(embeddings, "neftune_noise_alpha", None) is None
    steps = list(seen)
    for batch in trainer.get_train_dataloader():  # a loop of the user's own, which no step cleans
        assert blocks.NOISE_WIDTH_KEY not in batch
    return steps


def _pad(features, **kwargs):
    ids = torch.tensor([row["input_ids"] for row in features])
    return transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


@pytest.mark.parametrize(
    "options",
    [{}, {"stream": True}, {"gradient_accumulation_steps": 2}],
    ids = ["rows", "stream", "accumulation"],
)
def test_noise_is_that_of_the_batch_before_padding(monkeypatch, tmp_path, options):
    plain = _train(monkeypatch, tmp_path, wanted = False, **options)
    padded = _train(monkeypatch, tmp_path, **options)
    assert len(padded) == len(plain) >= 4
    assert [width for width, *_ in padded] == [
        blocks.graph_bucket_length(width) for width, *_ in plain
    ]
    assert any(a[0] != b[0] for a, b in zip(plain, padded))
    for _, alpha, keys in plain + padded:
        assert alpha == pytest.approx(5.0, rel = 0.05)
        assert keys == ["attention_mask", "input_ids", "labels"]


def test_batches_stay_as_they_were_without_noise(monkeypatch, tmp_path):
    def never(*args):
        raise AssertionError("no noise, nothing to keep")

    monkeypatch.setattr(blocks, "_keep_noise_of_rows", never)
    steps = _train(monkeypatch, tmp_path, neftune_noise_alpha = None)
    assert all(blocks.graph_bucket_length(width) == width for width, *_ in steps)
    assert all(alpha < 1e-3 for _, alpha, _ in steps)


def _trainer(**args):
    class Trainer:
        data_collator = staticmethod(lambda rows: rows)
        train_dataset = datasets.Dataset.from_list([{"a": 1}]).to_iterable_dataset()

    trainer = Trainer()
    trainer.args = SimpleNamespace(**{"neftune_noise_alpha": 5.0, "world_size": 1, **args})
    return trainer


def test_no_padding_where_the_width_cannot_reach_the_step(monkeypatch):
    monkeypatch.setattr(blocks, "_keep_noise_of_rows", lambda trainer: None)
    monkeypatch.setattr(blocks, "_CUDAGRAPH_MODE", "auto")
    assert blocks.install_bucket_collator(_trainer())
    for args in ({"world_size": 2}, {"torch_compile": True}):
        assert not blocks.install_bucket_collator(_trainer(**args))
        assert blocks.install_bucket_collator(_trainer(**args, neftune_noise_alpha = None))


@pytest.mark.parametrize("on_trainer", [False, True])
def test_a_failed_step_restores_alpha(on_trainer):
    class Trainer:
        def training_step(self, model, inputs):
            self.alpha = self.model.embeddings.neftune_noise_alpha
            raise RuntimeError("boom")

    trainer = Trainer()
    if on_trainer:  # as the batch report does before training
        before = trainer.training_step
        trainer.training_step = lambda *args: before(*args)
    blocks._keep_noise_of_rows(trainer)
    once = Trainer.training_step, trainer.training_step
    blocks._keep_noise_of_rows(trainer)
    assert (Trainer.training_step, trainer.training_step) == once
    embeddings = SimpleNamespace(neftune_noise_alpha = 5.0)
    trainer.model = SimpleNamespace(embeddings = embeddings, get_input_embeddings = lambda: embeddings)
    ids = torch.ones(1, 64, dtype = torch.long)
    inputs = {"input_ids": ids, blocks.NOISE_WIDTH_KEY: ids.new_empty((0, 16))}
    with pytest.raises(RuntimeError, match = "boom"):
        trainer.training_step(None, inputs)
    assert trainer.alpha == 10.0 and embeddings.neftune_noise_alpha == 5.0


def test_a_second_train_leaves_later_wrappers_on_top():
    """auto_fit._drop_previous finds the wrapper of an old optimizer only there."""

    class Trainer:
        def training_step(self, model, inputs):
            return None

    trainer = Trainer()
    blocks._keep_noise_of_rows(trainer)
    before = trainer.training_step
    later = trainer.training_step = lambda *args: before(*args)
    blocks._keep_noise_of_rows(trainer)
    assert trainer.training_step is later


def test_layer_major_windows_leave_these_batches_alone():
    import unsloth.models._layer_major_ga as layer_major
    assert layer_major._NOISE_WIDTH_KEY == blocks.NOISE_WIDTH_KEY
