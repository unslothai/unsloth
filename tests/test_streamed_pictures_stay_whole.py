# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests._rendezvous_port import free_port  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_streamed_pictures", ROOT / "unsloth" / "models" / "_streamed_pictures.py"
)
streamed_pictures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(streamed_pictures)

ROWS, PATCHES = 12, 5


class Trainer(transformers.Trainer):
    def _get_train_sampler(self, *_):
        return None


streamed_pictures.keep_streamed_pictures_whole(Trainer)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.seen = []

    def forward(
        self,
        input_ids,
        pixel_values = None,
    ):
        self.seen.append(input_ids[:, 0].tolist())
        return {"loss": (self.weight * input_ids).mean()}


class TextCollator:
    def __call__(self, rows):
        return {"input_ids": torch.tensor([[row["x"]] * 3 for row in rows])}


class DataCollatorForVisionThings(TextCollator):
    def __call__(self, rows):
        patches = [float(row["x"]) for row in rows for _ in range(PATCHES + row["x"] % 2)]
        return {**super().__call__(rows), "pixel_values": torch.tensor(patches)[:, None]}


class OnePatchPerRowVisionCollator(TextCollator):
    def __call__(self, rows):
        return {
            **super().__call__(rows),
            "pixel_values": torch.tensor([[float(row["x"])] for row in rows]),
        }


class PicksOne:
    def __init__(self):
        self.text, self.media = TextCollator(), DataCollatorForVisionThings()

    def __call__(self, rows):
        return self.media(rows)


class Wrapped:
    def __init__(self):
        self.inner = DataCollatorForVisionThings()

    def __call__(self, rows):
        return self.inner(rows)


def read_files(files):
    for first, last in files:
        yield from ({"x": i} for i in range(first, last))


def rows_of(streamed, files = ((0, ROWS),)):
    from datasets import Dataset, IterableDataset
    if streamed:
        return IterableDataset.from_generator(read_files, gen_kwargs = {"files": list(files)})
    return Dataset.from_list(list(read_files(files)))


def make(
    collator,
    path,
    dispatch = None,
    streamed = True,
    data = None,
    **training,
):
    options = dict(
        output_dir = str(path),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        max_steps = 6,
        report_to = "none",
        remove_unused_columns = False,
        use_cpu = True,
        label_names = ["input_ids"],
        accelerator_config = {"dispatch_batches": dispatch},
    )
    args = transformers.TrainingArguments(**{**options, **training})
    data = data or rows_of(streamed)
    return Trainer(
        model = Model(),
        args = args,
        data_collator = collator,
        train_dataset = data,
        eval_dataset = data,
    )


def read(loader):
    return [{name: value.tolist() for name, value in batch.items()} for batch in loader]


LOADERS = {
    "train": lambda trainer: trainer.get_train_dataloader(),
    "eval": lambda trainer: trainer.get_eval_dataloader(),
    "test": lambda trainer: trainer.get_test_dataloader(trainer.eval_dataset),
}


@pytest.mark.parametrize("which", LOADERS)
@pytest.mark.parametrize("collator", [DataCollatorForVisionThings, PicksOne, Wrapped])
def test_streamed_batches_equal_those_of_the_whole_dataset(tmp_path, which, collator):
    streamed = make(collator(), tmp_path)
    batches = read(LOADERS[which](streamed))
    assert batches == read(LOADERS[which](make(collator(), tmp_path, streamed = False)))
    assert [len(batch["pixel_values"]) for batch in batches] == [2 * PATCHES + 1] * (ROWS // 2)
    assert streamed.accelerator.dataloader_config.dispatch_batches is None


@pytest.mark.parametrize("collator", [DataCollatorForVisionThings, PicksOne, Wrapped])
def test_pictures_are_seen_through_the_wrapper_of_the_length_buckets(tmp_path, collator):
    class Buckets:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, rows):
            return self.inner(rows)

    assert not streamed_pictures._reads_pictures(Buckets(TextCollator()))
    loader = make(Buckets(collator()), tmp_path).get_train_dataloader()
    assert [len(batch["pixel_values"]) for batch in read(loader)] == [2 * PATCHES + 1] * (ROWS // 2)


def test_a_wrapper_that_holds_itself_is_read_once():
    loop = Wrapped()
    loop.inner = loop
    assert not streamed_pictures._reads_pictures(loop)


def test_a_proxy_that_makes_up_every_attribute_ends():
    class Proxy:
        def __getattr__(self, name):
            return Proxy()

    assert not streamed_pictures._reads_pictures(Proxy())


def test_asking_for_dispatch_is_refused_with_a_message(tmp_path, caplog):
    trainer = make(DataCollatorForVisionThings(), tmp_path, dispatch = True)
    with caplog.at_level("WARNING", logger = "unsloth"):
        batches = read(trainer.get_train_dataloader())
    assert len(batches[0]["pixel_values"]) == 2 * PATCHES + 1
    assert "dispatch_batches" in caplog.text
    assert trainer.accelerator.dataloader_config.dispatch_batches is True


def test_text_is_dispatched_as_before(tmp_path):
    loader = make(TextCollator(), tmp_path).get_train_dataloader()
    assert type(loader).__name__ == "DataLoaderDispatcher"
    assert len(read(loader)) == ROWS // 2


def test_the_setting_returns_after_an_error(tmp_path):
    trainer = make(DataCollatorForVisionThings(), tmp_path)
    trainer.train_dataset = None
    with pytest.raises(ValueError):
        trainer.get_train_dataloader()
    assert trainer.accelerator.dataloader_config.dispatch_batches is None
    assert "prepare_data_loader" not in vars(trainer.accelerator)


def test_a_subclass_with_its_own_loader_method(tmp_path):
    class Own(Trainer):
        def get_train_dataloader(self):
            return super().get_train_dataloader()

    trainer = make(DataCollatorForVisionThings(), tmp_path)
    trainer.__class__ = Own
    assert len(read(trainer.get_train_dataloader())[0]["pixel_values"]) == 2 * PATCHES + 1


def test_an_accelerator_without_the_setting_is_left_alone():
    class Older:
        accelerator, data_collator = object(), DataCollatorForVisionThings()

        def get_train_dataloader(self):
            return "loader"

        get_eval_dataloader = get_train_dataloader

    streamed_pictures.keep_streamed_pictures_whole(Older)
    assert Older().get_train_dataloader() == Older().get_eval_dataloader() == "loader"


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_continues_with_the_next_rows(tmp_path, workers):
    def run(**resume):
        trainer = make(
            DataCollatorForVisionThings(),
            tmp_path,
            data = rows_of(True, ((0, 6), (6, ROWS))).shuffle(seed = 0, buffer_size = 6),
            save_steps = 2,
            save_only_model = True,
            dataloader_num_workers = workers,
        )
        trainer.train(**resume)
        return trainer.model.seen

    whole = run()
    assert len(whole) == 6
    assert run(resume_from_checkpoint = str(tmp_path / "checkpoint-2")) == whole[2:]


UNEVEN, SHORT = ((0, 2), (2, ROWS)), ((0, ROWS - 1),)


def two_process_cases(path):
    def loader(
        files,
        collator = DataCollatorForVisionThings,
        shuffle = None,
        which = "train",
        **options,
    ):
        data = rows_of(True, files)
        if shuffle is not None:
            data = data.shuffle(buffer_size = 6, **shuffle)
        made = LOADERS[which](make(collator(), path, data = data, **options))
        return [
            type(made).__name__,
            [[row[0] for row in batch["input_ids"]] for batch in read(made)],
        ]

    def evaluated(files, **options):
        trainer = make(DataCollatorForVisionThings(), path, data = rows_of(True, files), **options)
        return [trainer.evaluate()["eval_loss"], trainer.model.seen]

    batches = read(make(DataCollatorForVisionThings(), path).get_train_dataloader())
    return {
        "patches": [len(batch["pixel_values"]) for batch in batches],
        "plain": loader(((0, ROWS),)),
        "uneven": loader(UNEVEN),
        "seeded": loader(UNEVEN, shuffle = {"seed": 0}),
        "unseeded": loader(UNEVEN, collator = OnePatchPerRowVisionCollator, shuffle = {}),
        "workers": loader(UNEVEN, dataloader_num_workers = 2, dataloader_persistent_workers = True),
        "dispatch_off": loader(UNEVEN, dispatch = False),
        "text": loader(UNEVEN, collator = TextCollator),
        "evaluated": evaluated(UNEVEN),
        "evaluated_dispatch_off": evaluated(UNEVEN, dispatch = False),
        "evaluated_short": evaluated(SHORT),
        "evaluated_short_workers": evaluated(
            ((0, 4), (4, ROWS - 1)), dataloader_num_workers = 2, dataloader_persistent_workers = True
        ),
    }


@pytest.fixture(scope = "module")
def two_processes(tmp_path_factory):
    path = tmp_path_factory.mktemp("two")
    port = str(free_port())
    ranks = []
    for rank in "01":
        env = dict(
            os.environ,
            RANK = rank,
            LOCAL_RANK = rank,
            WORLD_SIZE = "2",
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = port,
            USE_LIBUV = "0",
        )
        with open(path / f"{rank}.log", "w") as log:
            command = [sys.executable, __file__, str(path)]
            ranks.append(subprocess.Popen(command, env = env, stdout = log, stderr = subprocess.STDOUT))
    try:
        codes = [rank.wait(timeout = 600) for rank in ranks]
    finally:
        for rank in ranks:
            rank.kill()
    said = [(path / f"{rank}.log").read_text() for rank in "01"]
    assert codes == [0, 0], said[0][-3000:] + said[1][-3000:]
    first, second = (json.loads(text.split("CASES ")[1].splitlines()[0]) for text in said)
    return {name: (first[name], second[name]) for name in first}, said


def rows_in(case):
    return sorted(row for _, batches in case for batch in batches for row in batch)


@pytest.mark.parametrize("case", ["plain", "uneven", "dispatch_off", "seeded", "unseeded", "text"])
def test_two_processes_share_the_rows(two_processes, case):
    first, second = two_processes[0][case]
    assert len(first[1]) == len(second[1]) == 3
    assert rows_in((first, second)) == list(range(ROWS))
    dispatched = case in ("text", "unseeded")
    assert first[0] == ("DataLoaderDispatcher" if dispatched else "DataLoaderShard")


def test_two_processes_keep_every_patch(two_processes):
    for patches in two_processes[0]["patches"]:
        assert patches == [2 * PATCHES + 1] * 3


def test_a_stream_shuffled_without_a_seed_gets_a_message(two_processes):
    assert "Use shuffle(seed" in two_processes[1][0]


def test_two_processes_with_workers_take_equally_many_batches(two_processes):
    first, second = two_processes[0]["workers"]
    assert len(first[1]) == len(second[1])
    assert set(rows_in((first, second))) == set(range(ROWS))


@pytest.mark.parametrize(
    "case", ["evaluated", "evaluated_dispatch_off", "evaluated_short", "evaluated_short_workers"]
)
def test_two_processes_evaluate_each_row_once(two_processes, case):
    rows = ROWS - 1 if "short" in case else ROWS
    (loss, first), (other, second) = two_processes[0][case]
    assert len(first) == len(second) == 3
    assert loss == other
    if rows == ROWS:
        assert loss == pytest.approx(sum(range(rows)) / rows)
    else:
        # The filler row that completes the last batch is left out: 11 losses, not 12.
        means = [sum(batch) / 2 for pair in zip(first, second) for batch in pair for _ in batch]
        assert loss == pytest.approx(sum(means[:rows]) / rows)


if __name__ == "__main__":
    print("CASES " + json.dumps(two_process_cases(sys.argv[1])), flush = True)
