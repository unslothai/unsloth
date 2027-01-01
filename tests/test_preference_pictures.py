# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")
pytest.importorskip("PIL")

import unsloth  # noqa: F401
from unsloth.models import rl_replacements as rl

VISION = SimpleNamespace(config = SimpleNamespace(vision_config = {}))
TEXT = SimpleNamespace(config = SimpleNamespace())


def _rows(cells, column = "images"):
    from PIL import Image

    pictures = [
        [Image.new("RGB", (8, 8)) if x else None for x in c] if isinstance(c, list) else c
        for c in cells
    ]
    kind = datasets.Sequence(datasets.Image())
    text = datasets.Value("string")
    return datasets.Dataset.from_dict(
        {column: pictures, "prompt": ["a"] * len(cells), "chosen": ["b"] * len(cells)},
        features = datasets.Features({column: kind, "prompt": text, "chosen": text}),
    )


def _refuse(model, *data):
    from unsloth._unread_pictures import refuse_unread_pictures
    refuse_unread_pictures("ORPOTrainer", model, *data)


def test_old_dpo_keeps_the_pixels_of_a_row():
    stock = (
        "    def _set_signature_columns_if_needed(self):\n"
        "            self._signature_columns = [\n"
        '                "prompt_input_ids",\n'
        '                "image_sizes",\n'
        "{between}"
        '                "ref_chosen_logps",\n'
        "            ]\n"
    )
    for between in ("", '                "token_type_ids",\n'):
        source = stock.replace("{between}", between)
        got = rl.dpo_trainer_vision_signature_columns("_set_signature_columns_if_needed", source)
        for column in ("pixel_values", "pixel_attention_mask", "image_grid_thw", "image_sizes"):
            assert f'"{column}",\n' in got, column


def test_a_prompt_limit_inside_the_picture_is_an_error():
    class Tokenizer:
        bos_token_id = eos_token_id = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2]}

    class Processor:
        tokenizer, image_token_id = Tokenizer(), 7

        def __call__(self, **kwargs):
            return {"input_ids": [[7] * 6 + [1] * 4], "pixel_values": [[0.0]]}

    row = {"prompt": "x", "chosen": "a", "rejected": "b", "images": ["picture"]}
    with pytest.raises(ValueError, match = "max_prompt_length = 8"):
        rl.dpo_trainer_vision_process_row(row, Processor(), max_prompt_length = 8)
    row["images"] = None
    assert rl.dpo_trainer_vision_process_row(row, Processor(), max_prompt_length = 4)[
        "prompt_input_ids"
    ] == [1, 1, 1, 1]


def test_pictures_the_prompt_does_not_place_are_an_error():
    class Tokenizer:
        bos_token_id = eos_token_id = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2]}

    class Processor:
        tokenizer, image_token, image_token_id = Tokenizer(), "<image>", 7

        def __call__(self, text, **kwargs):
            return {"input_ids": [[7, 1] if "<image>" in text else [1, 1]], "pixel_values": [[0.0]]}

    row = {"prompt": "what is this", "chosen": "a", "rejected": "b", "images": ["picture"]}
    with pytest.raises(ValueError, match = "does not say where they belong"):
        rl.dpo_trainer_vision_process_row(row, Processor())
    with pytest.raises(ValueError, match = "does not say where they belong"):
        rl.dpo_trainer_vision_process_row({**row, "images": np.zeros((1, 2, 2, 3))}, Processor())
    for kept in (
        {"prompt": "<image> what is this"},
        {"prompt": "<image> what is this", "images": np.zeros((1, 2, 2, 3))},
        {"images": np.zeros((0,))},
        {"images": []},
        {"images": None},
    ):
        assert rl.dpo_trainer_vision_process_row({**row, **kept}, Processor())[
            "chosen_input_ids"
        ] == [1, 2]


def test_a_single_picture_column_reaches_the_processor():
    class Tokenizer:
        bos_token_id = eos_token_id = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2]}

    class Processor:
        tokenizer, image_token_id = Tokenizer(), 7

        def __call__(self, images, **kwargs):
            return {"input_ids": [[7, 1]], **({"pixel_values": [images]} if images else {})}

    row = {"prompt": "x", "chosen": "a", "rejected": "b"}
    got = rl.dpo_trainer_vision_process_row({**row, "image": "picture"}, Processor())
    assert got["pixel_values"] == ["picture"]
    for empty in ({}, {"image": None}):
        got = rl.dpo_trainer_vision_process_row({**row, **empty}, Processor())
        assert "pixel_values" not in got


@pytest.mark.parametrize("cells", [[[1]], [None, [], [None], [1]], [[]] * 250 + [[1, 1]]])
def test_pictures_nobody_reads_are_an_error(cells):
    with pytest.raises(ValueError, match = "ORPOTrainer reads text only.*`images` column"):
        _refuse(VISION, _rows(cells))
    with pytest.raises(ValueError, match = "`images` column"):
        _refuse(VISION, _rows([[]]), {"eval": _rows(cells)})


def test_a_picture_named_in_a_message_is_an_error():
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "a"}]}]
    data = datasets.Dataset.from_list([{"prompt": messages, "chosen": "b", "rejected": "c"}])
    with pytest.raises(ValueError, match = "`prompt` column"):
        _refuse(VISION, data)
    with pytest.raises(ValueError, match = "`prompt` column"):
        _refuse(VISION, data.to_iterable_dataset())
    text = [{"role": "user", "content": [{"type": "text", "text": "a"}]}]
    rows = [{"prompt": text, "chosen": "b", "rejected": "c"}] * 250
    _refuse(VISION, datasets.Dataset.from_list(rows))
    with pytest.raises(ValueError, match = "`prompt` column"):
        _refuse(VISION, datasets.Dataset.from_list([*rows, {**rows[0], "prompt": messages}]))


@pytest.mark.parametrize("kind", ["parts", "image"])
def test_a_stream_is_not_read_to_its_end(kind):
    def chat(role):
        return [{"role": role, "content": [{"type": "text", "text": "a"}]}]

    row = {"prompt": "a", "chosen": "b", "rejected": "c"}
    if kind == "parts":
        row = {"prompt": chat("user"), "chosen": chat("assistant"), "rejected": chat("assistant")}
    features = datasets.Dataset.from_list([row]).features
    if kind == "image":
        row["image"], features["image"] = None, datasets.Image()
    read = [0]

    def rows():
        for _ in range(2000):
            read[0] += 1
            yield row

    stream = datasets.IterableDataset.from_generator(rows, features = features)
    _refuse(VISION, stream)
    assert 0 < read[0] < 500


def test_text_rows_and_text_models_still_train():
    _refuse(VISION, _rows([None, [], [None]]), None)
    _refuse(VISION, datasets.Dataset.from_list([{"prompt": "a", "chosen": "b"}]))
    _refuse(TEXT, _rows([[1]]))


@pytest.mark.parametrize("name", ["ORPOTrainer", "CPOTrainer", "KTOTrainer", "DPOTrainer"])
def test_the_trainers_that_read_no_pictures_check_their_rows(name):
    import trl

    cls = getattr(trl, name, None)
    if cls is None:
        import importlib
        module = importlib.import_module(f"trl.experimental.{name[: -len('Trainer')].lower()}")
        cls = getattr(module, name)
    patched = [k for k in cls.__mro__ if "Unsloth" in k.__module__ + k.__name__]
    if not patched:
        pytest.skip(f"Unsloth does not patch {name} on this TRL")
    source = "".join(inspect.getsource(k) for k in cls.__mro__ if k is not object)
    reads = "pixel_values" in source or '"images"' in source
    assert reads != ("refuse_unread_pictures" in source)
