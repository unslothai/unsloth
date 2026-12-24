# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RLOO repeat each prompt's images: the image processor sees each distinct one once, with the same output."""

import gc
import importlib.util
import pathlib
import weakref

import pytest
import torch

transformers = pytest.importorskip("transformers")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
pytest.importorskip("torchvision")

_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_repeated_images.py"
_spec = importlib.util.spec_from_file_location("_repeated_images_under_test", _PATH)
once = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(once)


def image(
    seed,
    size = (90, 70),
    mode = "RGB",
):
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    pixels = np.random.default_rng(seed).integers(
        0, 255, (size[1], size[0], channels), dtype = np.uint8
    )
    return Image.fromarray(pixels.squeeze(-1) if channels == 1 else pixels, mode)


FAST = [
    name
    for name in (
        "Qwen2VLImageProcessorFast",
        "Gemma3ImageProcessorFast",
        "PixtralImageProcessorFast",
        "SiglipImageProcessorFast",
        "Idefics3ImageProcessorFast",
        "LlavaOnevisionImageProcessorFast",
        "Qwen2VLImageProcessor",
        "Gemma3ImageProcessor",
        "Gemma4ImageProcessor",
    )
    if getattr(transformers, name, None) is not None
]


def build(name):
    cls = getattr(transformers, name)
    options = {"size": {"longest_edge": 56}, "patch_size": 14} if name.startswith("Pixtral") else {}
    try:
        return cls(**options)
    except Exception as error:
        pytest.skip(f"{name}: {error}")


class Holder:
    def __init__(self, processor):
        self.image_processor = processor


def spied(processor, monkeypatch):
    """Counts the images that reach the class's own preprocess."""
    seen = []
    original = type(processor).preprocess

    def preprocess(self, images, *args, **kwargs):
        seen.append(sum(len(row) if isinstance(row, (list, tuple)) else 1 for row in images))
        return original(self, images, *args, **kwargs)

    monkeypatch.setattr(type(processor), "preprocess", preprocess)
    return seen


@pytest.fixture(autouse = True)
def clean(monkeypatch):
    monkeypatch.setattr(once, "_VERDICT", {})
    monkeypatch.setattr(once, "STATS", {"images": 0, "processed": 0, "reused": 0, "refused": None})
    monkeypatch.delenv("UNSLOTH_GRPO_IMAGE_DEDUP", raising = False)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("name", FAST)
def test_same_output_for_every_layout(name, nested, monkeypatch):
    processor = build(name)
    sizes = [(90, 70), (120, 64), (90, 70)]
    rows = [image(i, sizes[i]) for i in (0, 0, 0, 1, 1, 1, 2, 2, 2)]  # new objects, equal pixels
    rows = [[row] for row in rows] if nested else rows
    try:
        full = processor(images = rows, return_tensors = "pt")
    except Exception as error:
        pytest.skip(f"{name} does not take this input: {error}")
    first_call = None  # the rollout asks for lists, scoring for tensors
    try:
        processor(images = rows, return_tensors = None)
    except AttributeError:  # LLaVA-OneVision of Transformers 4 makes tensors only
        first_call = "pt"
    seen = spied(processor, monkeypatch)
    outs = []
    for _ in range(3):  # steps
        with once.repeated_images_once(Holder(processor)):
            listed = processor(images = rows, return_tensors = first_call)
            outs.append(processor(images = rows, return_tensors = "pt"))
        assert all(len(listed[key]) == len(full[key]) for key in full)
    for out in outs:
        assert list(out.keys()) == list(full.keys())
        assert all(once._same(full[key], out[key]) for key in full)
    assert "preprocess" not in vars(processor)
    if once.STATS["refused"] is None:
        # Step 1 checks both calls against the full output, later steps process 3 images instead of 18.
        assert seen == [3, 9, 9, 3, 3]
    else:
        assert seen[-1] == 9


def test_the_layouts_we_train_are_not_refused(monkeypatch):
    for name in FAST:
        if name.startswith(("Qwen", "Gemma", "Siglip")):
            processor = build(name)
            rows = [image(i // 2) for i in range(4)]
            with once.repeated_images_once(Holder(processor)):
                processor(images = rows, return_tensors = "pt")
            assert once.STATS["refused"] is None, once.STATS


def test_rows_with_several_images(monkeypatch):
    processor = build(FAST[0])
    a, b, c = image(0), image(1, (120, 64)), image(2)
    rows = [[a, b], [a, b], [c], [c], [b], [b]]
    full = processor(images = [x for row in rows for x in row], return_tensors = "pt")
    flat = [x for row in rows for x in row]
    with once.repeated_images_once(Holder(processor)):
        for _ in range(2):
            out = processor(images = flat, return_tensors = "pt")
            assert all(once._same(full[key], out[key]) for key in full)
    assert once.STATS["images"] == 0  # call 1 is checked, call 2 reuses it and is checked too
    with once.repeated_images_once(Holder(processor)):
        for _ in range(2):
            out = processor(images = flat, return_tensors = "pt")
            assert all(once._same(full[key], out[key]) for key in full)
    assert (once.STATS["images"], once.STATS["processed"], once.STATS["reused"]) == (16, 3, 3)


def test_rows_without_images_do_not_shift_the_others():
    class PerRow:
        def preprocess(self, images, **kwargs):
            values = [sum(float(np.asarray(x).mean()) for x in row) for row in images]
            return transformers.BatchFeature({"pixel_values": torch.tensor(values)})

    processor = PerRow()
    a, b, c = image(0), image(1), image(2)
    for rows in ([[a], [a], [b], [b]], [[a, b], [a, b], [], []], [[a, b], [], [c], [], [a, b]]):
        full = PerRow().preprocess(rows)["pixel_values"]
        for _ in range(2):
            with once.repeated_images_once(Holder(processor)):
                assert torch.equal(processor.preprocess(rows)["pixel_values"], full)


def test_images_known_by_identity_live_as_long_as_their_output():
    class Sizes:
        def preprocess(self, images, **kwargs):
            return transformers.BatchFeature({"width": torch.tensor([x.size[0] for x in images])})

    processor = Sizes()
    with once.repeated_images_once(Holder(processor)):
        row = Image.new("P", (5, 4))  # palette images are compared by id()
        alive = weakref.ref(row)
        processor.preprocess([row, row])
        del row
        gc.collect()
        assert alive() is not None  # else a new image could get its id, and its output
    gc.collect()
    assert alive() is None


def test_a_step_does_not_see_the_images_of_the_step_before(monkeypatch):
    processor = build(FAST[0])
    seen = spied(processor, monkeypatch)
    for seed in (0, 1, 1):
        with once.repeated_images_once(Holder(processor)):
            out = processor(images = [image(seed), image(seed)], return_tensors = "pt")
        full = processor(images = [image(seed)], return_tensors = "pt")
        assert torch.equal(out["pixel_values"][: len(full["pixel_values"])], full["pixel_values"])
    assert seen == [1, 2, 1, 1, 1, 1, 1]


def test_handed_out_tensors_are_not_shared():
    processor = build(FAST[0])
    rows = [image(0), image(0)]
    for _ in range(2):
        with once.repeated_images_once(Holder(processor)):
            first = processor(images = rows, return_tensors = "pt")["pixel_values"]
            kept = first.clone()
            first.zero_()
            assert torch.equal(processor(images = rows, return_tensors = "pt")["pixel_values"], kept)


def test_dpo_collator_processes_each_image_once(monkeypatch):
    dpo_trainer = pytest.importorskip("trl.trainer.dpo_trainer")
    inner = build(FAST[0])
    seen = spied(inner, monkeypatch)

    class Collator:
        processor = Holder(inner)

        def torch_call(self, examples):
            return self.processor.image_processor(
                images = [[x] for x in examples] * 2, return_tensors = "pt"
            )

    monkeypatch.setattr(dpo_trainer, "DataCollatorForVisionPreference", Collator, raising = False)
    once.install_repeated_images(object)
    once.install_repeated_images(object)  # wraps once
    for _ in range(2):
        out = Collator().torch_call([image(0), image(1)])
    assert len(out["image_grid_thw"]) == 4 and seen == [2, 4, 2]


def test_different_images_and_the_switch_change_nothing(monkeypatch):
    processor = build(FAST[0])
    seen = spied(processor, monkeypatch)
    with once.repeated_images_once(Holder(processor)):
        processor(images = [image(0), image(1)], return_tensors = "pt")
        processor(images = [image(0)], return_tensors = "pt")
    monkeypatch.setenv("UNSLOTH_GRPO_IMAGE_DEDUP", "0")
    with once.repeated_images_once(Holder(processor)):
        processor(images = [image(0), image(0)], return_tensors = "pt")
    with once.repeated_images_once(None):
        pass
    assert seen == [2, 1, 2]


def test_a_processor_that_mixes_images_is_left_alone():
    class Odd:
        calls = []

        def preprocess(self, images, **kwargs):
            self.calls.append(len(images))
            total = sum(float(np.asarray(x).mean()) for x in images)
            return transformers.BatchFeature({"pixel_values": torch.full((len(images), 2), total)})

    odd = Odd()
    rows = [image(0), image(0), image(1), image(1)]
    full = Odd().preprocess(rows)["pixel_values"]
    odd.calls.clear()
    with once.repeated_images_once(Holder(odd)):
        for _ in range(3):
            assert torch.equal(odd.preprocess(rows)["pixel_values"], full)
    assert odd.calls == [2, 4, 4, 4]
    assert "different output" in once.STATS["refused"]


def test_the_original_comes_back_after_an_error():
    processor = build(FAST[0])
    with pytest.raises(RuntimeError):
        with once.repeated_images_once(Holder(processor)):
            raise RuntimeError
    assert "preprocess" not in vars(processor)


def test_a_rollout_uses_the_trainers_processor(monkeypatch):
    processor = build(FAST[0])
    seen = spied(processor, monkeypatch)

    class Trainer:
        processing_class = Holder(processor)

        def _generate_and_score_completions(
            self,
            rows,
            fail = False,
        ):
            """Docs."""
            self.processing_class.image_processor(images = rows, return_tensors = None)
            if fail:
                raise RuntimeError("rollout failed")
            return self.processing_class.image_processor(images = rows, return_tensors = "pt")

    once.install_repeated_images(Trainer)
    once.install_repeated_images(Trainer)
    rows = [image(0) for _ in range(8)]
    for _ in range(2):
        out = Trainer()._generate_and_score_completions(rows)
    assert len(out["image_grid_thw"]) == 8 and seen == [1, 8, 8, 1]
    with pytest.raises(RuntimeError, match = "rollout failed"):
        Trainer()._generate_and_score_completions(rows, fail = True)
    assert "preprocess" not in vars(processor)
    assert Trainer._generate_and_score_completions.__doc__ == "Docs."
