# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resize and normalize each distinct image of a GRPO / RLOO / DPO step once.

GRPO and RLOO repeat every prompt num_generations times, and its images with it: the image processor did the same
work for each copy, for the rollout and again for scoring. DPO passes each image for chosen and for rejected.
The first batch of each layout is compared with the full result; a processor whose output cannot be mapped back is
left alone. Nothing is kept past the step. UNSLOTH_GRPO_IMAGE_DEDUP=0 turns it off."""

import contextlib
import functools
import math
import os

import torch

STATS = {"images": 0, "processed": 0, "reused": 0, "refused": None}
_VERDICT = {}  # (image processor class, output layout) -> True / False


class _Unknown(Exception):
    pass


def _key(image):
    """Equal for equal pixels. The dataset decodes every copy of a row on its own, so identity is not enough."""
    mode = getattr(image, "mode", None)
    if mode in ("RGB", "RGBA", "L") and hasattr(image, "tobytes"):
        return (mode, image.size, hash(image.tobytes()))
    if type(image).__module__ == "numpy" and hasattr(image, "dtype"):
        return (str(image.dtype), image.shape, hash(image.tobytes()))
    return id(image)


def _plan(images):
    """(distinct rows, their keys, each row's index in them, images per distinct row), or None without a repeat.
    A row is one image, or one prompt's list of images."""
    if not isinstance(images, (list, tuple)) or len(images) < 2:
        return None
    nested = [isinstance(row, (list, tuple)) for row in images]
    if any(nested) and not all(nested):
        return None
    if nested[0] and any(isinstance(image, (list, tuple)) for row in images for image in row):
        return None
    known = {}  # DPO passes the same objects twice: read their pixels once

    def key_of(image):
        if id(image) not in known:
            known[id(image)] = _key(image)
        return known[id(image)]

    slots, distinct, inverse = {}, [], []
    for row in images:
        key = tuple(map(key_of, row)) if nested[0] else key_of(row)
        if key not in slots:
            slots[key] = len(distinct)
            distinct.append(row)
        inverse.append(slots[key])
    if len(distinct) == len(images):
        return None
    counts = [len(row) for row in distinct] if nested[0] else [1] * len(distinct)
    if sum(counts) == len(counts) and 0 in counts:
        return None  # e.g. rows of 2 and 0 images: per-image and per-row outputs look the same
    return distinct, (nested[0], *slots), inverse, counts


def _repeat(value, sizes, inverse):
    """`value` holds one block of sizes[i] entries per distinct row: lay the blocks out for every row."""
    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + size)
    index = [i for row in inverse for i in range(starts[row], starts[row + 1])]
    if isinstance(value, torch.Tensor):
        return value.index_select(0, torch.tensor(index, dtype = torch.long, device = value.device))
    if isinstance(value, (list, tuple)):
        return type(value)(value[i] for i in index)
    return value[index]  # numpy


def _expand(output, inverse, counts):
    patches = None
    grid = output.get("image_grid_thw")
    if grid is not None:
        per_image = [math.prod(int(x) for x in row) for row in grid]
        if len(per_image) != sum(counts):
            raise _Unknown("image_grid_thw")
        patches, start = [], 0
        for count in counts:
            patches.append(sum(per_image[start : start + count]))
            start += count
    out = {}
    for name, value in output.items():
        if value is None or isinstance(value, (bool, int, float, str)):
            out[name] = value
            continue
        if not hasattr(value, "__len__") or getattr(value, "ndim", 1) == 0:
            raise _Unknown(name)
        length = len(value)
        if name == "pixel_values" and patches is not None:
            sizes = patches  # Qwen's layout: the patches of all images in one list
        elif length == sum(counts):
            sizes = counts
        else:
            sizes = [1] * len(counts)
        if length != sum(sizes):
            raise _Unknown(name)
        out[name] = _repeat(value, sizes, inverse)
    return out


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if hasattr(a, "tobytes") and hasattr(a, "shape"):
        return a.shape == getattr(b, "shape", None) and a.tobytes() == b.tobytes()
    return a == b


@contextlib.contextmanager
def repeated_images_once(processing_class):
    """While active, `processing_class.image_processor` runs on the distinct images of each call only."""
    processor = getattr(processing_class, "image_processor", None)
    original = getattr(processor, "preprocess", None)
    if (
        original is None
        or "preprocess" in getattr(processor, "__dict__", {"preprocess": None})
        or os.environ.get("UNSLOTH_GRPO_IMAGE_DEDUP", "1") == "0"
    ):
        yield
        return

    # Holds the distinct images too: _key can be an id(), which must not be reused within the step.
    done = {}  # distinct images and options -> (return_tensors, output, distinct images)

    def processed(distinct, keys, kwargs):
        """The output for the distinct images, and whether an earlier call made it."""
        wanted = kwargs.get("return_tensors")
        options = tuple(sorted((k, repr(v)) for k, v in kwargs.items() if k != "return_tensors"))
        had = done.get((keys, options))
        if had is not None and had[0] == wanted:
            return had[1], True
        if had is not None and had[0] is None:  # the rollout asks for lists, scoring for tensors
            return type(had[1])(data = dict(had[1]), tensor_type = wanted), True
        output = original(distinct, **kwargs)
        done[(keys, options)] = (wanted, output, distinct)
        return output, False

    def preprocess(
        images = None,
        *args,
        **kwargs,
    ):
        plan = None
        if not args and kwargs.get("videos") is None and _VERDICT.get(type(processor), True):
            plan = _plan(images)
        if plan is None:
            return original(images, *args, **kwargs)
        distinct, keys, inverse, counts = plan
        try:
            output, reused = processed(distinct, keys, kwargs)
            expanded = _expand(output, inverse, counts)
        except (_Unknown, TypeError, ValueError, IndexError) as error:
            _VERDICT[type(processor)] = False
            STATS["refused"] = f"{type(processor).__name__}: {error}"
            return original(images, **kwargs)  # an error of the images themselves is raised here
        layout = (
            type(processor),
            tuple(output),
            str(kwargs.get("return_tensors")),
            keys[0],
            reused,
        )
        if layout not in _VERDICT:
            full = original(images, **kwargs)
            same = full.keys() == output.keys()
            same = same and all(_same(full[name], expanded[name]) for name in expanded)
            _VERDICT[layout] = same
            if not same:
                _VERDICT[type(processor)] = False
                STATS["refused"] = f"{type(processor).__name__}: different output"
            return full
        STATS["images"] += len(images)
        STATS["reused" if reused else "processed"] += len(distinct)
        return type(output)(data = expanded)

    processor.preprocess = preprocess
    try:
        yield
    finally:
        processor.__dict__.pop("preprocess", None)


def _wrap(cls, name, holder):
    """`cls.name` runs with the image reuse of the processor in its attribute `holder`."""
    original = getattr(cls, name, None)
    if original is None or getattr(original, "_unsloth_images_once", False):
        return

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        with repeated_images_once(getattr(self, holder, None)):
            return original(self, *args, **kwargs)

    wrapped._unsloth_images_once = True
    setattr(cls, name, wrapped)


def install_repeated_images(trainer_cls):
    """GRPO / RLOO: a rollout batch from the prompts to the scores. DPO: its image collator (if TRL has one), which hands
    each image to the processor for chosen and for rejected."""
    if hasattr(trainer_cls, "_generate_and_score_completions"):
        _wrap(trainer_cls, "_generate_and_score_completions", "processing_class")
        return
    from trl.trainer import dpo_trainer

    collator = getattr(dpo_trainer, "DataCollatorForVisionPreference", None)
    if collator is not None:
        _wrap(collator, "torch_call", "processor")
