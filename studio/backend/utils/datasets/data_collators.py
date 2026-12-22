# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Custom training data collators, particularly for VLM/OCR processing."""

import io
import math
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Union
from loggers import get_logger

logger = get_logger(__name__)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Data collator for Whisper speech-to-text training.

    Pads audio input features and text labels separately, masks label padding
    with -100, and strips the decoder start token that the model adds when
    shifting labels right to construct decoder inputs.
    """

    processor: Any
    # Not bos_token_id: Whisper's bos is <|endoftext|>, labels open with <|startoftranscript|>.
    decoder_start_token_id: Optional[int] = None
    # Trainer's label smoother pops labels before the forward, so Whisper can no longer shift them itself.
    decoder_inputs_from_labels: bool = False
    pad_token_id: Optional[int] = None

    def __call__(self, features: List[dict]) -> dict:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors = "pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors = "pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        start_id = self.decoder_start_token_id
        if start_id is None:
            start_id = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (labels[:, 0] == start_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        if self.decoder_inputs_from_labels:
            from transformers.models.whisper.modeling_whisper import shift_tokens_right

            pad_id = self.pad_token_id
            if pad_id is None:
                pad_id = self.processor.tokenizer.pad_token_id
            batch["decoder_input_ids"] = shift_tokens_right(labels, pad_id, start_id)
        return batch


def mask_padding_labels(
    batch,
    pad_token_id = None,
    ignore_ids = (),
    ignore_index: int = -100,
):
    """Mask by attention mask, else by pad id (pad == eos would drop real EOS); also the token after left padding."""
    import torch

    labels = batch["input_ids"].clone()
    attention_mask = batch.get("attention_mask")
    if torch.is_tensor(attention_mask) and attention_mask.shape == labels.shape:
        pad = attention_mask.to(labels.device) == 0
        labels.masked_fill_(pad, ignore_index)
        labels[:, 1:].masked_fill_(pad[:, :-1], ignore_index)
    elif pad_token_id is not None:
        labels[labels == pad_token_id] = ignore_index
    for token_id in ignore_ids:
        labels[labels == token_id] = ignore_index
    return labels


_DEEPSEEK_OCR_IMAGE = "<image>"
_DEEPSEEK_OCR_ASSISTANT_ROLES = ("assistant", "<|Assistant|>")


def _deepseek_ocr_turns(messages):
    turns = []
    for message in messages:
        content = message.get("content", "")
        images = [image for image in (message.get("images") or []) if image is not None]
        if isinstance(content, list):
            texts, part_images, pieces = [], [], []
            for part in content:
                if isinstance(part, str):
                    texts.append(part)
                    pieces.append(part)
                elif isinstance(part, dict) and part.get("type") == "image":
                    if part.get("image") is not None:
                        part_images.append(part["image"])
                        pieces.append(None)
                elif isinstance(part, dict):
                    texts.append(str(part.get("text") or ""))
                    pieces.append(texts[-1])
            if len(part_images) > 1:
                # Multi-image rows keep part order so "Page 1: <image>" stays paired.
                content = ""
                for piece in pieces:
                    if piece == "":
                        continue
                    if content and not content.endswith("\n"):
                        content += "\n"
                    content += _DEEPSEEK_OCR_IMAGE + "\n" if piece is None else piece
            else:
                # Images first, as in DeepSeek-OCR's own prompts: "<image>\nFree OCR."
                content = (_DEEPSEEK_OCR_IMAGE + "\n") * len(part_images) + "\n".join(
                    t for t in texts if t
                )
            images += part_images
        turns.append((message.get("role") in _DEEPSEEK_OCR_ASSISTANT_ROLES, str(content), images))
    return turns


@dataclass
class DeepSeekOCRDataCollator:
    tokenizer: Any
    model: Any
    image_size: int = 640
    base_size: int = 1024
    crop_mode: bool = True
    train_on_responses_only: bool = True
    ignore_index: int = -100
    max_crops: int = 9
    row_separator: bool = True

    image_token_id = 128815
    patch_size = 16
    downsample_ratio = 4

    def _setup(self):
        if hasattr(self, "image_transform"):
            return
        import torch
        from deepseek_ocr.modeling_deepseekocr import BasicImageTransform, dynamic_preprocess

        self._dynamic_preprocess = dynamic_preprocess
        self.image_transform = BasicImageTransform(
            mean = (0.5, 0.5, 0.5), std = (0.5, 0.5, 0.5), normalize = True
        )
        self.dtype = getattr(self.model, "dtype", None) or torch.float32
        bos = getattr(self.tokenizer, "bos_token_id", None)
        self.bos_id = 0 if bos is None else bos
        self.eos_id = self.tokenizer.eos_token_id
        pad = getattr(self.tokenizer, "pad_token_id", None)
        self.pad_id = self.eos_id if pad is None else pad

    def _queries(self, size: int) -> int:
        return math.ceil((size // self.patch_size) / self.downsample_ratio)

    def _to_rgb(self, image):
        from PIL import Image

        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, dict) and image.get("bytes") is not None:
            return Image.open(io.BytesIO(image["bytes"])).convert("RGB")
        if isinstance(image, (str, bytes, os.PathLike)):
            return Image.open(image).convert("RGB")
        raise ValueError(f"Unsupported image for DeepSeek OCR: {type(image).__name__}")

    def _process_image(self, image):
        from PIL import Image, ImageOps

        fill = tuple(int(x * 255) for x in self.image_transform.mean)
        crops = []
        if self.crop_mode:
            if image.size[0] <= self.image_size and image.size[1] <= self.image_size:
                crop_ratio, raw_crops = (1, 1), []
            else:
                raw_crops, crop_ratio = self._dynamic_preprocess(
                    image,
                    min_num = 2,
                    max_num = self.max_crops,
                    image_size = self.image_size,
                    use_thumbnail = False,
                )
            views = [
                self.image_transform(
                    ImageOps.pad(image, (self.base_size, self.base_size), color = fill)
                )
            ]
            width_crops, height_crops = crop_ratio
            if width_crops > 1 or height_crops > 1:
                crops = [self.image_transform(crop) for crop in raw_crops]
            base, local = self._queries(self.base_size), self._queries(self.image_size)
            sep = int(self.row_separator)
            n_tokens = (base + sep) * base + 1
            if width_crops > 1 or height_crops > 1:
                n_tokens += (local * width_crops + sep) * (local * height_crops)
        else:
            width_crops = height_crops = 1
            if self.base_size <= self.image_size:
                view = image.resize((self.base_size, self.base_size), Image.LANCZOS)
            else:
                view = ImageOps.pad(image, (self.base_size, self.base_size), color = fill)
            views = [self.image_transform(view)]
            base = self._queries(self.base_size)
            n_tokens = (base + int(self.row_separator)) * base + 1
        views = [v.to(self.dtype) for v in views]
        crops = [c.to(self.dtype) for c in crops]
        return views, crops, [[width_crops, height_crops]], [self.image_token_id] * n_tokens

    def _process_sample(self, messages):
        import torch

        ids, image_mask, labels_on = [self.bos_id], [False], [False]
        views, crops, spatial = [], [], []
        saw_image = False
        for is_assistant, text, images in _deepseek_ocr_turns(messages):
            images = [self._to_rgb(image) for image in images]
            pieces = text.strip() if is_assistant else text
            splits = pieces.split(_DEEPSEEK_OCR_IMAGE)
            if len(splits) - 1 != len(images):
                raise ValueError(
                    f"DeepSeek OCR sample has {len(splits) - 1} <image> placeholders for {len(images)} images."
                )
            trained = is_assistant or not self.train_on_responses_only
            for i, piece in enumerate(splits):
                tokens = self.tokenizer.encode(piece, add_special_tokens = False) if piece else []
                ids += tokens
                image_mask += [False] * len(tokens)
                labels_on += [trained] * len(tokens)
                if i < len(images):
                    v, c, s, placeholder = self._process_image(images[i])
                    views += v
                    crops += c
                    spatial += s
                    ids += placeholder
                    image_mask += [True] * len(placeholder)
                    labels_on += [False] * len(placeholder)
                    saw_image = True
            if is_assistant:
                ids.append(self.eos_id)
                image_mask.append(False)
                labels_on.append(True)
        if not saw_image:
            raise ValueError("DeepSeek OCR sample has no image; every training row needs one.")
        if crops:
            images_crop = torch.stack(crops, dim = 0)
        else:
            images_crop = torch.zeros((1, 3, self.base_size, self.base_size), dtype = self.dtype)
        return {
            "input_ids": ids,
            "images_seq_mask": image_mask,
            "labels_on": labels_on,
            "images_ori": torch.stack(views, dim = 0),
            "images_crop": images_crop,
            "images_spatial_crop": torch.tensor(spatial, dtype = torch.long),
        }

    def __call__(self, features: List[dict]) -> dict:
        import torch

        self._setup()
        rows = [self._process_sample(feature["messages"]) for feature in features]
        width = max(len(row["input_ids"]) for row in rows)
        input_ids = torch.full((len(rows), width), self.pad_id, dtype = torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype = torch.long)
        images_seq_mask = torch.zeros((len(rows), width), dtype = torch.bool)
        labels = torch.full((len(rows), width), self.ignore_index, dtype = torch.long)
        for i, row in enumerate(rows):
            n = len(row["input_ids"])
            ids = torch.tensor(row["input_ids"], dtype = torch.long)
            input_ids[i, :n] = ids
            attention_mask[i, :n] = 1
            images_seq_mask[i, :n] = torch.tensor(row["images_seq_mask"], dtype = torch.bool)
            on = torch.tensor(row["labels_on"], dtype = torch.bool)
            labels[i, :n] = torch.where(on, ids, torch.full_like(ids, self.ignore_index))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "images": [(row["images_crop"], row["images_ori"]) for row in rows],
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": torch.cat([row["images_spatial_crop"] for row in rows], dim = 0),
        }


@dataclass
class VLMDataCollator:
    """Generic VLM data collator for various processors (Qwen2VL, LLaVA, etc.)."""

    processor: Any
    max_length: int = 2048
    ignore_index: int = -100
    mask_input_tokens: bool = True

    def __call__(self, batch: List[dict]) -> dict:
        """Collate a batch of VLM samples."""
        all_messages = []
        all_images = []

        for sample in batch:
            messages = sample.get("messages", [])
            all_messages.append(messages)

            for msg in messages:
                content = msg.get("content", [])
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict):
                            img = item.get("image")
                            if img is not None:
                                all_images.append(img)

        texts = [
            self.processor.apply_chat_template(msgs, tokenize = False, add_generation_prompt = False)
            for msgs in all_messages
        ]

        inputs = self.processor(
            text = texts,
            images = all_images if all_images else None,
            return_tensors = "pt",
            padding = True,
            truncation = True,
            max_length = self.max_length,
        )

        labels = inputs["input_ids"].clone()

        if hasattr(self.processor, "tokenizer"):
            pad_token_id = self.processor.tokenizer.pad_token_id
        else:
            pad_token_id = self.processor.pad_token_id

        if pad_token_id is not None:
            labels[labels == pad_token_id] = self.ignore_index

        inputs["labels"] = labels

        return inputs
