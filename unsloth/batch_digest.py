# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Batch digest for TP / CP peer checks; apart from context_parallel, which probes the device at import."""

import torch


# packed_seq_lengths: the segment boundaries of a packed row when no position_ids carry them.
# shift_labels: supplied next-token targets, used in place of labels. mm_token_type_ids: media rows.
# cu_seq_lens_* / cu_seqlens / seq_idx: explicit packed boundaries, used in place of the inferred ones.
_BATCH_DIGEST_KEYS = (
    "input_ids",
    "labels",
    "shift_labels",
    "attention_mask",
    "position_ids",
    "token_type_ids",
    "mm_token_type_ids",
    "packed_seq_lengths",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "cu_seqlens",
    "seq_idx",
)
_BATCH_DIGEST_MODALITY = ("pixel_", "image_", "video_", "audio_", "input_features", "aspect_ratio")


def _batch_digest_keys(inputs):
    if not hasattr(inputs, "get") or not hasattr(inputs, "keys"):
        return []
    return sorted(
        key
        for key in inputs.keys()
        if isinstance(key, str)
        and (key in _BATCH_DIGEST_KEYS or key.startswith(_BATCH_DIGEST_MODALITY))
    )


def batch_digest(inputs) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name in _batch_digest_keys(inputs):
        tensor = inputs.get(name)
        if isinstance(tensor, (list, tuple)) and all(isinstance(v, int) for v in tensor):
            tensor = torch.tensor(tensor, dtype = torch.int64)
        if isinstance(tensor, torch.Tensor):
            digest.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}".encode())
            # A byte view hashes bf16 / fp16 pixels too (numpy has no bfloat16).
            flat = tensor.detach().cpu().contiguous().reshape(-1)
            digest.update(flat.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
