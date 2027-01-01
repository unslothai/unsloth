# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat turns with audio for processors whose template takes no audio parts: Granite Speech and Voxtral."""

from __future__ import annotations

import base64
import importlib.util
import inspect
import io

import numpy as np

_SAMPLE_RATE = 16000


def _parts(message) -> list:
    content = message.get("content")
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": content}] if content else []


def is_voxtral(processor) -> bool:
    return type(processor).__name__ == "VoxtralProcessor"


def voxtral_problem() -> str | None:
    """Why this environment cannot load Voxtral's processor, or None."""
    import transformers

    if importlib.util.find_spec("mistral_common") is None:
        return (
            "Voxtral reads text and audio with the package mistral-common, which is not installed. "
            'Install it in the environment of Unsloth Studio with: pip install "mistral-common[audio]", '
            "then restart Unsloth Studio."
        )
    if int(transformers.__version__.split(".")[0]) < 5:
        return (
            f"Voxtral needs Transformers 5 or newer, and {transformers.__version__} is installed."
        )
    return None


def audio_token_ids(processor) -> set[int]:
    tokenizer = getattr(processor, "tokenizer", None)
    ids = {getattr(holder, "audio_token_id", None) for holder in (processor, tokenizer)}
    ids = {token_id for token_id in ids if type(token_id) is int}
    token = getattr(processor, "audio_token", None)
    # Granite Speech names its token only as text.
    if not ids and isinstance(token, str) and hasattr(tokenizer, "convert_tokens_to_ids"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if type(token_id) is int and token_id != getattr(tokenizer, "unk_token_id", None):
            ids.add(token_id)
    return ids


def _plain_turns(messages, audio_token) -> list:
    return [
        {
            **message,
            "content": "".join(
                audio_token if part.get("type") == "audio" else part.get("text") or ""
                for part in _parts(message)
            ),
        }
        for message in messages
    ]


def takes_plain_turns(processor) -> bool:
    """Granite Speech: the template prints or drops audio parts, and wants the audio token written in the text."""
    token = getattr(processor, "audio_token", None)
    if is_voxtral(processor) or not isinstance(token, str):
        return False
    turns = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "x"}]}]

    def keeps_token(messages):
        try:
            return token in processor.apply_chat_template(
                messages, tokenize = False, add_generation_prompt = True
            )
        except Exception:
            return False

    return not keeps_token(turns) and keeps_token(_plain_turns(turns, token))


def _voxtral_turns(messages, clips) -> list:
    """The processor takes encoded clips only, and refuses a system turn beside audio."""
    import soundfile

    audio = iter(clips)

    def encoded():
        wav = io.BytesIO()
        soundfile.write(wav, next(audio), _SAMPLE_RATE, format = "WAV", subtype = "FLOAT")
        return {"type": "audio", "base64": base64.b64encode(wav.getvalue()).decode()}

    return [
        {
            "role": message["role"],
            "content": [
                encoded() if part.get("type") == "audio" else {"type": "text", "text": part["text"]}
                for part in _parts(message)
            ],
        }
        for message in messages
        if message["role"] != "system"
    ]


def audio_prompt_inputs(processor, conversations, clips, **template_kwargs):
    """Left-padded prompts the way the model cards build them. clips holds one list per conversation."""
    if is_voxtral(processor):
        turns = [_voxtral_turns(messages, row) for messages, row in zip(conversations, clips)]
        render = processor.apply_chat_template
        # Transformers 5.5 parses the template argument even when it is None; 4.57 has no such argument.
        takes_template = "chat_template" in inspect.signature(render).parameters
        return render(turns, **({"chat_template": ""} if takes_template else {}))
    # Transformers 5.5 refuses several clips in one Granite Speech prompt: they become one clip.
    token = processor.audio_token
    texts = [
        processor.apply_chat_template(
            _plain_turns(messages, token),
            tokenize = False,
            add_generation_prompt = True,
            **template_kwargs,
        ).replace(token * len(row), token)
        for messages, row in zip(conversations, clips)
    ]
    return processor(
        text = texts,
        audio = [row[0] if len(row) == 1 else np.concatenate(row) for row in clips],
        return_tensors = "pt",
        padding = True,
    )


def prompt_answer_batch(processor, conversations, clips, completions_only):
    """Prompt, then answer and end token, as these models' fine-tuning guides do: their templates close no
    answer (Granite Speech 4) or refuse one (Voxtral)."""
    import torch

    tokenizer = processor.tokenizer
    prompts = [messages[:-1] for messages in conversations]
    batch = dict(audio_prompt_inputs(processor, prompts, [[clip] for clip in clips]))
    ids, mask = batch["input_ids"], batch["attention_mask"]
    # SFTTrainer pads on the right: an answer put after a padded prompt starts behind pad tokens.
    rows, starts = [], []
    for messages, prompt, valid in zip(conversations, ids, mask):
        text = "".join(part["text"] for part in _parts(messages[-1]))
        answer = tokenizer.encode(text, add_special_tokens = False) + [tokenizer.eos_token_id]
        prompt = prompt[valid.bool()]
        starts.append(prompt.numel())
        rows.append(torch.cat([prompt, ids.new_tensor(answer)]))

    batch["input_ids"] = torch.nn.utils.rnn.pad_sequence(
        rows, batch_first = True, padding_value = tokenizer.pad_token_id
    )
    positions = torch.arange(batch["input_ids"].shape[1], device = ids.device)
    keep = positions < ids.new_tensor([row.numel() for row in rows])[:, None]
    batch["attention_mask"] = keep.to(mask.dtype)
    if completions_only:
        keep = keep & (positions >= ids.new_tensor(starts)[:, None])
    batch["labels"] = batch["input_ids"].masked_fill(~keep, -100)
    for token_id in audio_token_ids(processor):
        batch["labels"][batch["labels"] == token_id] = -100
    return batch


def require_audio_tokens(batch, token_ids, clips) -> None:
    """Without its tokens a clip never reaches the model, and training would go on with the text alone.
    Clips under 0.1 s may give no token."""
    if not token_ids:
        return
    found = sum((batch["input_ids"] == token_id).sum(1) for token_id in token_ids).tolist()
    if any(not count and len(clip) >= _SAMPLE_RATE // 10 for count, clip in zip(found, clips)):
        raise ValueError(
            "this model's chat template leaves no place for the audio, so it would train on the text alone. "
            "Unsloth Studio cannot train this model on audio."
        )
