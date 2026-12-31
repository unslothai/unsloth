# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Runs in its own process: the CUDA spoof FastModel needs on a CPU is process wide."""

import os
import shutil
import sys
import tempfile

import _zoo_aggressive_cuda_spoof

_zoo_aggressive_cuda_spoof.apply()

import unsloth  # noqa: E402
import huggingface_hub  # noqa: E402
import peft  # noqa: E402
import torch  # noqa: E402
import unsloth_zoo.saving_utils as saving_utils  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model  # noqa: E402

from unsloth import FastSentenceTransformer  # noqa: E402
from unsloth.models import sentence_transformer as module  # noqa: E402

for owner in (peft.peft_model, peft.utils.save_and_load):
    owner.infer_device = lambda: "cpu"
saving_utils._active_merge_device = lambda *args, **kwargs: "cpu"
saving_utils._merge_non_blocking = lambda *args, **kwargs: False

TEXTS = ["a red square", "square a a red", "red"]
LORA = dict(
    r = 4,
    lora_alpha = 8,
    target_modules = ["q_proj", "v_proj"],
    use_gradient_checkpointing = False,
    random_state = 0,
)


def make_base(folder):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.models import Normalize, Pooling, Transformer

    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "</s>", "a", "red", "square"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = tokenizer, pad_token = "<pad>", unk_token = "<unk>", eos_token = "</s>"
    )
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 8,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 64,
        pad_token_id = 0,
        bos_token_id = 2,
        eos_token_id = 2,
    )
    inner = os.path.join(folder, "inner")
    Qwen3Model(config).save_pretrained(inner)
    tokenizer.save_pretrained(inner)
    base = os.path.join(folder, "base")
    transformer = Transformer(inner)
    modules = [transformer, Pooling(32, pooling_mode = "lasttoken"), Normalize()]
    SentenceTransformer(modules = modules, device = "cpu").save_pretrained(base)
    return base


def load(folder, **kwargs):
    kwargs.setdefault("max_seq_length", 32)
    return FastSentenceTransformer.from_pretrained(
        folder,
        dtype = torch.float32,
        load_in_4bit = False,
        device_map = "cpu",
        **kwargs,
    )


def encode(model):
    return model.encode(TEXTS, convert_to_tensor = True).float().cpu()


def train(model):
    before = encode(model)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    for _ in range(3):
        features = (
            model.preprocess(TEXTS) if hasattr(model, "preprocess") else model.tokenize(TEXTS)
        )
        embeddings = model(features)["sentence_embedding"]
        (embeddings @ embeddings.T).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    assert (encode(model) - before).abs().max() > 1e-2


def close(a, b, atol):
    torch.testing.assert_close(a, b, atol = atol, rtol = 0)


def main(refuse):
    work = tempfile.mkdtemp()
    model = FastSentenceTransformer.get_peft_model(load(make_base(work)), **LORA)
    train(model)
    folder, want = os.path.join(work, "lora"), encode(model)
    model.save_pretrained(folder)

    # Without a length: the 32 it was trained with, not the 64 of the decoder. A given length wins, also a longer one.
    assert [load(folder, max_seq_length = n).max_seq_length for n in (16, 48)] == [16, 48]
    model = load(folder, max_seq_length = None)
    assert model.max_seq_length == 32
    close(encode(model), want, 1e-5)
    model = FastSentenceTransformer.get_peft_model(model, **LORA)
    if refuse:
        try:
            FastSentenceTransformer.get_peft_model(model, **{**LORA, "target_modules": ["q_proj"]})
        except TypeError:
            pass
        else:
            raise AssertionError("other target modules were not refused")
    close(encode(model), want, 1e-5)
    train(model)
    want = encode(model)

    merged = os.path.join(work, "merged")
    model.save_pretrained_merged(merged)
    assert "adapter_config.json" not in os.listdir(merged)
    close(encode(load(merged, for_inference = True)), want, 2e-3)

    pushed = os.path.join(work, "pushed")

    class Api:
        def __init__(self, *args, **kwargs): ...

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

        def upload_folder(self, folder_path, **kwargs):
            shutil.copytree(folder_path, pushed)

    import unsloth.save as save

    module.HfApi = huggingface_hub.HfApi = Api
    save._refuse_private_push_to_public_repo = lambda *args, **kwargs: None
    save._keep_hub_model_card = lambda *args, **kwargs: False
    model.push_to_hub_merged("me/merged", token = "none")
    close(encode(load(pushed, for_inference = True)), want, 2e-3)

    converted = []
    module.unsloth_save_pretrained_gguf = lambda inner, **kwargs: converted.append(inner) or {}
    model.save_pretrained_gguf(os.path.join(work, "gguf"))
    save._assert_export_target_is_not_base_with_lora_layers(converted[0])
    save._assert_export_target_is_not_base_with_lora_layers(
        model[0].auto_model.save_pretrained_gguf.__self__
    )
    shutil.rmtree(work)
    print("WORKER OK")


if __name__ == "__main__":
    main(sys.argv[1] == "refuse")
