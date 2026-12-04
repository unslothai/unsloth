# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen4-35B-A3B ships a remote-code (tiktoken) tokenizer and processor; without trust_remote_code the VLM processor
fallback must still build a Qwen3-VL-style processor (it needs a video processor), and the Jinja chat template the
repo keeps in tokenizer-compat/ must be found."""

import ast
import json
import os

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISION = os.path.join(HERE, "unsloth", "models", "vision.py")


def _load(*names):
    source = open(VISION, encoding = "utf-8").read()

    def _tokenizer_fast(
        name,
        padding_side = "left",
        **kwargs,
    ):
        return transformers.PreTrainedTokenizerFast.from_pretrained(name, padding_side = padding_side)

    ns = {
        "os": os,
        "_hub_repo_or_local_path": lambda name, **kwargs: name,
        "_load_pretrained_tokenizer_fast": _tokenizer_fast,
        "_is_offline_related_error": lambda e: False,
    }
    wanted = set(names)
    for node in ast.parse(source).body:
        targets = [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
        name = node.name if isinstance(node, ast.FunctionDef) else (targets or [None])[0]
        if name in wanted:
            exec(ast.get_source_segment(source, node), ns)
            wanted.discard(name)
    return ns, wanted


NS, MISSING = _load(
    "_NATIVE_DEFAULT_IMAGE_PROCESSOR_TYPES",
    "_missing_torchvision_error",
    "_preprocessor_config_exists",
    "_native_default_image_processor",
    "_construct_vlm_processor_fallback",
    "_compat_chat_template",
)
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
)
REMOTE = {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}


def test_functions_exist():
    assert not MISSING, f"not found in vision.py: {sorted(MISSING)}"


def _qwen4_like_repo(tmp_path, compat = True):
    """A Qwen4-35B-A3B layout: remote-code tokenizer / processor at the root, the Jinja template in tokenizer-compat/."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    tok = Tokenizer(
        models.WordLevel(
            {t: i for i, t in enumerate(specials + ["hi", "there"])}, unk_token = "<|endoftext|>"
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(specials)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "image_token": "<|image_pad|>",
                "video_token": "<|video_pad|>",
            }
        )
    )
    common = {
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "processor_class": "Qwen4VLProcessor",
        "auto_map": REMOTE,
    }
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                **common,
                "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                "image_processor_type": "Qwen2VLImageProcessor",
            }
        )
    )
    (tmp_path / "video_preprocessor_config.json").write_text(
        json.dumps(
            {
                **common,
                "size": {"longest_edge": 25165824, "shortest_edge": 4096},
                "video_processor_type": "Qwen3VLVideoProcessor",
            }
        )
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"processor_class": "Qwen4VLProcessor", "auto_map": REMOTE})
    )
    if compat:
        (tmp_path / "tokenizer-compat").mkdir()
        (tmp_path / "tokenizer-compat" / "chat_template.jinja").write_text(TEMPLATE)
    return str(tmp_path)


def test_vlm_fallback_builds_a_processor_with_its_video_processor(tmp_path):
    pytest.importorskip("torchvision")
    from packaging.version import Version

    if getattr(transformers, "Qwen3VLProcessor", None) is None:
        pytest.skip("this transformers has no Qwen3-VL")
    if Version(transformers.__version__).major < 5:
        pytest.skip(
            "transformers 4.x Qwen3VLProcessor accepts only a Qwen2 tokenizer class (and has no qwen4_moe)"
        )
    repo = _qwen4_like_repo(tmp_path)
    # The repo's own processor is remote code: without trust_remote_code AutoProcessor refuses it.
    with pytest.raises(Exception):
        transformers.AutoProcessor.from_pretrained(repo, trust_remote_code = False)
    # qwen4_moe maps to Qwen3VLProcessor (transformers 5.26+); qwen3_vl maps there on every release that has it.
    processor, err = NS["_construct_vlm_processor_fallback"](repo, "qwen3_vl", None, False)
    assert err is None, err
    assert type(processor).__name__ == "Qwen3VLProcessor"
    assert processor.image_processor is not None and processor.video_processor is not None
    from PIL import Image

    batch = processor(
        images = [Image.new("RGB", (64, 64))],
        text = ["<|vision_start|><|image_pad|><|vision_end|> hi"],
        return_tensors = "pt",
    )
    assert "pixel_values" in batch and "image_grid_thw" in batch


def test_compat_chat_template_is_read_from_tokenizer_compat(tmp_path):
    repo = _qwen4_like_repo(tmp_path)
    assert NS["_compat_chat_template"](repo) == TEMPLATE


def test_no_compat_folder_gives_none(tmp_path):
    repo = _qwen4_like_repo(tmp_path, compat = False)
    assert NS["_compat_chat_template"](repo) is None


def test_loader_applies_the_compat_template_only_without_one():
    """from_pretrained sets it only when neither the processor nor its tokenizer has a template and remote code is off."""
    source = open(VISION, encoding = "utf-8").read()
    call = source.index("_compat_template = _compat_chat_template(")
    guard = source.rindex("if (", 0, call)
    condition = source[guard:call]
    assert "not trust_remote_code" in condition
    assert 'getattr(tokenizer, "chat_template", None) is None' in condition
