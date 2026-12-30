# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
UTILS_PATH = REPO_ROOT / "unsloth" / "models" / "_utils.py"
LOADER_PATH = REPO_ROOT / "unsloth" / "models" / "loader.py"


def _helpers():
    tree = ast.parse(UTILS_PATH.read_text(encoding = "utf-8"))
    wanted = {"_QWEN3_ASR_PACKAGE_KEY_MAPPING", "_convert_qwen3_asr_package_config"}
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in wanted for t in n.targets))
    ]
    ns = {"re": re}
    exec(compile(ast.Module(nodes, []), str(UTILS_PATH), "exec"), ns)
    return ns["_convert_qwen3_asr_package_config"], ns["_QWEN3_ASR_PACKAGE_KEY_MAPPING"]


def _tiny_native():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    Config = getattr(transformers, "Qwen3ASRConfig", None)
    Model = getattr(transformers, "Qwen3ASRForConditionalGeneration", None)
    if Config is None or Model is None:
        pytest.skip("transformers has no Qwen3-ASR")
    audio = dict(
        d_model = 32,
        encoder_layers = 1,
        encoder_attention_heads = 2,
        encoder_ffn_dim = 64,
        output_dim = 32,
        downsample_hidden_size = 16,
        num_mel_bins = 128,
    )
    text = dict(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        vocab_size = 256,
    )
    config = Config(
        audio_config = audio,
        text_config = text,
        audio_token_id = 5,
        pad_token_id = 0,
        eos_token_id = 1,
        tie_word_embeddings = True,
    )
    torch.manual_seed(0)
    return Model(config).eval(), audio, text


def _package_layout(model, audio, text, path):
    import json
    from safetensors.torch import save_file

    inverse = [
        (r"^model\.multi_modal_projector\.linear_1\.", "thinker.audio_tower.proj1."),
        (r"^model\.multi_modal_projector\.linear_2\.", "thinker.audio_tower.proj2."),
        (r"^model\.audio_tower\.", "thinker.audio_tower."),
        (r"^model\.language_model\.", "thinker.model."),
        (r"^lm_head\.", "thinker.lm_head."),
    ]
    out = {}
    for key, value in model.state_dict().items():
        for pattern, repl in inverse:
            if re.match(pattern, key):
                key = re.sub(pattern, repl, key, count = 1)
                break
        out[key] = value.contiguous().clone()
    save_file(out, str(path / "model.safetensors"), metadata = {"format": "pt"})
    thinker = {
        "model_type": "qwen3_asr",
        "audio_config": audio,
        "text_config": text,
        "audio_token_id": 5,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "tie_word_embeddings": True,
    }
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ASRForConditionalGeneration"],
                "model_type": "qwen3_asr",
                "thinker_config": thinker,
            }
        )
    )


def test_package_layout_loads_the_checkpoint_weights(tmp_path):
    import torch
    from transformers import AutoConfig, Qwen3ASRForConditionalGeneration

    convert, mapping = _helpers()
    native, audio, text = _tiny_native()
    _package_layout(native, audio, text, tmp_path)

    plain = AutoConfig.from_pretrained(tmp_path)
    assert (
        plain.text_config.hidden_size != text["hidden_size"]
    )  # the defect: sizes fall back to defaults

    config, key_mapping = convert(plain)
    assert key_mapping == mapping
    assert config.text_config.hidden_size == text["hidden_size"]
    assert config.audio_config.output_dim == audio["output_dim"]

    loaded = Qwen3ASRForConditionalGeneration.from_pretrained(
        tmp_path, config = config, key_mapping = key_mapping
    )
    want, got = native.state_dict(), loaded.state_dict()
    assert set(want) == set(got)
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_native_and_other_configs_pass_through():
    convert, _ = _helpers()
    native, _, _ = _tiny_native()
    assert convert(native.config) == (native.config, None)
    converted, mapping = convert(native.config)
    assert convert(converted)[1] is None

    class Other:
        model_type = "qwen2_audio"
        thinker_config = {"audio_config": {}, "text_config": {}}

    other = Other()
    assert convert(other) == (other, None)

    class Aligner:  # Qwen/Qwen3-ForcedAligner-0.6B: same layout, classifier head
        model_type = "qwen3_asr"
        thinker_config = {
            "model_type": "qwen3_forced_aligner",
            "audio_config": {},
            "text_config": {},
        }

    aligner = Aligner()
    assert convert(aligner) == (aligner, None)


def test_fast_model_applies_and_drops_the_mapping():
    source = LOADER_PATH.read_text(encoding = "utf-8")
    assert "_convert_qwen3_asr_package_config(model_config)" in source
    assert "if user_config is None and not fast_inference:" in source
    assert "_drop_text_only_key_mapping(model, _qwen3_asr_key_mapping)" in source


# chat_template.json of Qwen/Qwen3-ASR-0.6B and 1.7B, shortened: it writes no assistant turn.
_PACKAGE_TEMPLATE = (
    "{%- set ns = namespace(system_text='') -%}"
    "{%- for m in messages if m.role == 'system' -%}{%- set ns.system_text = m.content -%}{%- endfor -%}"
    "{%- set ns2 = namespace(audio_tokens='') -%}"
    "{%- for m in messages if m.content is not string -%}{%- for c in m.content if c.type == 'audio' -%}"
    "{%- set ns2.audio_tokens = ns2.audio_tokens + '<|audio_start|><|audio_pad|><|audio_end|>' -%}"
    "{%- endfor -%}{%- endfor -%}"
    "{{- '<|im_start|>system\n' + ns.system_text + '<|im_end|>\n' -}}"
    "{{- '<|im_start|>user\n' + ns2.audio_tokens + '<|im_end|>\n' -}}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"
)


def _add_turns():
    tree, ns = ast.parse(UTILS_PATH.read_text(encoding = "utf-8")), {}
    wanted = {
        "_QWEN3_ASR_GENERATION_PROMPT",
        "_QWEN3_ASR_ASSISTANT_TURNS",
        "_add_qwen3_asr_assistant_turns",
    }
    nodes = [n for n in tree.body if getattr(n, "name", None) in wanted]
    nodes += [
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) in wanted for t in n.targets)
    ]
    exec(compile(ast.Module(nodes, []), str(UTILS_PATH), "exec"), ns)
    return ns["_add_qwen3_asr_assistant_turns"]


@pytest.mark.parametrize("parts", [True, False])
def test_the_transcript_is_in_the_training_text(parts):
    from types import SimpleNamespace

    render = pytest.importorskip("transformers.utils.chat_template_utils").render_jinja_template
    transcript = "language English<asr_text>the cat sat on the mat."
    prompt = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    chat = [
        {"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}]},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": transcript}] if parts else transcript,
        },
    ]
    processor = SimpleNamespace(chat_template = _PACKAGE_TEMPLATE)
    assert render([chat], chat_template = _PACKAGE_TEMPLATE)[0][0] == prompt  # the defect
    _add_turns()(processor)
    fixed = processor.chat_template
    text, spans = render([chat], chat_template = fixed, return_assistant_tokens_mask = True)
    assert text[0] == prompt + f"<|im_start|>assistant\n{transcript}<|im_end|>\n"
    ((start, end),) = spans[0]
    assert text[0][start:end] == f"{transcript}<|im_end|>\n"
    asked = render([chat[:1]], chat_template = fixed, add_generation_prompt = True)[0][0]
    assert asked == prompt + "<|im_start|>assistant\n"
    # Templates that have the turn stay, and an old adapter folder has the template on the tokenizer too.
    own = _PACKAGE_TEMPLATE.replace(
        "{%- if add",
        '{%- for m in messages if m.role == "assistant" -%}{{- m.content -}}{%- endfor -%}{%- if add',
    )
    tokenizer = SimpleNamespace(chat_template = _PACKAGE_TEMPLATE)
    for before, after in (fixed, fixed), (own, own), (None, None):
        processor = SimpleNamespace(chat_template = before, tokenizer = tokenizer)
        _add_turns()(processor)
        assert processor.chat_template == after
    assert tokenizer.chat_template == fixed


def test_fast_model_adds_the_assistant_turn():
    source = LOADER_PATH.read_text(encoding = "utf-8")
    assert "if _is_qwen3_asr:\n            _add_qwen3_asr_assistant_turns(tokenizer)" in source
