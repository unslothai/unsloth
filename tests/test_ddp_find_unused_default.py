# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
from pathlib import Path

import types

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "unsloth" / "models" / "_ddp_defaults.py"


def _helper():
    assert HELPER.exists(), "unsloth/models/_ddp_defaults.py is missing"
    spec = importlib.util.spec_from_file_location("_unsloth_ddp_defaults", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.unsloth_default_ddp_find_unused_parameters


def _llama(**extra):
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        **extra,
    )
    return transformers.LlamaForCausalLM(config)


def _lora(model, **kwargs):
    kwargs.setdefault("target_modules", ["q_proj", "v_proj", "gate_proj"])
    return peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 8, **kwargs))


def _args(**kwargs):
    kwargs.setdefault("gradient_checkpointing", True)
    return transformers.TrainingArguments(output_dir = "unused", report_to = "none", **kwargs)


@pytest.fixture
def ddp_env(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("UNSLOTH_DDP_FIND_UNUSED_PARAMETERS_AUTO", raising = False)
    monkeypatch.delenv("UNSLOTH_DDP_TOWER_SYNC", raising = False)


def test_plain_lora_defaults_to_false(ddp_env):
    args = _args()
    assert args.ddp_find_unused_parameters is None
    assert _helper()(args, _lora(_llama())) is False
    assert args.ddp_find_unused_parameters is False


def test_no_gradient_checkpointing_keeps_default(ddp_env):
    args = _args(gradient_checkpointing = False)
    assert _helper()(args, _lora(_llama())) is None
    assert args.ddp_find_unused_parameters is None


def test_checkpointing_armed_on_model_only_defaults_to_false(ddp_env):
    # Unsloth may arm checkpointing on the model while args leave it off.
    model = _llama()
    model.gradient_checkpointing_enable()
    assert _helper()(_args(gradient_checkpointing = False), _lora(model)) is False


def test_user_value_is_kept(ddp_env):
    args = _args(ddp_find_unused_parameters = True)
    assert _helper()(args, _lora(_llama())) is True


def test_not_distributed_is_untouched(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    args = _args()
    assert _helper()(args, _lora(_llama())) is None


def test_env_opt_out(ddp_env, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DDP_FIND_UNUSED_PARAMETERS_AUTO", "0")
    args = _args()
    assert _helper()(args, _lora(_llama())) is None


@pytest.mark.parametrize(
    "make",
    [
        lambda: _lora(_llama(num_local_experts = 4)),
        lambda: _lora(_llama(), modules_to_save = ["lm_head", "mlp"]),
        # Unsloth's fused paths may read head or embedding base weights directly.
        lambda: _lora(_llama(), target_modules = ["q_proj", "lm_head"]),
        lambda: _lora(_llama(), target_modules = ["q_proj", "embed_tokens"]),
        lambda: _llama(),
    ],
)
def test_skippable_models_keep_transformers_default(ddp_env, make):
    args = _args()
    assert _helper()(args, make()) is None


@pytest.mark.parametrize(
    "extra",
    [
        {"num_experts": 4},
        {"n_routed_experts": 4},
        {"moe_num_experts": 4},
        {"num_experts_per_tok": 2},
        {"layerdrop": 0.1},
        {"encoder_layerdrop": 0.1},
        {"decoder_layerdrop": 0.1},
        {"add_cross_attention": True},
        {"cross_attention_layers": [3, 8]},  # MllamaTextConfig: layers skipped without images
        {"speech_encoder_layerdrop": 0.1},
        {"is_encoder_decoder": True},
    ],
)
def test_moe_and_layerdrop_config_keys_keep_default(ddp_env, extra):
    model = _lora(_llama())
    for key, value in extra.items():
        setattr(model.get_base_model().config, key, value)
    assert _helper()(_args(), model) is None


def test_vision_sub_config_keeps_default(ddp_env):
    model = _lora(_llama())
    model.get_base_model().config.vision_config = transformers.CLIPVisionConfig()
    assert _helper()(_args(), model) is None


def test_vision_config_under_text_config_keeps_default(ddp_env):
    model = _lora(_llama())
    outer = transformers.PretrainedConfig()
    outer.text_config = model.get_base_model().config
    outer.text_config.audio_config = transformers.PretrainedConfig()
    model.get_base_model().config = outer
    assert _helper()(_args(), model) is None


def test_frozen_second_adapter_defaults_to_false(ddp_env):
    # TRL's DPOTrainer adds a frozen "ref" adapter after Unsloth's first decision.
    model = _lora(_llama())
    model.add_adapter("ref", peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"]))
    assert not any(p.requires_grad for n, p in model.named_parameters() if ".ref." in n)
    assert _helper()(_args(), model) is False


def test_two_trainable_adapters_keep_default(ddp_env):
    model = _lora(_llama())
    model.add_adapter("second", peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"]))
    for n, p in model.named_parameters():
        if ".second." in n:
            p.requires_grad_(True)
    assert _helper()(_args(), model) is None


def test_non_lora_peft_keeps_default(ddp_env):
    model = peft.get_peft_model(
        _llama(),
        peft.IA3Config(target_modules = ["q_proj", "down_proj"], feedforward_modules = ["down_proj"]),
    )
    assert _helper()(_args(), model) is None


@pytest.mark.parametrize("attr", ["target_parameters", "trainable_token_indices"])
def test_extra_trainable_targets_keep_default(ddp_env, attr):
    model = _lora(_llama())
    cfg = next(iter(model.peft_config.values()))
    object.__setattr__(
        cfg, attr, ["mlp.experts.gate_up_proj"] if attr == "target_parameters" else [1, 2]
    )
    assert _helper()(_args(), model) is None


@pytest.mark.parametrize("tied", [False, True])
def test_active_trainable_token_rows_default_to_false(ddp_env, tied):
    rows = [1, 2] if tied else {"embed_tokens": [1, 2], "lm_head": [1, 2]}
    model = _lora(_llama(tie_word_embeddings = tied), trainable_token_indices = rows)
    assert _helper()(_args(), model) is False
    assert _helper()(_args(ddp_find_unused_parameters = True), model) is True
    model.get_base_model().model.norm.weight.requires_grad_(True)
    assert _helper()(_args(), model) is None


def test_transformers_native_adapter_keeps_default(ddp_env):
    model = _llama()
    model.add_adapter(peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"]))
    assert isinstance(model.peft_config, dict) and len(model.peft_config) == 1
    assert _helper()(_args(), model) is None


def test_non_lora_peft_type_keeps_default(ddp_env):
    model = _lora(_llama())
    cfg = next(iter(model.peft_config.values()))
    object.__setattr__(cfg, "peft_type", peft.PeftType.ADALORA)
    assert _helper()(_args(), model) is None


def test_modules_to_save_config_keeps_default(ddp_env):
    model = _lora(_llama(), modules_to_save = ["rotary_emb", "mlp"])
    assert _helper()(_args(), model) is None


def _llama_classifier():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        num_labels = 3,
        pad_token_id = 0,
    )
    return transformers.LlamaForSequenceClassification(config)


def test_sequence_classification_head_defaults_to_false(ddp_env):
    model = _lora(_llama_classifier(), task_type = "SEQ_CLS")
    assert any(".modules_to_save." in n and p.requires_grad for n, p in model.named_parameters())
    assert _helper()(_args(), model) is False


def test_sequence_classification_extra_modules_to_save_keep_default(ddp_env):
    model = _lora(_llama_classifier(), task_type = "SEQ_CLS", modules_to_save = ["score", "mlp"])
    assert _helper()(_args(), model) is None


def test_sequence_classification_trainable_embeddings_default_to_false(ddp_env):
    model = _lora(
        _llama_classifier(), task_type = "SEQ_CLS", modules_to_save = ["score", "embed_tokens"]
    )
    assert _helper()(_args(), model) is False


@pytest.mark.parametrize(
    "modules_to_save",
    [
        ["embed_tokens", "lm_head"],
        ["lm_head"],
        ["embed_tokens"],
        ["model.embed_tokens"],
        ["model.embed_tokens", "lm_head"],
    ],
)
def test_trainable_embeddings_default_to_false(ddp_env, modules_to_save):
    model = _lora(_llama(), modules_to_save = modules_to_save)
    assert any(".modules_to_save." in n and p.requires_grad for n, p in model.named_parameters())
    assert _helper()(_args(), model) is False


def test_another_module_that_ends_like_the_embedding_keeps_default(ddp_env):
    model = _llama()
    model.model.aux = torch.nn.ModuleDict({"embed_tokens": torch.nn.Embedding(64, 16)})
    model = _lora(model, modules_to_save = ["embed_tokens"])
    assert _helper()(_args(), model) is None


def _qwen3():
    config = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
    )
    return transformers.Qwen3ForCausalLM(config)


@pytest.mark.parametrize(
    "modules_to_save",
    [
        ["input_layernorm"],
        ["layers.1.post_attention_layernorm"],
        ["q_norm", "k_norm"],
        ["model.norm"],
    ],
)
def test_trainable_layer_norms_default_to_false(ddp_env, modules_to_save):
    model = _lora(_qwen3(), modules_to_save = modules_to_save)
    assert any(".modules_to_save." in n and p.requires_grad for n, p in model.named_parameters())
    assert _helper()(_args(), model) is False
    model.get_base_model().config.num_experts = 4
    assert _helper()(_args(), model) is None


@pytest.mark.parametrize("where", ["branch", "vision", "expert", "reused_kv"])
def test_layer_norms_a_step_can_skip_keep_default(ddp_env, where):
    model = _qwen3()
    layer = model.model.layers[1]
    if where == "branch":
        layer.branches = torch.nn.ModuleList(
            [torch.nn.ModuleDict({"q_norm": torch.nn.LayerNorm(16)})]
        )
    elif where == "reused_kv":
        layer.self_attn.is_kv_shared_layer = True
    else:
        setattr(layer, where, torch.nn.ModuleDict({"q_norm": torch.nn.LayerNorm(16)}))
    saved = "k_norm" if where == "reused_kv" else "q_norm"
    assert _helper()(_args(), _lora(model, modules_to_save = [saved])) is None


@pytest.mark.parametrize("kwargs", [{}, {"modules_to_save": ["encoder_attn_layer_norm"]}])
def test_unused_cross_attention_of_a_decoder_only_model_keeps_default(ddp_env, kwargs):
    config = transformers.BartConfig(
        vocab_size = 64,
        d_model = 16,
        encoder_layers = 1,
        decoder_layers = 1,
        encoder_attention_heads = 2,
        decoder_attention_heads = 2,
        encoder_ffn_dim = 32,
        decoder_ffn_dim = 32,
    )
    model = transformers.BartForCausalLM(config)
    targets = r".*\.self_attn\.q_proj" if kwargs else ["q_proj"]
    assert _helper()(_args(), _lora(model, target_modules = targets, **kwargs)) is None


@pytest.mark.skipif(
    sys.platform == "win32",
    reason = "torchrun's rendezvous needs libuv, which Windows torch builds lack",
)
def test_trainable_embeddings_train_under_ddp_reentrant_checkpointing(tmp_path):
    import json
    import subprocess
    import sys

    worker = Path(__file__).with_name("_ddp_trainable_embeddings_worker.py")
    env = _rank_env(tmp_path)
    single = _run_child([sys.executable, str(worker), str(tmp_path / "single")], env)
    assert single.returncode == 0, (single.stdout + single.stderr)[-4000:]
    proc = _run_child(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            "2",
            "--master_port",
            str(_free_port()),
            str(worker),
            str(tmp_path / "ddp"),
        ],
        env,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-4000:]
    assert out.count("RANK_OK find_unused=False") == 2, out[-4000:]
    ref = json.loads((tmp_path / "single" / "result_0.json").read_text(encoding = "utf-8"))
    for rank in (0, 1):
        got = json.loads((tmp_path / "ddp" / f"result_{rank}.json").read_text(encoding = "utf-8"))
        assert got["names"] == ref["names"]
        assert any("embed_tokens.modules_to_save" in n for n in got["names"])
        assert any("lm_head.modules_to_save" in n for n in got["names"])
        assert any("input_layernorm.modules_to_save" in n for n in got["names"])
        for a, b in zip(got["losses"], ref["losses"]):
            assert abs(a - b) <= 1e-5 * max(1.0, abs(b)), (got["losses"], ref["losses"])
        for name, a, b in zip(got["names"], got["grad_norms"], ref["grad_norms"]):
            assert abs(a - b) <= 1e-4 * max(1.0, abs(b)), (name, a, b)


def test_lora_on_linear_embedding_projection_keeps_default(ddp_env):
    # A Linear embedding projection gets lora_A/B, so only the name rule excludes it.
    model = _llama()
    model.model.embed_proj = torch.nn.Linear(16, 16, bias = False)
    model = _lora(model, target_modules = ["q_proj", "embed_proj"])
    assert any("embed_proj.lora_A" in n for n, _ in model.named_parameters())
    assert _helper()(_args(), model) is None


def test_layerdrop_in_a_composite_encoder_config_keeps_default(ddp_env):
    model = _lora(_llama())
    model.get_base_model().config.encoder = types.SimpleNamespace(layerdrop = 0.1)
    assert _helper()(_args(), model) is None


def test_non_causal_lm_keeps_default(ddp_env):
    # SeamlessM4T-style models have generation-only submodules a training forward never runs.
    model = _llama()
    model.__class__ = type("TinyForSpeechToSpeech", (type(model),), {})
    assert _helper()(_args(), _lora(model)) is None


def test_lora_on_an_output_head_alias_keeps_default(ddp_env):
    model = _llama()
    model.output_layer = torch.nn.Linear(16, 64, bias = False)
    model.get_output_embeddings = lambda: model.output_layer
    model = _lora(model, target_modules = ["q_proj", "output_layer"])
    assert _helper()(_args(), model) is None


def test_dora_defaults_to_false(ddp_env):
    assert _helper()(_args(), _lora(_llama(), use_dora = True)) is False


def test_non_lora_trainable_param_keeps_default(ddp_env):
    model = _lora(_llama())
    model.base_model.model.model.norm.weight.requires_grad_(True)
    assert _helper()(_args(), model) is None


def test_reused_args_redecides(ddp_env):
    args = _args()
    helper = _helper()
    assert helper(args, _lora(_llama())) is False
    assert helper(args, _lora(_llama(num_local_experts = 4))) is None


def test_reused_args_keep_a_value_set_after_the_auto_default(ddp_env):
    args = _args()
    helper = _helper()
    assert helper(args, _lora(_llama())) is False
    args.ddp_find_unused_parameters = True
    assert helper(args, _lora(_llama())) is True


def test_generated_trainer_calls_helper():
    source = (ROOT / "unsloth" / "models" / "rl.py").read_text(encoding = "utf-8")
    call = "unsloth_default_ddp_find_unused_parameters(args, model)"
    assert call in source
    # transformers 5.x builds the DDP kwargs inside Trainer.__init__.
    template_init = source.index("class Unsloth{RLTrainer_name}(_Unsloth{RLTrainer_name}):")
    super_call = source.index("super().__init__({RLTrainer_call_args}", template_init)
    assert template_init < source.index(call, template_init) < super_call


def _llava(**text_extra):
    text = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        **text_extra,
    )
    vision = transformers.CLIPVisionConfig(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        image_size = 8,
        patch_size = 4,
    )
    config = transformers.LlavaConfig(text_config = text, vision_config = vision, image_token_index = 63)
    model = transformers.LlavaForConditionalGeneration(config)
    model._unsloth_vlm_gc_non_reentrant = True
    return model


def test_full_finetune_vlm_searches_unused_tower(ddp_env):
    args = _args()
    assert _helper()(args, _llava()) is True
    assert args.ddp_find_unused_parameters is True


def test_frozen_tower_keeps_transformers_default(ddp_env):
    model = _llava()
    for name, param in model.named_parameters():
        if "vision" in name or "projector" in name:
            param.requires_grad_(False)
    assert _helper()(_args(), model) is None


@pytest.mark.parametrize("case", ["no_flag", "reentrant_kwargs", "gemma4", "no_checkpointing"])
def test_vlm_tower_rule_needs_non_reentrant_checkpointing(ddp_env, case):
    model = _llava()
    kwargs = {}
    if case == "no_flag":
        model._unsloth_vlm_gc_non_reentrant = False
    elif case == "reentrant_kwargs":
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": True}
    elif case == "gemma4":
        model.config.model_type = "gemma4"
    else:
        kwargs["gradient_checkpointing"] = False
    assert _helper()(_args(**kwargs), model) is None


def test_unsloth_config_reentrant_pin_is_overridden_by_the_ddp_wrapper(ddp_env, monkeypatch):
    # Under DDP, vision.py's checkpoint wrapper forces use_reentrant = False over the pin.
    import torch.utils.checkpoint as torch_checkpoint

    original = torch_checkpoint.checkpoint
    args = _args(gradient_checkpointing_kwargs = {"use_reentrant": True})
    assert _helper()(args, _llava()) is None

    def forced(function, *a, **k):
        k["use_reentrant"] = False
        return original(function, *a, **k)

    forced._unsloth_original = original
    monkeypatch.setattr(torch_checkpoint, "checkpoint", forced)
    args = _args(gradient_checkpointing_kwargs = {"use_reentrant": True})
    assert _helper()(args, _llava()) is True


def test_lora_vlm_tower_is_true_like_transformers(ddp_env):
    model = _lora(_llava(), target_modules = ["q_proj", "v_proj"])
    assert _helper()(_args(), model) is True


def test_reused_args_redecide_after_an_auto_true(ddp_env):
    args = _args()
    helper = _helper()
    assert helper(args, _llava()) is True
    assert helper(args, _lora(_llama())) is False
    assert helper(args, _lora(_llama(num_local_experts = 4))) is None


def test_full_finetune_vlm_text_only_batches_train_under_ddp(tmp_path):
    import subprocess
    import sys

    worker = Path(__file__).with_name("_ddp_vlm_text_only_worker.py")
    proc = _run_child(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            "2",
            "--master_port",
            str(_free_port()),
            str(worker),
            str(tmp_path),
        ],
        _rank_env(tmp_path),
        timeout = 300,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-4000:]
    assert out.count("RANK_OK find_unused=True") == 2, out[-4000:]


# A leaked WORLD_SIZE made the single-process reference hang in init_process_group.
_DIST_ENV = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "UNSLOTH_DDP_FIND_UNUSED_PARAMETERS_AUTO",
)


def _rank_env(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", TMPDIR = str(tmp_path), TEST_RANK = "1")
    for name in _DIST_ENV:
        env.pop(name, None)
    return env


def _run_child(
    cmd,
    env,
    timeout = 150,
):
    """Stay under pytest-timeout (330 s) so a hung child shows output."""
    import subprocess
    try:
        return subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = timeout)
    except subprocess.TimeoutExpired as e:
        # TimeoutExpired keeps raw bytes even with text = True, or None.
        out = "".join(
            (s.decode(errors = "replace") if isinstance(s, bytes) else s) or ""
            for s in (e.stdout, e.stderr)
        )
        pytest.fail(f"{cmd[-2:]} hung past {timeout}s:\n{out[-4000:]}")


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _gemma4_like(**text_extra):
    # vision.py checkpoints Gemma 4 reentrantly even under DDP.
    model = _llava(**text_extra)
    model.config.model_type = "gemma4_unified"
    model._unsloth_vlm_gc_non_reentrant = False
    return model


def test_gemma4_language_lora_defaults_to_false(ddp_env):
    args = _args()
    model = _lora(_gemma4_like(), target_modules = r".*language_model.*\.(q_proj|v_proj)")
    assert _helper()(args, model) is False
    assert args.ddp_find_unused_parameters is False


def test_gemma4_tower_lora_defaults_to_false(ddp_env, monkeypatch):
    # Tower adapters are kept out of DDP and averaged separately.
    model = _lora(_gemma4_like(), target_modules = ["q_proj", "v_proj"])
    assert any("vision" in n for n, p in model.named_parameters() if p.requires_grad)
    assert _helper()(_args(), model) is False
    monkeypatch.setenv("UNSLOTH_DDP_TOWER_SYNC", "0")
    assert _helper()(_args(), model) is None


@pytest.mark.parametrize("case", ["moe", "not_gemma4", "no_checkpointing"])
def test_gemma4_lora_rule_needs_dense_adapters(ddp_env, case):
    kwargs, extra, targets = {}, {}, r".*language_model.*\.(q_proj|v_proj)"
    if case == "moe":
        extra = {"num_local_experts": 4}
    elif case == "no_checkpointing":
        kwargs["gradient_checkpointing"] = False
    model = _gemma4_like(**extra)
    if case == "not_gemma4":
        model.config.model_type = "llava"
    assert _helper()(_args(**kwargs), _lora(model, target_modules = targets)) is None
