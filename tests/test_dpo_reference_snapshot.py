# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO default reference: an in-memory policy is snapshotted, not reloaded from its checkpoint path."""

import ast
import pathlib
import re
import textwrap
import types

import pytest
import torch


def _hooks():
    path = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    wanted = {
        "_insert_after_docstring",
        "_unsloth_dpo_reference_loadable",
        "_unsloth_dpo_copy_policy_into_reference",
        "_unsloth_complete_reference_adapter",
        "_unsloth_resize_reference_vocab",
        "_unsloth_sync_reference_rope",
        "dpo_trainer_reference_snapshot",
    }
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    namespace = {"re": re, "textwrap": textwrap, "torch": torch}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(path), "exec"), namespace)
    return namespace


_NS = _hooks()
hook = _NS["dpo_trainer_reference_snapshot"]

# Shape of TRL >= 0.29 DPOTrainer.__init__ around the default reference.
TRL_INIT = '''
    def __init__(self, model, ref_model = None, args = None):
        """Docstring."""
        if isinstance(model, str):
            model = create_model_from_path(model)
        self.model = model
        if ref_model is None:
            if is_peft_model(self.model):
                self.ref_model = None
            else:
                ref_model_init_kwargs = dict(args or {})  # copy
                ref_model_init_kwargs.setdefault("trust_remote_code", False)
                ref_model_path = get_config_model_id(self.model.config)
                self.ref_model = create_model_from_path(ref_model_path, **ref_model_init_kwargs)
        else:
            self.ref_model = ref_model
        warnings.warn("later TRL warning")  # e.g. use_liger_kernel, via TRL's module-level import
'''


class _Policy(torch.nn.Module):
    config = "ckpt"

    def __init__(
        self,
        out = 2,
        tied = False,
        offload = False,
    ):
        super().__init__()
        torch.manual_seed(0)  # the checkpoint's weights
        self.lin = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, out)
        if tied:
            self.head.weight = self.lin.weight
        if offload == "meta":  # one meta tensor: two would also differ in tying (both data_ptr 0)
            self.head.weight = torch.nn.Parameter(self.head.weight.to("meta"))
        elif offload == "quantized":  # e.g. TorchAO Int8Tensor from model_init_kwargs
            self.head.weight = torch.nn.Parameter(self.head.weight.detach().as_subclass(_Shard))


class _Shard(torch.Tensor):  # stands in for DTensor (FSDP2 / tensor parallel)
    pass


class _ShardedPolicy(_Policy):
    def __init__(self):
        super().__init__()
        self.lin.weight = torch.nn.Parameter(self.lin.weight.detach().as_subclass(_Shard))


def _run(
    source,
    model,
    monkeypatch,
    zero3 = False,
    out = 2,
    ref_model = None,
    tied = False,
    offload = False,
    dtype = torch.float32,
):
    import transformers.integrations.deepspeed as ds

    monkeypatch.setattr(ds, "is_deepspeed_zero3_enabled", lambda: zero3)
    namespace = {
        "_unsloth_dpo_reference_loadable": _NS["_unsloth_dpo_reference_loadable"],
        "_unsloth_dpo_copy_policy_into_reference": _NS["_unsloth_dpo_copy_policy_into_reference"],
        "_unsloth_resize_reference_vocab": _NS.get("_unsloth_resize_reference_vocab"),
        "_unsloth_sync_reference_rope": _NS.get("_unsloth_sync_reference_rope"),
        "create_model_from_path": lambda path, **kwargs: _Policy(out, tied, offload).to(dtype),
        "is_peft_model": lambda m: False,
        "get_config_model_id": lambda config: config,
        "torch": torch,
        "warnings": __import__("warnings"),
    }
    exec(textwrap.dedent(source), namespace)
    trainer = types.SimpleNamespace()
    with pytest.warns(UserWarning, match = "later TRL warning"):
        namespace["__init__"](trainer, model, ref_model)
    return trainer.ref_model


def _trained(cls = _Policy):
    policy = cls()
    with torch.no_grad():
        policy.lin.weight.add_(1.0)
    return policy


def test_instance_reference_is_in_memory_policy(monkeypatch):
    policy = _trained()
    # Unsloth patches instance forwards with closures over the policy's modules (block-compiled experts).
    policy.lin.forward = torch.compiler.disable(policy.lin.forward)
    ref = _run(hook("__init__", TRL_INIT), policy, monkeypatch)
    assert ref is not policy and torch.equal(ref.lin.weight, policy.lin.weight)
    x = torch.ones(1, 2)
    before = ref.lin(x)
    with torch.no_grad():
        policy.lin.weight.add_(1.0)
    assert torch.equal(ref.lin(x), before)
    ref = _run(TRL_INIT, _trained(), monkeypatch)
    assert torch.equal(ref.lin.weight, _Policy().lin.weight)


@pytest.mark.parametrize("model, zero3", [("hub/id", False), (None, True)])
def test_path_and_zero3_keep_checkpoint(monkeypatch, model, zero3):
    model = _trained() if model is None else model
    ref = _run(hook("__init__", TRL_INIT), model, monkeypatch, zero3 = zero3)
    assert torch.equal(ref.lin.weight, _Policy().lin.weight)


def test_reference_keeps_policy_dtypes(monkeypatch):
    # BF16 full finetune keeps FP32 norms; the reference loads in the policy's (BF16) dtype.
    policy = _trained().to(torch.bfloat16)
    policy.lin.float()
    with torch.no_grad():
        policy.lin.weight.add_(1e-3)  # below BF16 resolution at ~1
    ref = _run(hook("__init__", TRL_INIT), policy, monkeypatch, dtype = torch.bfloat16)
    for name, value in policy.state_dict().items():
        assert ref.state_dict()[name].dtype == value.dtype and torch.equal(
            ref.state_dict()[name], value
        ), name


def test_explicit_reference_kept(monkeypatch):
    explicit = _Policy()
    assert _run(hook("__init__", TRL_INIT), _trained(), monkeypatch, ref_model = explicit) is explicit


@pytest.mark.parametrize(
    "policy, out, tied, offload",
    [
        (_Policy, 3, False, False),
        (_Policy, 2, True, False),
        (_ShardedPolicy, 2, False, False),
        (_Policy, 2, False, "meta"),
        (_Policy, 2, False, "quantized"),
    ],
    ids = [
        "resized",
        "untied_policy_tied_checkpoint",
        "sharded",
        "offloaded_reference",
        "quantized_reference",
    ],
)
def test_mismatched_reference_keeps_whole_checkpoint(monkeypatch, policy, out, tied, offload):
    with pytest.warns(UserWarning, match = "do not match its checkpoint"):
        ref = _run(
            hook("__init__", TRL_INIT),
            _trained(policy),
            monkeypatch,
            out = out,
            tied = tied,
            offload = offload,
        )
    checkpoint = _Policy(out, tied, offload)
    for name, value in checkpoint.state_dict().items():
        if not value.is_meta:
            assert torch.equal(ref.state_dict()[name], value), name


def test_rewrite_scope():
    patched = hook("__init__", TRL_INIT)
    assert patched != TRL_INIT and hook("__init__", patched) == patched
    assert ".state_dict()" not in patched
    assert hook("compute_loss", TRL_INIT) == TRL_INIT
    legacy = TRL_INIT.replace(
        "create_model_from_path(ref_model_path, **ref_model_init_kwargs)",
        "create_reference_model(model)",
    )
    assert hook("__init__", legacy) == legacy


def test_installed_trl_rewrites_and_compiles():
    trl = pytest.importorskip("trl")
    import trl.trainer.dpo_trainer as installed

    # From the file: conftest imports unsloth, which swaps in the compiled UnslothDPOTrainer.
    text = pathlib.Path(installed.__file__).read_text(encoding = "utf-8")
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "DPOTrainer"
    )
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    source = ast.get_source_segment(text, init, padded = True)
    if "create_model_from_path(ref_model_path" not in source:
        pytest.skip(f"TRL {trl.__version__} already copies the policy")
    patched = hook("__init__", source)
    assert "_unsloth_dpo_copy_policy_into_reference(self.ref_model" in patched
    # rl.py's _strip_vllm_weight_loads deletes `.state_dict()` from every generated trainer.
    assert ".state_dict()" not in patched
    compile(textwrap.dedent(patched), "<patched>", "exec")


def _bf16_llama(seed):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    return LlamaForCausalLM(cfg).to(torch.bfloat16)


def test_bf16_full_finetuning_reference_gets_the_policy_autocast(monkeypatch):
    # bfloat16 full finetuning: FP32 norms beside BF16 projections, forward under bfloat16 autocast. The reference
    # recast to FP32 norms must run under the same autocast, else its forward raises a Float vs BFloat16 mismatch.
    import transformers.integrations.deepspeed as ds
    from unsloth_zoo.training_utils import _wrap_forward_in_bf16_autocast

    monkeypatch.setattr(ds, "is_deepspeed_zero3_enabled", lambda: False)
    policy = _bf16_llama(0)
    for module in policy.modules():
        if "norm" in type(module).__name__.lower():
            module.float()
    _wrap_forward_in_bf16_autocast(policy, torch.bfloat16)
    namespace = {
        "_unsloth_dpo_reference_loadable": _NS["_unsloth_dpo_reference_loadable"],
        "_unsloth_dpo_copy_policy_into_reference": _NS["_unsloth_dpo_copy_policy_into_reference"],
        "_unsloth_resize_reference_vocab": _NS.get("_unsloth_resize_reference_vocab"),
        "_unsloth_sync_reference_rope": _NS.get("_unsloth_sync_reference_rope"),
        "create_model_from_path": lambda path, **kwargs: _bf16_llama(1),
        "is_peft_model": lambda m: False,
        "get_config_model_id": lambda config: config,
        "torch": torch,
        "warnings": __import__("warnings"),
    }
    exec(textwrap.dedent(hook("__init__", TRL_INIT)), namespace)
    trainer = types.SimpleNamespace()
    with pytest.warns(UserWarning, match = "later TRL warning"):
        namespace["__init__"](trainer, policy, None)
    reference = trainer.ref_model
    assert reference is not policy and reference.model.norm.weight.dtype == torch.float32
    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        torch.testing.assert_close(reference(input_ids = ids).logits, policy(input_ids = ids).logits)
    # Without an autocast-wrapped policy the reference forward is left alone.
    plain = _bf16_llama(2)
    _NS["_unsloth_dpo_copy_policy_into_reference"](
        plain, torch.nn.Module.state_dict(_bf16_llama(3))
    )
    assert not getattr(plain, "_unsloth_bf16_autocast_wrapped", False)


_ROPES = {
    "llama_linear": ("llama", {"rope_type": "linear", "factor": 4.0}),
    "llama_yarn": (
        "llama",
        {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64},
    ),
    "llama_llama3": (
        "llama",
        {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 16,
        },
    ),
    "llama_dynamic": ("llama", {"rope_type": "dynamic", "factor": 4.0}),
    "qwen3_linear": ("qwen3", {"rope_type": "linear", "factor": 4.0}),
    "gemma3_yarn": (
        "gemma3",
        {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64},
    ),
    "gemma3_vlm_yarn": (
        "gemma3_vlm",
        {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64},
    ),
}


def _with_rope(cfg, rope):
    params = getattr(cfg, "rope_parameters", None)
    if isinstance(params, dict) and "full_attention" in params:
        cfg.rope_parameters = {**params, "full_attention": {**params["full_attention"], **rope}}
    elif params is not None:
        # Transformers 5 keeps the base inside rope_parameters.
        cfg.rope_parameters = {**params, **rope}
    else:
        cfg.rope_scaling = dict(rope)


def _model(
    seed,
    case = "llama_linear",
    scaled = True,
):
    import transformers

    family, rope = _ROPES[case]
    size = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    if family == "llama":
        cfg = transformers.LlamaConfig(**size)
        cls = transformers.LlamaForCausalLM
    elif family == "qwen3":
        cfg = transformers.Qwen3Config(head_dim = 8, **size)
        cls = transformers.Qwen3ForCausalLM
    else:
        cfg = transformers.Gemma3TextConfig(
            head_dim = 8,
            sliding_window = 16,
            layer_types = ["sliding_attention", "full_attention"],
            **size,
        )
        cls = transformers.Gemma3ForCausalLM
    if scaled:
        _with_rope(cfg, rope)
    if family == "gemma3_vlm":
        try:
            cfg = transformers.Gemma3Config(
                text_config = cfg.to_dict(),
                vision_config = dict(
                    hidden_size = 16,
                    intermediate_size = 32,
                    num_hidden_layers = 1,
                    num_attention_heads = 2,
                    image_size = 28,
                    patch_size = 14,
                ),
                mm_tokens_per_image = 4,
            )
        except KeyError as error:
            # Some transformers releases (5.5.x) validate a per-layer-type yarn block by reading
            # original_max_position_embeddings from the top level of rope_parameters, so plain
            # transformers cannot build this config at all; there is nothing for Unsloth to keep.
            if "original_max_position_embeddings" not in str(error):
                raise
            pytest.skip(
                f"transformers {transformers.__version__} cannot build a Gemma 3 VLM config with per-layer yarn"
            )
        cls = transformers.Gemma3ForConditionalGeneration
    torch.manual_seed(seed)
    return cls(cfg).eval()


def _frequencies(model):
    return {
        f"{name}.{key}": value
        for name, module in model.named_modules()
        for key, value in module._buffers.items()
        if "inv_freq" in key
    }


def _fields(model):
    configs = [model.config, model.config.get_text_config()]
    return [
        repr(getattr(config, name, None))
        for config in configs
        for name in (
            "rope_parameters",
            "rope_scaling",
            "rope_theta",
            "max_position_embeddings",
            "original_max_position_embeddings",
        )
    ]


def _assert_same_rope(reference, policy):
    ours, theirs = _frequencies(reference), _frequencies(policy)
    assert ours.keys() == theirs.keys() and ours
    assert all(torch.equal(ours[k], theirs[k]) for k in ours)
    assert _fields(reference) == _fields(policy)
    # Longer than max_position_embeddings, so dynamic scaling engages too.
    ids = torch.randint(5, 64, (1, 96), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        # Separately built models may round apart in the last bits; the frequencies above are compared exactly.
        torch.testing.assert_close(
            reference(input_ids = ids).logits, policy(input_ids = ids).logits, rtol = 0, atol = 1e-4
        )


def _rope_reference(monkeypatch, policy, case):
    import transformers.integrations.deepspeed as ds

    monkeypatch.setattr(ds, "is_deepspeed_zero3_enabled", lambda: False)
    namespace = {
        **{k: v for k, v in _NS.items() if k.startswith("_unsloth_")},
        "create_model_from_path": lambda path, **kwargs: _model(1, case, scaled = False),
        "is_peft_model": lambda m: False,
        "get_config_model_id": lambda config: config,
        "torch": torch,
        "warnings": __import__("warnings"),
    }
    exec(textwrap.dedent(hook("__init__", TRL_INIT)), namespace)
    trainer = types.SimpleNamespace()
    with pytest.warns(UserWarning, match = "later TRL warning"):
        namespace["__init__"](trainer, policy, None)
    return trainer.ref_model.eval()


@pytest.mark.parametrize("case", sorted(_ROPES))
def test_reference_keeps_load_time_rope_scaling(monkeypatch, case):
    policy = _model(0, case)
    reference = _rope_reference(monkeypatch, policy, case)
    assert reference is not policy
    _assert_same_rope(reference, policy)


def test_reference_rope_left_alone_when_it_matches(monkeypatch):
    policy = _model(0, scaled = False)
    reference = _rope_reference(monkeypatch, policy, "llama_linear")
    assert reference.model.rotary_emb is not policy.model.rotary_emb
    _assert_same_rope(reference, policy)
