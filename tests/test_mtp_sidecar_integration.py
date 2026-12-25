# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def test_cached_mtp_sidecar_restores_tiny_model(tmp_path):
    pytest.importorskip("unsloth_zoo.speculative.stitch")
    pytest.importorskip("transformers.models.glm4_moe")
    root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent("""
        import ast, os, shutil, sys, types
        from importlib.machinery import ModuleSpec
        from pathlib import Path
        import torch
        from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

        root, cache = map(Path, sys.argv[1:])
        package = types.ModuleType("unsloth")
        package.__path__ = [str(root / "unsloth")]
        package.__spec__ = ModuleSpec("unsloth", None, is_package = True)
        sys.modules["unsloth"] = package
        models = types.ModuleType("unsloth.models")
        models.__path__ = [str(root / "unsloth/models")]
        models.__spec__ = ModuleSpec("unsloth.models", None, is_package = True)
        sys.modules["unsloth.models"] = models
        from unsloth.models.speculative import get_mtp_head
        from unsloth_zoo.speculative.stitch import save_mtp_head

        config = Glm4MoeConfig(
            vocab_size = 97, hidden_size = 64, intermediate_size = 128,
            moe_intermediate_size = 32, num_attention_heads = 4, num_key_value_heads = 2,
            head_dim = 16, num_hidden_layers = 2, n_routed_experts = 4,
            num_experts_per_tok = 2, n_shared_experts = 1, first_k_dense_replace = 1,
            num_nextn_predict_layers = 1, partial_rotary_factor = 0.5,
        )
        original = Glm4MoeForCausalLM(config).eval()
        head = get_mtp_head(original, random_init = True)
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.add_(0.01)
        expected = {key: value.detach().clone() for key, value in head.mtp_state_dict().items()}
        repo = cache / "models--org--adapter"
        revision = "a" * 40
        snapshot = repo / "snapshots" / revision
        saved = save_mtp_head(cache / "trained", head.mtp_state_dict(), head._unsloth_mtp_info)
        snapshot.mkdir(parents = True)
        shutil.copyfile(saved, snapshot / "mtp_head.safetensors")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(revision)

        source = root / "unsloth/models/loader.py"
        tree = ast.parse(source.read_text(encoding = "utf-8"))
        helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "_reattach_saved_mtp_head")
        namespace = {"os": os, "__package__": "unsloth.models"}
        exec(compile(ast.Module(body = [helper], type_ignores = []), str(source), "exec"), namespace)
        fresh = Glm4MoeForCausalLM(config).eval()
        namespace["_reattach_saved_mtp_head"](
            fresh, "org/adapter", cache_dir = str(cache), local_files_only = True
        )
        loaded = getattr(fresh, "_unsloth_mtp_head", None)
        assert loaded is not None
        assert all(torch.equal(loaded.mtp_state_dict()[key], value)
                   for key, value in expected.items())
    """)
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "UNSLOTH_ZOO_DISABLE_GPU_INIT": "1",
        "UNSLOTH_IS_PRESENT": "1",
        "UNSLOTH_ALLOW_CPU": "1",  # the lifted helper imports loader_utils, which refuses a host with no GPU
    }
    subprocess.run(
        [sys.executable, "-c", script, str(root), str(tmp_path)],
        env = env,
        check = True,
        timeout = 60,
    )


def test_recasting_the_attached_head_keeps_fp32_rope_and_router_bias():
    pytest.importorskip("transformers.models.glm4_moe")
    mtp = pytest.importorskip("unsloth_zoo.speculative.mtp")
    if not hasattr(mtp, "cast_mtp_head"):
        pytest.skip("needs unsloth_zoo with cast_mtp_head (unslothai/unsloth-zoo#3754)")
    root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent("""
        import sys, types
        from importlib.machinery import ModuleSpec
        from pathlib import Path
        import torch
        from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

        root = Path(sys.argv[1])
        for name, path in (("unsloth", "unsloth"), ("unsloth.models", "unsloth/models")):
            module = types.ModuleType(name)
            module.__path__ = [str(root / path)]
            module.__spec__ = ModuleSpec(name, None, is_package = True)
            sys.modules[name] = module
        save = types.ModuleType("unsloth.save")
        save._attached_mtp_head = lambda model: model.__dict__.get("_unsloth_mtp_head")
        sys.modules["unsloth.save"] = save
        import unsloth.models.speculative as speculative
        speculative._wrap_save_pretrained = lambda model: None
        config = Glm4MoeConfig(
            vocab_size = 97, hidden_size = 64, intermediate_size = 128,
            moe_intermediate_size = 32, num_attention_heads = 4, num_key_value_heads = 2,
            head_dim = 16, num_hidden_layers = 2, n_routed_experts = 4,
            num_experts_per_tok = 2, n_shared_experts = 1, first_k_dense_replace = 1,
            num_nextn_predict_layers = 1, partial_rotary_factor = 0.5,
        )
        model = Glm4MoeForCausalLM(config).eval()
        head = speculative.get_mtp_head(model, random_init = True)
        with torch.no_grad():
            for name, buffer in head.named_buffers():
                if "e_score_correction_bias" in name:
                    buffer.copy_(0.7 + 1e-3 * torch.arange(buffer.numel(), dtype = torch.float32))
        keep = {n: b.clone() for n, b in head.named_buffers()
                if "inv_freq" in n or "e_score_correction_bias" in n}
        assert any("e_score_correction_bias" in n for n in keep) and any("inv_freq" in n for n in keep)
        cast = speculative.get_mtp_head(model, dtype = torch.bfloat16)
        assert cast is model._unsloth_mtp_head
        assert next(cast.parameters()).dtype == torch.bfloat16
        # Same dtypes as a head built in bf16; the router bias is fp32 only where transformers keeps it so.
        from unsloth_zoo.speculative.mtp import build_mtp_head
        built = build_mtp_head(config, dtype = torch.bfloat16).state_dict()
        assert {n: t.dtype for n, t in cast.state_dict().items()} == {n: t.dtype for n, t in built.items()}
        buffers = dict(cast.named_buffers())
        for name, value in keep.items():
            if "inv_freq" in name or built[name].dtype == torch.float32:
                assert buffers[name].dtype == torch.float32 and torch.equal(buffers[name], value), name
    """)
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "UNSLOTH_ZOO_DISABLE_GPU_INIT": "1",
        "UNSLOTH_IS_PRESENT": "1",
    }
    subprocess.run([sys.executable, "-c", script, str(root)], env = env, check = True, timeout = 60)
