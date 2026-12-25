# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA GGUF export (`save_method = "lora"`) of a Gemma 4 MoE that FSDP2 shards, two gloo ranks on CPU.

The export folds the frozen `router.per_expert_scale` into the experts' down_proj LoRA, so rank 0 needs that weight
whole although an adapter-only gather skips frozen weights. The adapter handed to llama.cpp's converter must equal
the one a single process writes, for save_pretrained_gguf and push_to_hub_gguf; no other frozen weight is gathered.
"""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import importlib.util  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_fsdp2_gguf_lora_expert_scale_gloo")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E, H, I, LAYERS = 5, 64, 48, 2  # 5 experts: the ranks hold 3 and 2 of the scales

fsdp_mod = pytest.importorskip("torch.distributed.fsdp")
if not hasattr(fsdp_mod, "fully_shard"):
    pytest.skip("torch has no FSDP2 fully_shard", allow_module_level = True)
if (
    sys.platform == "win32"
    or not torch.distributed.is_available()
    or not torch.distributed.is_gloo_available()
):
    pytest.skip("needs torch.distributed with gloo", allow_module_level = True)
pytest.importorskip("transformers.models.gemma4")
if not hasattr(pytest.importorskip("peft.tuners.lora.layer"), "ParamWrapper"):
    pytest.skip("this PEFT has no LoRA on parameters", allow_module_level = True)

# Stands in for llama.cpp's convert_lora_to_gguf.py: keeps the adapter folder it was given.
CONVERTER = """
import os, shutil, sys
args = sys.argv[1:]
outfile = args[args.index("--outfile") + 1]
folder = next(a for a in args if os.path.isfile(os.path.join(a, "adapter_model.safetensors")))
shutil.copytree(folder, os.environ["CONVERTER_INPUT_COPY"])
open(outfile, "wb").write(b"GGUF")
"""


def _import_checkout_unsloth():
    for name in [n for n in sys.modules if n == "unsloth" or n.startswith("unsloth.")]:
        del sys.modules[name]
    sys.path.insert(0, REPO)
    spec = importlib.util.spec_from_file_location(
        "_expert_scale_conftest", os.path.join(REPO, "tests", "conftest.py")
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    import unsloth

    assert os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__))) == REPO


def _make_base(directory):
    from transformers import Gemma4ForCausalLM
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    torch.manual_seed(0)
    model = Gemma4ForCausalLM(
        Gemma4TextConfig(
            vocab_size = 128,
            hidden_size = H,
            intermediate_size = 96,
            num_hidden_layers = LAYERS,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 32,
            global_head_dim = 64,
            num_global_key_value_heads = 1,
            attention_k_eq_v = True,
            layer_types = ["sliding_attention", "full_attention"],
            sliding_window = 64,
            enable_moe_block = True,
            num_experts = E,
            top_k_experts = 2,
            moe_intermediate_size = I,
            hidden_size_per_layer_input = 0,
            num_kv_shared_layers = 0,
        )
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("router.per_expert_scale"):
                p.uniform_(0.5, 2.0)
    model.save_pretrained(directory)
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2} | {f"t{i}": i for i in range(3, 128)}
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>")),
        unk_token = "<unk>",
        pad_token = "<pad>",
        eos_token = "<eos>",
    ).save_pretrained(directory)


def _load(base, world_size):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Gemma4ForCausalLM
    from unsloth.save import patch_saving_functions

    torch.manual_seed(1)
    model = get_peft_model(
        Gemma4ForCausalLM.from_pretrained(base, dtype = torch.float32),
        LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj"],
            target_parameters = ["experts.gate_up_proj", "experts.down_proj"],
        ),
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    if world_size:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (world_size,))
        for layer in model.get_base_model().model.layers:
            fully_shard(layer, mesh = mesh)
        fully_shard(model, mesh = mesh)
    tokenizer = AutoTokenizer.from_pretrained(base)
    return patch_saving_functions(model), patch_saving_functions(tokenizer)


def _run(rank, world_size, base, out):
    import huggingface_hub
    import unsloth.save as save
    from torch.distributed.tensor import DTensor

    tag = f"rank{rank}" if world_size else "single"
    llama_cpp = os.path.join(out, f"llama.cpp_{tag}")
    os.makedirs(llama_cpp)
    with open(os.path.join(llama_cpp, "convert_lora_to_gguf.py"), "w") as f:
        f.write(CONVERTER)
    save.LLAMA_CPP_DEFAULT_DIR = llama_cpp
    save.install_llama_cpp = lambda *args, **kwargs: None
    save._newer_lora_gguf_converter = lambda converter, *args, **kwargs: converter

    class Hub:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return lambda *args, **kwargs: {"name": "user"} if name == "whoami" else None

    huggingface_hub.HfApi = save.HfApi = Hub
    result = {}
    whole = []  # frozen weights the export saw whole on rank 0
    real = save._lora_gguf_per_expert_adapter

    def rewritten(model, *args):
        whole[:] = [
            n
            for n, p in model.named_parameters()
            if not p.requires_grad and not isinstance(p, DTensor)
        ]
        return real(model, *args)

    save._lora_gguf_per_expert_adapter = rewritten
    for case in ("save", "push"):
        model, tokenizer = _load(base, world_size)
        copy = os.path.join(out, f"{case}_input_{tag}")
        os.environ["CONVERTER_INPUT_COPY"] = copy
        whole.clear()
        try:
            if case == "save":
                model.save_pretrained_gguf(
                    os.path.join(out, f"save_{tag}"), tokenizer, save_method = "lora"
                )
            else:
                model.push_to_hub_gguf("user/repo", tokenizer, save_method = "lora", token = "x")
            error = None
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        result[case] = dict(error = error, wrote = os.path.isdir(copy), whole = sorted(whole))
        if world_size:
            result[case]["sharded_after"] = all(isinstance(p, DTensor) for p in model.parameters())
    torch.save(result, os.path.join(out, f"{tag}.pt"))


def _rank(rank, world_size, base, out, port):
    import torch.distributed as dist

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world_size),
        LOCAL_RANK = str(rank),
    )
    torch.set_num_threads(1)
    _import_checkout_unsloth()
    dist.init_process_group("gloo", rank = rank, world_size = world_size)
    try:
        _run(rank, world_size, base, out)
    finally:
        dist.destroy_process_group()


def _single(rank, base, out):
    torch.set_num_threads(1)
    _import_checkout_unsloth()
    _make_base(base)
    _run(0, 0, base, out)


@pytest.fixture(scope = "module")
def runs(tmp_path_factory):
    import socket
    import torch.multiprocessing as mp

    out = tmp_path_factory.mktemp("expert_scale")
    base = str(out / "gemma4-moe")
    mp.spawn(_single, args = (base, str(out)), nprocs = 1, join = True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_rank, args = (2, base, str(out), port), nprocs = 2, join = True)
    yield out, {t: torch.load(out / f"{t}.pt") for t in ("single", "rank0", "rank1")}
    shutil.rmtree(out, ignore_errors = True)


@pytest.mark.parametrize("case", ["save", "push"])
def test_sharded_expert_lora_gguf_equals_one_process(runs, case):
    from safetensors.torch import load_file

    out, results = runs
    assert results["single"][case]["error"] is None, results["single"][case]
    assert results["rank0"][case]["error"] is None, results["rank0"][case]
    assert results["rank1"][case]["error"] is None, results["rank1"][case]
    assert results["rank0"][case]["wrote"] and not results["rank1"][case]["wrote"]
    want, got = (
        load_file(out / f"{case}_input_{t}" / "adapter_model.safetensors")
        for t in ("single", "rank0")
    )
    assert want.keys() == got.keys()
    assert sum(".experts.down_proj." in k for k in want) == 2 * LAYERS
    for key in want:
        torch.testing.assert_close(got[key], want[key], rtol = 0, atol = 0, msg = key)


@pytest.mark.parametrize("case", ["save", "push"])
def test_only_the_scales_are_gathered_and_the_model_stays_sharded(runs, case):
    rank0, rank1 = runs[1]["rank0"][case], runs[1]["rank1"][case]
    assert [n.split(".layers.")[-1] for n in rank0["whole"] if "embed" not in n] == [
        f"{i}.router.per_expert_scale" for i in range(LAYERS)
    ]
    assert rank0["sharded_after"] and rank1["sharded_after"]
