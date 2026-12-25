# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Whole-model exports of an FSDP2-sharded model, two gloo ranks on CPU, against one process.

Every rank makes the export call, as a notebook script under torchrun does. The shards are gathered to
rank 0, which runs the single-process export alone; rank 1 writes nothing and returns rank 0's result.
- save_pretrained_merged (merged_16bit): the files equal a one-process merged save, tensor for tensor.
- save_pretrained_gguf (the llama.cpp converter stubbed): rank 0 alone converts, from a 16-bit merge
  equal to the one-process merge; both ranks return the same result.
- push_to_hub_gguf (converter and Hub stubbed): only rank 0 talks to the Hub.
- save_pretrained_torchao: a LoRA model with a given torchao config, and a QAT-trained full model
  (the Qwen3 ExecuTorch notebook), equal to one process; the sharded model still trains afterwards.
- A gathered model that does not fit rank 0's host RAM is refused on every rank, with the numbers.
- An export that fails on rank 0 raises on every rank.
"""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_fsdp2_exports_gloo")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"  # tokenizer only; the weights are built here

fsdp_mod = pytest.importorskip("torch.distributed.fsdp")
if not hasattr(fsdp_mod, "fully_shard"):
    pytest.skip("torch has no FSDP2 fully_shard", allow_module_level = True)
if (
    sys.platform == "win32"
    or not torch.distributed.is_available()
    or not torch.distributed.is_gloo_available()
):
    pytest.skip("needs torch.distributed with gloo", allow_module_level = True)
pytest.importorskip("peft")
HAS_TORCHAO = importlib.util.find_spec("torchao") is not None


def _import_checkout_unsloth():
    """`import unsloth` from this checkout, conftest's device spoof first; None or why it failed."""
    for name in [n for n in sys.modules if n == "unsloth" or n.startswith("unsloth.")]:
        del sys.modules[name]
    sys.path.insert(0, REPO)
    try:
        spec = importlib.util.spec_from_file_location(
            "_exports_conftest", os.path.join(REPO, "tests", "conftest.py")
        )
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        import unsloth  # noqa: F401
    except Exception as e:
        return repr(e)
    # The spoofed device is "cuda"; the merge asks its name (T4 check) on this GPU-less host.
    torch.cuda.get_device_name = lambda *args, **kwargs: "cpu"
    return None


def _make_base(directory):
    """A small random Qwen3 checkpoint with real-sized groups (every Linear in_features % 32 == 0)."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(TINY)
    config = Qwen3Config(
        vocab_size = len(tokenizer),
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        tie_word_embeddings = False,
        torch_dtype = "bfloat16",
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def _load(
    base,
    lora = True,
    qat = None,
    grow = 0,
    second_adapter = False,
    four_bit = False,
    **lora_options,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unsloth.save import patch_saving_functions

    config = None
    if four_bit:
        from transformers import BitsAndBytesConfig
        config = BitsAndBytesConfig(
            load_in_4bit = True,
            bnb_4bit_quant_type = "nf4",
            bnb_4bit_compute_dtype = torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype = torch.bfloat16, quantization_config = config
    )
    # Older transformers record {"": "cpu"} for a 4-bit load here, which the sharding reads as offloading.
    model.__dict__.pop("hf_device_map", None)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if qat is not None:
        from unsloth.models._utils import _prepare_model_for_qat
        _prepare_model_for_qat(model, qat)
    if grow:
        torch.manual_seed(2)
        model.resize_token_embeddings(model.config.vocab_size + grow)
    if lora:
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(1)
        options = dict(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "v_proj", "down_proj"],
            init_lora_weights = False,  # random B: the merge changes the weights
        )
        model = get_peft_model(model, LoraConfig(**{**options, **lora_options}))
        if second_adapter:
            # Switched off, on a layer the active one leaves alone.
            options.update(target_modules = ["o_proj"])
            model.add_adapter("second", LoraConfig(**options))
    return patch_saving_functions(model), patch_saving_functions(tokenizer)


def _shard(model, world_size):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    mesh = init_device_mesh("cpu", (world_size,))
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    for layer in inner.model.layers:
        fully_shard(layer, mesh = mesh)
    fully_shard(model, mesh = mesh)
    return model


def _all_dtensor(model):
    from torch.distributed.tensor import DTensor
    return all(isinstance(p, DTensor) for p in model.parameters())


class _StubGGUF:
    """Stub for unsloth.save.save_to_gguf: writes a fake GGUF listing the 16-bit checkpoint."""

    def __init__(
        self,
        rank,
        fail = False,
    ):
        self.rank, self.fail, self.calls = rank, fail, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs["quantization_method"])
        if self.fail:
            raise OSError("converter crashed")
        directory = kwargs["gguf_directory"]
        os.makedirs(directory, exist_ok = True)
        path = os.path.join(directory, "model.Q8_0.gguf")
        with open(path, "w") as f:
            json.dump(sorted(os.listdir(kwargs["model_directory"])), f)
        return [path], False, False


class _StubHub:
    """huggingface_hub.HfApi: records every call; uploads nothing."""

    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        def call(*args, **kwargs):
            _StubHub.calls.append(name)
            return {"name": "user"} if name == "whoami" else None

        return call


def _run_cases(rank, world_size, base, out):
    """Each case isolated; world_size 0 = one-process reference; errors go to <case>_raised."""
    import huggingface_hub
    import unsloth.save as save
    from unsloth.models import fsdp2_save

    sharded = world_size > 0
    tag = f"rank{rank}" if sharded else "single"
    result = {}

    def load(**kwargs):
        model, tokenizer = _load(base, **kwargs)
        if sharded and kwargs.get("four_bit"):
            from unsloth.models.fsdp2_native import shard_model

            os.environ["UNSLOTH_FSDP2_LAYOUT"] = "sharded"
            shared = shard_model(model)
            return (shared if isinstance(shared, torch.nn.Module) else model), tokenizer
        return (_shard(model, world_size) if sharded else model), tokenizer

    def mine(name):
        # rank 0 writes where the reference does; rank 1 gets a folder of its own, which must stay absent
        return os.path.join(out, name if rank == 0 else f"{name}_{tag}")

    def merged():
        model, tokenizer = load()
        result["merged_return"] = model.save_pretrained_merged(
            mine("merged"), tokenizer, save_method = "merged_16bit"
        )
        result["merged_wrote"] = os.path.isdir(mine("merged"))

    def counted(
        name,
        broken = False,
        **kwargs,
    ):
        """A merged save that notes which weights travelled to rank 0; `broken`: it reads a base weight after all."""
        from peft.tuners.lora import LoraLayer

        model, tokenizer = load(**kwargs)
        names = {id(p): n for n, p in model.named_parameters()}
        gathered, tries = [], []
        real, real_merge = fsdp2_save._gather_full, save.unsloth_generic_save

        def gather(param, *args):
            gathered.append(names.get(id(param), "?"))
            return real(param, *args)

        def merge(*args, **options):
            tries.append(1)
            if broken:
                layer = next(m for m in model.modules() if isinstance(m, LoraLayer))
                try:
                    layer.base_layer.weight.detach().cpu().clone().float().numpy()
                except Exception as error:
                    raise RuntimeError("a long list, " * 300 + str(error))
            return real_merge(*args, **options)

        fsdp2_save._gather_full, save.unsloth_generic_save = gather, merge
        try:
            model.save_pretrained_merged(mine(name), tokenizer, save_method = "merged_16bit")
        finally:
            fsdp2_save._gather_full, save.unsloth_generic_save = real, real_merge
        result[f"{name}_gathered"], result[f"{name}_tries"] = gathered, len(tries)
        result[f"{name}_restored"] = _all_dtensor(model) if sharded else None

    def m_plain():
        counted("m_plain")

    def m_vocab():
        # A larger vocabulary, trained embedding and head, and every bias of the merge read from the live model.
        counted("m_vocab", grow = 8, modules_to_save = ["embed_tokens", "lm_head"], bias = "all")

    def m_tokens():
        counted("m_tokens", grow = 8, trainable_token_indices = [1, 5])

    def m_head():
        counted("m_head", target_modules = ["q_proj", "lm_head", "embed_tokens"])

    def m_second():
        counted("m_second", second_adapter = True)

    def m_4bit():
        import unsloth_zoo.saving_utils

        # An older unsloth_zoo cannot list a gathered 4-bit model at all.
        if hasattr(unsloth_zoo.saving_utils, "_state_dict_tensors"):
            counted("m_4bit", four_bit = True)
        else:
            result["m_4bit_gathered"] = None

    def m_broken():
        counted("m_broken", broken = True)

    def gguf():
        model, tokenizer = load()
        stub = save.save_to_gguf = _StubGGUF(rank)
        if sharded:
            skip = fsdp2_save.weights_read_from_the_checkpoint(model)
            options = dict(offload_to_cpu = True, offload_4bit = True)
            result["gguf_host_bytes"] = (
                fsdp2_save._gathered_host_bytes(model, **options),
                fsdp2_save._gathered_host_bytes(model, skip = skip, **options),
                sum(p.numel() * 2 for n, p in model.named_parameters() if n in skip),
            )
        answer = model.save_pretrained_gguf(mine("gguf"), tokenizer, quantization_method = "q8_0")
        result["gguf_return"] = {
            k: answer[k] for k in ("gguf_files", "want_full_precision", "is_vlm")
        }
        result["gguf_calls"] = stub.calls
        result["gguf_wrote"] = os.path.isdir(mine("gguf"))
        result["all_dtensor_after_gguf"] = _all_dtensor(model) if sharded else None

    def g_broken():
        # A converter that reads a base weight after all: the export runs again with everything gathered.
        model, tokenizer = load()
        stub, tries = _StubGGUF(rank), []
        weight = "model.layers.0.mlp.down_proj.base_layer.weight"

        def convert(**kwargs):
            tries.append(dict(model.get_base_model().named_parameters())[weight].device.type)
            model.get_base_model().get_parameter(weight).detach().cpu()
            return stub(**kwargs)

        save.save_to_gguf = convert
        model.save_pretrained_gguf(mine("g_broken"), tokenizer, quantization_method = "q8_0")
        result["g_broken_tries"], result["g_broken_calls"] = tries, stub.calls

    def g_other():
        # Any other failure is reported once, a repository named meta-llama included.
        model, tokenizer = load()
        tries, real_merge = [], save.unsloth_generic_save

        def merge(*args, **kwargs):
            tries.append(1)
            raise OSError("no space left in /data/meta-llama/meta/merged")

        save.unsloth_generic_save = merge
        try:
            model.save_pretrained_gguf(mine("g_other"), tokenizer, quantization_method = "q8_0")
        except Exception as error:
            result["g_other_error"] = str(error)
        finally:
            save.unsloth_generic_save = real_merge
        result["g_other_tries"] = len(tries)

    def p_broken():
        # The first upload stops halfway: the second leaves the files of an undisturbed one in the repository.
        import shutil

        import unsloth_zoo.saving_utils as zoo

        remote, uploads, merged_shards = {}, [], []

        class _Remote(_StubHub):
            def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
                with open(path_or_fileobj, "rb") as f:
                    remote[path_in_repo] = f.read()
                uploads.append(path_in_repo)

            def upload_folder(self, folder_path, **kwargs):
                for name in os.listdir(folder_path):
                    self.upload_file(os.path.join(folder_path, name), name)

            def list_repo_files(self, **kwargs):
                return sorted(remote)

        small = os.path.join(out, f"small_{tag}")
        shutil.copytree(base, small)
        from transformers import AutoModelForCausalLM

        for name in os.listdir(small):
            if name.endswith(".safetensors"):
                os.remove(os.path.join(small, name))
        AutoModelForCausalLM.from_pretrained(base, dtype = torch.bfloat16).save_pretrained(
            small, max_shard_size = "200KB"
        )
        model, tokenizer = _load(small)
        if sharded:
            model = _shard(model, world_size)
        weight = "model.layers.0.mlp.down_proj.base_layer.weight"
        real = zoo._merge_and_overwrite_lora

        def merge(*args, **kwargs):
            merged_shards.append(kwargs["filename"])
            if len(merged_shards) == 2:
                model.get_base_model().get_parameter(weight).detach().cpu()
            return real(*args, **kwargs)

        # The merged push uploads each shard as soon as it is written.
        here, work = os.getcwd(), os.path.join(out, f"push_{tag}")
        os.makedirs(work)
        real_repo, zoo._merge_and_overwrite_lora = zoo.create_huggingface_repo, merge
        zoo.create_huggingface_repo = lambda *args, **kwargs: ("user", "user/model", _Remote())
        os.chdir(work)
        try:
            model.push_to_hub_merged("user/model", tokenizer, token = "not-a-token")
        finally:
            os.chdir(here)
            zoo.create_huggingface_repo, zoo._merge_and_overwrite_lora = real_repo, real
        result["p_broken_uploads"], result["p_broken_merged"] = uploads, merged_shards
        if remote:
            os.makedirs(mine("p_broken"))
            for name, data in remote.items():
                with open(os.path.join(mine("p_broken"), name), "wb") as f:
                    f.write(data)

    def rounded_experts():
        # Quantization-aware training rounded the frozen experts: the merge reads them from the model.
        from unsloth.models.qat_expert_stacks import _MERGE_BASE_HOOK

        model, _ = load()
        found = [bool(fsdp2_save.weights_read_from_the_checkpoint(model))]
        model.get_base_model().model.layers[0].mlp.__dict__[_MERGE_BASE_HOOK] = lambda *args: None
        found.append(bool(fsdp2_save.weights_read_from_the_checkpoint(model)))
        result["rounded_experts"] = found

    def lora_gguf():
        class _Converter(Exception):
            pass

        def converter(*args, **kwargs):
            raise _Converter("converter reached")

        model, tokenizer = load()
        real = save.install_llama_cpp
        save.install_llama_cpp = converter
        try:
            model.save_pretrained_gguf(
                mine("lora_gguf"), tokenizer, save_method = "lora", quantization_method = "q8_0"
            )
            result["lora_gguf_error"] = None
        except Exception as e:
            result["lora_gguf_error"] = f"{type(e).__name__}: {e}"
        finally:
            save.install_llama_cpp = real
        result["lora_gguf_wrote"] = os.path.isfile(
            os.path.join(mine("lora_gguf"), "adapter_model.safetensors")
        )
        result["all_dtensor_after_lora_gguf"] = _all_dtensor(model) if sharded else None

    def push_gguf():
        model, tokenizer = load()
        huggingface_hub.HfApi = _StubHub
        _StubHub.calls = []
        stub = save.save_to_gguf = _StubGGUF(rank)
        os.chdir(out)  # the push stages its folders under the working directory
        model.push_to_hub_gguf("user/repo", tokenizer, quantization_method = "q8_0", token = "hf_x")
        result["push_hub_calls"] = sorted(set(_StubHub.calls))
        result["push_gguf_calls"] = stub.calls

    def fail():
        # A converter that fails on rank 0 raises on every rank.
        model, tokenizer = load()
        save.save_to_gguf = _StubGGUF(rank, fail = True)
        try:
            model.save_pretrained_gguf(mine("gguf_fail"), tokenizer)
            result["fail_error"] = None
        except Exception as e:
            result["fail_error"] = f"{type(e).__name__}: {e}"

    def ram():
        # Too big for rank 0's host RAM: refused on every rank before anything is gathered.
        model, tokenizer = load()
        save.save_to_gguf = _StubGGUF(rank)
        real = fsdp2_save._host_available_bytes
        fsdp2_save._host_available_bytes = lambda: 512 * 1024**2
        try:
            model.save_pretrained_gguf(mine("gguf_ram"), tokenizer)
            result["ram_error"] = None
        except Exception as e:
            result["ram_error"] = f"{type(e).__name__}: {e}"
        finally:
            fsdp2_save._host_available_bytes = real
        result["ram_wrote"] = os.path.isdir(mine("gguf_ram"))

    def estimate():
        # Eval forward leaves root unit gathered, so estimates must still count those weights.
        model, tokenizer = load()
        full = fsdp2_save._gathered_host_bytes(model, offload_to_cpu = True, offload_4bit = True)
        model.eval()
        with torch.no_grad():
            model(input_ids = torch.arange(16).reshape(2, 8))
        result["estimate_gathered_after_eval"] = not _all_dtensor(model)
        after = fsdp2_save._gathered_host_bytes(model, offload_to_cpu = True, offload_4bit = True)
        result["estimate_bytes"] = (full, after)

    def ptq():
        # A LoRA model, quantized after a 16-bit merge.
        from torchao.quantization import Int8WeightOnlyConfig

        model, tokenizer = load()
        model.save_pretrained_torchao(mine("ptq"), tokenizer, torchao_config = Int8WeightOnlyConfig())
        result["ptq_wrote"] = os.path.isdir(mine("ptq") + "-torchao")

    def qat():
        # The ExecuTorch notebook: a full QAT model converted in place, then saved.
        model, tokenizer = load(lora = False, qat = "phone-deployment")
        model.save_pretrained_torchao(mine("qat"), tokenizer)
        result["qat_wrote"] = os.path.isdir(mine("qat"))
        if sharded:
            # Rank 0's model is the sharded fake-quantized one again, so training goes on in step.
            result["qat_all_dtensor_after"] = _all_dtensor(model)
            ids = torch.arange(16).reshape(2, 8) + 100 * rank
            loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            result["qat_loss_after"] = float(loss)

    def qat_fallback():
        # Too big for rank 0's GPU: module-by-module convert must match whole-model convert.
        from unsloth.models import _utils

        calls = []
        real_convert = _utils._convert_module_by_module
        real_options = fsdp2_save.gather_on_accelerator_if_it_fits

        def counted(*args, **kwargs):
            calls.append(1)
            return real_convert(*args, **kwargs)

        _utils._convert_module_by_module = counted
        if sharded:
            fsdp2_save.gather_on_accelerator_if_it_fits = lambda model: dict(
                offload_to_cpu = True, offload_4bit = True, convert_on = torch.device("cpu")
            )
        try:
            model, tokenizer = load(lora = False, qat = "phone-deployment")
            model.save_pretrained_torchao(mine("qat_fallback"), tokenizer)
        finally:
            _utils._convert_module_by_module = real_convert
            fsdp2_save.gather_on_accelerator_if_it_fits = real_options
        result["qat_fallback_wrote"] = os.path.isdir(mine("qat_fallback"))
        result["qat_fallback_calls"] = len(calls)

    def cgroup():
        # A container is killed at its cgroup limit, not at host RAM: the check takes the smaller.
        import builtins

        root = os.path.join(out, f"cgroup_{tag}")
        os.makedirs(os.path.join(root, "job"), exist_ok = True)
        for name, value in (("memory.max", 4 * 1024**3), ("memory.current", 1024**3)):
            with open(os.path.join(root, "job", name), "w") as f:
                f.write(str(value))
        with open(os.path.join(root, "self"), "w") as f:
            f.write("0::/job\n")
        real_open = builtins.open

        def fake_open(path, *args, **kwargs):
            path = str(path)
            if path == "/proc/self/cgroup":
                path = os.path.join(root, "self")
            elif path.startswith("/sys/fs/cgroup"):
                path = root + path[len("/sys/fs/cgroup") :]
            return real_open(path, *args, **kwargs)

        # cgroup v1: the limit on the parent (/job), the process in /job/worker under no limit of its own.
        v1 = os.path.join(root, "v1")
        os.makedirs(os.path.join(v1, "memory", "job", "worker"), exist_ok = True)
        for where, limit, used in (("job", 2 * 1024**3, 512 * 1024**2), ("job/worker", 1 << 62, 0)):
            for name, value in (("memory.limit_in_bytes", limit), ("memory.usage_in_bytes", used)):
                with open(os.path.join(v1, "memory", where, name), "w") as f:
                    f.write(str(value))
        with open(os.path.join(v1, "self"), "w") as f:
            f.write("4:memory:/job/worker\n")

        builtins.open = fake_open
        try:
            result["cgroup_bytes"] = (
                fsdp2_save._cgroup_available_bytes(),
                fsdp2_save._host_available_bytes(),
            )
            root = v1
            result["cgroup_v1_bytes"] = fsdp2_save._cgroup_available_bytes()
        finally:
            builtins.open = real_open

    def restore_devices():
        # A replicated bias on a device other than its gathered weight's goes home; CPU<->CUDA keeps
        # the Parameter via .data, CPU to meta makes a new one; home tensors are untouched.
        from unsloth.models import _utils

        layer = torch.nn.Linear(4, 4)
        weight = layer.weight
        homes = {"weight": torch.device("cpu"), "bias": torch.device("meta")}
        _utils._restore_tensor_devices(layer, homes, torch.device("cpu"))
        result["restore_devices"] = [
            str(layer.weight.device),
            str(layer.bias.device),
            layer.weight is weight,
            isinstance(layer.bias, torch.nn.Parameter),
        ]

    def placement():
        # 10 GiB gathered converts on a 16 GiB card only with the quantized copy counted too.
        result["placement_need"] = fsdp2_save._accelerator_convert_bytes(10 * 1024**3)

    cases = [merged, gguf, lora_gguf, push_gguf, placement, restore_devices]
    cases += [
        g_broken,
        g_other,
        p_broken,
        rounded_experts,
        m_plain,
        m_4bit,
        m_vocab,
        m_tokens,
        m_head,
        m_second,
        m_broken,
    ]
    if sharded:
        cases += [fail, ram, estimate, cgroup]
    if HAS_TORCHAO:
        cases += [ptq, qat, qat_fallback]
    for case in cases:
        try:
            case()
        except Exception as e:
            result[f"{case.__name__}_raised"] = f"{type(e).__name__}: {e}"
    return result


def _worker(rank, world_size, port, base, out, queue):
    try:
        why = _import_checkout_unsloth()
        if why is not None:
            queue.put((rank, {"skip": why}))
            return
        if world_size:
            import torch.distributed as dist
            os.environ.update(
                MASTER_ADDR = "127.0.0.1",
                MASTER_PORT = str(port),
                RANK = str(rank),
                WORLD_SIZE = str(world_size),
            )
            dist.init_process_group("gloo", rank = rank, world_size = world_size)
        result = _run_cases(rank, world_size, base, out)
        queue.put((rank, result))
        if world_size:
            dist.destroy_process_group()
    except BaseException as error:
        import traceback
        queue.put((rank, {"error": f"{type(error).__name__}: {error}\n{traceback.format_exc()}"}))


def _spawn(world_size, base, out):
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    ranks = range(max(world_size, 1))
    procs = [
        ctx.Process(target = _worker, args = (r, world_size, port, base, out, queue)) for r in ranks
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, result = queue.get(timeout = 900)
            results[rank] = result
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.terminate()
    for r in results.values():
        if "skip" in r:
            pytest.skip(f"import unsloth failed on this host: {r['skip']}")
        assert "error" not in r, r.get("error")
    return results


def _tensors(directory):
    """name -> tensor of every weight file in `directory` (safetensors or torch pickles)."""
    from safetensors.torch import load_file

    tensors = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if name.endswith(".safetensors"):
            tensors.update(load_file(path))
        elif name.endswith(".bin") and "training_args" not in name:
            tensors.update(torch.load(path, map_location = "cpu", weights_only = False))
    return tensors


def _plain(t):
    """A comparable plain tensor: a torchao quantized tensor by its inner data (qdata, scales, ...)."""
    if hasattr(t, "__tensor_flatten__") and type(t) is not torch.Tensor:
        names, _ = t.__tensor_flatten__()
        return [_plain(getattr(t, n)) for n in names]
    return t.detach().cpu()


def _same(a, b):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_same, a, b))
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def _assert_same_files(single, sharded):
    a, b = _tensors(single), _tensors(sharded)
    assert a and sorted(a) == sorted(b), (sorted(a), sorted(b))
    differ = [k for k in a if not _same(_plain(a[k]), _plain(b[k]))]
    assert not differ, differ


def _no_raise(runs, case):
    for where, result in [("one process", runs["single"])] + [
        (f"rank {r}", runs["ranks"][r]) for r in (0, 1)
    ]:
        raised = result.get(f"{case}_raised")
        assert raised is None, f"{case} raised on {where}: {raised}"


@pytest.fixture(scope = "module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("fsdp2_exports")
    base = str(root / "base")
    # Built here with transformers alone: `import unsloth` happens only in the spawned processes,
    # so this one keeps the unsloth modules other test files imported (and monkeypatch).
    _make_base(base)
    single, sharded = root / "single", root / "sharded"
    single.mkdir()
    sharded.mkdir()
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        one = _spawn(0, base, str(single))[0]
        two = _spawn(2, base, str(sharded))
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    return {"single": one, "ranks": two, "single_dir": single, "sharded_dir": sharded}


def test_merged_16bit_equals_one_process(runs):
    _no_raise(runs, "merged")
    for rank in (0, 1):
        assert runs["ranks"][rank]["merged_return"] is None
    assert not runs["ranks"][1]["merged_wrote"]
    _assert_same_files(runs["single_dir"] / "merged", runs["sharded_dir"] / "merged")


@pytest.mark.parametrize(
    "case", ["m_plain", "m_4bit", "m_vocab", "m_tokens", "m_head", "m_second", "m_broken"]
)
def test_a_merged_save_leaves_the_base_it_reads_from_the_checkpoint_on_the_cards(runs, case):
    _no_raise(runs, case)
    if runs["ranks"][0][f"{case}_gathered"] is None:
        pytest.skip("needs a newer unsloth_zoo")
    _assert_same_files(str(runs["single_dir"] / case), str(runs["sharded_dir"] / case))
    writer, other = runs["ranks"][0], runs["ranks"][1]
    # The gather is collective: the same weights on both ranks.
    assert writer[f"{case}_gathered"] == other[f"{case}_gathered"] and writer[f"{case}_restored"]
    ends = ("base_layer.weight", "proj.weight")
    base = [n for n in writer[f"{case}_gathered"] if n.endswith(ends)]
    layers = 3
    if case == "m_broken":
        # A read nobody knew of: everything is gathered and the save runs again.
        assert writer["m_broken_tries"] == 2 and len(base) == 7 * layers
        return
    assert writer[f"{case}_tries"] == 1 and any("lora_A" in n for n in writer[f"{case}_gathered"])
    assert len(base) == {"m_head": 2, "m_second": layers, "m_tokens": 1}.get(case, 0), base


def test_gguf_runs_on_rank0_only_from_the_same_merge(runs):
    _no_raise(runs, "gguf")
    r0, r1 = runs["ranks"][0], runs["ranks"][1]
    assert r0["gguf_calls"] == [["q8_0"]] and r1["gguf_calls"] == [], (r0, r1)
    assert not r1["gguf_wrote"]
    assert r0["all_dtensor_after_gguf"] and r1["all_dtensor_after_gguf"]
    assert r0["gguf_return"] == r1["gguf_return"]
    single = runs["single"]["gguf_return"]
    assert [os.path.basename(p) for p in single["gguf_files"]] == [
        os.path.basename(p) for p in r0["gguf_return"]["gguf_files"]
    ]
    # The 16-bit checkpoint the converter was handed equals the one-process one.
    _assert_same_files(runs["single_dir"] / "gguf", runs["sharded_dir"] / "gguf")


def test_an_export_that_reads_the_base_after_all_runs_again(runs):
    _no_raise(runs, "g_broken")
    assert runs["ranks"][0]["g_broken_tries"] == ["meta", "cpu"]
    assert runs["ranks"][0]["g_broken_calls"] == runs["single"]["g_broken_calls"] != []
    assert runs["ranks"][1]["g_broken_tries"] == []


def test_another_failure_of_an_export_is_reported_once(runs):
    for result, tries in ((runs["single"], 1), (runs["ranks"][0], 1), (runs["ranks"][1], 0)):
        assert result["g_other_tries"] == tries
        assert "no space left" in result["g_other_error"]
        assert "meta device" not in result["g_other_error"]


def test_an_upload_that_runs_again_leaves_the_files_of_an_undisturbed_one(runs):
    _no_raise(runs, "p_broken")
    single, writer, other = runs["single"], runs["ranks"][0], runs["ranks"][1]
    shards = single["p_broken_merged"]
    assert len(shards) > 2 and writer["p_broken_merged"] == shards[:2] + shards
    assert writer["p_broken_uploads"].count(shards[0]) == 2
    assert other["p_broken_uploads"] == []
    a, b = runs["single_dir"] / "p_broken", runs["sharded_dir"] / "p_broken"
    assert sorted(os.listdir(a)) == sorted(os.listdir(b))
    _assert_same_files(str(a), str(b))


def test_experts_rounded_in_training_are_collected(runs):
    _no_raise(runs, "rounded_experts")
    assert runs["ranks"][0]["rounded_experts"] == [True, False]


def test_lora_gguf_saves_the_adapter_on_rank0_and_equals_one_process(runs):
    _no_raise(runs, "lora_gguf")
    r0, r1 = runs["ranks"][0], runs["ranks"][1]
    # Rank 1 mirrors rank 0's outcome.
    assert "converter reached" in runs["single"]["lora_gguf_error"]
    assert "converter reached" in r0["lora_gguf_error"], r0["lora_gguf_error"]
    assert "converter reached" in r1["lora_gguf_error"], r1["lora_gguf_error"]
    assert "version_counter" not in r0["lora_gguf_error"] + r1["lora_gguf_error"]
    assert r0["lora_gguf_wrote"] and not r1["lora_gguf_wrote"]
    assert r0["all_dtensor_after_lora_gguf"] and r1["all_dtensor_after_lora_gguf"]
    single = _tensors(runs["single_dir"] / "lora_gguf")
    assert single and all(".lora_" in k for k in single), sorted(single)
    _assert_same_files(runs["single_dir"] / "lora_gguf", runs["sharded_dir"] / "lora_gguf")


def test_push_to_hub_gguf_uploads_from_rank0_only(runs):
    _no_raise(runs, "push_gguf")
    r0, r1 = runs["ranks"][0], runs["ranks"][1]
    assert "create_commit" in r0["push_hub_calls"] or "upload_file" in r0["push_hub_calls"], r0
    assert r0["push_gguf_calls"] == [["q8_0"]]
    assert r1["push_hub_calls"] == [] and r1["push_gguf_calls"] == [], r1


def test_a_rank0_failure_raises_on_every_rank(runs):
    _no_raise(runs, "fail")
    r0, r1 = runs["ranks"][0], runs["ranks"][1]
    assert r0["fail_error"] and "converter crashed" in r0["fail_error"], r0["fail_error"]
    assert r1["fail_error"] and "failed on rank 0" in r1["fail_error"], r1["fail_error"]
    assert "converter crashed" in r1["fail_error"]


def test_the_host_ram_check_leaves_out_what_stays_on_the_cards(runs):
    whole, needed, stays = runs["ranks"][0]["gguf_host_bytes"]
    assert stays > 0 and whole - needed == stays


def test_too_big_for_host_ram_is_refused_on_every_rank(runs):
    _no_raise(runs, "ram")
    for rank in (0, 1):
        error = runs["ranks"][rank]["ram_error"]
        assert error and "host RAM" in error and "0.5 GiB is available" in error, error
        assert not runs["ranks"][rank]["ram_wrote"]


def test_export_estimate_counts_units_an_eval_forward_left_gathered(runs):
    _no_raise(runs, "estimate")
    for rank in (0, 1):
        res = runs["ranks"][rank]
        assert res["estimate_gathered_after_eval"], "the eval forward must leave a unit gathered"
        full, after = res["estimate_bytes"]
        assert full > 0 and after == full, res["estimate_bytes"]


@pytest.mark.skipif(not HAS_TORCHAO, reason = "torchao not installed")
def test_torchao_lora_ptq_equals_one_process(runs):
    _no_raise(runs, "ptq")
    assert runs["ranks"][0]["ptq_wrote"] and not runs["ranks"][1]["ptq_wrote"]
    _assert_same_files(runs["single_dir"] / "ptq-torchao", runs["sharded_dir"] / "ptq-torchao")


@pytest.mark.skipif(not HAS_TORCHAO, reason = "torchao not installed")
def test_torchao_qat_full_model_equals_one_process_and_keeps_training(runs):
    _no_raise(runs, "qat")
    r0, r1 = runs["ranks"][0], runs["ranks"][1]
    assert r0["qat_wrote"] and not r1["qat_wrote"]
    assert r0["qat_all_dtensor_after"] and r1["qat_all_dtensor_after"]
    assert r0["qat_loss_after"] == r0["qat_loss_after"]  # finite, not NaN
    _assert_same_files(runs["single_dir"] / "qat", runs["sharded_dir"] / "qat")


@pytest.mark.skipif(not HAS_TORCHAO, reason = "torchao not installed")
def test_torchao_qat_fallback_converts_module_by_module_and_equals_one_process(runs):
    _no_raise(runs, "qat_fallback")
    r0, r1 = runs["ranks"][0], runs["ranks"][1]
    assert r0["qat_fallback_wrote"] and not r1["qat_fallback_wrote"]
    assert r0["qat_fallback_calls"] > 0 and r1["qat_fallback_calls"] == 0
    assert runs["single"]["qat_fallback_calls"] == 0
    _assert_same_files(runs["single_dir"] / "qat_fallback", runs["sharded_dir"] / "qat_fallback")


def test_host_ram_check_honours_the_cgroup_limit(runs):
    _no_raise(runs, "cgroup")
    limit, available = runs["ranks"][0]["cgroup_bytes"]
    assert limit == 3 * 1024**3 and available <= limit, runs["ranks"][0]["cgroup_bytes"]
    assert runs["ranks"][0]["cgroup_v1_bytes"] == 1536 * 1024**2, runs["ranks"][0][
        "cgroup_v1_bytes"
    ]


def test_gpu_placement_counts_the_converted_copy(runs):
    _no_raise(runs, "placement")
    assert runs["single"]["placement_need"] == 15 * 1024**3


def test_module_by_module_convert_restores_each_tensor_device(runs):
    _no_raise(runs, "restore_devices")
    assert list(runs["single"]["restore_devices"]) == ["cpu", "meta", True, True]
