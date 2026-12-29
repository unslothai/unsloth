# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AsyncGRPO / AsyncDistillation sharded vLLM sync: same stream from rank 0 as TRL, fewer bytes gathered."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ast  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

TRAINERS = (
    ("trl.trainer.async_grpo_trainer", "AsyncGRPOTrainer"),
    ("trl.experimental.async_distillation.async_distillation_trainer", "AsyncDistillationTrainer"),
)
PRESERVED = "model.embed_tokens.weight"


def _trl_trainer_modules():
    import importlib

    out = []
    for module_name, cls_name in TRAINERS:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        cls = getattr(module, cls_name, None)
        if cls is not None and hasattr(cls, "_streaming_iter"):
            out.append((module, cls))
    return out


# TRL 1.21's AsyncGRPOTrainer._streaming_iter, so its checkpoint-name walk is tested on any TRL.
# fmt: off
class _TRL121:
    def _streaming_iter(self):
        device = self.accelerator.device
        model = self.accelerator.unwrap_model(self.model)
        lora_layers = {}
        if is_peft_model(model):  # noqa: F821
            lora_layers = {
                module.get_param() if isinstance(module, ParamWrapper) else module.get_base_layer().weight: module  # noqa: F821
                for module in model.modules()
                if isinstance(module, LoraLayer)  # noqa: F821
            }
        base_model = model.get_base_model() if is_peft_model(model) else model  # noqa: F821
        for name, param in _iter_vllm_named_params(model):  # noqa: F821
            if param in lora_layers:
                with implicit_replication():  # noqa: F821
                    param = _merge_lora(lora_layers[param], param)  # noqa: F821
            if param.is_cpu:
                param = param.to(device)
            full = param.full_tensor() if isinstance(param, DTensor) else param.detach()  # noqa: F821
            yield from revert_weight_conversion(base_model, {name: full}).items()  # noqa: F821
# fmt: on


def _with_trl_1_21():
    out = [(cls.__name__, module, cls) for module, cls in _trl_trainer_modules()]
    try:
        from transformers.core_model_loading import revert_weight_conversion
    except ImportError:
        return out
    if not out or not hasattr(out[0][1], "_merge_lora"):
        return out
    _, module, cls = out[0]
    shim = types.ModuleType("unsloth_test_trl_1_21_async_grpo")
    vars(shim).update({k: v for k, v in vars(module).items() if not k.startswith("__")})
    shim.revert_weight_conversion = revert_weight_conversion
    sys.modules[shim.__name__] = shim
    walk = types.FunctionType(_TRL121._streaming_iter.__code__, vars(shim), "_streaming_iter")
    walk.__module__ = shim.__name__
    sync_cls = type(
        cls.__name__,
        (),
        {"_streaming_iter": walk, "_sync_weight_merged": cls._sync_weight_merged},
    )
    return out + [("TRL121", shim, sync_cls)]


def _moe_model():
    import transformers

    config = transformers.Qwen3MoeConfig(
        vocab_size = 37,
        hidden_size = 32,
        intermediate_size = 48,
        moe_intermediate_size = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    return transformers.Qwen3MoeForCausalLM(config).to(torch.bfloat16)


def _computed_model():
    """Its checkpoint form is computed, not only moved: rounding to bf16 first gives other values."""
    from transformers.core_model_loading import ConversionOps, WeightConverter

    class Compute(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            tensor = next(iter(input_dict.values()))
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            return {target_patterns[0]: (tensor * 3 + 1) / 7}

        @property
        def reverse_op(self):
            return self

    model = _model(False)
    model._weight_conversions = [
        WeightConverter("mlp.up_ckpt.weight", "mlp.up_proj.weight", [Compute()])
    ]
    return model


def _reverted(module, base, name, tensor):
    if hasattr(module, "_revert_weight_conversion"):
        return list(module._revert_weight_conversion(base, name, tensor))
    if hasattr(module, "revert_weight_conversion"):
        return list(module.revert_weight_conversion(base, {name: tensor}).items())
    return [(name, tensor)]


def _model(peft, kind = None):
    import transformers

    if kind == "moe":
        return _moe_model()
    if kind == "computed":
        return _computed_model()
    config = transformers.LlamaConfig(
        vocab_size = 37,  # odd: rank 1 holds one row less of the embedding and lm_head
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    if peft:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
        )
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.normal_(0, 0.05, generator = g)
    else:
        model.model.layers[0].mlp.down_proj.weight.requires_grad_(False)
    return model


def _prepare(model, world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    mesh = init_device_mesh("cpu", (world,))
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for layer in base.model.layers:
        fully_shard(layer, mesh = mesh)
    fully_shard(model, mesh = mesh)
    return model


class _Server:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append(name)


def _trainer(module, cls, model, manifest, rank, client_module):
    import torch.distributed as dist

    Trainer = type(
        cls.__name__,
        (),
        {"_streaming_iter": cls._streaming_iter, "_sync_weight_merged": cls._sync_weight_merged},
    )
    trainer = Trainer()
    trainer.model = model
    trainer.model_version = 0
    trainer.rollout_worker = None
    trainer._lora_sync = False
    trainer.accelerator = types.SimpleNamespace(
        device = torch.device("cpu"),
        is_main_process = rank == 0,
        unwrap_model = lambda m: m,
        wait_for_everyone = dist.barrier,
        state = None,
    )
    trainer.weight_transfer = None
    if rank == 0:
        client_cls = module.WeightTransferClient
        client = client_cls.__new__(client_cls)
        client.vllm = _Server()
        client.compute_dtype = "bfloat16"
        client.model_update_group = object()
        client._weight_update_info = manifest
        if "_sent" in client_cls.send_weights.__code__.co_names:
            client._sent = [name != PRESERVED for name in manifest["names"]]
            client._update_info = manifest
        trainer.weight_transfer = client
    return trainer


def _run_sync(trainer, client_module):
    sent = []

    def producer(iterator, group, src, post_iter_func):
        for item in iterator:
            tensor = post_iter_func(item)
            sent.append((item[0], tensor.dtype, tuple(tensor.shape), tensor.clone()))

    client_module._HAS_STATEFUL_TRAINER_ENGINE = True
    client_module.packed_nccl_broadcast_producer = producer
    trainer._sync_weight_merged(0.0)
    return sent


class _Meter:
    def __init__(self):
        from torch.distributed.tensor import DTensor
        import torch.distributed as dist

        self.full_tensor_bytes = 0
        self.full_tensor_calls = 0
        self.gather_bytes = 0
        self.gather_calls = 0
        self._dtensor, self._dist = DTensor, dist
        self._full_tensor, self._gather = DTensor.full_tensor, dist.gather

    def __enter__(self):
        meter = self

        def full_tensor(self, *args, **kwargs):
            out = meter._full_tensor(self, *args, **kwargs)
            meter.full_tensor_calls += 1
            meter.full_tensor_bytes += out.numel() * out.element_size()
            return out

        def gather(
            tensor,
            gather_list = None,
            *args,
            **kwargs,
        ):
            meter.gather_calls += 1
            if gather_list:
                meter.gather_bytes += sum(t.numel() * t.element_size() for t in gather_list)
            return meter._gather(tensor, gather_list, *args, **kwargs)

        self._dtensor.full_tensor = full_tensor
        self._dist.gather = gather
        return self

    def __exit__(self, *exc):
        self._dtensor.full_tensor = self._full_tensor
        self._dist.gather = self._gather

    def result(self):
        return dict(
            bytes = self.full_tensor_bytes + self.gather_bytes,
            full_tensor_calls = self.full_tensor_calls,
            gather_calls = self.gather_calls,
        )


def _digest(sent):
    h = hashlib.sha256()
    for name, dtype, shape, tensor in sent:
        h.update(f"{name}|{dtype}|{shape}|".encode())
        h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _rl_function(name):
    path = os.path.join(REPO, "unsloth", "models", "rl.py")
    ns = {"torch": torch, "__name__": "unsloth.models.rl", "__package__": "unsloth.models"}
    for node in ast.parse(open(path, encoding = "utf-8").read()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module([node], []), path, "exec"), ns)
    return ns[name]


def _cases(rank, world):
    import importlib

    from unsloth_models_loader import load_models_module

    load_models_module("rl_replacements")
    install = _rl_function("_async_grpo_gguf_merged_sync")
    out = {}
    for label, module, cls in _with_trl_1_21():
        client_module = importlib.import_module(module.WeightTransferClient.__module__)
        module.logger = client_module.logger = logging.getLogger("trl_sync_test")
        for kind in ("full", "lora", "moe", "computed"):
            peft = kind == "lora"
            if kind in ("moe", "computed") and _transformers_major() < 5:
                continue
            case = f"{label}_{kind}"
            try:
                arms = {}
                for arm in ("trl", "unsloth"):
                    model = _model(peft, kind)
                    # TRL builds its manifest in __init__, before Accelerate's prepare upcasts to fp32.
                    manifest = {"names": [], "dtype_names": [], "shapes": []}
                    base = model.get_base_model() if peft else model
                    for own_name, p in module._iter_vllm_named_params(model):
                        meta = torch.empty(p.shape, dtype = p.dtype, device = "meta")
                        for name, entry in _reverted(module, base, own_name, meta):
                            manifest["names"].append(name)
                            manifest["dtype_names"].append(str(entry.dtype).split(".")[-1])
                            manifest["shapes"].append(list(entry.shape))
                    model = _prepare(model, world)
                    trainer = _trainer(module, cls, model, manifest, rank, client_module)
                    if arm == "unsloth":
                        install(trainer, model, cls.__name__)
                    with _Meter() as meter:
                        sent = _run_sync(trainer, client_module)
                    arms[arm] = dict(
                        meter.result(),
                        installed = "_streaming_iter" in vars(trainer),
                        n_sent = len(sent),
                        digest = _digest(sent) if rank == 0 else None,
                        dtypes = sorted({str(d) for _, d, _, _ in sent}),
                        preserved_sent = any(n == PRESERVED for n, _, _, _ in sent),
                        n_manifest = len(manifest["names"]),
                        experts = sum(".experts." in n for n in manifest["names"]),
                        has_sent_mask = rank == 0 and hasattr(trainer.weight_transfer, "_sent"),
                    )
                out[case] = arms
            except Exception as exc:
                out[case] = {
                    "crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"
                }
    return out


def _transformers_major():
    import transformers
    return int(transformers.__version__.split(".")[0])


def _worker(rank, world, port, queue):
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "UNSLOTH_DISABLE_CPU_FALLBACK"):
        os.environ.pop(name, None)
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        try:
            res = _cases(rank, world)
        except Exception:
            res = {"fatal": traceback.format_exc()}
        queue.put((rank, res))
    finally:
        dist.destroy_process_group()


def test_sharded_async_sync_gathers_less_and_sends_the_same():
    pytest.importorskip("peft")
    if not _trl_trainer_modules():
        pytest.skip(reason = "this TRL has no AsyncGRPOTrainer / AsyncDistillationTrainer")
    from tests._rendezvous_port import free_port
    import torch.multiprocessing as mp

    queue = mp.get_context("spawn").Queue()
    mp.start_processes(
        _worker, args = (2, free_port(), queue), nprocs = 2, join = True, start_method = "spawn"
    )
    results = {}
    while not queue.empty():
        rank, res = queue.get(timeout = 5)
        results[rank] = res
    assert sorted(results) == [0, 1], results
    for rank in (0, 1):
        assert "fatal" not in results[rank], results[rank]["fatal"]
    cases = sorted(results[0])
    assert cases, results
    for case in cases:
        r0, r1 = results[0][case], results[1][case]
        print("ASYNC_SHARDED_SYNC", case, "rank0", r0, "rank1", r1)
        assert "crash" not in r0 and "crash" not in r1, (r0.get("crash"), r1.get("crash"))
        trl0, uns0, trl1, uns1 = r0["trl"], r0["unsloth"], r1["trl"], r1["unsloth"]
        assert uns0["installed"] and uns1["installed"], (uns0, uns1)
        assert uns0["digest"] == trl0["digest"] and uns0["n_sent"] == trl0["n_sent"] > 0, (
            uns0,
            trl0,
        )
        assert uns0["dtypes"] == trl0["dtypes"] == ["torch.bfloat16"], (uns0, trl0)
        assert uns1["n_sent"] == trl1["n_sent"] == 0
        assert trl1["bytes"] > 0 and uns1["bytes"] == 0, (trl1, uns1)
        # Uneven split pads the gather by at most one row per rank, hence the 1% slack.
        assert uns0["bytes"] <= 1.01 * trl0["bytes"], (uns0, trl0)
        if trl0["has_sent_mask"]:
            assert not trl0["preserved_sent"] and not uns0["preserved_sent"]
            assert uns0["full_tensor_calls"] + uns0["gather_calls"] == trl0["full_tensor_calls"] - 1
        if case == "TRL121_moe":
            # TRL 1.21 splits the stacked experts into their checkpoint entries: 2 layers x 4 experts x 3.
            assert uns0["experts"] == 24, uns0
        if case == "TRL121_computed":
            assert uns0["bytes"] > 0.9 * trl0["bytes"], (uns0, trl0)
        if case.endswith(("_full", "_moe")):
            # fp32 masters sent as bf16: about half the bytes, plus the odd vocab's padding row.
            assert uns0["bytes"] < 0.55 * trl0["bytes"], (uns0, trl0)


def _load_sync_module():
    from unsloth_models_loader import load_models_module
    return load_models_module("_async_sharded_sync")


def test_unrecognised_trainer_keeps_trl_walk():
    sync = _load_sync_module()

    class Custom:
        def _streaming_iter(self):
            yield from ()

        def _sync_weight_merged(self, t0):
            return t0, t0, t0

    trainer = Custom()
    assert not sync.install_sharded_stream(trainer)
    assert "_streaming_iter" not in vars(trainer)


def test_kill_switch_and_adapter_sync_keep_trl_walk(monkeypatch):
    modules = _trl_trainer_modules()
    if not modules:
        pytest.skip(reason = "this TRL has no AsyncGRPOTrainer / AsyncDistillationTrainer")
    sync = _load_sync_module()
    _, cls = modules[0]
    Trainer = type(
        cls.__name__,
        (),
        {"_streaming_iter": cls._streaming_iter, "_sync_weight_merged": cls._sync_weight_merged},
    )
    adapter = Trainer()
    adapter._lora_sync = True
    assert not sync.install_sharded_stream(adapter)
    monkeypatch.setenv("UNSLOTH_ASYNC_SHARDED_SYNC", "0")
    assert not sync.install_sharded_stream(Trainer())
    monkeypatch.delenv("UNSLOTH_ASYNC_SHARDED_SYNC")
    trainer = Trainer()
    assert sync.install_sharded_stream(trainer) and "_streaming_iter" in vars(trainer)


def test_an_unknown_walk_says_so_in_one_line(capsys):
    sync = _load_sync_module()
    modules = _trl_trainer_modules()
    if not modules:
        pytest.skip(reason = "this TRL has no AsyncGRPOTrainer / AsyncDistillationTrainer")
    _, cls = modules[0]

    class Reworded(cls):
        def __init__(self):
            self.accelerator = types.SimpleNamespace(is_main_process = True)

        def _streaming_iter(self):
            yield from super()._streaming_iter()

    assert not sync.install_sharded_stream(Reworded())
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "Reworded's weight sync is not one Unsloth knows" in out, out
    other_rank = Reworded()
    other_rank.accelerator.is_main_process = False
    assert not sync.install_sharded_stream(other_rank)
    assert capsys.readouterr().out == ""
