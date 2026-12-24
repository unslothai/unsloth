# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 sharded loading (fsdp2_sharded_loading) on a gloo CPU world of 2 vs the full load + shard_model:
every FSDP2 local shard and 3 training steps are bitwise equal, and each rank reads only its rows."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import dataclasses  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_tp_native_oracle import ARCHS, build  # noqa: E402
from test_tp_native_gloo import _free_port  # noqa: E402

WORLD = 2


def _load_module():
    native = _load_native()
    import importlib
    return native, importlib.import_module("unsloth.models.fsdp2_load")


VLM = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"

# Per-expert checkpoints stacked on load (gate + up concatenated); gpt-oss stores its stack (interleaved).
MOE = {
    "qwen3_moe": (
        "Qwen3MoeConfig",
        dict(head_dim = 8, moe_intermediate_size = 8, num_experts = 12, decoder_sparse_step = 1),
    ),
    "mixtral": ("MixtralConfig", dict(head_dim = 8, num_local_experts = 12)),
    "glm4_moe": (
        "Glm4MoeConfig",
        dict(
            head_dim = 8,
            moe_intermediate_size = 8,
            n_routed_experts = 12,
            n_shared_experts = 1,
            first_k_dense_replace = 1,
            n_group = 1,
            topk_group = 1,
        ),
    ),
    "gpt_oss": (
        "GptOssConfig",
        dict(head_dim = 8, num_local_experts = 12, layer_types = ["sliding_attention", "full_attention"]),
    ),
}


def _auto(arch):
    import transformers
    return (
        transformers.AutoModelForImageTextToText
        if arch == "qwen2_5_vl"
        else transformers.AutoModelForCausalLM
    )


def _save(
    arch,
    directory,
    overrides = None,
    remap = False,
):
    if arch == "nemotron_h":
        pytest.importorskip("transformers.models.nemotron_h")
        from transformers import NemotronHConfig, NemotronHForCausalLM

        torch.manual_seed(0)
        model = NemotronHForCausalLM(
            NemotronHConfig(
                vocab_size = 128,
                hidden_size = 16,
                intermediate_size = 32,
                layers_block_type = ["moe", "full_attention"],
                num_attention_heads = 2,
                num_key_value_heads = 2,
                head_dim = 8,
                n_routed_experts = 12,
                moe_intermediate_size = 32,
                moe_shared_expert_intermediate_size = 32,
                moe_latent_size = 8,
                num_experts_per_tok = 2,
                use_mamba_kernels = False,
                # Layer 0 is an MoE block, whose cache slot on transformers >= 5.23 is a DummyLayer without
                # get_seq_length, which a forward that builds a cache reads: training needs none.
                use_cache = False,
            )
        ).bfloat16()
    elif arch in MOE:
        import transformers

        name, kwargs = MOE[arch]
        config = getattr(transformers, name)(
            vocab_size = 128,
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            num_experts_per_tok = 2,
            **{**kwargs, **(overrides or {})},
        )
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_config(config, torch_dtype = torch.float32)
    elif arch == "qwen2_5_vl":
        import transformers

        config = transformers.AutoConfig.from_pretrained(VLM)
        torch.manual_seed(0)
        # transformers 4 keeps the text config's own dtype (bfloat16 here): one dtype in the checkpoint.
        model = transformers.AutoModelForImageTextToText.from_config(
            config, torch_dtype = torch.float32
        ).float()
    else:
        repo, base = ARCHS[arch]
        model = build(repo, {**base, **(overrides or {})}, lora = False)
    model.generation_config.pad_token_id = None
    model.save_pretrained(directory, max_shard_size = "1MB", safe_serialization = True)
    if remap:
        _prefix_checkpoint_keys(directory)
    return directory


# A VLM-style checkpoint of a text decoder, loaded through from_pretrained(key_mapping = ...) as Unsloth's
# text-only loads do (_apply_text_only_key_mapping).
REMAP = {r"^language_model\.model\.": "model.", r"^language_model\.lm_head\.": "lm_head."}


def _prefix_checkpoint_keys(directory):
    import glob
    import json

    from safetensors.torch import load_file, save_file

    rename = lambda k: "language_model." + k
    for path in glob.glob(os.path.join(directory, "*.safetensors")):
        save_file(
            {rename(k): v for k, v in load_file(path).items()}, path, metadata = {"format": "pt"}
        )
    index = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding = "utf-8") as f:
            data = json.load(f)
        data["weight_map"] = {rename(k): v for k, v in data["weight_map"].items()}
        with open(index, "w", encoding = "utf-8") as f:
            json.dump(data, f)


def _transformers_5():
    import transformers
    return int(transformers.__version__.split(".")[0]) >= 5


def _raised(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return str(e)
    return None


def _prep(model, mode):
    if mode in ("lora", "lora_mts", "expert_lora"):
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(1)
        if mode == "expert_lora":
            stacks = sorted(
                {
                    "experts." + n.rsplit(".", 1)[-1]
                    for n, p in model.named_parameters()
                    if n.rsplit(".", 2)[-2] == "experts" and p.ndim == 3
                }
            )
            assert stacks, "no stacked expert parameters"
            config = LoraConfig(
                r = 4,
                lora_alpha = 8,
                target_modules = "all-linear",
                target_parameters = stacks,
                init_lora_weights = False,
            )
        elif mode == "lora":
            config = LoraConfig(
                r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False
            )
        else:
            # modules_to_save deep-copies a sharded-loaded linear (its chunk and its forward guard).
            config = LoraConfig(
                r = 4,
                lora_alpha = 8,
                target_modules = ["q_proj"],
                modules_to_save = ["down_proj"],
                init_lora_weights = False,
            )
        return get_peft_model(model, config)
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _shards(model):
    """name -> (type, local tensor, padded FSDP2 storage or None)."""
    padded = {}
    for module in model.modules():
        get = getattr(module, "_get_fsdp_state", None)
        if get is None:
            continue
        group = getattr(get(), "_fsdp_param_group", None)
        for fp in getattr(group, "fsdp_params", None) or ():
            padded[id(fp.sharded_param)] = fp._sharded_param_data.detach().clone()
    return {
        n: (type(p).__name__, _local(p).detach().clone(), padded.get(id(p)))
        for n, p in model.named_parameters()
    }


def _train(
    native,
    model,
    ids,
    steps = 3,
):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    losses, norms = [], []
    for _ in range(steps):
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        norms.append(float(native.native_clip_grad_norm_(model.parameters(), 1.0)))
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(loss))
    return losses, norms


IGNORED = ("layers.0.mlp.down_proj.weight", "layers.0.mlp.down_proj.base_layer.weight")


def _ignoring(config, model, ignore):
    """`config` with FSDP2Config.ignored_params = {the weight of `model` named `ignore`} (None: as is)."""
    if not ignore:
        return config
    picked = {p for n, p in model.named_parameters() if n.endswith(ignore)}
    assert len(picked) == 1, ignore
    return dataclasses.replace(config, ignored_params = picked)


def _ignored_state(model, config):
    """Each FSDP2Config.ignored_params entry: (is a live parameter of `model`, kept a plain whole tensor)."""
    live = {id(p): n for n, p in model.named_parameters()}
    return [
        (id(p) in live, type(p).__name__ != "DTensor" and p.device.type != "meta")
        for p in config.ignored_params or ()
    ]


def _case(
    rank,
    world,
    tmp,
    ckpt,
    mode,
    fit,
    arch,
    ignore = None,
    remap = False,
):
    native, loading = _load_module()
    AutoModelForCausalLM = _auto(arch)

    dtype = torch.bfloat16 if arch == "nemotron_h" else torch.float32
    element_size = torch.empty((), dtype = dtype).element_size()
    kw = dict(torch_dtype = dtype, attn_implementation = "eager")
    if remap:
        kw["key_mapping"] = REMAP
    base_config = native.FSDP2Config(param_dtype = dtype, fit_layout = fit, device = "cpu")

    full = _prep(AutoModelForCausalLM.from_pretrained(ckpt, **kw), mode)
    config = _ignoring(base_config, full, ignore)
    native.shard_model(full, config)
    ignored_full = _ignored_state(full, config)

    with loading.fsdp2_sharded_loading() as state:
        model = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
    stats = dict(model._unsloth_fsdp2_load_stats)
    state_keys = model.state_dict().keys()
    buffer_bytes = sum(
        b.numel() * element_size for n, b in model.named_buffers() if n in state_keys
    )
    if arch == "nemotron_h" or arch in MOE:
        experts = getattr(model.config, "num_local_experts", None) or getattr(
            model.config, "num_experts", None
        )
        experts = experts or model.config.n_routed_experts
        stacks = [
            (n, p)
            for n, p in model.named_parameters()
            if n.rsplit(".", 2)[-2] == "experts" and p.ndim == 3
        ]
        # transformers 4 stacks only the gpt-oss experts; the others are per-expert linears, sliced as such.
        assert stacks or not (_transformers_5() or arch == "gpt_oss")
        for name, param in stacks:
            info = getattr(param, loading._PRELOAD)
            assert info["shape"][0] == experts, (name, info)
            start, stop = info["rows"]
            assert param.shape[0] == stop - start > 0, (name, info)
            assert (start, stop) == (
                rank * -(-experts // world),
                min(experts, (rank + 1) * -(-experts // world)),
            ), (name, info)
    loaded_numel = sum(p.numel() for p in model.parameters())
    full_numel = sum(
        p.numel() for p in AutoModelForCausalLM.from_pretrained(ckpt, **kw).parameters()
    )
    expect_sliced = 0
    for p in model.parameters():
        info = getattr(p, loading._PRELOAD, None)
        if info is not None:
            start, stop = info["rows"]
            assert tuple(p.shape) == (stop - start,) + info["shape"][1:]
            expect_sliced += p.numel() * element_size
    ids = torch.randint(0, 100, (2, 7), generator = torch.Generator().manual_seed(1))
    unsharded = _raised(lambda: model(input_ids = ids))
    model = _prep(model, mode)
    config = _ignoring(base_config, model, ignore)
    native.shard_model(model, config)
    ignored_sharded = _ignored_state(model, config)

    a, b = _shards(full), _shards(model)
    diffs = sorted(set(a) ^ set(b))
    for name in a:
        if name not in b:
            continue
        (ta, la, pa), (tb, lb, pb) = a[name], b[name]
        if ta != tb or la.shape != lb.shape or not torch.equal(la, lb):
            diffs.append(name)
        elif (pa is None) != (pb is None) or (pa is not None and not torch.equal(pa, pb)):
            diffs.append(name + " (padded storage)")
    ref = _train(native, full, ids)
    out = _train(native, model, ids)
    a, b = _shards(full), _shards(model)
    trained_diffs = [n for n in a if n in b and not torch.equal(a[n][1], b[n][1])]
    return {
        "diffs": diffs,
        "trained_diffs": trained_diffs,
        "ref": ref,
        "out": out,
        "stats": stats,
        "buffer_bytes": buffer_bytes,
        "element_size": element_size,
        "expect_sliced": expect_sliced,
        "numel": (loaded_numel, full_numel),
        "unsharded": unsharded,
        "models": len(state["models"]),
        "dtensors": sum(1 for v in b.values() if v[0] == "DTensor"),
        "ignored": (ignored_full, ignored_sharded),
    }


def _case_refusals(rank, world, tmp, ckpt):
    native, loading = _load_module()
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForCausalLM

    kw = dict(torch_dtype = torch.float32, attn_implementation = "eager")
    out = {}
    with loading.fsdp2_sharded_loading():
        out["4bit"] = _raised(
            lambda: AutoModelForCausalLM.from_pretrained(ckpt, load_in_4bit = True, **kw)
        )
    with loading.fsdp2_sharded_loading():
        model = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
    mesh = init_device_mesh("cpu", (1, world), mesh_dim_names = ("r", "s"))
    out["2d"] = _raised(
        lambda: native.shard_model(
            model, native.FSDP2Config(param_dtype = torch.float32, mesh = mesh, device = "cpu")
        )
    )
    out["offload"] = _raised(
        lambda: native.shard_model(
            model, native.FSDP2Config(param_dtype = torch.float32, cpu_offload = True, device = "cpu")
        )
    )
    return out


def _case_dora(rank, world, tmp, ckpt):
    """DoRA's magnitude init reads the whole base weight: refused with sharded loading, before PEFT fails on
    this rank's rows."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    native, loading = _load_module()
    kw = dict(torch_dtype = torch.float32, attn_implementation = "eager")
    with loading.fsdp2_sharded_loading():
        model = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
    dora = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", use_dora = True)
    out = {"dora": _raised(lambda: get_peft_model(model, dora))}
    # The full load still takes DoRA (the refusal is scoped to sharded-loaded weights).
    full = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
    out["full"] = _raised(lambda: get_peft_model(full, dora))
    # Trainable tokens copy embedding rows, which a chunked embedding holds only partly: refused at shard time.
    with loading.fsdp2_sharded_loading():
        model = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
    tokens = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = "all-linear", trainable_token_indices = [0, 1]
    )
    out["tokens"] = _raised(
        lambda: native.shard_model(
            get_peft_model(model, tokens),
            native.FSDP2Config(param_dtype = torch.float32, device = "cpu"),
        )
    )
    return out


def _lora_factors(model):
    return {
        n: _full_tensor(p)
        for n, p in model.named_parameters()
        if ".lora_A." in n or ".lora_B." in n
    }


def _full_tensor(t):
    t = t.full_tensor() if hasattr(t, "full_tensor") else t
    return t.detach().clone()


def _one_step(native, model, ids):
    """One forward / backward / AdamW step: (loss, clipped grad norm, full grads, full trained factors)."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    norm = float(native.native_clip_grad_norm_(model.parameters(), 1.0))
    grads = {
        n: _full_tensor(p.grad)
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    opt.step()
    return float(loss), norm, grads, _lora_factors(model)


def _case_random_init(rank, world, tmp, ckpt, init):
    """A random LoRA init under sharded loading vs one process (a full load, no FSDP2) from the same seed.
    Rank 1 draws from another seed: shard_model's first-rank sync must make every rank agree."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    native, loading = _load_module()
    kw = dict(torch_dtype = torch.float32, attn_implementation = "eager")
    lora = lambda r = 4, i = init: LoraConfig(
        r = r, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = i
    )
    ids = torch.randint(0, 100, (2, 7), generator = torch.Generator().manual_seed(1))
    out = {}

    torch.manual_seed(1)
    ref = get_peft_model(AutoModelForCausalLM.from_pretrained(ckpt, **kw), lora())
    out["init_ref"] = _lora_factors(ref)
    out["step_ref"] = _one_step(native, ref, ids)

    with loading.fsdp2_sharded_loading():
        model = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
    torch.manual_seed(1 + rank)
    model = get_peft_model(model, lora())
    out["init_local"] = _lora_factors(model)  # before shard_model: this rank's own draw, full size
    out["sliced"] = sum(
        1 for p in model.parameters() if getattr(p, loading._PRELOAD, None) is not None
    )
    config = native.FSDP2Config(param_dtype = torch.float32, device = "cpu")
    out["error"] = _raised(lambda: native.shard_model(model, config))
    if out["error"] is None:
        out["init_sharded"] = _lora_factors(model)
        out["step"] = _one_step(native, model, ids)

    for name, kwargs in (
        ("odd_r", dict(r = 3, i = "orthogonal")),
        ("pissa", dict(i = "pissa")),
        ("olora", dict(i = "olora")),
    ):
        with loading.fsdp2_sharded_loading():
            other = AutoModelForCausalLM.from_pretrained(ckpt, **kw)

        def attempt():
            peft_model = get_peft_model(other, lora(**kwargs))
            native.shard_model(
                peft_model, native.FSDP2Config(param_dtype = torch.float32, device = "cpu")
            )

        out[name] = _raised(attempt)
    return out


CASES = {
    "parity": _case,
    "refusals": _case_refusals,
    "dora": _case_dora,
    "random_init": _case_random_init,
}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
        # The refusal cases end without a collective. Rank 0 hosts the TCPStore: let it exit while the other
        # rank is still setting up a mesh subgroup through that store and the other rank dies on a broken pipe.
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn(
    case,
    world = WORLD,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize(
    "arch,overrides,mode,fit",
    [
        (
            "llama",
            {"intermediate_size": 37},
            "lora",
            False,
        ),  # odd rows: uneven chunks, FSDP2 padding
        (
            "llama",
            {"intermediate_size": 37},
            "lora",
            True,
        ),  # fit layout: frozen chunks gathered back
        ("llama", {"intermediate_size": 37}, "full", False),
        ("qwen3", None, "lora", False),
        ("qwen3", None, "full", False),
        ("nemotron_h", None, "full", False),
        ("nemotron_h", None, "expert_lora", False),
        ("qwen3_moe", None, "full", False),
        ("qwen3_moe", None, "expert_lora", False),
        ("qwen3_moe", {"num_experts": 5}, "full", False),  # uneven chunks
        ("mixtral", None, "lora", False),
        ("glm4_moe", None, "expert_lora", False),
        ("gpt_oss", None, "full", False),
        ("qwen2_5_vl", None, "lora", False),  # vision tower + projector linears sliced too
        # FSDP2Config.ignored_params naming a sharded-loaded weight: gathered whole and kept replicated.
        ("llama", {"intermediate_size": 37}, "full", "ignore"),
        ("llama", {"intermediate_size": 37}, "lora", "ignore"),
        ("llama", {"intermediate_size": 37}, "lora_mts", False),
        # A load-specific key_mapping (VLM-prefixed checkpoint of a text decoder).
        ("llama", {"intermediate_size": 37}, "lora", "remap"),
    ],
)
def test_sharded_loading_matches_full_load_shard_model(arch, overrides, mode, fit):
    ignore, remap = None, fit == "remap"
    if not _transformers_5():
        if mode == "expert_lora" and arch in MOE:
            pytest.skip("transformers 4 has no stacked expert parameters")
        if remap:
            pytest.skip(
                "text-only loads pass no key_mapping on transformers 4, whose own full load refuses it"
            )
    if fit == "ignore":
        fit, ignore = False, IGNORED[mode == "lora"]
    if remap:
        fit = False
    with tempfile.TemporaryDirectory() as ckpt:
        _save(arch, ckpt, overrides, remap = remap)
        results = _spawn(
            "parity", ckpt = ckpt, mode = mode, fit = fit, arch = arch, ignore = ignore, remap = remap
        )
    sliced = [r["stats"]["read_bytes_sliced"] for r in results]
    for rank, res in enumerate(results):
        assert res["models"] == 1
        ignored_full, ignored_sharded = res["ignored"]
        assert ignored_sharded == ignored_full == ([(True, True)] if ignore else []), res["ignored"]
        assert res["diffs"] == [], (rank, res["diffs"][:6])
        assert res["dtensors"] > 0
        # 3 steps bitwise equal to the full load (losses, clipped grad norms, final local shards).
        assert res["out"] == res["ref"], (rank, res["out"], res["ref"])
        assert res["trained_diffs"] == [], (rank, res["trained_diffs"][:6])
        assert res["unsharded"] and "shard it first" in res["unsharded"], res["unsharded"]
        stats = res["stats"]
        # This rank read only its own rows of the sliced weights, everything else whole, nothing twice.
        assert stats["read_bytes_sliced"] == res["expect_sliced"] > 0, stats
        size = res["element_size"]
        assert (
            stats["read_bytes_full"] == stats["replicated_numel"] * size + res["buffer_bytes"]
        ), stats
        loaded, full = res["numel"]
        assert loaded == full - stats["sharded_numel"] + res["expect_sliced"] // size < full
    assert sum(sliced) == results[0]["stats"]["sharded_numel"] * results[0]["element_size"]


def test_sharded_loading_refusals():
    with tempfile.TemporaryDirectory() as ckpt:
        _save("llama", ckpt, None)
        results = _spawn("refusals", ckpt = ckpt)
    for res in results:
        assert "safetensors checkpoints only" in (res["4bit"] or ""), res["4bit"]
        assert "QLoRA" in res["4bit"]
        assert "1-D shard mesh" in (res["2d"] or ""), res["2d"]
        assert "cpu_offload" in (res["offload"] or ""), res["offload"]


def test_sharded_loading_refuses_dora():
    with tempfile.TemporaryDirectory() as ckpt:
        _save("llama", ckpt, {"intermediate_size": 37})
        results = _spawn("dora", ckpt = ckpt)
    for res in results:
        assert res["full"] is None, res["full"]
        assert "use_dora" in (res["dora"] or "") and "full" in res["dora"], res["dora"]
        assert "trainable_token_indices" in (res["tokens"] or ""), res["tokens"]


@pytest.mark.parametrize("init", ["orthogonal", "gaussian", True])
def test_sharded_loading_random_lora_init_matches_one_process(init):
    """Random LoRA inits read only full in/out features and dtype, not sharded rows; after
    shard_model's sync every rank holds the one-process init, and an AdamW step matches."""
    with tempfile.TemporaryDirectory() as ckpt:
        _save("llama", ckpt, {"intermediate_size": 37})
        results = _spawn("random_init", ckpt = ckpt, init = init)
    for rank, res in enumerate(results):
        assert res["sliced"] > 0
        assert res["error"] is None, res["error"]
        ref = res["init_ref"]
        assert set(res["init_local"]) == set(res["init_sharded"]) == set(ref) and ref
        for name, full in ref.items():
            assert res["init_local"][name].shape == full.shape, name
            if rank == 0:  # same seed as the one-process run: the sharded rows change nothing
                assert torch.equal(res["init_local"][name], full), name
            assert torch.equal(res["init_sharded"][name], full), name
        if init == "orthogonal":
            for name, A in ref.items():
                if ".lora_A." in name:
                    B = ref[name.replace(".lora_A.", ".lora_B.")]
                    assert A.abs().sum() > 0 and B.abs().sum() > 0, name
                    torch.testing.assert_close(B @ A, torch.zeros_like(B @ A), rtol = 0, atol = 1e-6)
        loss_ref, norm_ref, grads_ref, step_ref = res["step_ref"]
        loss, norm, grads, step = res["step"]
        assert loss == pytest.approx(loss_ref, rel = 1e-6)
        assert norm == pytest.approx(norm_ref, rel = 1e-5)
        assert set(grads) == set(grads_ref) and grads
        for name in grads_ref:
            torch.testing.assert_close(grads[name], grads_ref[name], rtol = 1e-4, atol = 1e-6, msg = name)
        for name in step_ref:
            torch.testing.assert_close(step[name], step_ref[name], rtol = 1e-4, atol = 1e-6, msg = name)
        assert "rank to be even" in (res["odd_r"] or ""), res["odd_r"]
        for name in ("pissa", "olora"):
            assert "reads the base weight" in (res[name] or ""), (name, res[name])


def test_chunk_rows_match_fully_shard():
    _, loading = _load_module()
    for rows in (1, 2, 5, 7, 37, 64):
        for world in (1, 2, 3, 4, 8):
            chunks = list(torch.arange(rows).chunk(world))
            chunks += [torch.empty(0, dtype = torch.long)] * (world - len(chunks))
            for rank in range(world):
                start, stop = loading._chunk_rows(rows, world, rank)
                assert torch.equal(torch.arange(rows)[start:stop], chunks[rank]), (
                    rows,
                    world,
                    rank,
                )


def test_env_wrapper_is_inert_without_the_flag(monkeypatch):
    _, loading = _load_module()
    monkeypatch.delenv("UNSLOTH_FSDP2_SHARDED_LOAD", raising = False)
    calls = []
    wrapped = loading.sharded_load_env(lambda *a, **k: calls.append((a, k)) or "ok")
    assert wrapped(1, x = 2) == "ok" and calls == [((1,), {"x": 2})]
    assert loading.fsdp2_sharded_load_requested() is False
    monkeypatch.setenv("UNSLOTH_FSDP2_SHARDED_LOAD", "1")
    monkeypatch.setenv("UNSLOTH_FSDP2", "0")
    assert loading.fsdp2_sharded_load_requested() is False
