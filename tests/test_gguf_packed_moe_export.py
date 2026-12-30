# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import errno
import os
import types

import numpy as np
import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

_C = dict(
    hidden = 256,
    heads = 2,
    kv = 1,
    head_dim = 128,
    k_heads = 1,
    v_heads = 2,
    layers = 4,
    experts = 4,
    used = 2,
    expert_ffn = 256,
    shared_ffn = 256,
    vocab = 512,
)
_F16_FIELDS = {"Q8_0": (0,), "Q4_K": (0, 2), "Q6_K": (208,)}
# Small block scales keep activations O(1), so routing is stable under fp32 rounding.
_SCALES = {"Q8_0": 1e-3, "Q4_K": 1e-5, "Q6_K": 1e-5}
_EXPERT_STACKS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
_LORA_RANK = 4


def _blocks(name, rows, cols, seed):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    half = np.array([_SCALES[name]], dtype = np.float16).view(np.uint8)
    for offset in _F16_FIELDS[name]:
        raw[:, offset : offset + 2] = half
    return raw.reshape(rows, ref.row_bytes(t, cols))


def _write_qwen35moe_gguf(path):
    gguf = pytest.importorskip("gguf")
    c = _C
    value_dim, key_dim = c["v_heads"] * c["head_dim"], c["k_heads"] * c["head_dim"]
    arch = "qwen35moe"
    writer = gguf.GGUFWriter(str(path), arch)
    for key, value in {
        "context_length": 256,
        "embedding_length": c["hidden"],
        "block_count": c["layers"],
        "attention.head_count": c["heads"],
        "attention.head_count_kv": c["kv"],
        "attention.key_length": c["head_dim"],
        "attention.value_length": c["head_dim"],
        "rope.dimension_count": 32,
        "full_attention_interval": 4,
        "ssm.conv_kernel": 4,
        "ssm.state_size": c["head_dim"],
        "ssm.group_count": c["k_heads"],
        "ssm.time_step_rank": c["v_heads"],
        "ssm.inner_size": value_dim,
        "expert_count": c["experts"],
        "expert_used_count": c["used"],
        "expert_feed_forward_length": c["expert_ffn"],
        "expert_shared_feed_forward_length": c["shared_ffn"],
    }.items():
        writer.add_uint32(f"{arch}.{key}", value)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    writer.add_array(f"{arch}.rope.dimension_sections", [6, 5, 5, 0])
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(c["vocab"])])
    rng = np.random.default_rng(0)
    seed = iter(range(10_000))

    def quantized(
        name,
        rows,
        cols,
        type_name,
        experts = None,
    ):
        data = _blocks(type_name, rows * (experts or 1), cols, next(seed))
        if experts:
            data = data.reshape(experts, rows, -1)
        writer.add_tensor(name, data, raw_dtype = getattr(gguf.GGMLQuantizationType, type_name))

    def floats(
        name,
        *shape,
        offset = 0.0,
        std = 0.1,
    ):
        writer.add_tensor(name, (offset + std * rng.standard_normal(shape)).astype(np.float32))

    H, E = c["hidden"], c["experts"]
    quantized("token_embd.weight", c["vocab"], H, "Q8_0")
    quantized("output.weight", c["vocab"], H, "Q6_K")
    floats("output_norm.weight", H, offset = 1.0)
    for layer in range(c["layers"]):
        p = f"blk.{layer}."
        floats(p + "attn_norm.weight", H, offset = 1.0)
        floats(p + "post_attention_norm.weight", H, offset = 1.0)
        # Gate and up share a type: transformers concatenates them before dequantizing.
        floats(p + "ffn_gate_inp.weight", E, H, std = 1.0)
        quantized(p + "ffn_gate_exps.weight", c["expert_ffn"], H, "Q4_K", experts = E)
        quantized(p + "ffn_up_exps.weight", c["expert_ffn"], H, "Q4_K", experts = E)
        quantized(p + "ffn_down_exps.weight", H, c["expert_ffn"], "Q6_K", experts = E)
        floats(p + "ffn_gate_inp_shexp.weight", H)
        quantized(p + "ffn_gate_shexp.weight", c["shared_ffn"], H, "Q4_K")
        quantized(p + "ffn_up_shexp.weight", c["shared_ffn"], H, "Q4_K")
        quantized(p + "ffn_down_shexp.weight", H, c["shared_ffn"], "Q6_K")
        if (layer + 1) % 4 == 0:
            quantized(p + "attn_q.weight", 2 * c["heads"] * c["head_dim"], H, "Q4_K")
            quantized(p + "attn_k.weight", c["kv"] * c["head_dim"], H, "Q8_0")
            quantized(p + "attn_v.weight", c["kv"] * c["head_dim"], H, "Q6_K")
            quantized(p + "attn_output.weight", H, c["heads"] * c["head_dim"], "Q4_K")
            floats(p + "attn_q_norm.weight", c["head_dim"], offset = 1.0)
            floats(p + "attn_k_norm.weight", c["head_dim"], offset = 1.0)
            continue
        quantized(p + "attn_qkv.weight", 2 * key_dim + value_dim, H, "Q8_0")
        quantized(p + "attn_gate.weight", value_dim, H, "Q8_0")
        quantized(p + "ssm_beta.weight", c["v_heads"], H, "Q8_0")
        quantized(p + "ssm_alpha.weight", c["v_heads"], H, "Q8_0")
        quantized(p + "ssm_out.weight", H, value_dim, "Q4_K")
        writer.add_tensor(
            p + "ssm_a", -np.exp(0.1 * rng.standard_normal(c["v_heads"])).astype(np.float32)
        )
        floats(p + "ssm_dt.bias", c["v_heads"])
        floats(p + "ssm_conv1d.weight", 2 * key_dim + value_dim, 4)
        floats(p + "ssm_norm.weight", c["head_dim"])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _lora_config(peft):
    return peft.LoraConfig(
        r = _LORA_RANK,
        lora_alpha = 16,  # Scale 4: a merge that drops it is far outside the tolerance.
        target_modules = ["q_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "down_proj"],
        target_parameters = list(_EXPERT_STACKS),
    )


def _randomize_lora(model):
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = generator) * 0.05)


def _read_checkpoint(folder):
    from safetensors.torch import load_file

    tensors = {}
    for name in os.listdir(folder):
        if name.endswith(".safetensors"):
            tensors.update(load_file(os.path.join(folder, name)))
    return tensors


def _assert_is_the_oracle_merge(
    got,
    base,
    merged,
    dtype = torch.bfloat16,
):
    assert not [k for k in got if "weight_packed" in k or "lora_" in k]
    assert set(got) == set(merged), sorted(set(got) ^ set(merged))[:10]
    changed = []
    for key, want32 in merged.items():
        value = got[key]
        assert value.dtype == dtype, (key, value.dtype)
        delta = want32 - base[key]
        want = (base[key].to(dtype).float() + delta).to(dtype)
        if not torch.any(delta):
            assert torch.equal(value, base[key].to(dtype)), key
            continue
        changed.append(key)
        assert value.shape == want.shape, (key, value.shape, want.shape)
        # Absolute slack: B @ A order differs by CPU/BLAS, and base-delta cancellation inflates ulp error.
        spacing = torch.ldexp(
            torch.ones_like(want, dtype = torch.float32),
            torch.frexp(want.float().abs().clamp_min(1e-30))[1] - 8,
        )
        rounding = (
            2
            * (_LORA_RANK + 2)
            * torch.finfo(torch.float32).eps
            * float((base[key].abs() + delta.abs()).max())
        )
        tol = spacing + rounding
        err = (value.float() - want.float()).abs() / tol
        assert float(err.max()) <= 1.0, (key, float(err.max()), float((err * tol / spacing).max()))
        assert float((delta.abs() / tol).max()) > 32, key
    return changed


@pytest.fixture(scope = "module")
def moe_case(tmp_path_factory):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    pytest.importorskip("transformers.models.qwen3_5_moe")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    folder = tmp_path_factory.mktemp("moe")
    _write_qwen35moe_gguf(folder / "tiny-moe.gguf")
    dense = AutoModelForCausalLM.from_pretrained(
        folder, gguf_file = "tiny-moe.gguf", dtype = torch.float32, attn_implementation = "eager"
    )
    with gp.gguf_packed_load(str(folder / "tiny-moe.gguf")):
        packed = AutoModelForCausalLM.from_pretrained(
            folder,
            gguf_file = "tiny-moe.gguf",
            dtype = torch.bfloat16,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    census = packed._unsloth_gguf_packed_census
    if census["packed_experts"] == 0:
        pytest.skip("this unsloth_zoo has no packed expert stacks")
    assert census["packed_experts"] == 2 * _C["layers"], census
    base = {k: v.detach().clone() for k, v in dense.state_dict().items()}
    lora = peft.get_peft_model(packed, _lora_config(peft))
    _randomize_lora(lora)
    oracle = peft.get_peft_model(dense, _lora_config(peft))
    state = peft.get_peft_model_state_dict(lora)
    assert any(".experts." in k for k in state), sorted(state)[:5]
    peft.set_peft_model_state_dict(oracle, state)
    ids = torch.randint(0, _C["vocab"], (2, 11), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        oracle_logits = oracle(input_ids = ids).logits
        with oracle.disable_adapter():
            base_logits = oracle(input_ids = ids).logits
    merged = {k: v.detach().clone() for k, v in oracle.merge_and_unload().state_dict().items()}
    packed_state = {k: v.detach().clone() for k, v in lora.state_dict().items()}
    return dict(
        folder = folder,
        lora = lora,
        packed_state = packed_state,
        base = base,
        merged = merged,
        ids = ids,
        oracle_logits = oracle_logits,
        base_logits = base_logits,
    )


def _assert_packed_model_untouched(case):
    now = case["lora"].state_dict()
    assert now.keys() == case["packed_state"].keys()
    for key, value in case["packed_state"].items():
        assert now[key].dtype == value.dtype and torch.equal(now[key], value), key
    assert gp.is_gguf_packed_model(case["lora"])


def test_the_oracle_merge_is_the_lora_forward(moe_case):
    effect = (moe_case["oracle_logits"] - moe_case["base_logits"]).abs().max()
    assert effect > 0.1, float(effect)
    from transformers import AutoModelForCausalLM

    config = moe_case["lora"].get_base_model().config
    reloaded = AutoModelForCausalLM.from_config(
        config, dtype = torch.float32, attn_implementation = "eager"
    )
    reloaded.load_state_dict(moe_case["merged"], strict = True)
    with torch.no_grad():
        got = reloaded.eval()(input_ids = moe_case["ids"]).logits
    scale = float(moe_case["oracle_logits"].abs().max())
    torch.testing.assert_close(
        got, moe_case["oracle_logits"], rtol = 1e-4, atol = 1e-5 * max(scale, 1.0)
    )


@pytest.fixture
def cpu_merge(monkeypatch):
    # The suite spoofs CUDA; the merge's T4 probe would otherwise initialise CUDA.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NVIDIA A100-SPOOFED")


@pytest.mark.parametrize("reuse", ["1", "0"])
@pytest.mark.parametrize("precreated", [False, True])
def test_merged_16bit_save_of_packed_moe_lora(
    moe_case, tmp_path, cpu_merge, monkeypatch, reuse, precreated
):
    from unsloth.save import unsloth_generic_save

    shards = {}
    write = gp.write_gguf_dense_base

    def record_shards(model, directory, **kwargs):
        result = write(model, directory, **kwargs)
        for name in os.listdir(directory):
            if name.endswith(".safetensors"):
                shards[name] = os.stat(os.path.join(directory, name))
        return result

    monkeypatch.setenv("UNSLOTH_GGUF_REUSE_MERGE_BASE", reuse)
    monkeypatch.setattr(gp, "write_gguf_dense_base", record_shards)
    out = tmp_path / "merged"
    if precreated:
        out.mkdir(mode = 0o750)
        original = out.stat()
    unsloth_generic_save(moe_case["lora"], None, str(out), save_method = "merged_16bit")
    if precreated:
        assert os.path.samestat(original, out.stat())
        assert original.st_mode == out.stat().st_mode
    assert shards
    for name, stat in shards.items():
        assert os.path.samestat(stat, (out / name).stat()) == (reuse == "1"), name
    assert oct(out.stat().st_mode)[-3:] != "700"
    changed = _assert_is_the_oracle_merge(
        _read_checkpoint(out), moe_case["base"], moe_case["merged"]
    )
    for layer in range(_C["layers"]):
        for stack in _EXPERT_STACKS:
            assert f"model.layers.{layer}.{stack}" in changed, (layer, stack)
    assert not list(tmp_path.glob(".unsloth_gguf_dense_base_*"))
    _assert_packed_model_untouched(moe_case)


def _link_folder(link, target):
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory = True)


def test_only_a_new_or_empty_folder_takes_the_merge_files(tmp_path, monkeypatch):
    from unsloth.save import _is_new_or_empty_folder

    out, link = tmp_path / "out", tmp_path / "link"
    assert _is_new_or_empty_folder(str(out))
    out.mkdir()
    _link_folder(link, out)
    assert _is_new_or_empty_folder(str(out))
    assert _is_new_or_empty_folder(str(link))

    with monkeypatch.context() as patch:
        stat = os.stat

        def other_disk(path, **kwargs):
            result = stat(path, **kwargs)
            if os.fspath(path) != str(link):
                return result
            return types.SimpleNamespace(st_dev = result.st_dev + 1, st_mode = result.st_mode)

        patch.setattr(os, "stat", other_disk)
        assert not _is_new_or_empty_folder(str(link))

    with monkeypatch.context() as patch:

        def unreadable(path):
            raise PermissionError(errno.EACCES, "Permission denied", path)

        patch.setattr(os, "listdir", unreadable)
        assert not _is_new_or_empty_folder(str(out))

    (out / ".keep").touch()
    assert not _is_new_or_empty_folder(str(out))
    assert not _is_new_or_empty_folder(str(link))
    assert not _is_new_or_empty_folder(str(out / ".keep"))
    (out / ".keep").unlink()
    out.rmdir()
    assert not _is_new_or_empty_folder(str(link))


def test_a_save_through_a_link_moves_the_files(moe_case, tmp_path, cpu_merge):
    from unsloth.save import unsloth_generic_save

    out, link = tmp_path / "out", tmp_path / "link"
    out.mkdir()
    _link_folder(link, out)
    unsloth_generic_save(moe_case["lora"], None, str(link), save_method = "merged_16bit")
    assert os.path.samefile(link, out)
    _assert_is_the_oracle_merge(_read_checkpoint(out), moe_case["base"], moe_case["merged"])


@pytest.mark.parametrize("fails", ["merge", "move"])
def test_a_failed_save_leaves_the_premade_folder_empty(
    moe_case, tmp_path, cpu_merge, monkeypatch, fails
):
    import shutil

    import unsloth_zoo.saving_utils as zoo
    from unsloth.save import unsloth_generic_save

    out = tmp_path / "merged"
    out.mkdir()
    before_failure = []
    if fails == "merge":
        merge = zoo.merge_and_overwrite_lora

        def failing_merge(*args, **kwargs):
            merge(*args, **kwargs)
            before_failure.extend(os.listdir(kwargs["save_directory"]))
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(zoo, "merge_and_overwrite_lora", failing_merge)
    else:
        replace = os.replace

        def cross_device(src, dst, **kwargs):
            if os.path.dirname(os.fspath(dst)) == str(out):
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return replace(src, dst, **kwargs)

        def full_disk(src, dst):
            if os.path.basename(src) == "config.json":
                with open(dst, "wb") as file:
                    file.write(b"{")
                before_failure.extend(os.listdir(out))
                raise OSError(errno.ENOSPC, "No space left on device")
            shutil.copyfile(src, dst)

        monkeypatch.setattr(os, "replace", cross_device)
        monkeypatch.setattr(shutil, "move", full_disk)
    with pytest.raises(OSError, match = "No space left"):
        unsloth_generic_save(moe_case["lora"], None, str(out), save_method = "merged_16bit")
    assert any(name.endswith(".safetensors") for name in before_failure)
    assert os.listdir(out) == []
    assert not list(tmp_path.glob(".unsloth_gguf_dense_base_*"))


@pytest.mark.parametrize("fails", [False, True])
def test_a_studio_export_moves_the_files_into_its_premade_folder(
    moe_case, tmp_path, cpu_merge, monkeypatch, fails
):
    for module in ("structlog", "fastapi"):
        pytest.importorskip(module)
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "studio" / "backend"))
    import core.export.export as studio
    import unsloth.save as S

    class Tokenizer:
        def save_pretrained(self, save_directory, **kwargs):
            (Path(save_directory) / "tokenizer.json").write_text("{}", encoding = "utf-8")

    out, moved, move = tmp_path / "exports" / "model", [], S._move_merged_model

    def record(source, target):
        assert os.path.isdir(target) and os.listdir(target) == []
        moved.extend(name for name in os.listdir(source) if name.endswith(".safetensors"))
        if fails:
            monkeypatch.setattr(S, "_place_gguf_output", place_until_config)
        move(source, target)

    place = S._place_gguf_output

    def place_until_config(src, dst):
        if dst.endswith("config.json"):
            raise OSError(errno.ENOSPC, "No space left on device")
        place(src, dst)

    monkeypatch.setattr(S, "_move_merged_model", record)
    monkeypatch.setattr(studio, "_IS_MLX", False)
    monkeypatch.setattr(studio, "_export_runtime_available", lambda: True)
    monkeypatch.setattr(studio, "resolve_export_write_dir", Path)
    lora = moe_case["lora"]
    save = types.MethodType(S.unsloth_generic_save_pretrained_merged, lora)
    monkeypatch.setattr(lora, "save_pretrained_merged", save, raising = False)
    backend = object.__new__(studio.ExportBackend)
    backend.__dict__.update(
        current_model = lora,
        current_tokenizer = Tokenizer(),
        current_checkpoint = str(moe_case["folder"]),
        is_peft = True,
        is_vision = False,
        decision = None,
        diffusion_lm_profile = None,
    )
    ok, message, path = backend.export_merged_model(str(out), format_type = "16-bit (FP16)")
    assert moved, message
    assert not list(out.parent.glob(".unsloth_gguf_dense_base_*"))
    if fails:
        assert not ok and "No space left" in message
        assert os.listdir(out) == []
        return
    assert ok, message
    assert os.path.samefile(path, out)
    assert (out / "config.json").is_file() and (out / "tokenizer.json").is_file()
    _assert_is_the_oracle_merge(_read_checkpoint(out), moe_case["base"], moe_case["merged"])


def test_config_is_moved_last(tmp_path, monkeypatch):
    import unsloth.save as S

    source, target = tmp_path / "source", tmp_path / "target"
    (source / "extra").mkdir(parents = True), target.mkdir()
    for name in ("config.json", "model.safetensors", "extra/a.txt"):
        (source / name).touch()
    moved, place = [], S._place_gguf_output

    def killed_before_config(src, dst):
        if dst.endswith("config.json"):
            raise KeyboardInterrupt
        place(src, dst)
        moved.append(os.path.basename(dst))

    monkeypatch.setattr(S, "_place_gguf_output", killed_before_config)
    with monkeypatch.context() as patch:
        patch.setattr(os, "listdir", lambda path: ["config.json", "model.safetensors", "extra"])
        with pytest.raises(KeyboardInterrupt):
            S._move_merged_model(str(source), str(target))
    assert moved == ["model.safetensors", "extra"]
    assert os.listdir(target) == []


@pytest.mark.parametrize("precreated", [False, True])
def test_merged_16bit_save_fits_beside_its_own_temporary_copy(
    moe_case, tmp_path, cpu_merge, monkeypatch, precreated
):
    import inspect
    import shutil

    from unsloth.save import unsloth_generic_save
    from unsloth_zoo.saving_utils import prepare_saving

    if "merges_in_place" not in inspect.signature(prepare_saving).parameters:
        pytest.skip("this unsloth_zoo checks the disk for a second copy")
    write, usage = gp._write_gguf_dense_base, type(shutil.disk_usage(tmp_path))
    monkeypatch.setattr(
        gp,
        "_write_gguf_dense_base",
        lambda model, folder, dtype, _: write(model, folder, dtype, 1 << 20),
    )
    unsloth_generic_save(moe_case["lora"], None, str(tmp_path / "full"), save_method = "merged_16bit")
    size = sum(f.stat().st_size for f in (tmp_path / "full").iterdir())
    shutil.rmtree(tmp_path / "full")

    def limited(_path):
        used = sum(f.stat().st_size for f in tmp_path.rglob("*") if f.is_file())
        return usage(int(size * 1.3), used, int(size * 1.3) - used)

    monkeypatch.setattr(shutil, "disk_usage", limited)
    out = tmp_path / "merged"
    if precreated:
        out.mkdir()
    unsloth_generic_save(moe_case["lora"], None, str(out), save_method = "merged_16bit")
    _assert_is_the_oracle_merge(_read_checkpoint(out), moe_case["base"], moe_case["merged"])


def test_merged_16bit_save_moves_across_file_systems(moe_case, tmp_path, cpu_merge, monkeypatch):
    # `link/../out` puts the temporary folder and the output on different file systems.
    from unsloth.save import unsloth_generic_save

    out = tmp_path / "merged"
    replace, refused = os.replace, []

    def cross_device(src, dst, **kwargs):
        if os.path.dirname(os.fspath(dst)) == str(out):
            refused.append(dst)
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", cross_device)
    unsloth_generic_save(moe_case["lora"], None, str(out), save_method = "merged_16bit")
    assert refused
    _assert_is_the_oracle_merge(_read_checkpoint(out), moe_case["base"], moe_case["merged"])
    assert not list(tmp_path.glob(".unsloth_gguf_dense_base_*"))


def test_gguf_export_of_packed_moe_lora_hands_the_converter_the_merge(
    moe_case, tmp_path, monkeypatch, cpu_merge
):
    import unsloth.save as save_mod

    seen = {}

    def _save_to_gguf(**kwargs):
        folder = kwargs.get("model_directory") or kwargs.get("save_directory")
        seen.update(_read_checkpoint(folder))
        output = tmp_path / "out_gguf" / "model.Q8_0.gguf"
        output.parent.mkdir(exist_ok = True)
        output.write_bytes(b"GGUF")
        return [str(output)], True, False

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _t: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_a, **_kw: None)
    monkeypatch.setattr(save_mod, "_preflight_gguf_disk", lambda **kw: (kw["save_directory"], True))
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_a, **_kw: None)
    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)

    class _Tokenizer:
        bos_token_id = 1
        chat_template = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [[self.bos_token_id, 7]]}

        def save_pretrained(
            self,
            save_directory = None,
            **kwargs,
        ):
            pass

    save_mod.unsloth_save_pretrained_gguf(
        moe_case["lora"], str(tmp_path / "out"), tokenizer = _Tokenizer(), quantization_method = "q8_0"
    )
    assert seen
    changed = _assert_is_the_oracle_merge(seen, moe_case["base"], moe_case["merged"])
    assert sum(k.endswith(_EXPERT_STACKS) for k in changed) == 2 * _C["layers"]
    assert not list(tmp_path.glob(".unsloth_gguf_dense_base_*"))
    _assert_packed_model_untouched(moe_case)
