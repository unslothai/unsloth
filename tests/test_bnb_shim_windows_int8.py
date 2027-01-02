# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Windows without bitsandbytes (unsloth/bnb_shim): the stand-in is the default there, an installed bitsandbytes is
never imported, and load_in_8bit runs on its own LLM.int8 layers. CPU only, one fresh interpreter per case."""

import os
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_bnb_shim import run as _run


def run(*args, **kwargs):
    return _run(*args, windows_defaults = True, **kwargs)


def _fake_bitsandbytes(tmp_path):
    package = tmp_path / "bitsandbytes"
    package.mkdir()
    (package / "__init__.py").write_text(
        "raise SystemExit('the installed bitsandbytes was imported')"
    )
    info = tmp_path / "bitsandbytes-0.51.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: bitsandbytes\nVersion: 0.51.0\n")
    return repr(str(tmp_path))


def test_windows_never_imports_the_installed_package(tmp_path):
    out = run(
        f"""
        import importlib.metadata
        sys.path.insert(0, {_fake_bitsandbytes(tmp_path)})
        real, sys.platform = sys.platform, "win32"
        first = shim.install()
        # Studio's start-up registered it; unsloth's own copy finds that instead of adding a second one.
        spec2 = importlib.util.spec_from_file_location("_second", shim.__file__)
        other = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(other)
        second = other.install()
        sys.platform = real
        torch_loaded = "torch" in sys.modules
        import bitsandbytes
        print("OUT " + json.dumps(dict(
            first = first, second = second, shim = shim.is_shim(bitsandbytes), torch_loaded = torch_loaded,
            version = importlib.metadata.version("bitsandbytes"),
            finders = sum(bool(getattr(f, "_unsloth_bnb_shim", False)) for f in sys.meta_path))))
        """,
        mode = "auto",
    )
    assert out == {
        "first": True,
        "second": True,
        "shim": True,
        "torch_loaded": False,
        "version": "0.49.2",
        "finders": 1,
    }


@pytest.mark.parametrize("case", ["intel", "no_torch", "linux", "off"])
def test_where_the_installed_package_still_serves(tmp_path, case):
    out = run(
        f"""
        import importlib.metadata as metadata
        real_version = metadata.version
        case = {case!r}
        def version(name):
            if name == "torch":
                if case == "no_torch":
                    raise metadata.PackageNotFoundError(name)
                return "2.12.0+xpu" if case == "intel" else "2.12.0+cu130"
            return real_version(name)
        metadata.version = version
        shim._real_installed = lambda: True
        shim._real_unusable = lambda: False
        real = sys.platform
        sys.platform = "linux" if case == "linux" else "win32"
        got = shim.install()
        sys.platform = real
        print("OUT " + json.dumps(dict(installed = got)))
        """,
        mode = "0" if case == "off" else "auto",
    )
    assert out["installed"] is False


@pytest.mark.parametrize("version, stand_in", [("2.12.0", True), ("2.12.0+xpu", False)])
def test_a_torch_without_metadata_is_asked_itself(version, stand_in):
    out = run(
        f"""
        import importlib.metadata as metadata, types
        def missing(name):
            raise metadata.PackageNotFoundError(name)
        metadata.version = missing
        sys.modules["torch"] = types.SimpleNamespace(__version__ = {version!r})
        real, sys.platform = sys.platform, "win32"
        got = shim._windows_default()
        sys.platform = real
        print("OUT " + json.dumps(dict(got = got)))
        """,
        mode = "auto",
    )
    assert out["got"] is stand_in


def test_int8_layers_follow_the_switch():
    body = """
        shim.install()
        import bitsandbytes as bnb
        try:
            shim.refuse_int8(True)
            bnb.nn.Linear8bitLt(8, 8, has_fp16_weights = False)
            got = "built"
        except RuntimeError as error:
            got = str(error)
        print("OUT " + json.dumps(dict(got = got)))
        """
    auto = {"UNSLOTH_BNB_SHIM_INT8": "auto"}
    find = "importlib.machinery.PathFinder.find_spec"
    spec = "importlib.machinery.ModuleSpec(name, None{})"
    # Missing, a leftover folder without a module, installed.
    for package in (None, spec.format(""), spec.format(", origin = '__init__.py'")):
        seen = f"real = {find}; {find} = lambda name, path = None, target = None: {package} if path is None and name == 'bitsandbytes' else real(name, path, target)"
        got = run(f"\n        import importlib.machinery\n        {seen}" + body, extra_env = auto)[
            "got"
        ]
        assert (got == "built") is ("origin" not in str(package) or sys.platform == "win32"), got
    assert run(body, extra_env = {"UNSLOTH_BNB_SHIM_INT8": "1"})["got"] == "built"
    assert "load_in_8bit" in run(body, extra_env = {"UNSLOTH_BNB_SHIM_INT8": "0"})["got"]


INT8 = {"UNSLOTH_BNB_SHIM_INT8": "1"}


def test_int8_codes_product_and_gradients():
    out = run(
        """
        shim.install()
        import copy
        import torch
        import bitsandbytes as bnb
        torch.manual_seed(0)
        worst, exact = 0.0, True
        for dtype in (torch.float32, torch.bfloat16):
            for bias in (False, True):
                w = torch.randn(48, 80) * torch.linspace(0.01, 3, 48)[:, None]
                w[7] = 0
                layer = bnb.nn.Linear8bitLt(80, 48, bias = bias, has_fp16_weights = False, threshold = 6.0)
                layer.weight = bnb.nn.Int8Params(w.clone(), requires_grad = False, has_fp16_weights = False)
                layer = layer.to("cpu")
                half = w.to(torch.float16).float()
                scb = half.abs().amax(1)
                codes = torch.nan_to_num(torch.round(half * (127.0 / scb[:, None]))).to(torch.int8)
                exact &= torch.equal(layer.weight.data, codes) and torch.equal(layer.weight.SCB, scb)
                dense = (codes.float() * (scb[:, None] * (1.0 / 127.0))).to(dtype)
                x = torch.randn(3, 5, 80, dtype = dtype, requires_grad = True)
                y = layer(x)
                ref_x = x.detach().clone().requires_grad_()
                ref = torch.nn.functional.linear(ref_x, dense, layer.bias)
                y.sum().backward()
                ref.sum().backward()
                worst = max(worst, float((y - ref).detach().abs().max()), float((x.grad - ref_x.grad).abs().max()))
                twin = copy.deepcopy(layer)
                exact &= torch.equal(twin(x), y)
        # The weight trains (has_fp16_weights): straight-through gradient.
        train = bnb.nn.Linear8bitLt(16, 8, bias = False)
        a = torch.randn(4, 16)
        train(a).sum().backward()
        ste = torch.allclose(train.weight.grad, a.sum(0).expand(8, 16), atol = 1e-5)
        print("OUT " + json.dumps(dict(worst = worst, exact = bool(exact), ste = ste)))
        """,
        extra_env = INT8,
    )
    assert out == {"worst": 0.0, "exact": True, "ste": True}


def test_int8_state_dict_round_trip():
    out = run(
        """
        shim.install()
        import torch
        import bitsandbytes as bnb
        def make(seed):
            torch.manual_seed(seed)
            return bnb.nn.Linear8bitLt(32, 16, has_fp16_weights = False).to("cpu")
        a, b = make(0), make(1)
        x = torch.randn(2, 32)
        y = a(x)
        state = a.state_dict()
        keys = sorted(state)
        b.load_state_dict(state)
        try:
            bnb.nn.Linear8bitLt(32, 16, has_fp16_weights = False).load_state_dict({**state, "weight_format": 1})
            wrong = "loaded"
        except ValueError as error:
            wrong = str(error)
        print("OUT " + json.dumps(dict(keys = keys, same = torch.equal(b(x), y), wrong = wrong,
                                       dtypes = [str(state[k].dtype) for k in keys])))
        """,
        extra_env = INT8,
    )
    assert out["keys"] == ["SCB", "bias", "weight", "weight_format"] and out["same"]
    assert out["dtypes"] == ["torch.float32", "torch.float32", "torch.int8", "torch.uint8"]
    assert "row" in out["wrong"]


def test_transformers_and_peft_train_merge_and_reload_8bit(tmp_path):
    pytest.importorskip("peft")
    out = run(
        f"""
        path = {str(tmp_path / "model")!r}
        """
        + """
        shim.install()
        import torch
        import bitsandbytes as bnb
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(0)
        config = LlamaConfig(hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
                             num_key_value_heads = 2, vocab_size = 128, max_position_embeddings = 64)
        LlamaForCausalLM(config).save_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(
            path, quantization_config = BitsAndBytesConfig(load_in_8bit = True), device_map = {"": "cpu"},
            torch_dtype = torch.float32)
        eight = sum(type(m) is bnb.nn.Linear8bitLt for m in model.modules())
        ids = torch.arange(32).view(2, 16)
        with torch.no_grad():
            before = model(ids).logits
        model.save_pretrained(path + "-8bit")
        # Without a dtype, transformers 4 loads an 8-bit checkpoint in float16.
        again = AutoModelForCausalLM.from_pretrained(
            path + "-8bit", device_map = {"": "cpu"}, torch_dtype = torch.float32)
        with torch.no_grad():
            reloaded = again(ids).logits
        lora = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "down_proj"], task_type = "CAUSAL_LM"))
        kinds = sorted({type(m).__module__ + "." + type(m).__name__ for m in lora.modules()
                        if type(m).__name__ == "Linear8bitLt"})
        opt = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr = 1e-2)
        losses = []
        for _ in range(4):
            loss = lora(ids, labels = ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        lora.eval()
        with torch.no_grad():
            tuned = lora(ids).logits
            merged = lora.merge_and_unload()(ids).logits
        print("OUT " + json.dumps(dict(eight = eight, kinds = kinds, reload = torch.equal(before, reloaded),
            falls = losses[-1] < losses[0], merge = float((merged - tuned).norm() / tuned.norm()))))
        """.replace("\n        ", "\n        "),
        extra_env = INT8,
    )
    assert out["eight"] == 14 and out["reload"] and out["falls"]
    assert out["kinds"] == [
        "bitsandbytes.nn.modules.Linear8bitLt",
        "peft.tuners.lora.bnb.Linear8bitLt",
    ]
    assert out["merge"] < 0.02


@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
def test_cpu_dequantize_is_bitwise_the_reference(quant_type):
    out = run(
        f"""
        quant_type = {quant_type!r}
        """
        + """
        shim.install()
        import torch
        import bitsandbytes as bnb
        from bitsandbytes import _quantize as Q
        same = True
        for n in (1, 63, 64, 65, 129, 8192 * 64 + 7, 3 * (1 << 19) + 33):
            for blocksize in (64, 128):
                torch.manual_seed(n)
                codes, absmax = Q.quantize_4bit_torch(torch.randn(n), blocksize, quant_type)
                for dtype in (torch.float32, torch.bfloat16, torch.float16):
                    got = Q.dequantize_4bit_blockwise(codes, absmax, blocksize, quant_type, (n,), dtype)
                    q = torch.stack([codes.view(-1) >> 4, codes.view(-1) & 15], -1).reshape(-1)[:n]
                    table = torch.tensor(Q.NF4_CODE if quant_type == "nf4" else Q.FP4_CODE)
                    want = (table[q.long()] * absmax.float().repeat_interleave(blocksize)[:n]).to(dtype)
                    same &= torch.equal(got, want)
        print("OUT " + json.dumps(dict(same = bool(same))))
        """
    )
    assert out["same"]


def test_no_extra_installs_bitsandbytes_on_windows_except_for_intel_gpus():
    tomllib = pytest.importorskip("tomllib")
    from packaging.requirements import Requirement

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    rows = {"": project["dependencies"], **project["optional-dependencies"]}
    seen = {"win32": set(), "linux": set()}
    for extra, requirements in rows.items():
        for line in requirements:
            requirement = Requirement(line)
            if requirement.name != "bitsandbytes":
                continue
            for platform in seen:
                for machine in ("AMD64" if platform == "win32" else "x86_64", "ARM64"):
                    env = {"sys_platform": platform, "platform_machine": machine}
                    if requirement.marker is None or requirement.marker.evaluate(env):
                        seen[platform].add(extra)
    assert seen["win32"] and all(extra.startswith("intelgputorch") for extra in seen["win32"])
    assert len(seen["linux"]) > 100


def test_studio_registers_it_alone():
    """The image processes: the stand-in from its file, without `import unsloth` or torch."""
    helper = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "studio",
        "backend",
        "utils",
        "bnb_stand_in.py",
    )
    out = run(
        f"""
        sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r})
        import time
        spec = importlib.util.spec_from_file_location("bnb_stand_in", {helper!r})
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        before = len(sys.meta_path)
        real, sys.platform = sys.platform, "darwin"
        elsewhere = [helper.install_bnb_stand_in()]
        # On Linux an installed package keeps serving, also after Studio asked.
        sys.platform, find_spec = "linux", importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a: object() if name == "bitsandbytes" else find_spec(name, *a)
        elsewhere += [helper.install_bnb_stand_in(), len(sys.meta_path) == before]
        importlib.util.find_spec = find_spec
        sys.platform = "win32"
        start = time.perf_counter()
        first = helper.install_bnb_stand_in()
        took = time.perf_counter() - start
        second, support = helper.install_bnb_stand_in(), list(helper.low_bit_support())
        sys.platform = real
        clean = "unsloth" not in sys.modules and "torch" not in sys.modules
        import bitsandbytes
        from bitsandbytes import _quantize
        print("OUT " + json.dumps(dict(elsewhere = elsewhere, first = first, second = second, clean = clean,
            support = support, quick = took < 1.0,
            shim = bool(getattr(bitsandbytes, "__unsloth_shim__", False)), light = _quantize.light(),
            finders = sum(bool(getattr(f, "_unsloth_bnb_shim", False)) for f in sys.meta_path))))
        """,
        mode = "auto",
    )
    assert out == {
        "elsewhere": [False, False, True],
        "first": True,
        "second": True,
        "clean": True,
        "support": [True, True, True, "0.49.2"],
        "quick": True,
        "shim": True,
        "light": True,
        "finders": 1,
    }


def test_cpu_keeps_decoded_weights_within_its_budget_and_drops_them():
    out = run(
        """
        shim.install()
        import gc
        import torch
        import bitsandbytes as bnb
        import bitsandbytes.functional as F
        def layer(seed):
            torch.manual_seed(seed)
            made = bnb.nn.Linear4bit(128, 64, bias = False, quant_type = "nf4", compute_dtype = torch.float32)
            return made.to("cpu")
        one_weight = 128 * 64 * 4
        F._free_ram, F._CPU_DENSE_CHECK_SECONDS = lambda: 4 * (one_weight + 100) - F._CPU_DENSE_USE["held"], 0
        one, two = layer(0), layer(1)
        x = torch.randn(3, 128)
        with torch.inference_mode():
            first = one(x)
        kept, again = len(F._CPU_DENSE), one(x)
        two(x)
        full = len(F._CPU_DENSE)
        x.requires_grad_()
        one(x).sum().backward()  # a weight kept in inference mode still trains
        same = torch.equal(first, again)
        # The same layer with other codes: not the old weight.
        fresh = layer(1)
        one.weight = fresh.weight
        changed = torch.equal(one(x), two(x))
        del one, fresh
        gc.collect()
        print("OUT " + json.dumps(dict(kept = kept, full = full, same = same, changed = changed,
                                       left = len(F._CPU_DENSE), room = F._CPU_DENSE_USE["held"])))
        """
    )
    assert out == {"kept": 1, "full": 1, "same": True, "changed": True, "left": 0, "room": 0}


def test_the_fingerprint_of_a_packed_weight_sees_every_change():
    out = run(
        """
        shim.install()
        import torch
        import bitsandbytes.functional as F
        torch.manual_seed(0)
        def seen(change, size = 3 * 8192 + 100, offset = 0):
            data = torch.randint(0, 256, (size + offset,), dtype = torch.uint8)[offset:]
            entry = [None, None, F._fingerprint(data), None]
            before = F._same_bytes(entry, data) and F._same_bytes(entry, data.view(-1, 1))
            change(data)
            return before and not F._same_bytes(entry, data)
        def one(at): return lambda x: x[at].add_(1)
        def swap(x): x[:16] = torch.cat([x[8:16], x[:8]])
        def swap_rows(x): x[:16384] = torch.cat([x[8192:16384], x[:8192]])
        got = [seen(one(0)), seen(one(8191)), seen(one(20000)), seen(one(-1)), seen(swap), seen(swap_rows),
               seen(lambda x: x.fill_(0)), seen(one(9000), offset = 3), seen(one(5), size = 40)]
        size = sum(x.nbytes for x in F._fingerprint(torch.zeros(1 << 20, dtype = torch.uint8)))
        print("OUT " + json.dumps(dict(got = got, size = size)))
        """
    )
    assert out == {"got": [True] * 9, "size": 1024}


def test_image_processes_load_the_kernels_without_unsloth_zoo():
    pytest.importorskip("triton")
    out = run(
        """
        import os
        os.environ["UNSLOTH_BNB_SHIM_LIGHT"] = "1"
        class Refuse:
            def find_spec(self, name, path = None, target = None):
                if name.partition(".")[0] == "unsloth_zoo" and "." in name:
                    raise AssertionError(name)
        sys.meta_path.insert(0, Refuse())
        shim.install()
        from bitsandbytes import _quantize
        names = ("nf4_quantize", "nf4", "adam8bit_blockwise")
        loaded = [_quantize.kernel_module(name).__name__.rpartition(".")[2] for name in names]
        print("OUT " + json.dumps(dict(loaded = loaded, unsloth = "unsloth" in sys.modules,
            zoo = "unsloth_zoo" in sys.modules)))
        """
    )
    names = ["nf4_quantize", "nf4", "adam8bit_blockwise"]
    assert out == {"loaded": names, "unsloth": False, "zoo": False}
