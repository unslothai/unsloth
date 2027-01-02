# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Exports in a DDP script: called by every process or by one, one folder is written once and nobody waits for ever."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_FORCE_CPU"] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

# As llama.cpp's converter: the file is there a while before the process ends.
_CONVERTER = """import os, sys, time
out = sys.argv[sys.argv.index("--outfile") + 1]
if os.path.exists(os.environ["CONVERTER_FAILS"]):
    sys.exit("the disk is full")
time.sleep(0.3)
with open(out, "wb") as f:
    f.write(b"GGUF")
with open(os.environ["CONVERTER_CALLS"], "a") as f:
    f.write("one\\n")
time.sleep(0.7)
"""


def _model(tmp):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    base = os.path.join(tmp, "base")
    torch.manual_seed(0)
    config = LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = False)
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(base), config)
    return model, PreTrainedTokenizerFast.from_pretrained(base)


def _checkpoint(tmp):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    base = os.path.join(tmp, "base")
    LlamaForCausalLM(config).save_pretrained(base)
    words = Tokenizer(models.WordLevel({"<unk>": 0, "</s>": 1, "a": 2}, unk_token = "<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = words, unk_token = "<unk>", eos_token = "</s>", pad_token = "</s>"
    ).save_pretrained(base)


def _cases(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from unsloth import save

    llama = os.path.join(tmp, f"llama{rank}")
    os.makedirs(llama)
    with open(os.path.join(llama, "convert_lora_to_gguf.py"), "w") as f:
        f.write(_CONVERTER)
    calls, fails = os.path.join(tmp, "calls"), os.path.join(tmp, "fails")
    os.environ.update(CONVERTER_CALLS = calls, CONVERTER_FAILS = fails)
    save.LLAMA_CPP_DEFAULT_DIR = llama
    save.install_llama_cpp = lambda *a, **k: None
    save._newer_lora_gguf_converter = lambda converter, *a, **k: converter
    model, tokenizer = _model(tmp)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    out = {}

    def converted():
        """Conversions since the last call, once every process is here."""
        dist.barrier()
        count = 0
        if os.path.exists(calls):
            with open(calls) as f:
                count = len(f.read().split())
        dist.barrier()
        if rank == 0 and count:
            os.unlink(calls)
        dist.barrier()
        return count

    def gguf(folder, **kwargs):
        return save.unsloth_save_pretrained_gguf(
            model, os.path.join(tmp, folder), tokenizer, save_method = "lora", **kwargs
        )

    def stand_in(name, seconds = 0.5):
        """Replaces the slow part of an export by one that writes a file and counts."""

        def write(*args, **kwargs):
            time.sleep(seconds)
            with open(calls, "a") as f:
                f.write(f"{name}\n")

        return write

    one = gguf("same")
    out["same"] = (os.path.basename(one), os.path.isfile(one), converted())
    out["files"] = sorted(os.listdir(os.path.join(tmp, "same")))
    ggml = save.unsloth_convert_lora_to_ggml_and_save_locally(
        model, os.path.join(tmp, "ggml"), tokenizer
    )
    out["ggml"] = (os.path.isfile(ggml), converted())
    # The same folder again is a new export, not the old result.
    out["again"] = (os.path.isfile(gguf("same")), converted())
    out["two folders"] = (os.path.isfile(gguf(f"own{rank}")), converted())
    if rank == 0:
        gguf("guarded")
    out["guarded"] = converted()
    out["main process flag"] = (gguf("flag", is_main_process = rank == 0) is not None, converted())
    if rank == 0:
        open(fails, "w").close()
    dist.barrier()
    try:
        gguf("broken")
        out["broken"] = "no error"
    except Exception as e:
        out["broken"] = str(e)
    dist.barrier()
    if rank == 0:
        os.unlink(fails)
    dist.barrier()
    out["after an error"] = (os.path.isfile(gguf("broken")), converted())

    from transformers import AutoModelForCausalLM

    # Transformers 5 saves nothing on process 1 by itself.
    plain, own = AutoModelForCausalLM.from_pretrained(os.path.join(tmp, "base")), f"whole{rank}"
    save.unsloth_generic_save_pretrained_merged(plain, os.path.join(tmp, own), tokenizer)
    out["own whole model"] = sorted(os.listdir(os.path.join(tmp, own)))
    merged = os.path.join(tmp, "merged")
    if rank == 0:
        model.save_pretrained(merged)
    dist.barrier()
    save.unsloth_generic_save_pretrained_merged(model, merged, tokenizer)
    out["merged"] = sorted(os.listdir(merged))
    dist.barrier()
    out["merged gives the trained model back"] = trainable == [
        n for n, p in model.named_parameters() if p.requires_grad
    ]

    save.require_torchao = lambda *a, **k: None
    from unsloth import import_fixes

    import_fixes.require_torchao = lambda *a, **k: None
    save.savable_torchao_config = lambda config: config
    write = stand_in("torchao")

    def quantize(model, *args, **kwargs):
        model.config.quantization_config = {"quant_method": "torchao"}
        write()

    save._unsloth_save_torchao_with_given_config = quantize
    save.unsloth_save_pretrained_torchao(
        model, os.path.join(tmp, "torchao"), tokenizer, torchao_config = object()
    )
    out["torchao"] = converted()
    out["config unchanged"] = getattr(model.config, "quantization_config", None) is None
    save._unsloth_save_openvino = stand_in("openvino")
    save.unsloth_save_pretrained_openvino(model, os.path.join(tmp, "openvino"), tokenizer)
    out["openvino"] = converted()
    save.unsloth_save_pretrained_openvino(
        model, os.path.join(tmp, "openvino"), tokenizer, quantization_type = f"int{4 + 4 * rank}"
    )
    out["other quantization"] = converted()
    save.unsloth_save_pretrained_openvino(
        model, os.path.join(tmp, "openvino"), tokenizer, ratio = 0.5 + rank
    )
    out["other option"] = converted()
    save._unsloth_save_lora_gguf = stand_in("push")
    start = time.monotonic()
    save.unsloth_push_to_hub_gguf(model, "someone/model", tokenizer, save_method = "lora", token = "x")
    out["push waited"] = time.monotonic() - start >= 0.5
    out["push"] = converted()
    return out


def _merged_gguf(rank, world, tmp):
    """The real merge and export; only llama.cpp's converter and quantizer are stand-ins."""
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from unsloth import save

    calls = os.path.join(tmp, "calls")

    def made(kind, path):
        with open(path, "wb") as f:
            f.write(b"GGUF")
        with open(calls, "a") as f:
            f.write(f"{kind}\n")
        time.sleep(0.5)

    def convert_to_gguf(model_name, input_folder, quantization_type, **kwargs):
        assert os.path.isfile(os.path.join(input_folder, "model.safetensors"))
        path = f"{model_name}.{quantization_type.upper()}.gguf"
        made("convert", path)
        return [path], False

    def quantize_gguf(input_gguf, output_gguf, quant_type, **kwargs):
        assert os.path.isfile(input_gguf)
        made("quantize", output_gguf)

    save.check_llama_cpp = lambda *a, **k: ("llama-quantize", "convert.py")
    save._download_convert_hf_to_gguf = lambda *a, **k: ("convert.py", None, None)
    save.convert_to_gguf, save.quantize_gguf = convert_to_gguf, quantize_gguf
    model, tokenizer = _model(tmp)
    dist.barrier()
    result = save.unsloth_save_pretrained_gguf(
        model, os.path.join(tmp, "out"), tokenizer, quantization_method = "q4_k_m"
    )
    dist.barrier()
    with open(calls) as f:
        return {
            "result": result,
            "exist": all(os.path.isfile(p) for p in result["gguf_files"]),
            "calls": sorted(f.read().split()),
            "left": sorted(f for f in os.listdir(result["gguf_directory"])),
        }


def _turns(rank, world, tmp):
    """Which process writes, and whose result the other gets, when they do not call at the same time."""
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from unsloth.models import ddp_export

    ddp_export._GRACE_SECONDS = 4.0
    out = {}

    def export(
        case,
        folder,
        result,
        seconds = 0.2,
    ):
        wrote, start = [], time.monotonic()

        def call():
            time.sleep(seconds)
            wrote.append(rank)
            return result

        got = ddp_export.export_once(os.path.join(tmp, folder), "save", call)
        out.setdefault(case, []).append((got, bool(wrote), time.monotonic() - start >= 4.0))

    def train():
        dist.all_reduce(torch.ones(1))

    for step in range(3):
        train()
        if rank == 1:
            export("callback on process 1", f"checkpoint{step}", step)
    train()
    if rank == 1:
        export("still writing", "busy", "old", 2.0)
        train()
    else:
        time.sleep(0.7)
        ahead = dist.all_reduce(torch.ones(1), async_op = True)
        export("still writing", "busy", "new")
        ahead.wait()
    train()
    if rank == 1:
        export("folder used before", "best", "old")
    train()
    if rank == 0:
        export("folder used before", "best", "new")
        for step in range(2):
            export("guarded, then every process", "last", step)
    train()
    time.sleep(1.0 * (rank == 0))
    ddp_export._ALONE.clear()
    export("guarded, then every process", "last", "final")
    train()
    time.sleep(1.5 * rank)
    export("one process late", "late", "first")
    export("one process late", "late", "second", 3.0)
    train()
    return out


def _broken_counter(rank, world, tmp):
    """Without a usable count of collectives no export is skipped, none gets another's result, nothing hangs."""
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from unsloth.models import ddp_export

    ddp_export._GRACE_SECONDS = 2.0
    group, out = type(dist.distributed_c10d._get_default_group()), {}

    def raises(self):
        raise RuntimeError("no sequence number")

    counters = {
        "raises": raises,
        "raises on one": raises if rank else (lambda self: 5),
        "differs": lambda self: 5 + rank,
        "missing": None,
    }
    for name, counter in counters.items():
        if counter is None:
            del group._get_sequence_number_for_group
            assert not hasattr(dist.group.WORLD, "_get_sequence_number_for_group")
        else:
            group._get_sequence_number_for_group = counter
        ddp_export._ALONE.clear()
        folder = os.path.join(tmp, name)
        written = folder + ".txt"

        def export(
            result,
            seconds = 0.2,
            options = None,
        ):
            def call():
                time.sleep(seconds)
                with open(written, "w") as f:
                    f.write(result)
                return result

            return ddp_export.export_once(folder, "save", call, options = options)

        def on_disk():
            with open(written) as f:
                return f.read()

        got = out[name] = {}
        # An old export of process 1, then process 0 alone asks for the same folder.
        if rank == 1:
            export("old")
        dist.barrier()
        if rank == 0:
            got["alone"] = (export("new"), on_disk())
        dist.barrier()
        got["together"] = export("both", 1.0)
        got["after"] = on_disk()
        dist.barrier()
        time.sleep(1.0 * rank)
        got["late"] = (export("q4", options = "q4"), export("q8", options = "q8"))
        dist.barrier()
    return out


def _worker(rank, world, port, tmp, what):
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
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        torch.save(globals()[what](rank, world, tmp), os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _run(what):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        _checkpoint(tmp)
        procs = [ctx.Process(target = _worker, args = (r, 2, port, tmp, what)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        for p in procs:
            if p.is_alive():
                p.kill()
        assert codes == [0, 0]
        results = [torch.load(os.path.join(tmp, f"result_{r}.pt")) for r in range(2)]
    if "skip" in results[0]:
        pytest.skip(reason = f"import unsloth failed on this host: {results[0]['skip']}")
    return results


def test_merged_gguf_called_by_every_process():
    first, second = _run("_merged_gguf")
    assert first["calls"] == ["convert", "quantize"], first
    assert first["exist"] and second["exist"]
    assert second["result"]["gguf_files"] == first["result"]["gguf_files"]
    assert not [f for f in first["left"] if f.endswith(".tmp") or f.startswith(".")], first["left"]


def test_each_process_gets_the_export_of_its_own_call():
    first, second = _run("_turns")
    # (result, wrote it, waited for process 0)
    assert second["callback on process 1"] == [(0, True, True), (1, True, False), (2, True, False)]
    assert first["still writing"] == [("new", True, False)]
    assert second["folder used before"] == [("old", True, False)]
    assert first["folder used before"] == [("new", True, False)]
    assert first["guarded, then every process"][-1] == ("final", True, False)
    assert second["guarded, then every process"] == [("final", False, False)]
    assert first["one process late"] == [("first", True, False), ("second", True, False)]
    assert second["one process late"] == [("first", False, False), ("second", False, False)]


def test_a_counter_that_fails_skips_no_export_and_hangs_nobody():
    first, second = _run("_broken_counter")
    for name in ("raises", "raises on one", "differs", "missing"):
        assert first[name]["alone"] == ("new", "new"), (name, first)
        for res in (first[name], second[name]):
            assert (res["together"], res["after"]) == ("both", "both"), (name, res)
            assert res["late"] == ("q4", "q8"), (name, res)


def test_exports_under_ddp():
    results = _run("_cases")
    for rank, res in enumerate(results):
        assert res["same"] == ("base-lora-f16.gguf", True, 1)
        assert not [f for f in res["files"] if f.endswith(".tmp")], res["files"]
        assert res["ggml"] == (True, 1)
        assert res["again"] == (True, 1)
        assert res["two folders"] == (True, 2)
        assert res["guarded"] == 1
        assert res["main process flag"] == (rank == 0, 1)
        assert res["after an error"] == (True, 1)
        assert "model.safetensors" in res["own whole model"], res["own whole model"]
        aside = [f for f in res["merged"] if f.startswith("lora_adapter_before_merge")]
        assert aside == ["lora_adapter_before_merge"], res["merged"]
        assert any(f.endswith(".safetensors") for f in res["merged"])
        assert res["merged gives the trained model back"]
        assert (res["torchao"], res["openvino"], res["push"]) == (1, 1, 1)
        assert (res["config unchanged"], res["other quantization"], res["other option"]) == (
            True,
            2,
            2,
        )
        assert res["push waited"] == (rank == 0)  # an upload holds nobody else
    # One process had the error; the other stops too and says whose it was.
    texts = [res["broken"] for res in results]
    assert all("conversion failed (exit 1)" in t for t in texts), texts
    assert ["failed on process 1" in texts[0], "failed on process 0" in texts[1]].count(
        True
    ) == 1, texts


class _Store(dict):
    def add(self, key, n):
        self[key] = self.get(key, 0) + n
        return self[key]

    def set(self, key, value):
        self[key] = value.encode() if isinstance(value, str) else value

    def check(self, keys):
        return all(k in self for k in keys)


def test_a_writer_that_was_killed_does_not_leave_the_others_waiting(monkeypatch):
    from types import SimpleNamespace

    from unsloth.models import ddp_export, tp_replica

    store, dist = _Store(), SimpleNamespace(get_world_size = lambda: 3, get_rank = lambda: 1)
    monkeypatch.setattr(tp_replica, "_dist", lambda: dist)
    monkeypatch.setattr(tp_replica, "_store", lambda: store)
    monkeypatch.setattr(ddp_export, "_alive", lambda pid: False)
    monkeypatch.setattr(ddp_export, "_ALONE", [])
    monkeypatch.setattr(ddp_export, "_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(ddp_export, "_write", lambda *a: "written")
    assert ddp_export.export_once("folder", "save", None) == "written"
    dist.get_rank = lambda: 2  # now as another process
    with pytest.raises(RuntimeError, match = "has ended before it finished"):
        ddp_export.export_once("folder", "save", None)


def test_waiting_for_a_long_export_says_so_once_and_has_no_time_limit(monkeypatch, capsys):
    import threading

    from unsloth.models import _store_codec, ddp_export

    store = _Store()
    store.set("x/writer", '{"rank": 0, "pid": %d}' % os.getpid())
    monkeypatch.setattr(ddp_export, "_SAY_AFTER_SECONDS", 0.2)
    late = threading.Timer(2.0, store.set, ("x/result", _store_codec.encode(("ok", "file"))))
    late.start()
    assert ddp_export._wait(store, "x", "save", "folder")[0] == ("ok", "file")
    assert capsys.readouterr().out.count("waiting for process 0, which writes folder") == 1
