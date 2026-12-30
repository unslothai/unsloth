# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextvars
import copy
import json
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def worker():
    sys.path.insert(0, str(ROOT / "tests"))
    from _shared.fake_hub import hub_for_this_process

    hub, _ = hub_for_this_process()
    import _zoo_aggressive_cuda_spoof

    _zoo_aggressive_cuda_spoof.apply()
    import huggingface_hub
    from peft import PeftConfig
    from transformers.utils import hub as transformers_hub

    class Own(huggingface_hub.HfApi):
        def list_repo_files(
            self,
            repo_id,
            *,
            extra = None,
            **options,
        ):
            return ["own", extra]

    Own.__qualname__ = "Own"
    globals()["Own"] = Own  # pickle finds a class by its name
    own = Own(library_name = "own")
    shared = hasattr(transformers_hub, "hf_api")
    if shared and "--own" in sys.argv:
        transformers_hub._hf_api = own

    import unsloth  # noqa: F401
    from unsloth import _gguf_load
    from unsloth.models import gguf_packed, loader_utils

    out = {"shared": shared}

    def in_load(fn):
        return loader_utils._load_probe_memo_scope(fn)()

    def attempt(fn):
        try:
            return fn()
        except Exception as error:
            return f"{type(error).__name__}: {error}"

    if shared:
        api = transformers_hub.hf_api()
        stock = Own if "--own" in sys.argv else huggingface_hub.HfApi
        out["plain"] = [
            type(clone) is stock and vars(clone) == vars(api)
            for clone in (
                copy.copy(api),
                copy.deepcopy(api),
                *(pickle.loads(pickle.dumps(api, p)) for p in range(pickle.HIGHEST_PROTOCOL + 1)),
            )
        ]
        out["isinstance"] = isinstance(api, stock)
        out["others untouched"] = type(huggingface_hub.HfApi()) is huggingface_hub.HfApi
        if "--own" in sys.argv:
            out["own argument"] = api.list_repo_files("org/model", extra = 3)
            return out

        hub.commit("org/model", {"config.json": b"{}", "sub/a.model": b"x"})
        kept = {}

        def load():
            transformers_hub.resolve_revision("org/model")
            kept["context"] = contextvars.copy_context()
            hub.take()
            seen = {"load": sorted(api.list_repo_files("org/model")), "load asked": hub.take()}
            files = []
            context = contextvars.copy_context()
            thread = threading.Thread(
                target = context.run, args = (lambda: files.extend(api.list_repo_files("org/model")),)
            )
            thread.start()
            thread.join()
            seen["thread asked"] = len(hub.take())
            for path in ("sub/", "sub/a.model", "nothing"):
                seen[path] = attempt(lambda: list(api.list_repo_tree("org/model", path)))
            return seen

        out["in load"] = in_load(load)
        out["tree outside"] = {
            path: attempt(lambda: list(api.list_repo_tree("org/model", path)))
            for path in ("sub/", "sub/a.model", "nothing")
        }
        hub.commit("org/model", {"new.txt": b"x"})
        out["after"] = api.list_repo_files("org/model")
        out["copied context after"] = kept["context"].run(api.list_repo_files, "org/model")
        hub.take()
        api.model_info("org/model")
        api.model_info("org/model")
        out["asked outside"] = len(hub.take())

    # Commit 1 lacks the adapter files; the first loads cache that, then main moves to commit 2.
    adapter = b'{"peft_type": "LORA", "base_model_name_or_path": "org/base"}'
    hub.commit("org/lora", {"README.md": b"x"})

    def config():
        return _gguf_load._adapter_config("org/lora")[0]

    def probe():
        peft = loader_utils._memo_config_probe(
            PeftConfig.from_pretrained, "org/lora", token = None, revision = None
        )
        return peft.base_model_name_or_path

    def gguf():
        return os.path.basename(gguf_packed._gguf_first_shard("org/lora", "m.gguf", {}))

    loads = {"config": config, "probe": probe, "gguf": gguf}
    out["first"] = {name: attempt(lambda: in_load(fn)) for name, fn in loads.items()}
    hub.commit("org/lora", {"README.md": b"x", "adapter_config.json": adapter, "m.gguf": b"x"})
    route = hub._route
    hub._route = lambda path, token: (
        (503, {}, b"{}") if path.startswith("/api/models/") else route(path, token)
    )
    out["hub hiccup"] = {name: attempt(lambda: in_load(fn)) for name, fn in loads.items()}
    out["hiccup commit"] = in_load(lambda: loader_utils._probed_adapter_commit("org/lora", None))
    hub._route = route
    out["commit"] = in_load(lambda: loader_utils._probed_adapter_commit("org/lora", None))
    out["main"] = hub.repos["org/lora"]["refs"]["main"]
    return out


def _run(*flags):
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, __file__, *flags],
        env = {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""},
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
    )
    found = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, run.stdout[-3000:] + run.stderr[-6000:]
    return json.loads(found[-1].removeprefix("RESULT "))


# One worker: a second one runs the costly module fixture again.
pytestmark = pytest.mark.xdist_group("test_shared_hub_answer_scope")


@pytest.fixture(scope = "module")
def seen():
    import unsloth
    if getattr(unsloth, "_IS_MLX", False):
        pytest.skip("the MLX loader reads models its own way")
    return _run()


@pytest.fixture
def shared(seen):
    if not seen["shared"]:
        pytest.skip("transformers without a shared HfApi")
    return seen


def test_copies_and_pickles_are_plain(shared):
    assert all(shared["plain"]) and shared["isinstance"] and shared["others untouched"], shared


def test_a_callers_own_api_keeps_its_methods(shared):
    own = _run("--own")
    assert own["own argument"] == ["own", 3]
    assert all(own["plain"]) and own["isinstance"]


def test_the_answer_is_read_by_its_load_only(shared):
    assert shared["in load"]["load"] == ["config.json", "sub/a.model"]
    assert shared["in load"]["load asked"] == []
    assert shared["in load"]["thread asked"] == 1
    assert shared["after"] == shared["copied context after"] == ["new.txt"]
    assert shared["asked outside"] == 2


def test_a_missing_folder_is_the_hubs_error(shared):
    for path, answer in shared["tree outside"].items():
        assert shared["in load"][path].split("\n")[0] == answer.split("\n")[0]
        assert "EntryNotFound" in answer


def test_a_hub_hiccup_hides_no_new_file(seen):
    assert seen["first"]["config"] is None and "adapter_config.json" in seen["first"]["probe"]
    assert seen["hub hiccup"] == {
        "config": seen["hub hiccup"]["config"],
        "probe": "org/base",
        "gguf": "m.gguf",
    }
    assert seen["hub hiccup"]["config"]["peft_type"] == "LORA"
    assert seen["hiccup commit"] is None
    assert seen["commit"] == seen["main"]


def test_gguf_helpers_do_without_the_gpu_loader(monkeypatch, tmp_path):
    import huggingface_hub

    from unsloth import _gguf_load

    config = tmp_path / "adapter_config.json"
    config.write_text('{"base_model_name_or_path": "org/base"}', encoding = "utf-8")
    monkeypatch.setitem(sys.modules, "unsloth.models.loader_utils", None)  # an import raises
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **options: str(config))
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "list_repo_files",
        lambda *args, **options: ["tokenizer.json", "m.gguf"],
    )
    assert _gguf_load.adapter_base("org/lora") == "org/base"
    assert _gguf_load.has_tokenizer_files("org/base")
    assert "m.gguf" in str(_gguf_load.gguf_only_base_hint("org/base"))


if __name__ == "__main__":
    print("RESULT " + json.dumps(worker()))
