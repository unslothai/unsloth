# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

from core.inference import diffusion_lora as dl
from core.inference import video as vid
from core.inference import video_lora
from core.inference.video_families import detect_video_family

H3 = detect_video_family("", override = "minimax-h3")
PIKA = "Pika-Labs/Pika-H3-Flex"
TURBO = "Pika-Labs/Pika-H3-Flex-Turbo-LoRA"
LX = "lightx2v/Minimax-h3-Turbo"
REPOS = {
    PIKA: [
        "audio_vae/diffusion_pytorch_model.safetensors",
        "comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors",
        "comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
        "fl2va/adapter.safetensors",
        "fl2va/manifest.json",
        "ref2va/adapter.safetensors",
        "ref2va/manifest.json",
        "text_encoder/model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00007.safetensors",
        "transformer_ref/diffusion_pytorch_model-00001-of-00007.safetensors",
        "vae/diffusion_pytorch_model-00001-of-00002.safetensors",
    ],
    TURBO: [
        "pika_h3_flex_turbo_2step_draft_ref2va.safetensors",
        "pika_h3_flex_turbo_4step_fl2va.safetensors",
        "pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors",
        "pika_h3_flex_turbo_4step_ref2va.safetensors",
        "pika_h3_flex_turbo_8step_hd_fl2va.safetensors",
    ],
    LX: [
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_fp8.safetensors",
        "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
        "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors",
    ],
    "a/ref-first": ["x_h3_ref2va.safetensors", "y_style.safetensors", "z_style.safetensors"],
    "a/draft-first": ["a_ref2va.safetensors", "b_draft_t2v.safetensors", "c_t2v.safetensors"],
    "a/dirs": ["one/critic.safetensors", "two/lora.safetensors"],
    "a/both": ["h3-realism-people-t2v-i2v-r2v.safetensors"],
    "a/style": ["style.safetensors"],
    "a/x-H3_Ref2VA-LoRA": ["warp_3500.safetensors"],
    "a/MiniMax-H3-Image-Swap": ["h3_image_swap.safetensors"],
    "a/two": ["one.safetensors", "two.safetensors"],
    "a/pipeline": ["transformer/diffusion_pytorch_model.safetensors", "vae/x.safetensors"],
    "a/sub": ["1000/anime-motion-1000.safetensors", "README.md"],
    "a/subs": ["high/a.safetensors", "low/b.safetensors"],
}


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_files", lambda _self, repo, **_k: list(REPOS[repo])
    )


def _picked(repo, task):
    ((name,),) = dl.lora_plan_files(
        [(repo, 1.0)], family = "minimax-h3", hf_token = None, task = task
    ).values()
    return name


@pytest.mark.parametrize(
    "repo, task, file",
    [
        (PIKA, "fl2va", "fl2va/adapter.safetensors"),
        (PIKA, "ref2va", "ref2va/adapter.safetensors"),
        (TURBO, "fl2va", "pika_h3_flex_turbo_4step_fl2va.safetensors"),
        (LX, "ref2va", "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"),
        ("a/draft-first", "fl2va", "c_t2v.safetensors"),
        ("a/sub", "fl2va", "1000/anime-motion-1000.safetensors"),
    ],
)
def test_a_file_made_for_the_loaded_model_comes_first(hub, repo, task, file):
    assert _picked(repo, task) == file


@pytest.mark.parametrize(
    "repo, task",
    [
        (LX, "fl2va"),
        (TURBO, "ref2va"),
        ("a/both", "fl2va"),
        ("a/both", "ref2va"),
        ("a/style", "fl2va"),
        ("a/two", "fl2va"),
        ("a/x-H3_Ref2VA-LoRA", "fl2va"),
        ("a/MiniMax-H3-Image-Swap", "fl2va"),
        ("a/ref-first", "fl2va"),
    ],
)
def test_what_a_repo_gave_before_stays_when_no_file_says_better(hub, repo, task):
    assert _picked(repo, task) == _picked(repo, None) == sorted(REPOS[repo])[0]


def test_the_faster_pika_brings_its_own_steps_to_the_text_model(hub):
    from core.inference.video_minimax_h3_turbo import recipe_of_name
    assert recipe_of_name(_picked(TURBO, "fl2va")) == (4, 6.0)


def _headers(monkeypatch, **told):
    import huggingface_hub
    def parse(_self, _repo, name, **_kwargs):
        metadata, keys = told[name.split("/")[0]]
        return types.SimpleNamespace(metadata = metadata, tensors = dict.fromkeys(keys))

    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", parse)


LORA = ["blocks.0.attn.lora_A.weight"]


@pytest.mark.parametrize(
    "told, file",
    [
        (
            {"one": ({"task": "T2VA"}, LORA), "two": ({"task": "T2VA"}, LORA)},
            "one/critic.safetensors",
        ),
        ({"one": ({"task": "ref2va"}, LORA), "two": ({}, LORA)}, "two/lora.safetensors"),
        ({"one": (None, ["head.weight"]), "two": (None, LORA)}, "two/lora.safetensors"),
    ],
)
def test_the_headers_decide_when_no_name_does(hub, monkeypatch, told, file):
    _headers(monkeypatch, **told)
    assert _picked("a/dirs", "fl2va") == file


def test_the_user_is_asked_only_when_nothing_tells(hub, monkeypatch):
    one_labelled = {"one": ({"task": "T2VA"}, LORA), "two": ({}, LORA)}
    for told in (one_labelled, {"one": ({}, LORA), "two": ({}, LORA)}, {}):
        _headers(monkeypatch, **told)
        with pytest.raises(dl.LoraFileChoiceError, match = "after a colon: one/critic.*two/lora"):
            _picked("a/dirs", "fl2va")
    _headers(monkeypatch, one = ({"t": "ref2v"}, LORA), two = ({"t": "ref2v"}, LORA))
    with pytest.raises(dl.LoraFileChoiceError, match = "only files made for another one"):
        _picked("a/dirs", "fl2va")


def test_a_named_file_is_taken_as_it_is(hub):
    name = "pika_h3_flex_turbo_2step_draft_ref2va.safetensors"
    assert _picked(f"{TURBO}:{name}", "fl2va") == name


def test_a_pipeline_repo_has_no_lora(hub):
    for task in ("fl2va", None):
        with pytest.raises(FileNotFoundError, match = "no .safetensors/.gguf LoRA file"):
            dl.lora_plan_files([("a/pipeline", 1.0)], family = "minimax-h3", hf_token = None, task = task)


def test_other_models_keep_their_choice_and_find_a_subfolder(hub):
    assert _picked("a/two", None) == "one.safetensors"
    assert _picked("a/sub", None) == "1000/anime-motion-1000.safetensors"
    with pytest.raises(dl.LoraFileChoiceError, match = "high/a.safetensors, low/b.safetensors"):
        _picked("a/subs", None)


def test_a_cached_file_does_not_answer_for_the_user(hub, monkeypatch):
    monkeypatch.setattr(dl, "resolve_specs", lambda *_a, **_k: pytest.fail("took the cached file"))
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    with pytest.raises(dl.LoraFileChoiceError):
        video_lora.planned_side_branch_quant(
            H3, None, [("a/dirs", 1.0)], hf_token = None, task = "fl2va"
        )


def test_offline_the_cached_file_in_its_subfolder_is_found(monkeypatch, tmp_path):
    import huggingface_hub

    for name in ("fl2va/adapter.safetensors", "fl2va/manifest.json"):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_a, **_k: str(tmp_path))
    assert dl._pick_task_weight_file(PIKA, None, True, "fl2va") == "fl2va/adapter.safetensors"
    with pytest.raises(dl.LoraFileChoiceError):
        dl._pick_task_weight_file(PIKA, None, True, "ref2va")


@pytest.mark.parametrize("name, wanted", [("adapter", True), ("style", False)])
def test_the_manifest_comes_with_the_adapter(monkeypatch, tmp_path, name, wanted):
    import huggingface_hub

    snapshot = tmp_path / "models--Pika-Labs--Pika-H3-Flex" / "snapshots" / "abc" / "fl2va"
    path = snapshot / f"{name}.safetensors"
    asked = []
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda _repo, file, **_k: asked.append(file)
    )
    monkeypatch.setattr(video_lora, "_unbakeable_feature", lambda _path: None)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda *_a, **_k: [dl.ResolvedLora(PIKA, "pika", str(path), "safetensors", 1.0)],
    )
    video_lora.resolve([(PIKA, 1.0)], family = "minimax-h3", hf_token = None, task = "fl2va")
    assert ("fl2va/manifest.json" in asked) is wanted
    asked.clear()
    video_lora.resolve([(PIKA, 1.0)], family = "ltx-2", hf_token = None)
    assert "fl2va/manifest.json" not in asked


def test_the_load_says_which_file_it_took(tmp_path):
    root = tmp_path / "models--Pika-Labs--Pika-H3-Flex" / "snapshots" / "abc"
    pipe = types.SimpleNamespace()
    specs = [("a/off", 0.0), (PIKA, 1.0), (f"{PIKA}:x.safetensors", 1.0), ("mine", 1.0)]
    paths = [
        root / "fl2va" / "adapter.safetensors",
        root / "x.safetensors",
        tmp_path / "mine.safetensors",
    ]
    video_lora.mark_baked(pipe, tuple((f"l{n}", str(p), 1.0) for n, p in enumerate(paths)), specs)
    assert video_lora.baked_lora_files(pipe) == {PIKA: "fl2va/adapter.safetensors"}
    assert video_lora.baked_lora_files(None) == {}


@pytest.mark.parametrize("task, lines", [("fl2va", 1), ("ref2va", 0), (None, 0)])
def test_the_log_says_that_a_kept_file_is_for_the_other_model(monkeypatch, tmp_path, task, lines):
    path = tmp_path / "models--a--x" / "snapshots" / "abc" / "x_h3_ref2va.safetensors"
    said = []
    monkeypatch.setattr(video_lora.logger, "warning", lambda text, *args: said.append(text % args))
    monkeypatch.setattr(video_lora, "_unbakeable_feature", lambda _path: None)
    monkeypatch.setattr(video_lora, "_fetch_hub_adapter_config", lambda *_a: None)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda *_a, **_k: [dl.ResolvedLora("a/x", "x", str(path), "safetensors", 1.0)],
    )
    video_lora.resolve([("a/x", 1.0)], family = "minimax-h3", hf_token = None, task = task)
    assert (
        said
        == ["video.lora_file: 'x_h3_ref2va.safetensors' says it was made for the other model"]
        * lines
    )


def test_the_task_of_a_load():
    assert vid._lora_task(H3, "pipeline", None, None) == "fl2va"
    assert vid._lora_task(H3, "pipeline", None, "ref2va") == "ref2va"
    assert vid._lora_task(types.SimpleNamespace(name = "ltx-2.5"), "pipeline", None, None) is None


def test_every_h3_lora_lookup_of_a_load_says_the_task():
    def is_task(node):
        return any(
            getattr(getattr(n, "func", None), "id", "") == "_lora_task" for n in ast.walk(node)
        )

    def functions(node):
        return [n for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    lookups, without = 0, []
    for function in functions(ast.parse(Path(vid.__file__).read_text(encoding = "utf-8"))):
        nested = {
            id(n) for inner in functions(function) if inner is not function for n in ast.walk(inner)
        }
        own = [n for n in ast.walk(function) if id(n) not in nested]
        names = {
            target.id
            for node in own
            if isinstance(node, ast.Assign) and is_task(node.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for call in own:
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            if getattr(call.func.value, "id", "") != "video_lora" or call.func.attr not in (
                "resolve",
                "planned_side_branch_quant",
            ):
                continue
            lookups += 1
            task = next((k.value for k in call.keywords if k.arg == "task"), None)
            if task is None or not (is_task(task) or getattr(task, "id", "") in names):
                without.append(call.lineno)
    assert lookups >= 5 and not without, f"video.py lines without the task of the load: {without}"


def test_the_menu_offers_no_lora_of_the_other_h3_model(monkeypatch):
    own = dl.LoraCatalogEntry("mine", "Mine", "local", "safetensors", ("minimax-h3",))
    monkeypatch.setattr(dl, "_scan_local", lambda: [own])
    listed = lambda task: {e.id for e in dl.list_loras(family = "minimax-h3", task = task)}  # noqa: E731
    assert len(listed(None)) == 3 and listed("fl2va") == listed(None)
    assert listed("ref2va") == {"mine"}
